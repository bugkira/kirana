# src/kirana/processing/pipeline.py

import asyncio
import logging
from typing import Any
from uuid import UUID

import tiktoken  # Для токенизатора
from langchain_core.language_models import BaseLanguageModel

from kirana.config.settings import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    GlobalEntityCatalogRepository,
    GlossaryRepository,
    SourceDocumentRepository,
)
from kirana.fandom_wiki.pipeline import run_fandom_wiki_for_document_with_clients

# Сессия БД из PG
# Конфиг и результаты фаз
from kirana.processing.common.models import (
    PipelineStage,
    ProcessedDocContext,
    ProcessingStatus,
    StructuredUnitInternal,
    TextFragment,
    UnitSummaryRecord,
)
from kirana.processing.common.phase_results import (
    InitialPhaseResult,
    VectorizationPhaseResult,
)
from kirana.processing.common.pipeline_config import ProcessingPipelineConfig
from kirana.processing.container import PipelineDependencies
from kirana.processing.exceptions import (
    EnrichmentError,
    FileAccessError,
    ParsingError,
    ProcessingError,
    StorageError,
    UnsupportedFormatError,
)

# Шаги пайплайна
from kirana.processing.steps import (
    chunking_step,
    coreference_step,
    db_logging_step,
    enrichment_step,
    initialization_step,
    ner_step,
    parsing_step,
    preprocessing_step,
    raptor_step,
    storage_step,
    unit_vectorization_and_storage_step,
    vectorization_step,
)
from kirana.processing.steps.pronoun_detection_step import detect_pronouns
from kirana.processing.steps.character_extraction_v2.adapter import to_document_entity_registry
from kirana.processing.steps.character_extraction_v2.step import build_character_dictionary_v2
from kirana.processing.steps.coreference_step import (
    DocumentEntityRegistry,
    GlobalEntityCatalogSnapshot,
)

logger = logging.getLogger(__name__)

__all__ = ["ProcessingPipelineConfig", "run_processing_pipeline"]


async def _run_pipeline_phase_initial(
    *,
    source_id: UUID,
    context: ProcessedDocContext,
    pipeline_config: ProcessingPipelineConfig,
    dependencies: PipelineDependencies,
    tokenizer_instance: tiktoken.Encoding | None,
) -> InitialPhaseResult:
    """Шаги 1–5: mark processing, preprocess, parse, save doc/units,
    chunking."""
    await initialization_step.mark_as_processing(
        source_id=source_id,
        source_doc_repo=dependencies.source_doc_repo,
    )
    await initialization_step.update_pipeline_stage_best_effort(
        source_id=source_id,
        source_doc_repo=dependencies.source_doc_repo,
        stage=PipelineStage.PARSE_AND_STRUCTURE,
    )
    await preprocessing_step.preprocess_file(context=context)
    all_units: list[StructuredUnitInternal] = await parsing_step.parse_document_structure(
        context=context,
    )
    if not all_units:
        logger.warning(
            "Парсинг не вернул структурных единиц для source_id: %s. Документ может быть пустым.",
            source_id,
        )
    if not context.extracted_metadata:
        logger.error(
            "Метаданные не были извлечены (context.extracted_metadata is None) для source_id %s",
            source_id,
        )
        msg = "Extracted metadata is missing before saving ProcessedDocument"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        )
    await db_logging_step.save_processed_document(
        context=context,
        processed_doc_repo=dependencies.processed_doc_repo,
    )
    if all_units:
        await db_logging_step.save_structural_units(
            context=context,
            units=all_units,
            structural_unit_repo=dependencies.structural_unit_repo,
        )
    else:
        logger.info("Нет юнитов для сохранения в БД для source_id: %s", source_id)
    text_fragments = await chunking_step.chunk_document_units(
        context=context,
        all_units=all_units,
        chunker_strategy_name=pipeline_config.chunker_strategy,
        chunk_size=pipeline_config.chunk_size,
        chunk_overlap=pipeline_config.chunk_overlap,
        keep_separator=pipeline_config.keep_separator,
        tokenizer_instance=tokenizer_instance,
    )
    await initialization_step.update_pipeline_stage_best_effort(
        source_id=source_id,
        source_doc_repo=dependencies.source_doc_repo,
        stage=PipelineStage.CHUNKING,
    )
    return InitialPhaseResult(
        all_units=all_units,
        text_fragments=text_fragments,
    )


async def _run_raptor_phase(
    *,
    source_id: UUID,
    context: ProcessedDocContext,
    text_fragments: list[TextFragment],
    pipeline_config: ProcessingPipelineConfig,
    dependencies: PipelineDependencies,
    llm: BaseLanguageModel[Any],
    llm_semaphore: asyncio.Semaphore,
) -> list[UnitSummaryRecord]:
    """Сохраняет чанки/резюме для RAPTOR, запускает RAPTOR, сохраняет векторы
    юнитов в Qdrant."""
    unit_summary_records: list[UnitSummaryRecord] = []
    try:
        await storage_step.save_chunks_and_summaries_for_raptor(
            context=context,
            fragments=text_fragments,
            chunk_pg_repo=dependencies.chunk_pg_repo,
            es_client=dependencies.es_client,
        )
    except (DatabaseError, StorageError):
        logger.exception(
            "Ошибка при сохранении chunks/резюме перед RAPTOR для source_id: %s",
            source_id,
        )
        return unit_summary_records
    logger.info("Запуск RAPTOR суммаризации для source_id: %s...", source_id)
    try:
        async with llm_semaphore:
            unit_summary_records = await raptor_step.generate_raptor_summaries(
                processed_doc_id=context.processed_doc_id,
                structural_unit_repo=dependencies.structural_unit_repo,
                chunk_repo=dependencies.chunk_pg_repo,
                es_client=dependencies.es_client,
                llm=llm,
                max_length=200,
            )
        logger.info("RAPTOR суммаризация завершена для source_id: %s", source_id)
    except EnrichmentError as e:
        logger.exception(
            "Ошибка при RAPTOR суммаризации для source_id: %s: %s",
            source_id,
            e.message,
        )
        return unit_summary_records
    if unit_summary_records and context.processed_doc_id:
        try:
            await unit_vectorization_and_storage_step.save_unit_vectors_to_qdrant(
                unit_summaries=unit_summary_records,
                document_id=context.processed_doc_id,
                source_id=context.source_id,
                collection_name=pipeline_config.qdrant_chunk_collection_name,
                vector_db_client=dependencies.vector_db_client,
                vectorizer_model_name=pipeline_config.vectorizer_model,
            )
        except (DatabaseError, OSError, ConnectionError, TimeoutError):
            logger.exception(
                "Ошибка при сохранении векторов юнитов в Qdrant для source_id: %s",
                source_id,
            )
    return unit_summary_records


def _should_run_raptor(
    *,
    llm: BaseLanguageModel[Any] | None,
    process_only_chunks: bool,
    all_units: list[StructuredUnitInternal],
    processed_doc_id: UUID | None,
    text_fragments: list[TextFragment],
) -> bool:
    """Проверяет, нужно ли запускать RAPTOR (полный режим с иерархической
    суммаризацией)."""
    return bool(
        llm and not process_only_chunks and all_units and processed_doc_id and text_fragments,
    )


async def _run_ner_coref_enrich(  # noqa: PLR0915
    *,
    source_id: UUID,
    context: ProcessedDocContext,
    text_fragments: list[TextFragment],
    dependencies: PipelineDependencies,
    llm: BaseLanguageModel[Any] | None,
    llm_semaphore: asyncio.Semaphore,
) -> tuple[DocumentEntityRegistry | None, list[str], Any]:
    """Сначала NER по всем чанкам (кандидаты-упоминания), затем Coreference и
    обогащение параллельно.

    Порядок NER → Coref соответствует чтению: сначала выделяем сущности в
    тексте, потом связываем их с уже накопленным контекстом; параллельный
    запуск Coref до завершения NER давал бы гонку на хвосте документа.
    Суммаризация не зависит от Coref — после NER может идти вместе с Coref
    под общим семафором LLM.
    """
    entity_registry_ref: list[DocumentEntityRegistry | None] = [None]
    glossary_ref: list[Any] = [None]
    global_catalog_snapshot_ref: list[GlobalEntityCatalogSnapshot | None] = [None]
    phase_warnings: list[str] = []

    async def _character_v2_task() -> None:
        logger.info("Запуск этапа Character Extraction v2 для source_id: %s...", source_id)
        try:
            async with llm_semaphore:
                dictionary = await build_character_dictionary_v2(
                    fragments=text_fragments,
                    context=context,
                    llm=llm,
                    fragments_per_window=settings.character_v2_fragments_per_window,
                    overlap=settings.character_v2_overlap_fragments,
                    state_top_k=settings.character_v2_state_top_k,
                    state_recency_windows=settings.character_v2_state_recency_windows,
                )
            if dictionary is None:
                entity_registry_ref[0] = None
                logger.warning("Character v2: dictionary is None (no entities)")
            else:
                entity_registry_ref[0] = to_document_entity_registry(dictionary=dictionary)
                logger.info(
                    "Character v2: extracted %s characters (registry=%s)",
                    len(dictionary.characters),
                    len(entity_registry_ref[0].list_all_canonical_names())
                    if entity_registry_ref[0] is not None
                    else None,
                )
            logger.info("Character Extraction v2 завершен для source_id: %s", source_id)
        except EnrichmentError:
            logger.exception("Ошибка в Character Extraction v2 для source_id: %s", source_id)
            phase_warnings.append("Character v2 failed")

    async def _ner_task() -> None:
        logger.info("Запуск этапа NER для source_id: %s...", source_id)
        try:
            async with llm_semaphore:
                await ner_step.extract_entities_from_chunks(
                    fragments=text_fragments,
                    ner_category_repo=dependencies.ner_category_repo,
                )
            logger.info("NER завершен для source_id: %s", source_id)
        except EnrichmentError:
            logger.exception("Ошибка при извлечении сущностей для source_id: %s", source_id)
            phase_warnings.append("NER failed")

    async def _coref_task() -> None:
        logger.info("Запуск этапа Coreference Resolution для source_id: %s...", source_id)
        try:
            async with llm_semaphore:
                if settings.coref_global_catalog_first_enabled:
                    reg, snap = await coreference_step.resolve_coreferences_global_catalog_first(
                        fragments=text_fragments,
                        context=context,
                        llm=llm,
                    )
                    entity_registry_ref[0] = reg
                    global_catalog_snapshot_ref[0] = snap
                else:
                    entity_registry_ref[0] = await coreference_step.resolve_coreferences(
                        fragments=text_fragments,
                        context=context,
                        llm=llm,
                    )
                    if (
                        settings.coref_phase2_enabled
                        and entity_registry_ref[0] is not None
                        and llm is not None
                    ):
                        logger.info(
                            "Phase 2 coref (повторный проход) для source_id: %s",
                            source_id,
                        )
                        entity_registry_ref[0] = (
                            await coreference_step.refine_coreferences_phase2(
                                fragments=text_fragments,
                                context=context,
                                llm=llm,
                                draft_registry=entity_registry_ref[0],
                            )
                        )
            logger.info("Coreference Resolution завершен для source_id: %s", source_id)
        except EnrichmentError:
            logger.exception("Ошибка при разрешении кореференций для source_id: %s", source_id)
            phase_warnings.append("Coreference failed")

    async def _enrich_task() -> None:
        logger.info("Запуск этапа обогащения (суммаризация чанков) для source_id: %s...", source_id)
        try:
            async with llm_semaphore:
                await enrichment_step.generate_chunk_summaries(
                    fragments=text_fragments,
                    llm=llm,
                    max_length=100,
                    use_entity_canonical_names=settings.enrichment_use_entity_canonical_names,
                )
            logger.info("Суммаризация чанков завершена для source_id: %s", source_id)
        except EnrichmentError as e:
            logger.exception(
                "Ошибка при генерации резюме для source_id: %s: %s",
                source_id,
                e.message,
            )
            phase_warnings.append("Chunk summarization failed")

    async def _glossary_task() -> None:
        if not settings.glossary_pipeline_enabled:
            return
        from kirana.glossary.pipeline_step import build_glossary_for_fragments

        logger.info("Запуск этапа Glossary для source_id: %s...", source_id)
        try:
            if settings.glossary_pipeline_llm_enabled and llm is not None:
                async with llm_semaphore:
                    glossary_ref[0] = await build_glossary_for_fragments(
                        fragments=text_fragments,
                        llm=llm,
                        llm_enabled=True,
                        batch_size=settings.glossary_llm_batch_size,
                        max_examples=settings.glossary_llm_max_examples,
                        max_retries=settings.glossary_llm_max_retries,
                        only_oov=settings.glossary_llm_only_oov,
                    )
            else:
                glossary_ref[0] = await build_glossary_for_fragments(
                    fragments=text_fragments,
                    llm=None,
                    llm_enabled=False,
                    batch_size=settings.glossary_llm_batch_size,
                    max_examples=settings.glossary_llm_max_examples,
                    max_retries=settings.glossary_llm_max_retries,
                    only_oov=settings.glossary_llm_only_oov,
                )
            g = glossary_ref[0]
            if g is not None and g.error:
                phase_warnings.append(f"Glossary: {g.error}")
            logger.info("Этап Glossary завершен для source_id: %s", source_id)
        except Exception:
            logger.exception("Ошибка в Glossary для source_id: %s", source_id)
            phase_warnings.append("Glossary failed")
            if settings.glossary_pipeline_fail_fast:
                raise

    await _ner_task()
    if settings.pronoun_detection_enabled:
        detect_pronouns(text_fragments)
    if settings.character_extraction_v2_enabled:
        await _character_v2_task()
    else:
        await _coref_task()
    parallel: list[Any] = []
    parallel.append(_enrich_task())
    if settings.glossary_pipeline_enabled:
        parallel.append(_glossary_task())
    await asyncio.gather(*parallel)
    return (
        entity_registry_ref[0],
        phase_warnings,
        glossary_ref[0],
        global_catalog_snapshot_ref[0],
    )


async def _run_pipeline_phase_vectorization_through_raptor(
    *,
    source_id: UUID,
    context: ProcessedDocContext,
    all_units: list[StructuredUnitInternal],
    text_fragments: list[TextFragment],
    pipeline_config: ProcessingPipelineConfig,
    dependencies: PipelineDependencies,
    llm: BaseLanguageModel[Any] | None,
) -> VectorizationPhaseResult:
    """Векторизация, NER, coreference, enrichment, save for RAPTOR, RAPTOR,
    unit vectors."""
    logger.info("Начало векторизации данных...")
    await vectorization_step.vectorize_data(
        context=context,
        fragments=text_fragments,
        units_to_vectorize=None,
        process_only_chunks=True,
        vectorizer_model_name=pipeline_config.vectorizer_model,
    )
    llm_semaphore = asyncio.Semaphore(pipeline_config.max_concurrent_llm_tasks)
    # Для режима "только чанки" (process_only_chunks=True) нам достаточно:
    # чанкинга + векторизации + storage (ES/Qdrant). LLM-зависимые enrichment/coref
    # часто самые долгие и нестабильные; выключаем их, чтобы ingest был надёжным.
    llm_for_aux = None if pipeline_config.process_only_chunks else llm
    (
        entity_registry,
        phase_warnings,
        glossary_result,
        global_catalog_snapshot,
    ) = await _run_ner_coref_enrich(
        source_id=source_id,
        context=context,
        text_fragments=text_fragments,
        dependencies=dependencies,
        llm=llm_for_aux,
        llm_semaphore=llm_semaphore,
    )
    unit_summary_records: list[UnitSummaryRecord] = []
    if _should_run_raptor(
        llm=llm,
        process_only_chunks=pipeline_config.process_only_chunks,
        all_units=all_units,
        processed_doc_id=context.processed_doc_id,
        text_fragments=text_fragments,
    ):
        assert llm is not None  # гарантировано _should_run_raptor
        unit_summary_records = await _run_raptor_phase(
            source_id=source_id,
            context=context,
            text_fragments=text_fragments,
            pipeline_config=pipeline_config,
            dependencies=dependencies,
            llm=llm,
            llm_semaphore=llm_semaphore,
        )
    return VectorizationPhaseResult(
        text_fragments=text_fragments,
        unit_summary_records=unit_summary_records,
        entity_registry=entity_registry,
        glossary=glossary_result,
        global_catalog_snapshot=global_catalog_snapshot,
        warnings=phase_warnings,
    )


async def _run_pipeline_phase_final(
    *,
    source_id: UUID,
    context: ProcessedDocContext,
    text_fragments: list[TextFragment],
    pipeline_config: ProcessingPipelineConfig,
    dependencies: PipelineDependencies,
    entity_registry: DocumentEntityRegistry | None,
    glossary: Any | None = None,
    global_catalog_snapshot: GlobalEntityCatalogSnapshot | None = None,
) -> list[str]:
    """Сохранение чанков/векторов/обогащения. Возвращает предупреждения пост-шагов (профиль персонажей)."""
    phase_warnings: list[str] = []
    await initialization_step.update_pipeline_stage_best_effort(
        source_id=source_id,
        source_doc_repo=dependencies.source_doc_repo,
        stage=PipelineStage.PERSIST_STORAGE,
    )
    await storage_step.save_processed_data(
        context=context,
        processed_fragments=text_fragments,
        chunk_pg_repo=dependencies.chunk_pg_repo,
        es_client=dependencies.es_client,
        vector_db_client=dependencies.vector_db_client,
        qdrant_chunk_collection_name=pipeline_config.qdrant_chunk_collection_name,
        process_only_chunks=pipeline_config.process_only_chunks,
        ner_repo=dependencies.ner_repo,
        entity_repo=dependencies.entity_repo,
        entity_registry=entity_registry,
        source_doc_repo=dependencies.source_doc_repo,
        source_id=source_id,
    )
    if (
        settings.glossary_pipeline_enabled
        and context.processed_doc_id is not None
        and glossary is not None
    ):
        # Lazy import: glossary depends on optional heavy deps (e.g. pymorphy3).
        from kirana.glossary.pipeline_step import (
            entries_for_persistence,
            glossary_run_status,
            persist_params_from_app_settings,
        )
        from kirana.glossary.schemas import GLOSSARY_COLD_SCHEMA_VERSION

        try:
            gloss_repo = GlossaryRepository(dependencies.chunk_pg_repo.session)
            run_status, run_err = glossary_run_status(glossary)
            gloss_entries = entries_for_persistence(glossary)
            await gloss_repo.replace_document_glossary(
                processed_doc_id=context.processed_doc_id,
                source_id=context.source_id,
                params=persist_params_from_app_settings(),
                cold_schema=GLOSSARY_COLD_SCHEMA_VERSION,
                llm_schema=glossary.llm_schema,
                model_id=glossary.llm_model_id,
                status=run_status,
                error=run_err,
                entries=gloss_entries,
            )
            logger.info(
                "Glossary сохранён: processed_doc_id=%s status=%s entries=%s",
                context.processed_doc_id,
                run_status,
                len(gloss_entries),
            )
        except Exception:
            logger.exception(
                "Glossary: сбой сохранения для processed_doc_id=%s",
                context.processed_doc_id,
            )
            if settings.glossary_pipeline_fail_fast:
                raise
            phase_warnings.append("Glossary persist failed")
    if context.processed_doc_id is not None and global_catalog_snapshot is not None:
        try:
            gec_repo = GlobalEntityCatalogRepository(dependencies.chunk_pg_repo.session)
            await gec_repo.upsert_document_global_entity_catalog(
                processed_doc_id=context.processed_doc_id,
                schema_version=global_catalog_snapshot.schema_version,
                model_id=global_catalog_snapshot.model_id,
                raw_ner_stats=global_catalog_snapshot.raw_ner_stats,
                llm_catalog_response=global_catalog_snapshot.llm_catalog_response,
                pre_merge_entities=global_catalog_snapshot.pre_merge_entities,
                merged_entities=global_catalog_snapshot.merged_entities,
            )
            logger.info(
                "Global entity catalog snapshot сохранён: processed_doc_id=%s",
                context.processed_doc_id,
            )
        except Exception:
            logger.exception(
                "Global entity catalog: сбой сохранения для processed_doc_id=%s",
                context.processed_doc_id,
            )
            phase_warnings.append("Global entity catalog persist failed")
    if settings.character_profile_pipeline_enabled and context.processed_doc_id is not None:
        if dependencies.ner_repo is None or dependencies.entity_repo is None:
            msg = "Character profile: пропуск (ner_repo или entity_repo не заданы)."
            logger.warning(msg)
            phase_warnings.append(msg)
        elif not isinstance(dependencies.es_client, ElasticsearchClient):
            msg = (
                "Character profile: пропуск (ES-клиент не ElasticsearchClient, нужен get_chunk_texts_bulk)."
            )
            logger.warning(msg)
            phase_warnings.append(msg)
        else:
            try:
                out = await run_fandom_wiki_for_document_with_clients(
                    processed_doc_id=context.processed_doc_id,
                    session=dependencies.chunk_pg_repo.session,
                    es_client=dependencies.es_client,
                    processed_format=context.detected_format,
                    fail_fast_override=settings.character_profile_fail_fast,
                )
                logger.info(
                    "Character profile A/B/C: processed_doc_id=%s status=%s prompt_profile=%s "
                    "chunks_total=%s entities_merged=%s phase_a_errors=%s phase_b_errors=%s phase_c_errors=%s",
                    context.processed_doc_id,
                    out.get("status"),
                    out.get("prompt_profile"),
                    out.get("chunks_total"),
                    out.get("entities_merged"),
                    out.get("phase_a_errors"),
                    out.get("phase_b_errors"),
                    out.get("phase_c_errors"),
                )
                if out.get("status") != "done":
                    phase_warnings.append(f"Character profile: не завершён — {out!r}")
                elif (out.get("phase_a_errors") or 0) + (out.get("phase_b_errors") or 0) + (
                    out.get("phase_c_errors") or 0
                ) > 0:
                    phase_warnings.append(
                        f"Character profile: завершён с ошибками фаз A/B/C — {out!r}",
                    )
            except Exception:
                logger.exception(
                    "Character profile: сбой для processed_doc_id=%s",
                    context.processed_doc_id,
                )
                if settings.character_profile_fail_fast:
                    raise
                phase_warnings.append("Character profile: исключение при прогоне (см. логи).")
    return phase_warnings


async def _mark_pipeline_failed(
    source_id: UUID | None,
    source_doc_repo: SourceDocumentRepository,
    error_message: str,
) -> None:
    """Обновляет статус на FAILED в БД при ошибке пайплайна."""
    if not source_id:
        return
    try:
        await initialization_step.mark_as_failed(
            source_id=source_id,
            error_message=error_message,
            source_doc_repo=source_doc_repo,
        )
    except (DatabaseError, OSError, RuntimeError):
        logger.exception(
            "КРИТИЧЕСКАЯ ОШИБКА: Не удалось обновить статус на FAILED в БД для %s",
            source_id,
        )


async def run_processing_pipeline(  # noqa: PLR0915
    *,
    filepath: str,
    pipeline_config: ProcessingPipelineConfig,
    dependencies: PipelineDependencies,
    tokenizer_instance: tiktoken.Encoding | None = None,
    llm: BaseLanguageModel[Any] | None = None,
    source_id_override: UUID | None = None,
    resume_if_incomplete: bool = False,  # noqa: ARG001 — зарезервировано под возобновление с INCOMPLETE
) -> tuple[UUID, ProcessingStatus]:
    """Запускает полный пайплайн обработки для указанного файла.

    При resume_if_incomplete=True и документе со статусом INCOMPLETE
    пайплайн в будущем может загружать существующие юниты/чанки из БД и
    продолжать с фазы векторизации (идемпотентность/возобновление).
    """
    source_id: UUID | None = source_id_override
    final_status: ProcessingStatus = ProcessingStatus.PENDING  # Начальный статус

    # Шаг 0: Инициализация SourceDocument, если не передан source_id_override
    if source_id is None:
        try:
            (
                source_id,
                resolved_filepath,
            ) = await initialization_step.initialize_processing(
                filepath=filepath,
                source_doc_repo=dependencies.source_doc_repo,
            )
            # filepath может быть абсолютным после resolve
            filepath = resolved_filepath  # Обновляем путь
            final_status = ProcessingStatus.PENDING  # Фактически это будет дефолтный статус в БД
        except (FileAccessError, DatabaseError, ProcessingError):
            logger.exception("Критическая ошибка на этапе инициализации для файла %s", filepath)
            # source_id еще не создан, нечего обновлять в БД на FAILED. Просто ошибка.
            # Если бы SourceDocument создавался с ошибкой, мы бы это узнали
            raise  # Пайплайн не может начаться

    context = ProcessedDocContext(
        source_id=source_id,
        filepath=filepath,
        correlation_id=source_id,
    )
    logger.info(
        "Запуск пайплайна обработки для Source ID: %s, correlation_id: %s, Файл: %s",
        source_id,
        context.correlation_id,
        filepath,
    )

    await initialization_step.update_pipeline_stage_best_effort(
        source_id=source_id,
        source_doc_repo=dependencies.source_doc_repo,
        stage=PipelineStage.WORKER_RECEIVED,
    )

    try:
        initial_result = await _run_pipeline_phase_initial(
            source_id=source_id,
            context=context,
            pipeline_config=pipeline_config,
            dependencies=dependencies,
            tokenizer_instance=tokenizer_instance,
        )
        all_units = initial_result.all_units
        text_fragments = initial_result.text_fragments
        if not text_fragments:
            logger.warning(
                "Нет чанков после парсинга/чанкинга для source_id: %s. Документ пустой или текст не извлечён.",
                source_id,
            )
            await initialization_step.mark_as_failed(
                source_id=source_id,
                source_doc_repo=dependencies.source_doc_repo,
                error_message="No text chunks: document is empty or invalid.",
            )
            return (source_id, ProcessingStatus.FAILED)

        if llm is None:
            msg = "LLM is required for coreference and enrichment when processing documents."
            raise ProcessingError(msg, source_id=str(source_id))  # noqa: TRY301

        await initialization_step.update_pipeline_stage_best_effort(
            source_id=source_id,
            source_doc_repo=dependencies.source_doc_repo,
            stage=PipelineStage.VECTORIZATION_ENRICHMENT,
        )
        await initialization_step.mark_as_incomplete(
            source_id=source_id,
            source_doc_repo=dependencies.source_doc_repo,
        )
        vec_result = await _run_pipeline_phase_vectorization_through_raptor(
            source_id=source_id,
            context=context,
            all_units=all_units,
            text_fragments=text_fragments,
            pipeline_config=pipeline_config,
            dependencies=dependencies,
            llm=llm,
        )
        text_fragments = vec_result.text_fragments
        entity_registry = vec_result.entity_registry
        final_phase_warnings = await _run_pipeline_phase_final(
            source_id=source_id,
            context=context,
            text_fragments=text_fragments,
            pipeline_config=pipeline_config,
            dependencies=dependencies,
            entity_registry=entity_registry,
            glossary=vec_result.glossary,
            global_catalog_snapshot=vec_result.global_catalog_snapshot,
        )
        merged_warnings = [*vec_result.warnings, *final_phase_warnings]
        if merged_warnings:
            final_status = ProcessingStatus.COMPLETED_WITH_WARNINGS
            await initialization_step.mark_as_completed_with_warnings(
                source_id=source_id,
                source_doc_repo=dependencies.source_doc_repo,
                warnings=merged_warnings,
            )
            logger.warning(
                "Пайплайн для Source ID: %s завершен с предупреждениями: %s",
                source_id,
                merged_warnings,
            )
        else:
            final_status = ProcessingStatus.COMPLETED
            await initialization_step.mark_as_completed(
                source_id=source_id,
                source_doc_repo=dependencies.source_doc_repo,
            )
            logger.info("Пайплайн обработки для Source ID: %s успешно завершен.", source_id)

    except (
        ProcessingError,
        FileAccessError,
        UnsupportedFormatError,
        ParsingError,
        StorageError,
        DatabaseError,
    ) as e:
        final_status = ProcessingStatus.FAILED
        error_message = f"{type(e).__name__}: {e.message if hasattr(e, 'message') else str(e)}"
        logger.exception("Ошибка в пайплайне обработки для Source ID: %s", source_id)
        await _mark_pipeline_failed(source_id, dependencies.source_doc_repo, error_message)
        if not isinstance(e, ProcessingError):
            msg = f"Pipeline failure for {source_id}: {error_message}"
            raise ProcessingError(
                msg,
                source_id=str(source_id),
            ) from e
        raise
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Намеренно: последний рубеж — любая непредусмотренная ошибка помечается и оборачивается.
        final_status = ProcessingStatus.FAILED
        error_message = f"Неожиданная критическая ошибка: {type(e).__name__}: {e!s}"
        logger.exception("Неожиданная критическая ошибка в пайплайне для Source ID: %s", source_id)
        await _mark_pipeline_failed(source_id, dependencies.source_doc_repo, error_message)
        msg = f"Unexpected critical pipeline failure for {source_id}: {error_message}"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        ) from e

    return source_id, final_status
