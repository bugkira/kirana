# src/kirana/processing/steps/storage_step.py

import logging
from typing import cast
from uuid import UUID, uuid4

from qdrant_client.http import models as rest_models

# Settings
from kirana.config.settings import settings

# DTO и репозитории/клиенты из database
from kirana.database import schemas as db_schemas
from kirana.database.abstract import SearchBackendProtocol, VectorStoreProtocol
from kirana.database.elastic_search.models import ChunkDocES, EntityDocES, SummaryDocES
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    NamedEntityMentionRepository,
    SourceDocumentRepository,
)
from kirana.database.qdrant.models import ChunkPayload, VectorPoint

# Модели из common и исключения
from kirana.processing.common.models import (
    IndexingStatus,
    PipelineStage,
    ProcessedDocContext,
    TextFragment,
)
from kirana.processing.entity_text_linking import resolve_entity_id_for_ner_mention
from kirana.processing.exceptions import ProcessingError, StorageError
from kirana.processing.steps.coreference_step import DocumentEntityRegistry

logger = logging.getLogger(__name__)


async def _update_pipeline_stage_safe(
    source_doc_repo: SourceDocumentRepository | None,
    source_id: UUID | None,
    stage: str | None,
) -> None:
    if source_doc_repo is None or source_id is None:
        return
    try:
        await source_doc_repo.update_pipeline_stage(
            source_id=source_id,
            pipeline_stage=stage,
        )
    except Exception:  # noqa: BLE001 — best-effort для UI
        logger.warning(
            "Не удалось обновить pipeline_stage для %s",
            source_id,
            exc_info=True,
        )


def _normalize_unit_id(unit_id: UUID | str | None) -> UUID | None:
    if unit_id is None:
        return None
    return UUID(unit_id) if isinstance(unit_id, str) else unit_id


def _assert_chunks_ready_for_indexing(
    *,
    fragments: list[TextFragment],
    source_id: str | None,
) -> None:
    """Перед ES+Qdrant: каждый чанк с chunk_db_id и parent_unit_db_id должен иметь
    непустой текст и вектор — иначе PG/ES без Qdrant при штатном проходе."""
    for frag in fragments:
        if not frag.chunk_db_id or frag.parent_unit_db_id is None:
            continue
        if not frag.text or not frag.text.strip():
            msg = (
                "Чанк с пустым текстом нельзя индексировать: "
                f"chunk_db_id={frag.chunk_db_id}, "
                f"sequence_order_in_unit={frag.sequence_order_in_unit}."
            )
            raise StorageError(msg, source_id=source_id)
        if frag.vector is None or not frag.vector_model_name:
            msg = (
                "Чанк без вектора нельзя индексировать (согласованность PG/ES/Qdrant): "
                f"chunk_db_id={frag.chunk_db_id}, "
                f"sequence_order_in_unit={frag.sequence_order_in_unit}."
            )
            raise StorageError(msg, source_id=source_id)


async def _save_chunks_metadata_to_pg(  # noqa: PLR0912
    *,
    context: ProcessedDocContext,
    fragments: list[TextFragment],
    chunk_pg_repo: ChunkRepository,
) -> None:
    """Сохраняет метаданные чанков в PostgreSQL и проставляет chunk_db_id во
    фрагментах.

    Создаёт записи только для фрагментов без chunk_db_id и с заполненным
    parent_unit_db_id.
    """
    if context.processed_doc_id is None:
        return
    doc_id = context.processed_doc_id
    chunks_to_create: list[db_schemas.ChunkCreate] = []
    for frag in fragments:
        if frag.chunk_db_id:
            continue
        unit_id = _normalize_unit_id(frag.parent_unit_db_id)
        if unit_id is None:
            logger.warning("Фрагмент без parent_unit_db_id пропущен при сохранении чанков в PG.")
            continue
        chunks_to_create.append(
            db_schemas.ChunkCreate(
                unit_id=unit_id,
                processed_doc_id=doc_id,
                sequence_order_in_unit=frag.sequence_order_in_unit,
                chunking_method=frag.chunking_method,
                token_count=frag.token_count,
            ),
        )
    if not chunks_to_create:
        return
    logger.info("Сохранение %s chunks в PostgreSQL...", len(chunks_to_create))
    created_chunks = await chunk_pg_repo.bulk_create(chunks_in=chunks_to_create)
    created_map: dict[tuple[UUID, int], UUID] = {
        (c.unit_id, c.sequence_order_in_unit): c.chunk_id for c in created_chunks
    }
    for frag in fragments:
        if frag.chunk_db_id or not frag.parent_unit_db_id:
            continue
        unit_id = _normalize_unit_id(frag.parent_unit_db_id)
        if unit_id is None:
            continue
        key = (unit_id, frag.sequence_order_in_unit)
        if key in created_map:
            frag.chunk_db_id = created_map[key]
    logger.info("Сохранено %s chunks в PostgreSQL", len(created_chunks))


async def _index_chunk_summaries_to_es(
    *,
    fragments: list[TextFragment],
    es_client: SearchBackendProtocol,
) -> None:
    """Индексирует резюме чанков в Elasticsearch.

    Использует только фрагменты с заполненными summary и chunk_db_id.
    """
    summary_docs: list[SummaryDocES] = []
    for frag in fragments:
        if frag.summary and frag.chunk_db_id:
            summary_model_name = getattr(frag, "summary_model_name", None) or "llm"
            summary_docs.append(
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=frag.chunk_db_id,
                    summarized_object_type="chunk",
                    summary_text=frag.summary,
                    summary_model_name=summary_model_name,
                ),
            )
    if not summary_docs:
        return
    logger.info("Сохранение %s резюме чанков в Elasticsearch...", len(summary_docs))
    for summary_doc in summary_docs:
        success = await es_client.index_summary(summary_doc=summary_doc)
        if not success:
            msg = (
                f"Failed to index summary {summary_doc.summary_id} "
                f"for chunk {summary_doc.summarized_object_id}"
            )
            raise DatabaseError(msg)
    logger.info("Резюме чанков успешно сохранены в Elasticsearch.")


async def _save_canonical_entities_to_pg(
    *,
    entity_registry: DocumentEntityRegistry,
    entity_repo: EntityRepository,
    context: ProcessedDocContext,
    processed_fragments: list[TextFragment],
) -> dict[str, UUID]:
    """Сохраняет канонические сущности (Coref) в PG.

    Возвращает словарь canonical_name -> entity_id. При ошибке логирует
    и возвращает {}.
    """
    canonical_to_entity_id: dict[str, UUID] = {}
    if context.processed_doc_id is None:
        return canonical_to_entity_id
    doc_id = context.processed_doc_id
    canonical_names = entity_registry.list_all_canonical_names()
    if not canonical_names:
        return canonical_to_entity_id
    try:
        logger.info(
            "Разрешение %s канонических имён в UUID для документа %s...",
            len(canonical_names),
            doc_id,
        )
        entities_to_create: list[db_schemas.EntityCreate] = []
        for canonical_name in canonical_names:
            entity_metadata = entity_registry.get_entity_metadata(canonical_name)
            if not entity_metadata:
                logger.warning(
                    "Метаданные для сущности '%s' не найдены в реестре, пропускаем.",
                    canonical_name,
                )
                continue
            first_mention_chunk_id = None
            if (
                entity_metadata.first_mention_chunk_idx is not None
                and entity_metadata.first_mention_chunk_idx < len(processed_fragments)
            ):
                frag = processed_fragments[entity_metadata.first_mention_chunk_idx]
                first_mention_chunk_id = frag.chunk_db_id
            entities_to_create.append(
                db_schemas.EntityCreate(
                    processed_doc_id=doc_id,
                    canonical_name=entity_metadata.canonical_name,
                    entity_type=entity_metadata.entity_type,
                    first_mention_text=entity_metadata.first_mention_text,
                    aliases=entity_metadata.aliases,
                    titles=list(getattr(entity_metadata, "titles", []) or []),
                    first_mention_chunk_id=first_mention_chunk_id,
                ),
            )
        for entity_create in entities_to_create:
            created_entity = await entity_repo.create(data_in=entity_create)
            canonical_to_entity_id[created_entity.canonical_name] = created_entity.entity_id
        logger.info(
            "Создано %s канонических сущностей в БД.",
            len(canonical_to_entity_id),
        )
    except DatabaseError:
        logger.exception(
            "Ошибка разрешения канонических имён в UUID, продолжаем без entity_id.",
        )
        return {}
    return canonical_to_entity_id


def _build_ner_mentions(
    *,
    processed_fragments: list[TextFragment],
    canonical_to_entity_id: dict[str, UUID],
    entity_registry: DocumentEntityRegistry | None = None,
) -> list[db_schemas.NamedEntityMentionCreate]:
    """Собирает DTO для создания NER mentions из фрагментов и словаря canonical
    -> entity_id."""
    mentions_to_create: list[db_schemas.NamedEntityMentionCreate] = []
    for frag in processed_fragments:
        if not frag.chunk_db_id or not frag.entities:
            continue
        for entity_dict in frag.entities:
            entity_text = entity_dict.get("entity_text")
            entity_type = entity_dict.get("entity_type")
            if not entity_text or not entity_type:
                continue
            canonical_name_val = entity_dict.get("canonical_name")
            cn_str = canonical_name_val if isinstance(canonical_name_val, str) else None
            entity_id_val = resolve_entity_id_for_ner_mention(
                entity_text=cast("str", entity_text),
                entity_type=cast("str", entity_type),
                canonical_from_coref=cn_str,
                canonical_to_entity_id=canonical_to_entity_id,
                entity_registry=entity_registry,
                strict_canonical_only=settings.coref_global_catalog_first_enabled,
            )
            mentions_to_create.append(
                db_schemas.NamedEntityMentionCreate(
                    chunk_id=frag.chunk_db_id,
                    entity_text=cast("str", entity_text),
                    entity_type=cast("str", entity_type),
                    start_offset_in_chunk=entity_dict.get("start_offset_in_chunk"),
                    end_offset_in_chunk=entity_dict.get("end_offset_in_chunk"),
                    confidence_score=entity_dict.get("confidence_score"),
                    ner_model_used=entity_dict.get("ner_model_used"),
                    entity_id=entity_id_val,
                ),
            )
    return mentions_to_create


async def _save_ner_mentions_to_pg(
    *,
    mentions_to_create: list[db_schemas.NamedEntityMentionCreate],
    ner_repo: NamedEntityMentionRepository,
    context: ProcessedDocContext,
) -> None:
    """Сохраняет NER mentions в PG.

    При ошибке выбрасывает StorageError.
    """
    if not mentions_to_create:
        return
    created_mentions = await ner_repo.bulk_create(mentions_in=mentions_to_create)
    logger.info(
        "Сохранено %s NER сущностей для документа %s",
        len(created_mentions),
        context.processed_doc_id,
    )


async def _aggregate_entity_ids_by_chunk(
    *,
    ner_repo: NamedEntityMentionRepository,
    processed_doc_id: UUID,
) -> dict[UUID, list[UUID]]:
    """Агрегирует entity_id по chunk_id по данным mentions в PG.

    При ошибке загрузки логирует и возвращает пустой словарь.
    """
    entity_ids_by_chunk: dict[UUID, list[UUID]] = {}
    try:
        mentions_list = await ner_repo.list_by_document(
            processed_doc_id=processed_doc_id,
        )
        by_chunk: dict[UUID, set[UUID]] = {}
        for m in mentions_list:
            if m.entity_id is not None:
                by_chunk.setdefault(m.chunk_id, set()).add(m.entity_id)
        entity_ids_by_chunk = {cid: list(ids) for cid, ids in by_chunk.items()}
    except DatabaseError as e:
        logger.warning(
            "Не удалось загрузить mentions для агрегации entity_ids: %s",
            e,
        )
    return entity_ids_by_chunk


async def _index_chunks_and_entities_to_es(  # noqa: PLR0912
    *,
    fragments_with_db_id: list[TextFragment],
    context: ProcessedDocContext,
    entity_ids_by_chunk: dict[UUID, list[UUID]],
    es_client: SearchBackendProtocol,
    ner_repo: NamedEntityMentionRepository | None,
    processed_fragments_full: list[TextFragment],
) -> None:
    """Индексирует в ES: тексты чанков (ChunkDocES), резюме чанков, сущности
    (EntityDocES).

    При неуспехе bulk чанков выбрасывает StorageError. Резюме и сущности
    — логируем предупреждения.
    """
    es_chunk_docs: list[ChunkDocES] = []
    for frag in fragments_with_db_id:
        if not frag.chunk_db_id or frag.parent_unit_db_id is None:
            continue
        es_chunk_docs.append(
            ChunkDocES(
                chunk_id=frag.chunk_db_id,
                unit_id=frag.parent_unit_db_id,
                processed_doc_id=frag.processed_doc_id,
                source_id=context.source_id,
                text_content_original=frag.text,
                text_content_resolved=frag.text_resolved,
                sequence_order_in_unit=frag.sequence_order_in_unit,
                chunking_method=frag.chunking_method,
                token_count=frag.token_count,
                detected_language=context.language,
                entity_ids=entity_ids_by_chunk.get(frag.chunk_db_id, []),
            ),
        )
    if es_chunk_docs:
        logger.info(
            "Индексация %s текстов чанков в Elasticsearch...",
            len(es_chunk_docs),
        )
        try:
            await es_client.bulk_index_chunks(chunk_docs=es_chunk_docs)
        except DatabaseError as e:
            chunk_es_msg = str(e) or "Failed to index chunk texts in Elasticsearch."
            raise StorageError(
                chunk_es_msg,
                source_id=str(context.source_id),
            ) from e
        logger.info("Тексты чанков успешно проиндексированы в Elasticsearch.")

    await _index_chunk_summaries_to_es(
        fragments=fragments_with_db_id,
        es_client=es_client,
    )

    if ner_repo and context.processed_doc_id is not None:
        created_mentions_for_es = await ner_repo.list_by_document(
            processed_doc_id=context.processed_doc_id,
        )
        entity_docs: list[EntityDocES] = []
        for mention in created_mentions_for_es:
            matched_frag = next(
                (f for f in processed_fragments_full if f.chunk_db_id == mention.chunk_id),
                None,
            )
            if matched_frag is not None and matched_frag.parent_unit_db_id is not None:
                entity_docs.append(
                    EntityDocES(
                        mention_id=mention.mention_id,
                        chunk_id=mention.chunk_id,
                        unit_id=matched_frag.parent_unit_db_id,
                        processed_doc_id=matched_frag.processed_doc_id,
                        entity_text=mention.entity_text,
                        entity_type=mention.entity_type,
                        start_offset_in_chunk=mention.start_offset_in_chunk,
                        end_offset_in_chunk=mention.end_offset_in_chunk,
                        confidence_score=mention.confidence_score,
                        ner_model_used=mention.ner_model_used,
                    ),
                )
        if entity_docs:
            logger.info(
                "Индексация %s сущностей в Elasticsearch...",
                len(entity_docs),
            )
            success_es_ent = await es_client.bulk_index_entities(entity_docs=entity_docs)
            if not success_es_ent:
                logger.warning("Ошибки при индексации сущностей в Elasticsearch, но продолжаем.")
            else:
                logger.info("Сущности успешно проиндексированы в Elasticsearch.")


async def _save_chunk_vectors_to_qdrant(
    *,
    fragments_with_db_id: list[TextFragment],
    context: ProcessedDocContext,
    entity_ids_by_chunk: dict[UUID, list[UUID]],
    vector_db_client: VectorStoreProtocol,
    qdrant_chunk_collection_name: str,
) -> None:
    """Собирает точки чанков, при необходимости создаёт коллекцию и индексы,
    выполняет upsert.

    Не обновляет indexing_status — это делает оркестратор.
    """
    qdrant_points: list[VectorPoint] = []
    for frag in fragments_with_db_id:
        if not frag.chunk_db_id or frag.parent_unit_db_id is None:
            continue
        unit_id = _normalize_unit_id(frag.parent_unit_db_id)
        if unit_id is None:
            msg = (
                "Некорректный parent_unit_db_id для Qdrant: "
                f"chunk_db_id={frag.chunk_db_id}, parent_unit_db_id={frag.parent_unit_db_id!r}."
            )
            raise StorageError(
                msg,
                source_id=str(context.source_id) if context.source_id else None,
            )
        if not frag.vector or not frag.vector_model_name:
            msg = (
                "Внутренняя ошибка: чанк дошёл до Qdrant без вектора после проверки инварианта: "
                f"chunk_db_id={frag.chunk_db_id}."
            )
            raise StorageError(
                msg,
                source_id=str(context.source_id) if context.source_id else None,
            )
        chunk_entity_ids = entity_ids_by_chunk.get(frag.chunk_db_id, [])
        qdrant_points.append(
            VectorPoint(
                id=frag.chunk_db_id,
                vector=frag.vector,
                payload=ChunkPayload(
                    object_type="chunk",
                    text=frag.text,
                    document_id=context.processed_doc_id,
                    chunk_id=frag.chunk_db_id,
                    source_id=context.source_id,
                    model_name=frag.vector_model_name,
                    unit_id=unit_id,
                    sequence_order_in_unit=frag.sequence_order_in_unit,
                    entity_ids=chunk_entity_ids,
                ),
            ),
        )
    if not qdrant_points:
        return
    collection_exists = await vector_db_client.collection_exists(
        collection_name=qdrant_chunk_collection_name,
    )
    if not collection_exists:
        first_vector = qdrant_points[0].vector if qdrant_points else None
        vector_size = len(first_vector) if isinstance(first_vector, list) else 384
        logger.info(
            "Создание коллекции '%s' с размерностью вектора %s...",
            qdrant_chunk_collection_name,
            vector_size,
        )
        await vector_db_client.create_collection(
            collection_name=qdrant_chunk_collection_name,
            vector_size=vector_size,
        )
        logger.info("Коллекция '%s' создана.", qdrant_chunk_collection_name)
        await vector_db_client.create_payload_indexes(
            collection_name=qdrant_chunk_collection_name,
            payload_schema={
                "entity_ids": rest_models.PayloadSchemaType.KEYWORD,
                "object_type": rest_models.PayloadSchemaType.KEYWORD,
                "document_id": rest_models.PayloadSchemaType.KEYWORD,
                "source_id": rest_models.PayloadSchemaType.KEYWORD,
                "unit_id": rest_models.PayloadSchemaType.KEYWORD,
            },
        )
    logger.info(
        "Сохранение %s векторов чанков в Qdrant (коллекция: %s)...",
        len(qdrant_points),
        qdrant_chunk_collection_name,
    )
    success_qdrant = await vector_db_client.upsert_points(
        collection_name=qdrant_chunk_collection_name,
        points=qdrant_points,
    )
    if not success_qdrant:
        msg = "Операция upsert векторов чанков в Qdrant завершилась неуспешно."
        raise StorageError(
            msg,
            source_id=str(context.source_id) if context.source_id else None,
        )
    logger.info("Векторы чанков успешно сохранены в Qdrant.")


async def _update_indexing_status(
    *,
    source_doc_repo: SourceDocumentRepository | None,
    source_id: UUID | None,
    status: str,
    indexing_error: str | None = None,
) -> None:
    """Единая точка обновления статуса индексации документа.

    При ошибке вызова репозитория логирует и не пробрасывает исключение.
    """
    if source_doc_repo is None or source_id is None:
        return
    try:
        await source_doc_repo.update_indexing_status(
            source_id=source_id,
            indexing_status=status,
            indexing_error=indexing_error,
        )
    except (DatabaseError, OSError, RuntimeError):
        logger.exception("Не удалось обновить indexing_status.")


async def save_chunks_and_summaries_for_raptor(
    *,
    context: ProcessedDocContext,
    fragments: list[TextFragment],
    chunk_pg_repo: ChunkRepository,
    es_client: SearchBackendProtocol,
) -> None:
    """Сохраняет chunks в PostgreSQL и их резюме в Elasticsearch перед RAPTOR.
    Это нужно, чтобы RAPTOR мог найти резюме чанков в ES. Сохраняет только
    chunks и резюме, без векторов и текстов в ES/Qdrant.

    Args:
        context: Контекст обработки
        fragments: Список TextFragment с резюме
        chunk_pg_repo: Репозиторий для chunks в PostgreSQL
        es_client: Elasticsearch клиент
    """
    if context.processed_doc_id is None:
        logger.warning("Не сохраняем chunks: processed_doc_id не установлен.")
        return

    try:
        await _save_chunks_metadata_to_pg(
            context=context,
            fragments=fragments,
            chunk_pg_repo=chunk_pg_repo,
        )
    except (DatabaseError, OSError, RuntimeError, ValueError) as e:
        logger.exception("Ошибка сохранения chunks в PostgreSQL")
        raptor_pg_msg = f"Failed to save chunks before RAPTOR: {e}"
        raise DatabaseError(raptor_pg_msg) from e
    except Exception as e:  # pylint: disable=broad-exception-caught
        # SQLAlchemy и прочие ошибки при записи в PG оборачиваем в DatabaseError.
        logger.exception("Ошибка сохранения chunks в PostgreSQL")
        msg = f"Failed to save chunks before RAPTOR: {e}"
        raise DatabaseError(msg) from e

    try:
        await _index_chunk_summaries_to_es(
            fragments=fragments,
            es_client=es_client,
        )
    except DatabaseError:
        logger.exception("Ошибка сохранения резюме чанков в Elasticsearch.")
        raise


async def save_processed_data(  # noqa: C901, PLR0912, PLR0913, PLR0915
    *,
    context: ProcessedDocContext,
    processed_fragments: list[TextFragment],
    chunk_pg_repo: ChunkRepository,
    es_client: SearchBackendProtocol,
    vector_db_client: VectorStoreProtocol,
    # --- Имя коллекции Qdrant должно приходить извне (конфиг/пайплайн) ---
    qdrant_chunk_collection_name: str,
    ner_repo: NamedEntityMentionRepository | None = None,  # Для NER
    entity_repo: EntityRepository | None = None,  # Для канонических сущностей (для Coref)
    entity_registry: DocumentEntityRegistry | None = None,  # Реестр сущностей из Coref (в памяти)
    source_doc_repo: SourceDocumentRepository | None = None,  # Для обновления indexing_status
    source_id: UUID | None = None,  # Для indexing_status (если не передан — из context)
    process_only_chunks: bool = True,  # noqa: ARG001 — резерв пайплайна
) -> None:
    """Сохраняет обработанные данные (чанки, их тексты, векторы и, в будущем,
    обогащения) в соответствующие базы данных (PostgreSQL, Elasticsearch,
    Qdrant).

    Модифицирует объекты TextFragment, записывая в них chunk_db_id.

    Args:
        context: Контекст обработки (нужен processed_doc_id, source_id).
        processed_fragments: Список объектов TextFragment с текстом и векторами.
        # all_processed_units: Список юнитов (для векторов юнитов).
        # processed_summaries: Список резюме.
        chunk_pg_repo: Репозиторий для метаданных чанков в PG.
        es_client: Клиент Elasticsearch.
        vector_db_client: Клиент Векторной БД.
        qdrant_chunk_collection_name: Имя коллекции Qdrant для чанков.
        # ner_repo: Репозиторий для NER.
        # link_repo: Репозиторий для ссылок.

    Raises:
        StorageError: При ошибках сохранения в любую из БД.
        ProcessingError: Другие ошибки.
    """
    if context.processed_doc_id is None:
        msg = "processed_doc_id отсутствует в контексте, сохранение невозможно."
        logger.error(msg)
        raise ProcessingError(msg, source_id=str(context.source_id) if context.source_id else None)

    if not processed_fragments:
        logger.info("Нет обработанных фрагментов (чанков) для сохранения.")
        # TODO(maintainer): Подумать, нужно ли сохранять юниты/резюме, если нет чанков  # noqa: TD003, FIX002
        return

    logger.info(
        "Начало сохранения данных для документа %s. Фрагментов: %s.",
        context.processed_doc_id,
        len(processed_fragments),
    )

    # 1. Сохранение метаданных чанков в PostgreSQL и проставление chunk_db_id
    logger.debug("Подготовка данных чанков для PostgreSQL...")
    try:
        await _save_chunks_metadata_to_pg(
            context=context,
            fragments=processed_fragments,
            chunk_pg_repo=chunk_pg_repo,
        )
    except DatabaseError as e:
        logger.exception("Ошибка сохранения метаданных чанков в PostgreSQL.")
        chunk_pg_msg = "Failed to save chunk metadata to PostgreSQL."
        raise StorageError(
            chunk_pg_msg,
            source_id=str(context.source_id),
        ) from e

    # 2. Канонические сущности (Coref) в PG
    canonical_to_entity_id: dict[str, UUID] = {}
    if entity_registry and entity_repo:
        canonical_to_entity_id = await _save_canonical_entities_to_pg(
            entity_registry=entity_registry,
            entity_repo=entity_repo,
            context=context,
            processed_fragments=processed_fragments,
        )

    # 3. NER mentions в PG
    mentions_to_create: list[db_schemas.NamedEntityMentionCreate] = []
    use_v2_dictionary_matcher = bool(
        settings.character_extraction_v2_enabled
        and settings.character_v2_matcher_enabled
        and entity_registry,
    )

    if use_v2_dictionary_matcher and entity_registry:
        try:
            # Lazy import: optional dependency chain (pyahocorasick, etc.)
            from kirana.processing.steps.character_extraction_v2.matcher import (
                match_dictionary_to_fragments,
            )

            matcher_mentions = match_dictionary_to_fragments(
                fragments=processed_fragments,
                entity_registry=entity_registry,
                canonical_to_entity_id=canonical_to_entity_id,
                morph_forms_cap=settings.character_v2_matcher_morph_forms_cap,
            )
        except ModuleNotFoundError as e:
            logger.warning(
                "Character v2 matcher deps missing (%s). Falling back to NER mentions.",
                e,
            )
            matcher_mentions = []
        mentions_to_create = [
            db_schemas.NamedEntityMentionCreate(
                chunk_id=m.chunk_id,
                entity_text=m.entity_text,
                entity_type=m.entity_type,
                start_offset_in_chunk=m.start_offset_in_chunk,
                end_offset_in_chunk=m.end_offset_in_chunk,
                confidence_score=m.confidence_score,
                ner_model_used=m.ner_model_used,
                entity_id=m.entity_id,
            )
            for m in matcher_mentions
        ]
    else:
        mentions_to_create = _build_ner_mentions(
            processed_fragments=processed_fragments,
            canonical_to_entity_id=canonical_to_entity_id,
            entity_registry=entity_registry,
        )
    if mentions_to_create and ner_repo is None:
        logger.warning(
            "NER entities are present but ner_repo is not provided. "
            "Entities will not be saved to database.",
        )
    elif mentions_to_create and ner_repo is not None:
        try:
            if use_v2_dictionary_matcher and context.processed_doc_id:
                await ner_repo.delete_by_document(processed_doc_id=context.processed_doc_id)
            await _save_ner_mentions_to_pg(
                mentions_to_create=mentions_to_create,
                ner_repo=ner_repo,
                context=context,
            )
            sid = source_id or context.source_id
            await _update_indexing_status(
                source_doc_repo=source_doc_repo,
                source_id=sid,
                status=IndexingStatus.METADATA_SAVED.value,
            )
        except DatabaseError as e:
            logger.exception("Ошибка сохранения NER в PostgreSQL.")
            ner_pg_msg = "Failed to save NER mentions to PostgreSQL."
            raise StorageError(
                ner_pg_msg,
                source_id=str(context.source_id),
            ) from e

    # 4. Агрегация entity_ids по chunk_id
    entity_ids_by_chunk: dict[UUID, list[UUID]] = {}
    if ner_repo and context.processed_doc_id:
        entity_ids_by_chunk = await _aggregate_entity_ids_by_chunk(
            ner_repo=ner_repo,
            processed_doc_id=context.processed_doc_id,
        )

    fragments_with_db_id = [f for f in processed_fragments if f.chunk_db_id]

    # 5. Индексация в ES (тексты чанков + резюме + сущности) и 6. Векторы в Qdrant
    sid = source_id or context.source_id
    try:
        _assert_chunks_ready_for_indexing(
            fragments=fragments_with_db_id,
            source_id=str(context.source_id) if context.source_id else None,
        )
        await _update_pipeline_stage_safe(
            source_doc_repo,
            sid,
            PipelineStage.INDEXING_ELASTICSEARCH.value,
        )
        await _index_chunks_and_entities_to_es(
            fragments_with_db_id=fragments_with_db_id,
            context=context,
            entity_ids_by_chunk=entity_ids_by_chunk,
            es_client=es_client,
            ner_repo=ner_repo,
            processed_fragments_full=processed_fragments,
        )
        await _update_pipeline_stage_safe(
            source_doc_repo,
            sid,
            PipelineStage.INDEXING_QDRANT.value,
        )
        await _save_chunk_vectors_to_qdrant(
            fragments_with_db_id=fragments_with_db_id,
            context=context,
            entity_ids_by_chunk=entity_ids_by_chunk,
            vector_db_client=vector_db_client,
            qdrant_chunk_collection_name=qdrant_chunk_collection_name,
        )
        await _update_indexing_status(
            source_doc_repo=source_doc_repo,
            source_id=sid,
            status=IndexingStatus.COMPLETED.value,
        )
    except (DatabaseError, StorageError) as e:
        await _update_indexing_status(
            source_doc_repo=source_doc_repo,
            source_id=sid,
            status=IndexingStatus.FAILED.value,
            indexing_error=str(e),
        )
        raise

    logger.info(
        "Шаг сохранения данных для документа %s завершен.",
        context.processed_doc_id,
    )
