#!/usr/bin/env python3
"""Очистка сущностей/NER/fandom_wiki по processed_doc_id и повторный прогон
векторизации → NER → coref → storage → fandom_wiki (без повторного парсинга).

Перед импортом kirana.config включаем global catalog first для лучшего слияния каталога.

Пример::

    COREF_GLOBAL_CATALOG_FIRST_ENABLED=true \\
    PYTHONPATH=src poetry run python scripts/reprocess_ner_coref_wiki_for_processed_doc.py \\
        --processed-doc-id <UUID>

Важно: не запускать параллельно ``run_fandom_wiki.py`` на тот же ``processed_doc_id`` —
открытая транзакция wiki блокирует ``DELETE FROM entities`` (ожидание Lock / transactionid).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from uuid import UUID

# Репозиторий: корень → src в PYTHONPATH
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

os.environ.setdefault("COREF_GLOBAL_CATALOG_FIRST_ENABLED", "true")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("reprocess_ner_coref_wiki")


async def _exec_delete(session, stmt, *, label: str) -> None:
    t0 = time.monotonic()
    result = await session.execute(stmt)
    n = getattr(result, "rowcount", None)
    logger.info("Очистка %s: rowcount=%s (%.2fs)", label, n, time.monotonic() - t0)


async def _run(*, processed_doc_id: UUID) -> int:  # noqa: PLR0915
    from kirana.config import settings
    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.postgres import models
    from kirana.database.postgres.repositories import (
        ChunkRepository,
        EntityRepository,
        GlobalEntityCatalogRepository,
        NamedEntityMentionRepository,
        NerEntityCategoryRepository,
        ProcessedDocumentRepository,
        SourceDocumentRepository,
    )
    from kirana.database.postgres.session import db_session_manager
    from kirana.database.qdrant.client import VectorDBClient
    from kirana.fandom_wiki.pipeline import run_fandom_wiki_for_document_with_clients
    from kirana.processing.common.models import ProcessedDocContext, TextFragment
    from kirana.processing.common.pipeline_config import ProcessingPipelineConfig
    from kirana.processing.steps import coreference_step, ner_step, storage_step, vectorization_step
    from kirana.tasks.document_processing import _create_llm
    from sqlalchemy import delete

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )
    es_client = ElasticsearchClient(
        hosts=settings.elasticsearch_hosts,
        api_key=settings.elasticsearch_api_key,
        username=settings.elasticsearch_username,
        password=settings.elasticsearch_password,
        verify_certs=settings.elasticsearch_verify_certs,
        ca_certs=settings.elasticsearch_ca_certs or None,
        timeout=settings.elasticsearch_timeout,
        max_retries=settings.elasticsearch_max_retries,
    )
    vector_db_client = VectorDBClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key,
        timeout=settings.qdrant_timeout,
    )

    llm = _create_llm()
    if llm is None:
        logger.error("LLM недоступен.")
        return 1

    try:
        async with db_session_manager.get_session() as session:
            ner_repo = NamedEntityMentionRepository(session=session)
            pd_repo = ProcessedDocumentRepository(session=session)
            pd = await pd_repo.get(processed_doc_id=processed_doc_id)
            if pd is None:
                logger.error("processed_doc_id не найден: %s", processed_doc_id)
                return 1

            logger.info("Очистка NER / entities / fandom_wiki / ontology / glossary / catalog…")
            await _exec_delete(
                session,
                delete(models.FandomWikiChunkExtraction).where(
                    models.FandomWikiChunkExtraction.processed_doc_id == processed_doc_id,
                ),
                label="fandom_wiki_chunk_extractions",
            )
            await _exec_delete(
                session,
                delete(models.FandomWikiEntityMerged).where(
                    models.FandomWikiEntityMerged.processed_doc_id == processed_doc_id,
                ),
                label="fandom_wiki_entity_merged",
            )
            await _exec_delete(
                session,
                delete(models.FandomWikiEntityDraft).where(
                    models.FandomWikiEntityDraft.processed_doc_id == processed_doc_id,
                ),
                label="fandom_wiki_entity_drafts",
            )
            await _exec_delete(
                session,
                delete(models.DocumentOntologyEntitySchema).where(
                    models.DocumentOntologyEntitySchema.processed_doc_id == processed_doc_id,
                ),
                label="document_ontology_entity_schemas",
            )
            await _exec_delete(
                session,
                delete(models.DocumentOntologyRecord).where(
                    models.DocumentOntologyRecord.processed_doc_id == processed_doc_id,
                ),
                label="document_ontologies",
            )
            t0 = time.monotonic()
            n_mentions = await ner_repo.delete_by_document(processed_doc_id=processed_doc_id)
            logger.info("Очистка named_entity_mentions: %s (%.2fs)", n_mentions, time.monotonic() - t0)
            await _exec_delete(
                session,
                delete(models.Entity).where(models.Entity.processed_doc_id == processed_doc_id),
                label="entities",
            )
            await _exec_delete(
                session,
                delete(models.DocumentGlossaryRun).where(
                    models.DocumentGlossaryRun.processed_doc_id == processed_doc_id,
                ),
                label="document_glossary_runs",
            )
            await _exec_delete(
                session,
                delete(models.DocumentGlobalEntityCatalog).where(
                    models.DocumentGlobalEntityCatalog.processed_doc_id == processed_doc_id,
                ),
                label="document_global_entity_catalogs",
            )
            t0 = time.monotonic()
            await session.commit()
            logger.info("PG commit после очистки (%.2fs)", time.monotonic() - t0)

            chunk_repo = ChunkRepository(session=session)
            chunks = await chunk_repo.list_by_document(processed_doc_id=processed_doc_id, limit=50_000)
            if not chunks:
                logger.error("Нет чанков для документа %s", processed_doc_id)
                return 1

            chunks_sorted = sorted(
                chunks,
                key=lambda c: (c.unit_id, c.sequence_order_in_unit),
            )

            logger.info("Загрузка текстов %s чанков из ES (bulk mget)…", len(chunks_sorted))
            t0 = time.monotonic()
            text_by_chunk = await es_client.get_chunk_texts_bulk(
                chunk_ids=[c.chunk_id for c in chunks_sorted],
            )
            logger.info(
                "ES bulk: получено %s/%s текстов (%.2fs)",
                len(text_by_chunk),
                len(chunks_sorted),
                time.monotonic() - t0,
            )

            fragments = [
                TextFragment(
                    parent_unit_db_id=c.unit_id,
                    processed_doc_id=processed_doc_id,
                    text=text_by_chunk.get(c.chunk_id, ""),
                    sequence_order_in_unit=c.sequence_order_in_unit,
                    entities=[],
                    chunk_db_id=c.chunk_id,
                    chunking_method=c.chunking_method,
                    token_count=c.token_count,
                )
                for c in chunks_sorted
            ]

            context = ProcessedDocContext(
                source_id=pd.source_id,
                filepath=pd.processed_filepath or "",
                processed_doc_id=processed_doc_id,
                correlation_id=pd.source_id,
                detected_format=pd.processed_format,
                language=pd.detected_language,
            )

            pipeline_config = ProcessingPipelineConfig(
                qdrant_chunk_collection_name=settings.qdrant_collection_name,
                chunker_strategy=settings.chunker_strategy,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                vectorizer_model=settings.embedding_model,
                process_only_chunks=True,
            )

            logger.info("Векторизация чанков…")
            await vectorization_step.vectorize_data(
                context=context,
                fragments=fragments,
                units_to_vectorize=None,
                process_only_chunks=True,
                vectorizer_model_name=pipeline_config.vectorizer_model,
            )

            logger.info("NER…")
            await ner_step.extract_entities_from_chunks(
                fragments=fragments,
                ner_category_repo=NerEntityCategoryRepository(session=session),
            )

            logger.info(
                "Coref (global_catalog_first=%s)…",
                settings.coref_global_catalog_first_enabled,
            )
            sem = asyncio.Semaphore(pipeline_config.max_concurrent_llm_tasks)
            catalog_snapshot = None
            async with sem:
                if settings.coref_global_catalog_first_enabled:
                    entity_registry, catalog_snapshot = (
                        await coreference_step.resolve_coreferences_global_catalog_first(
                            fragments=fragments,
                            context=context,
                            llm=llm,
                        )
                    )
                else:
                    entity_registry = await coreference_step.resolve_coreferences(
                        fragments=fragments,
                        context=context,
                        llm=llm,
                    )

            if catalog_snapshot is not None:
                gec = GlobalEntityCatalogRepository(session)
                await gec.upsert_document_global_entity_catalog(
                    processed_doc_id=processed_doc_id,
                    schema_version=catalog_snapshot.schema_version,
                    model_id=catalog_snapshot.model_id,
                    raw_ner_stats=catalog_snapshot.raw_ner_stats,
                    llm_catalog_response=catalog_snapshot.llm_catalog_response,
                    pre_merge_entities=catalog_snapshot.pre_merge_entities,
                    merged_entities=catalog_snapshot.merged_entities,
                )

            logger.info("Storage (PG + ES + Qdrant)…")
            await storage_step.save_processed_data(
                context=context,
                processed_fragments=fragments,
                chunk_pg_repo=chunk_repo,
                es_client=es_client,
                vector_db_client=vector_db_client,
                qdrant_chunk_collection_name=pipeline_config.qdrant_chunk_collection_name,
                ner_repo=ner_repo,
                entity_repo=EntityRepository(session=session),
                entity_registry=entity_registry,
                source_doc_repo=SourceDocumentRepository(session=session),
                source_id=context.source_id,
            )
            await session.commit()
            logger.info("PG commit OK.")

        logger.info("Fandom wiki (Phase A/B/C + опц. MediaWiki)…")
        async with db_session_manager.get_session() as session:
            out = await run_fandom_wiki_for_document_with_clients(
                processed_doc_id=processed_doc_id,
                session=session,
                es_client=es_client,
                prompt_profile=None,
                processed_format=pd.processed_format,
            )
            await session.commit()
        logger.info("Готово: %s", out)
        return 0
    finally:
        await es_client.close()
        await db_session_manager.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Повторный NER/coref/storage/wiki для processed_doc_id")
    p.add_argument("--processed-doc-id", required=True, help="UUID processed_documents")
    args = p.parse_args()
    pid = UUID(args.processed_doc_id.strip())
    return asyncio.run(_run(processed_doc_id=pid))


if __name__ == "__main__":
    raise SystemExit(main())
