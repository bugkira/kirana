#!/usr/bin/env python3
# ruff: noqa: T201 — CLI
"""Локальный прогон пайплайна Kirana для одного файла (хостовый путь к FB2).

Нужен для документов, обработанных воркером без NER (или с пустыми mentions),
когда на хосте доступны GLiNER и LLM. Пишет в ту же PostgreSQL, что и .env.

При нехватке VRAM после эмбеддингов задайте NER на CPU::

    NER_DEVICE=cpu poetry run python scripts/process_local_file_for_wiki.py \\
        --filepath src/kirana/library/raw/pushkin_pik_dama.fb2

Или::

    poetry run python scripts/process_local_file_for_wiki.py --ner-device cpu ...
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
    force=True,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Локальная обработка файла для wiki (NER+coref)")
    p.add_argument(
        "--filepath",
        type=Path,
        default=Path("src/kirana/library/raw/pushkin_pik_dama.fb2"),
        help="Путь к .fb2 от корня репозитория или абсолютный",
    )
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=80)
    p.add_argument(
        "--full-raptor",
        action="store_true",
        help="process_only_chunks=False (медленнее)",
    )
    p.add_argument(
        "--ner-device",
        default=None,
        metavar="cpu|cuda",
        help="Оверрайд NER_DEVICE до импорта настроек (см. settings.ner_device)",
    )
    p.add_argument(
        "--embedding-device",
        default=None,
        metavar="cpu|cuda",
        help="Оверрайд EMBEDDING_DEVICE до импорта настроек (см. settings.embedding_device)",
    )
    return p.parse_args()


async def _main() -> int:
    args = _parse_args()
    if args.ner_device:
        os.environ["NER_DEVICE"] = str(args.ner_device).strip()
        if str(args.ner_device).strip().lower() == "cpu":
            # GLiNER/Flair иногда всё равно пытаются инициализироваться на CUDA,
            # если устройство доступно. Для стабильности отключаем GPU целиком.
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    if args.embedding_device:
        os.environ["EMBEDDING_DEVICE"] = str(args.embedding_device).strip()

    from kirana.config.settings import settings
    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.postgres.repositories import (
        ChunkRepository,
        EntityRepository,
        NamedEntityMentionRepository,
        NerEntityCategoryRepository,
        ProcessedDocumentRepository,
        SourceDocumentRepository,
        StructuralUnitRepository,
    )
    from kirana.database.postgres.session import db_session_manager
    from kirana.database.qdrant.client import VectorDBClient
    from kirana.processing.container import PipelineDependencies
    from kirana.processing.pipeline import ProcessingPipelineConfig, run_processing_pipeline
    from kirana.tasks.document_processing import _create_llm

    fp = args.filepath.resolve()
    if not fp.is_file():
        print(f"Файл не найден: {fp}", file=sys.stderr)
        return 2

    llm = _create_llm()
    if llm is None:
        print("LLM недоступен.", file=sys.stderr)
        return 1

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=False,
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

    pipeline_config = ProcessingPipelineConfig(
        qdrant_chunk_collection_name=settings.qdrant_collection_name,
        chunker_strategy=settings.chunker_strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        vectorizer_model=settings.embedding_model,
        process_only_chunks=not args.full_raptor,
    )

    try:
        async with db_session_manager.get_session() as session:
            dependencies = PipelineDependencies(
                source_doc_repo=SourceDocumentRepository(session=session),
                processed_doc_repo=ProcessedDocumentRepository(session=session),
                structural_unit_repo=StructuralUnitRepository(session=session),
                chunk_pg_repo=ChunkRepository(session=session),
                es_client=es_client,
                vector_db_client=vector_db_client,
                ner_repo=NamedEntityMentionRepository(session=session),
                ner_category_repo=NerEntityCategoryRepository(session=session),
                entity_repo=EntityRepository(session=session),
            )
            source_id, status = await run_processing_pipeline(
                filepath=str(fp),
                pipeline_config=pipeline_config,
                dependencies=dependencies,
                tokenizer_instance=None,
                llm=llm,
            )
            proc_repo = ProcessedDocumentRepository(session=session)
            pd = await proc_repo.get_by_source_id(source_id=source_id)
            print(f"Готово: source_id={source_id} status={status}")
            if pd:
                print(f"processed_doc_id={pd.processed_doc_id}")
    finally:
        await es_client.close()
        await db_session_manager.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
