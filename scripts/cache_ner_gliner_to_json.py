#!/usr/bin/env python3
# ruff: noqa: E402
"""Локальный кэш: GLiNER по чанкам документа → JSON (без записи в PostgreSQL).

Загружает чанки из PG и тексты из Elasticsearch, прогоняет
``ner_step.extract_entities_from_chunks``, сериализует ``TextFragment.entities`` в файл.
Дальше можно читать JSON и экспериментировать с усечёнными промптами / агрегацией без
повторного GLiNER.

Запуск из корня репозитория (``poetry run python scripts/...`` или с ``PYTHONPATH=src``).

Пример::

    poetry run python scripts/cache_ner_gliner_to_json.py \\
        --processed-doc-id 336df468-d5bb-4455-9330-574510a37786

По умолчанию выход: ``local_cache/ner_gliner/<processed_doc_id>.json`` (каталог в .gitignore).

    poetry run python scripts/cache_ner_gliner_to_json.py \\
        --processed-doc-id <UUID> --out /tmp/ner.json --include-chunk-text
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

# Репозиторий: подключаем ``src/`` (как в ``reprocess_ner_coref_wiki_for_processed_doc.py``).
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import torch
from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    NerEntityCategoryRepository,
    ProcessedDocumentRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.processing.common.models import TextFragment
from kirana.processing.steps import ner_step

logger = logging.getLogger("cache_ner_gliner")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_out_path(processed_doc_id: UUID) -> Path:
    return _repo_root() / "local_cache" / "ner_gliner" / f"{processed_doc_id}.json"


def _effective_ner_device() -> str:
    if settings.ner_device:
        return str(settings.ner_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _fragments_to_payload(
    *,
    processed_doc_id: UUID,
    source_id: UUID | None,
    fragments: list[TextFragment],
    include_chunk_text: bool,
) -> dict[str, Any]:
    chunks_out: list[dict[str, Any]] = []
    entities_total = 0
    for frag in fragments:
        ents = list(frag.entities or [])
        entities_total += len(ents)
        row: dict[str, Any] = {
            "chunk_id": str(frag.chunk_db_id) if frag.chunk_db_id else None,
            "parent_unit_db_id": str(frag.parent_unit_db_id) if frag.parent_unit_db_id else None,
            "sequence_order_in_unit": frag.sequence_order_in_unit,
            "text_char_len": len(frag.text or ""),
            "entities": ents,
        }
        if include_chunk_text:
            row["text"] = frag.text or ""
        chunks_out.append(row)

    return {
        "schema": "ner_gliner_cache_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "processed_doc_id": str(processed_doc_id),
        "source_id": str(source_id) if source_id else None,
        "ner": {
            "model_name": settings.ner_model_name,
            "batch_size": settings.ner_batch_size,
            "threshold": settings.ner_threshold,
            "device_effective": _effective_ner_device(),
            "ner_use_db_categories": settings.ner_use_db_categories,
            "ner_entity_types_env": list(settings.ner_entity_types),
            "ner_fixed_entity_types": list(settings.ner_fixed_entity_types),
        },
        "counts": {
            "chunks": len(chunks_out),
            "entity_spans_total": entities_total,
        },
        "chunks": chunks_out,
    }


async def _run(
    *,
    processed_doc_id: UUID,
    out_path: Path,
    include_chunk_text: bool,
) -> int:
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
    try:
        async with db_session_manager.get_session() as session:
            pd_repo = ProcessedDocumentRepository(session=session)
            pd = await pd_repo.get(processed_doc_id=processed_doc_id)
            if pd is None:
                logger.error("processed_doc_id не найден: %s", processed_doc_id)
                return 1
            source_id = pd.source_id

            chunk_repo = ChunkRepository(session=session)
            chunks = await chunk_repo.list_by_document(processed_doc_id=processed_doc_id, limit=50_000)
            if not chunks:
                logger.error("Нет чанков для документа %s", processed_doc_id)
                return 1

            chunks_sorted = sorted(chunks, key=lambda c: (c.unit_id, c.sequence_order_in_unit))
            text_by_chunk: dict[UUID, str] = {}
            for c in chunks_sorted:
                t = await es_client.get_chunk_text(chunk_id=c.chunk_id)
                text_by_chunk[c.chunk_id] = (t or "").strip()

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

        logger.info("GLiNER: %s чанков…", len(fragments))
        # Репозиторий нельзя держать после закрытия сессии: заранее резолвим типы в БД.
        entity_types_override: list[str] | None = None
        if settings.ner_use_db_categories:
            async with db_session_manager.get_session() as session:
                repo = NerEntityCategoryRepository(session=session)
                entity_types_override = await ner_step._resolve_ner_entity_types(  # noqa: SLF001
                    None,
                    repo,
                )
            if not entity_types_override:
                entity_types_override = None

        await ner_step.extract_entities_from_chunks(
            fragments=fragments,
            ner_category_repo=None,
            entity_types=entity_types_override,
        )
        logger.info("GLiNER завершён, сериализация…")

        payload = _fragments_to_payload(
            processed_doc_id=processed_doc_id,
            source_id=source_id,
            fragments=fragments,
            include_chunk_text=include_chunk_text,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "Записано %s чанков, %s entity-спанов → %s",
            payload["counts"]["chunks"],
            payload["counts"]["entity_spans_total"],
            out_path,
        )
        return 0
    finally:
        await es_client.close()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Кэш GLiNER NER в JSON (локально, без PG NER-таблиц)")
    p.add_argument("--processed-doc-id", type=UUID, required=True)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Путь к JSON (по умолчанию local_cache/ner_gliner/<id>.json)",
    )
    p.add_argument(
        "--include-chunk-text",
        action="store_true",
        help="Включить поле text у каждого чанка (файл сильно раздуется)",
    )
    args = p.parse_args()
    out = args.out if args.out is not None else _default_out_path(args.processed_doc_id)
    return asyncio.run(
        _run(
            processed_doc_id=args.processed_doc_id,
            out_path=out,
            include_chunk_text=bool(args.include_chunk_text),
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
