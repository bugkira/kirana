#!/usr/bin/env python3
"""Экспорт NER-упоминаний документа в JSON с контекстом (текст чанка из Elasticsearch).

Порядок упоминаний — порядок чтения (иерархия юнитов + sequence_order_in_chunk),
внутри чанка — по start_offset_in_chunk, затем по entity_text.

Дедупликация: если строка ``context`` после strip() совпадает с уже встреченной,
поздняя запись отбрасывается (остаётся более раннее упоминание).

Пример::

    PYTHONPATH=src poetry run python src/kirana/tools/export_document_ner_mentions.py \\
      --processed-doc-id <uuid> --out ner_mentions.json

Требуются настройки БД (POSTGRES_URL) и Elasticsearch из ``kirana.config.settings``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from datetime import timezone as _timezone

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    UTC = _timezone.utc  # type: ignore[assignment]
from pathlib import Path
from typing import Any
from uuid import UUID

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    NamedEntityMentionRepository,
    StructuralUnitRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.document_snapshot import SnapshotLoaderDeps, load_document_wiki_snapshot

logger = logging.getLogger(__name__)


def _build_context(
    chunk_text: str,
    *,
    start: int | None,
    end: int | None,
    mode: str,
    radius: int,
) -> str:
    text = chunk_text or ""
    if mode == "full_chunk":
        return text.strip()
    if start is None or end is None:
        return text.strip()
    lo = max(0, start - max(0, radius))
    hi = min(len(text), end + max(0, radius))
    return text[lo:hi].strip()


def _mention_to_dict(
    m: Any,
    *,
    chunk_id: UUID,
    context: str,
    reading_order: int,
    unit_reading_index: int,
    sequence_order_in_unit: int,
) -> dict[str, Any]:
    return {
        "reading_order": reading_order,
        "mention_id": str(m.mention_id),
        "chunk_id": str(chunk_id),
        "unit_reading_index": unit_reading_index,
        "sequence_order_in_unit": sequence_order_in_unit,
        "entity_text": m.entity_text,
        "entity_type": m.entity_type,
        "entity_id": str(m.entity_id) if m.entity_id else None,
        "start_offset_in_chunk": m.start_offset_in_chunk,
        "end_offset_in_chunk": m.end_offset_in_chunk,
        "confidence_score": m.confidence_score,
        "ner_model_used": m.ner_model_used,
        "context": context,
    }


def _dedupe_by_context(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Оставляет первое упоминание при одинаковой строке context (после strip)."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = r["context"].strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out, len(rows) - len(out)


async def export_ner_mentions(
    *,
    processed_doc_id: UUID,
    context_mode: str,
    radius: int,
    entity_type: str | None,
    dedupe: bool,
) -> dict[str, Any]:
    es_client = ElasticsearchClient(hosts=settings.elasticsearch_hosts)
    try:
        async with db_session_manager.get_session() as session:
            su = StructuralUnitRepository(session=session)
            ch = ChunkRepository(session=session)
            ner = NamedEntityMentionRepository(session=session)
            ent = EntityRepository(session=session)
            deps = SnapshotLoaderDeps(
                structural_unit_repo=su,
                chunk_repo=ch,
                ner_repo=ner,
                entity_repo=ent,
                es_client=es_client,
            )
            snapshot = await load_document_wiki_snapshot(
                processed_doc_id=processed_doc_id,
                deps=deps,
                include_mentions_without_entity_id=True,
            )
            mentions = await ner.list_by_document(
                processed_doc_id=processed_doc_id,
                entity_type=entity_type,
            )
    finally:
        await es_client.close()

    by_chunk: dict[UUID, list[Any]] = defaultdict(list)
    for m in mentions:
        by_chunk[m.chunk_id].append(m)

    rows: list[dict[str, Any]] = []
    order = 0
    for ch_snap in snapshot.chunks:
        chunk_text = ch_snap.text
        ments = sorted(
            by_chunk.get(ch_snap.chunk_id, []),
            key=lambda x: (x.start_offset_in_chunk if x.start_offset_in_chunk is not None else -1, x.entity_text),
        )
        for m in ments:
            ctx = _build_context(
                chunk_text,
                start=m.start_offset_in_chunk,
                end=m.end_offset_in_chunk,
                mode=context_mode,
                radius=radius,
            )
            rows.append(
                _mention_to_dict(
                    m,
                    chunk_id=ch_snap.chunk_id,
                    context=ctx,
                    reading_order=order,
                    unit_reading_index=ch_snap.unit_reading_index,
                    sequence_order_in_unit=ch_snap.sequence_order_in_unit,
                ),
            )
            order += 1

    raw_count = len(rows)
    dropped = 0
    if dedupe:
        rows, dropped = _dedupe_by_context(rows)

    return {
        "schema": "document_ner_mentions_export_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "processed_doc_id": str(processed_doc_id),
        "params": {
            "context_mode": context_mode,
            "radius": radius,
            "entity_type": entity_type,
            "dedupe_identical_context": dedupe,
        },
        "counts": {
            "mentions_total_ordered": raw_count,
            "mentions_after_dedupe": len(rows),
            "deduplicated_dropped": dropped,
        },
        "mentions": rows,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Export NER mentions with context to JSON")
    p.add_argument("--processed-doc-id", type=UUID, required=True, help="processed_documents.processed_doc_id")
    p.add_argument("--out", type=str, default="", help="Output JSON path (default: stdout)")
    p.add_argument(
        "--context-mode",
        choices=("snippet", "full_chunk"),
        default="snippet",
        help="snippet: окно вокруг смещений; full_chunk: весь текст чанка",
    )
    p.add_argument("--radius", type=int, default=120, help="Символов контекста вокруг упоминания (snippet)")
    p.add_argument("--entity-type", type=str, default=None, help="Фильтр по entity_type (как в БД)")
    p.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Не убирать повторяющиеся одинаковые context",
    )
    args = p.parse_args(argv)

    try:
        db_session_manager.init(
            db_url=settings.postgres_url,
            pool_size=settings.postgres_pool_size,
            max_overflow=settings.postgres_max_overflow,
            echo_sql=False,
        )
    except RuntimeError:
        logger.debug("DatabaseSessionManager уже инициализирован")

    payload = asyncio.run(
        export_ner_mentions(
            processed_doc_id=args.processed_doc_id,
            context_mode=args.context_mode,
            radius=max(0, args.radius),
            entity_type=args.entity_type,
            dedupe=not args.no_dedupe,
        ),
    )

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        logger.info("Записано %s упоминаний в %s", len(payload["mentions"]), args.out)
    else:
        sys.stdout.write(text)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
