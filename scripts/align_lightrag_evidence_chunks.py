#!/usr/bin/env python3
"""Align LightRAG text chunks to Kirana chunk UUIDs via embedding similarity."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("align_lightrag_evidence_chunks")


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _resolve_db_url(explicit: str | None) -> str:
    if explicit:
        return explicit
    from kirana.config.settings import Settings

    settings = Settings()
    return settings.database_url or settings.postgres_url


async def _load_kirana_chunk_texts(
    session: AsyncSession,
    processed_doc_id: uuid.UUID,
    es_client: Any,
) -> dict[uuid.UUID, str]:
    from kirana.database.postgres.models import Chunk

    result = await session.execute(
        select(Chunk.chunk_id).where(Chunk.processed_doc_id == processed_doc_id),
    )
    chunk_ids = [row[0] for row in result.all()]
    if not chunk_ids:
        return {}
    id_to_text = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
    return {cid: text for cid, text in id_to_text.items() if text and str(text).strip()}


async def _run(
    *,
    db_url: str,
    processed_doc_id: uuid.UUID,
    kv_store_path: Path,
    min_similarity: float,
    dry_run: bool,
) -> dict[str, str]:
    import os

    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.postgres.models import EntityRelation
    from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer

    lr_data = json.loads(kv_store_path.read_text(encoding="utf-8"))
    lr_items: list[tuple[str, str]] = []
    for key, val in lr_data.items():
        if isinstance(val, dict):
            content = str(val.get("content") or "").strip()
        else:
            content = str(val).strip()
        if content:
            lr_items.append((key, content))
    logger.info("Loaded %d LightRAG segments from %s", len(lr_items), kv_store_path)

    engine = create_async_engine(db_url, echo=False)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    es = ElasticsearchClient(hosts=[os.environ.get("ELASTICSEARCH_URL", "http://127.0.0.1:9200")])

    embedding = build_embedding_vectorizer(
        model_name_or_path=os.environ.get("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B"),
        device=os.environ.get("EMBEDDING_DEVICE") or None,
        provider=os.environ.get("EMBEDDING_PROVIDER", "openai"),
        batch_size=int(os.environ.get("EMBEDDING_BATCH_SIZE", "16")),
        normalize_embeddings=str(os.environ.get("EMBEDDING_NORMALIZE", "true")).lower() in {"1", "true", "yes"},
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
        openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
        vector_size_hint=int(os.environ["EMBEDDING_VECTOR_SIZE_HINT"])
        if os.environ.get("EMBEDDING_VECTOR_SIZE_HINT")
        else None,
    )

    async with factory() as session:
        kirana_texts = await _load_kirana_chunk_texts(session, processed_doc_id, es)
        if not kirana_texts:
            await engine.dispose()
            raise SystemExit(f"No Kirana chunk texts for processed_doc_id={processed_doc_id}")

        kirana_ids = list(kirana_texts.keys())
        kirana_vec_map = await embedding.vectorize(
            items_to_vectorize=[(i, kirana_texts[cid]) for i, cid in enumerate(kirana_ids)],
            text_type="passage",
        )
        kirana_vecs = [kirana_vec_map.get(i, []) for i in range(len(kirana_ids))]
        lr_vec_map = await embedding.vectorize(
            items_to_vectorize=[(i, text) for i, (_k, text) in enumerate(lr_items)],
            text_type="passage",
        )
        lr_vecs = [lr_vec_map.get(i, []) for i in range(len(lr_items))]

        lr_to_kirana: dict[str, str] = {}
        for (lr_key, _lr_text), lr_vec in zip(lr_items, lr_vecs, strict=True):
            best_sim = -1.0
            best_cid: uuid.UUID | None = None
            for cid, k_vec in zip(kirana_ids, kirana_vecs, strict=True):
                sim = _cosine(lr_vec, k_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_cid = cid
            if best_cid is not None and best_sim >= min_similarity:
                lr_to_kirana[lr_key] = str(best_cid)
                logger.info("LR %s → %s (sim=%.3f)", lr_key[:24], best_cid, best_sim)
            else:
                logger.warning("LR %s: no match above %.2f (best=%.3f)", lr_key[:24], min_similarity, best_sim)

        result = await session.execute(
            select(EntityRelation).where(EntityRelation.processed_doc_id == processed_doc_id),
        )
        relations = list(result.scalars().all())
        updated = 0
        for rel in relations:
            source_ref = rel.source_ref or {}
            lr_sid = str(source_ref.get("lightrag_source_id") or "")
            if not lr_sid:
                continue
            chunk_uuids: list[uuid.UUID] = []
            for part in lr_sid.split("<SEP>"):
                part = part.strip()
                if not part:
                    continue
                mapped = lr_to_kirana.get(part)
                if mapped:
                    chunk_uuids.append(uuid.UUID(mapped))
            if not chunk_uuids:
                continue
            dedup: list[uuid.UUID] = []
            seen: set[uuid.UUID] = set()
            for cid in chunk_uuids:
                if cid not in seen:
                    seen.add(cid)
                    dedup.append(cid)
            if dry_run:
                logger.info("DRY RUN relation %s → %s", rel.relation_id, dedup)
            else:
                await session.execute(
                    update(EntityRelation)
                    .where(EntityRelation.relation_id == rel.relation_id)
                    .values(evidence_chunk_ids=dedup),
                )
            updated += 1
        if not dry_run:
            await session.commit()
        logger.info("Updated evidence_chunk_ids for %d / %d relations", updated, len(relations))

    await es.close()
    await engine.dispose()
    return lr_to_kirana


def main() -> int:
    parser = argparse.ArgumentParser(description="Align LightRAG chunks to Kirana UUIDs")
    parser.add_argument("--processed-doc-id", type=uuid.UUID, required=True)
    parser.add_argument(
        "--kv-store",
        type=Path,
        default=Path("lightrag_kv_store_text_chunks.json"),
        help="Path to kv_store_text_chunks.json (copy from docker volume first)",
    )
    parser.add_argument("--min-similarity", type=float, default=0.55)
    parser.add_argument("--db-url", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.kv_store.is_file():
        logger.error("kv_store not found: %s", args.kv_store)
        return 1

    mapping = asyncio.run(
        _run(
            db_url=_resolve_db_url(args.db_url),
            processed_doc_id=args.processed_doc_id,
            kv_store_path=args.kv_store,
            min_similarity=args.min_similarity,
            dry_run=args.dry_run,
        ),
    )
    out_path = Path(f"lightrag_chunk_alignment_{args.processed_doc_id}.json")
    out_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote mapping to %s (%d entries)", out_path, len(mapping))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
