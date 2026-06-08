# src/kirana/rag/context_expander.py
# Context Merging (вариант D): подтягивание соседних чанков и склейка в один Document.
# См. architecture/data_processing/DONE_rag/rag_context_format_and_neighbors.md

from __future__ import annotations

import asyncio
import contextlib
import logging
import operator
from typing import Protocol, cast
from uuid import UUID

from langchain_core.documents import Document

from kirana.database import schemas
from kirana.database.exceptions import DatabaseError


class _ChunkRepoProtocol(Protocol):
    """Контракт репозитория чанков для expand_and_merge_chunks."""

    async def get(self, *, chunk_id: UUID) -> schemas.ChunkRead | None: ...
    async def get_chunks_by_unit_sequence_pairs(
        self,
        pairs: list[tuple[UUID, int]],
    ) -> list[schemas.ChunkRead]: ...


class _ESClientProtocol(Protocol):
    """Контракт ES-клиента для получения текста чанка."""

    async def get_chunk_text(self, *, chunk_id: UUID) -> str | None: ...


logger = logging.getLogger(__name__)


async def expand_and_merge_chunks(  # noqa: C901, PLR0911, PLR0912, PLR0915
    source_docs: list[Document],
    config: object,
    *,
    chunk_repo: _ChunkRepoProtocol,
    es_client: _ESClientProtocol,
) -> list[Document]:
    """Подтягивает соседние чанки по (unit_id, sequence_order_in_unit),
    склеивает с основными, схлопывает пересекающиеся окна.

    Возвращает список Document для build_numbered_context.
    """
    if not getattr(config, "rag_add_neighbor_chunks", False) or not source_docs:
        return source_docs

    k = getattr(config, "rag_neighbor_chunks_per_side", 1)
    max_tokens = getattr(config, "rag_max_context_tokens", None)

    # 1. Enrich metadata: ensure unit_id, sequence_order_in_unit per doc
    chunk_ids_to_enrich = []
    for doc in source_docs:
        meta = getattr(doc, "metadata", {}) or {}
        if meta.get("unit_id") is None or meta.get("sequence_order_in_unit") is None:
            cid = meta.get("chunk_id")
            if cid and cid not in chunk_ids_to_enrich:
                chunk_ids_to_enrich.append(cid)

    if chunk_ids_to_enrich and chunk_repo is not None:
        try:
            chunks = await asyncio.gather(
                *[chunk_repo.get(chunk_id=UUID(str(cid))) for cid in chunk_ids_to_enrich],
                return_exceptions=True,
            )
            cid_to_meta = {}
            for cid, ch in zip(chunk_ids_to_enrich, chunks, strict=False):
                if isinstance(ch, Exception):
                    logger.debug("Enrich chunk %s failed: %s", cid, ch)
                    continue
                if ch is None:
                    continue
                chunk_read = cast("schemas.ChunkRead", ch)
                cid_to_meta[str(cid)] = {
                    "unit_id": str(chunk_read.unit_id),
                    "sequence_order_in_unit": chunk_read.sequence_order_in_unit,
                }
            for doc in source_docs:
                meta = getattr(doc, "metadata", {}) or {}
                if meta.get("unit_id") is not None:
                    continue
                cid = meta.get("chunk_id")
                if not cid:
                    continue
                en = cid_to_meta.get(str(cid))
                if en:
                    meta["unit_id"] = en["unit_id"]
                    meta["sequence_order_in_unit"] = en["sequence_order_in_unit"]
        except (KeyError, TypeError, AttributeError) as e:
            logger.warning("Обогащение метаданных чанков не удалось: %s", e)

    # 2. Collect unique (unit_id, seq) for main hits and neighbors
    pairs_set: set[tuple[str, int]] = set()
    for doc in source_docs:
        meta = getattr(doc, "metadata", {}) or {}
        uid = meta.get("unit_id")
        seq = meta.get("sequence_order_in_unit")
        if uid is None or seq is None:
            continue
        try:
            seq = int(seq)
        except (TypeError, ValueError):
            continue
        uid = str(uid)
        pairs_set.update((uid, seq + delta) for delta in range(-k, k + 1))

    if not pairs_set:
        return source_docs

    # 3. Batch fetch chunks by (unit_id, sequence_order_in_unit)
    pairs_list = [(UUID(uid), seq) for uid, seq in pairs_set]
    try:
        chunks_read: list[schemas.ChunkRead] = await chunk_repo.get_chunks_by_unit_sequence_pairs(
            pairs_list,
        )
    except DatabaseError as e:
        logger.warning("get_chunks_by_unit_sequence_pairs failed: %s", e)
        return source_docs

    if not chunks_read:
        return source_docs

    # 4. Fetch texts from ES (once per chunk_id)
    seen_cids: set[str] = set()
    unique_chunk_ids: list[UUID] = []
    for c in chunks_read:
        cid = getattr(c, "chunk_id", None)
        if cid and str(cid) not in seen_cids:
            seen_cids.add(str(cid))
            unique_chunk_ids.append(cid)

    text_futures = [es_client.get_chunk_text(chunk_id=cid) for cid in unique_chunk_ids]
    text_results = await asyncio.gather(*text_futures, return_exceptions=True)
    chunk_id_to_text: dict[str, str] = {}
    for cid, res in zip(unique_chunk_ids, text_results, strict=False):
        if isinstance(res, Exception):
            logger.debug("get_chunk_text %s: %s", cid, res)
            continue
        if isinstance(res, str):
            chunk_id_to_text[str(cid)] = res

    # Build (unit_id, seq) -> (chunk_id, text)
    pair_to_chunk: dict[tuple[str, int], tuple[str, str]] = {}
    for c in chunks_read:
        uid = getattr(c, "unit_id", None)
        seq = getattr(c, "sequence_order_in_unit", None)
        cid = getattr(c, "chunk_id", None)
        if uid is None or seq is None or cid is None:
            continue
        text = chunk_id_to_text.get(str(cid), "")
        pair_to_chunk[(str(uid), seq)] = (str(cid), text)

    # 5. Group by unit_id, sort by seq, collapse continuous runs into one Document per run
    by_unit: dict[str, list[tuple[int, str, str]]] = {}
    for (uid, seq), (cid, text) in pair_to_chunk.items():
        if uid not in by_unit:
            by_unit[uid] = []
        by_unit[uid].append((seq, cid, text))

    for _uid, seq_list in by_unit.items():
        seq_list.sort(key=operator.itemgetter(0))

    def continuous_runs(
        seq_list: list[tuple[int, str, str]],
    ) -> list[list[tuple[int, str, str]]]:
        runs: list[list[tuple[int, str, str]]] = []
        current: list[tuple[int, str, str]] = []
        for seq, cid, text in seq_list:
            if not current or seq == current[-1][0] + 1:
                current.append((seq, cid, text))
            else:
                if current:
                    runs.append(current)
                current = [(seq, cid, text)]
        if current:
            runs.append(current)
        return runs

    # Build one Document per run; track (uid, seq) covered by runs for orphans
    run_to_doc: list[Document] = []
    run_to_best_score: list[float] = []
    covered_by_run: set[tuple[str, int]] = set()

    for uid, seq_list in by_unit.items():
        runs = continuous_runs(seq_list)
        for run in runs:
            chunk_ids_run = [r[1] for r in run]
            texts_run = [r[2] for r in run]
            content = "\n\n".join(t for t in texts_run if t)

            run_seqs = {r[0] for r in run}
            covered_by_run.update((uid, seq) for seq in run_seqs)
            base_ids: list[str] = []
            best_score = 0.0
            source_val = ""
            for doc in source_docs:
                meta = getattr(doc, "metadata", {}) or {}
                if str(meta.get("unit_id")) != uid:
                    continue
                if meta.get("sequence_order_in_unit") in run_seqs:
                    cid = meta.get("chunk_id")
                    if cid and str(cid) not in base_ids:
                        base_ids.append(str(cid))
                    sc = meta.get("score")
                    if sc is not None:
                        with contextlib.suppress(TypeError, ValueError):
                            best_score = max(best_score, float(sc))
                    if not source_val and meta.get("source"):
                        source_val = str(meta.get("source", ""))

            run_to_doc.append(
                Document(
                    page_content=content,
                    metadata={
                        "chunk_ids": chunk_ids_run,
                        "base_chunk_ids": base_ids or chunk_ids_run,
                        "source": source_val,
                        "score": best_score,
                        "context_tier": "B",
                        "context_tier_detail": "B_neighbors",
                    },
                ),
            )
            run_to_best_score.append(best_score)

    # Orphans: source_docs not in any run (e.g. no neighbors found), add as-is
    for doc in source_docs:
        meta = getattr(doc, "metadata", {}) or {}
        uid = meta.get("unit_id")
        seq = meta.get("sequence_order_in_unit")
        if uid is None or seq is None:
            run_to_doc.append(doc)
            run_to_best_score.append(float(meta.get("score") or 0))
            continue
        try:
            seq = int(seq)
        except (TypeError, ValueError):
            run_to_doc.append(doc)
            run_to_best_score.append(float(meta.get("score") or 0))
            continue
        if (str(uid), seq) not in covered_by_run:
            # Ensure metadata has chunk_ids/base_chunk_ids for postprocess
            cid = meta.get("chunk_id")
            if cid and "base_chunk_ids" not in meta:
                new_meta = dict(meta)
                new_meta["base_chunk_ids"] = [str(cid)]
                new_meta["chunk_ids"] = [str(cid)]
                new_meta.setdefault("context_tier", "B")
                new_meta.setdefault("context_tier_detail", "B_neighbors")
                out_doc = Document(page_content=doc.page_content, metadata=new_meta)
            else:
                # Если метаданные уже есть, но tier-меток нет — проставим для трассируемости.
                meta2 = getattr(doc, "metadata", {}) or {}
                if "context_tier" in meta2 and "context_tier_detail" in meta2:
                    out_doc = doc
                else:
                    new_meta = dict(meta2)
                    new_meta.setdefault("context_tier", "B")
                    new_meta.setdefault("context_tier_detail", "B_neighbors")
                    out_doc = Document(page_content=doc.page_content, metadata=new_meta)
            run_to_doc.append(out_doc)
            run_to_best_score.append(float(meta.get("score") or 0))

    # Order by relevance (best score of base chunks in cluster, descending)
    if run_to_doc:
        order = sorted(
            range(len(run_to_doc)),
            key=lambda i: run_to_best_score[i],
            reverse=True,
        )
        merged_docs = [run_to_doc[i] for i in order]
    else:
        merged_docs = source_docs

    # 6. Token limit: trim tail of merged_docs
    if max_tokens and merged_docs:
        total_chars = sum(len(getattr(d, "page_content", "") or "") for d in merged_docs)
        approx_tokens = total_chars // 4
        while approx_tokens > max_tokens and len(merged_docs) > 1:
            removed = merged_docs.pop()
            total_chars -= len(getattr(removed, "page_content", "") or "")
            approx_tokens = total_chars // 4

    return merged_docs or source_docs
