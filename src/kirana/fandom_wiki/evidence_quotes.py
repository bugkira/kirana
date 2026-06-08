# ruff: noqa: TCH001, TCH003
# src/kirana/fandom_wiki/evidence_quotes.py
"""Цитаты из чанков: валидация Phase A и backfill в SourcedClaim перед Phase C."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any
from uuid import UUID

from kirana.fandom_wiki.llm_schemas import ChunkWikiExtractionLLMResponse, WikiFactFromChunk
from kirana.fandom_wiki.schemas import SourcedClaim

logger = logging.getLogger(__name__)

_MAX_BACKFILL_QUOTES_PER_CLAIM = 4


def strip_invalid_quote_facts(
    chunk_text: str,
    response: ChunkWikiExtractionLLMResponse,
) -> int:
    """Удаляет факты, у которых evidence_quote не является подстрокой чанка. Возвращает число удалённых фактов."""
    dropped = 0
    for ent in response.entities:
        kept: list[WikiFactFromChunk] = []
        for fact in ent.facts:
            q = (fact.evidence_quote or "").strip()
            if not q or q not in chunk_text:
                dropped += 1
                logger.debug(
                    "fandom_wiki Phase A drop fact (invalid quote) entity_id=%s quote_prefix=%r",
                    ent.entity_id,
                    q[:60],
                )
                continue
            kept.append(fact)
        ent.facts = kept
    return dropped


def _collect_quotes_for_claim(
    claim: SourcedClaim,
    by_chunk: dict[str, list[dict[str, Any]]],
    chunk_text_by_id: dict[UUID, str],
) -> list[str]:
    collected: list[str] = []
    seen_q: set[str] = set()
    for cid in claim.evidence_chunk_ids:
        chunk_text = chunk_text_by_id.get(cid)
        if not chunk_text:
            continue
        for f in by_chunk.get(str(cid), []):
            q = (f.get("evidence_quote") or "").strip()
            if q and q in chunk_text and q not in seen_q:
                seen_q.add(q)
                collected.append(q)
                if len(collected) >= _MAX_BACKFILL_QUOTES_PER_CLAIM:
                    return collected
    return collected


def backfill_claim_evidence_quotes_from_phase_a(
    claims: list[SourcedClaim],
    *,
    entity_serialized_items: list[dict[str, Any]],
    chunk_text_by_id: dict[UUID, str],
) -> list[SourcedClaim]:
    """Если Phase B не заполнил evidence_quotes, подставляет цитаты из сырых фактов Phase A по evidence_chunk_ids."""
    by_chunk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in entity_serialized_items:
        cid = item.get("chunk_id")
        if cid is None:
            continue
        for f in item.get("facts") or []:
            if isinstance(f, dict):
                by_chunk[str(cid)].append(f)

    out: list[SourcedClaim] = []
    for claim in claims:
        if claim.evidence_quotes:
            out.append(claim)
            continue
        collected = _collect_quotes_for_claim(claim, by_chunk, chunk_text_by_id)
        if collected:
            out.append(claim.model_copy(update={"evidence_quotes": collected}))
        else:
            out.append(claim)
    return out
