# src/kirana/fandom_wiki/ontology_wiki_context.py
"""Контекст wiki Phase B (merged claims) для O0 онтологии."""

from __future__ import annotations

from uuid import UUID

from kirana.database.postgres.repositories import FandomWikiRepository
from kirana.fandom_wiki.llm_schemas import MergedClaimsPackage
from kirana.fandom_wiki.schemas import SourcedClaim


def format_wiki_claims_for_o0(
    claims: list[SourcedClaim],
    *,
    max_claims: int,
    max_chars: int,
) -> str:
    """Текстовый блок утверждений wiki для human-промпта O0."""
    if not claims:
        return ""
    lines: list[str] = []
    total = 0
    for i, claim in enumerate(claims[:max_claims]):
        text = (claim.text or "").strip()
        if not text:
            continue
        hints: list[str] = []
        if claim.infobox_slot_id:
            hints.append(f"slot_hint={claim.infobox_slot_id}")
        if claim.section_intent:
            hints.append(f"section={claim.section_intent}")
        hint = f" ({', '.join(hints)})" if hints else ""
        line = f"- {text}{hint}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    if not lines:
        return ""
    return (
        "Уже извлечённые утверждения wiki (Phase B слияние; не добавляй новых фактов — "
        "предложи slot_id/pred_id, под которые эти утверждения уместно классифицировать):\n"
        + "\n".join(lines)
        + "\n"
    )


async def load_merged_claims_by_entity(
    wiki_repo: FandomWikiRepository,
    *,
    processed_doc_id: UUID,
    entity_ids: set[UUID] | None = None,
) -> dict[UUID, list[SourcedClaim]]:
    """Загружает merged claims по сущностям документа."""
    rows = await wiki_repo.list_entity_merged_for_document(processed_doc_id=processed_doc_id)
    out: dict[UUID, list[SourcedClaim]] = {}
    for row in rows:
        if entity_ids is not None and row.entity_id not in entity_ids:
            continue
        try:
            pkg = MergedClaimsPackage.model_validate(row.payload)
        except (ValueError, TypeError):
            continue
        if pkg.claims:
            out[row.entity_id] = pkg.claims
    return out
