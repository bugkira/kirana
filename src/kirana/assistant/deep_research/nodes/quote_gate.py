from __future__ import annotations

from typing import TYPE_CHECKING

from kirana.assistant.deep_research.schemas import EvidenceItem, SupportItem, Task  # noqa: TCH001
from kirana.rag.postprocess import quote_fuzzy_score_against_chunk

if TYPE_CHECKING:
    from uuid import UUID

# Согласовано с RAG: `rag_quote_similarity_threshold` в Settings / postprocess_config.
_DEFAULT_QUOTE_SIMILARITY_THRESHOLD = 0.95


def quote_matches_chunk(
    *,
    exact_quote: str,
    chunk_text: str,
    similarity_threshold: float = _DEFAULT_QUOTE_SIMILARITY_THRESHOLD,
) -> bool:
    """True если цитата проходит fuzzy-сверку с чанком (RapidFuzz, как в postprocess)."""
    if not exact_quote or not chunk_text:
        return False
    return quote_fuzzy_score_against_chunk(exact_quote, chunk_text) >= similarity_threshold


def _support_passes(
    s: SupportItem,
    task: Task | None,
    text: str,
    *,
    similarity_threshold: float,
) -> bool:
    if task is not None and task.expected_evidence_type == "quote_required":
        q = (s.exact_quote or "").strip()
        return bool(q) and quote_matches_chunk(
            exact_quote=q,
            chunk_text=text,
            similarity_threshold=similarity_threshold,
        )
    if s.exact_quote and s.exact_quote.strip():
        return quote_matches_chunk(
            exact_quote=s.exact_quote,
            chunk_text=text,
            similarity_threshold=similarity_threshold,
        )
    return True


def apply_quote_gate(
    *,
    evidence_items: list[EvidenceItem],
    task_by_id: dict[str, Task],
    chunk_texts: dict[UUID, str],
    similarity_threshold: float = _DEFAULT_QUOTE_SIMILARITY_THRESHOLD,
) -> list[EvidenceItem]:
    """Отбрасывает supports, не проходящие fuzzy-сверку с текстом чанка (как RAG validate_quotes)."""
    out: list[EvidenceItem] = []
    for ev in evidence_items:
        task = task_by_id.get(ev.task_id)
        new_supports = [
            s
            for s in ev.supports
            if (text := chunk_texts.get(s.chunk_id))
            and _support_passes(s, task, text, similarity_threshold=similarity_threshold)
        ]
        if new_supports:
            out.append(ev.model_copy(update={"supports": new_supports}))
    return out
