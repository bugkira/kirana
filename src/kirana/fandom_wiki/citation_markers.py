# ruff: noqa: TCH001, TCH003, PLR2004
# src/kirana/fandom_wiki/citation_markers.py
"""Маркеры <!--CITE:i,j,k--> в теле черновика → wikitext <ref> и секция «Источники»."""

from __future__ import annotations

import re
from uuid import UUID

from kirana.fandom_wiki.schemas import ArticleSectionNode, FandomCharacterArticleDraft, SourcedClaim

# Глобальные индексы claims (0-based), как во входе Phase C.
CITE_MARKER_RE = re.compile(r"<!--\s*CITE:\s*([\d,\s]+)\s*-->", re.IGNORECASE)

_REF_NAME_PREFIX = "kirana-c"


def _sanitize_ref_body(s: str) -> str:
    """Значение внутри <ref>: без сырого | и }} , ломающих парсер шаблонов."""
    v = (s or "").replace("\r", " ").replace("\n", " ")
    v = " ".join(v.split())
    return v.replace("|", " · ").replace("}}", "⟩⟩")


def _pick_quote_and_verified(
    claim: SourcedClaim,
    chunk_text_by_id: dict[UUID, str] | None,
) -> tuple[str, bool]:
    """Первая цитата; если есть тексты чанков — проверка подстроки."""
    quotes = [q.strip() for q in claim.evidence_quotes if (q or "").strip()]
    if not quotes:
        return "", False
    if chunk_text_by_id:
        for q in quotes:
            for cid in claim.evidence_chunk_ids:
                txt = chunk_text_by_id.get(cid)
                if txt and q in txt:
                    return q, True
    return quotes[0][:500], False


def _ref_inner_wikitext(
    claim: SourcedClaim,
    *,
    reading_index_by_chunk: dict[UUID, int],
    chunk_text_by_id: dict[UUID, str] | None,
) -> str:
    quote, verified = _pick_quote_and_verified(claim, chunk_text_by_id)
    primary_cid = claim.evidence_chunk_ids[0] if claim.evidence_chunk_ids else None
    frag_idx = reading_index_by_chunk.get(primary_cid) if primary_cid is not None else None
    frag_part = (
        f"Фрагмент книги № {frag_idx + 1}."
        if frag_idx is not None
        else "Источник: текст чанка в обработке."
    )
    if quote:
        qdisp = _sanitize_ref_body(quote)
        quote_part = f"'''«{qdisp}»''' "
    else:
        quote_part = ""
    ver_flag = "" if verified else " ''(цитата не сверена с текстом чанка)''"
    short_id = ""
    if primary_cid is not None:
        s = str(primary_cid)
        short_id = f" ''chunk:'' {s[:8]}…{s[-4:]}" if len(s) > 12 else f" ''chunk:'' {s}"
    return f"{quote_part}{frag_part}{ver_flag}{short_id}".strip()


def ref_wikitext_for_claim(
    claim_idx: int,
    claim: SourcedClaim,
    *,
    reading_index_by_chunk: dict[UUID, int],
    chunk_text_by_id: dict[UUID, str] | None,
    first_seen: set[int],
) -> str:
    """Один или два тега ref для claim_idx; первое вхождение с телом, далее self-closing."""
    name = f"{_REF_NAME_PREFIX}{claim_idx}"
    if claim_idx in first_seen:
        return f'<ref name="{name}"/>'
    first_seen.add(claim_idx)
    inner = _ref_inner_wikitext(
        claim,
        reading_index_by_chunk=reading_index_by_chunk,
        chunk_text_by_id=chunk_text_by_id,
    )
    return f'<ref name="{name}">{inner}</ref>'


def expand_cite_markers_in_text(
    text: str,
    claims: list[SourcedClaim],
    *,
    reading_index_by_chunk: dict[UUID, int],
    chunk_text_by_id: dict[UUID, str] | None,
    first_seen: set[int],
) -> str:
    """Заменяет <!--CITE:1,2--> на подряд идущие <ref>. Невалидные индексы пропускаются."""
    if not text or not claims:
        return text or ""

    def repl(m: re.Match[str]) -> str:
        raw = m.group(1)
        parts: list[str] = []
        for raw_piece in raw.split(","):
            piece = raw_piece.strip()
            if not piece:
                continue
            try:
                idx = int(piece)
            except ValueError:
                continue
            if idx < 0 or idx >= len(claims):
                continue
            parts.append(
                ref_wikitext_for_claim(
                    idx,
                    claims[idx],
                    reading_index_by_chunk=reading_index_by_chunk,
                    chunk_text_by_id=chunk_text_by_id,
                    first_seen=first_seen,
                ),
            )
        return "".join(parts) if parts else ""

    return CITE_MARKER_RE.sub(repl, text)


def expand_cite_markers_in_draft(
    draft: FandomCharacterArticleDraft,
    claims: list[SourcedClaim],
    *,
    reading_index_by_chunk: dict[UUID, int],
    chunk_text_by_id: dict[UUID, str] | None,
) -> tuple[FandomCharacterArticleDraft, bool]:
    """Обходит лид и секции DFS; один общий first_seen на весь черновик.

    Второй элемент — были ли развёрнуты хотя бы одна сноска (для блока «Источники»).
    """

    first_seen: set[int] = set()

    def walk(node: ArticleSectionNode) -> ArticleSectionNode:
        body = expand_cite_markers_in_text(
            node.body_md,
            claims,
            reading_index_by_chunk=reading_index_by_chunk,
            chunk_text_by_id=chunk_text_by_id,
            first_seen=first_seen,
        )
        children = [walk(child) for child in node.children]
        return node.model_copy(update={"body_md": body, "children": children})

    new_lead = expand_cite_markers_in_text(
        draft.lead,
        claims,
        reading_index_by_chunk=reading_index_by_chunk,
        chunk_text_by_id=chunk_text_by_id,
        first_seen=first_seen,
    )
    new_sections = [walk(s) for s in draft.sections]
    out = draft.model_copy(update={"lead": new_lead, "sections": new_sections})
    return out, bool(first_seen)


def sources_section_wikitext() -> str:
    """Заголовок блока сносок (Cite extension)."""
    return "== Источники ==\n<references />"


def collect_chunk_ids_from_claims(claims: list[SourcedClaim]) -> list[UUID]:
    """Уникальные chunk_id из claims для bulk ES."""
    seen: set[UUID] = set()
    out: list[UUID] = []
    for c in claims:
        for cid in c.evidence_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
    return out
