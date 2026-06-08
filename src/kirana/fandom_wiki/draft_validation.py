# src/kirana/fandom_wiki/draft_validation.py
"""Мягкие проверки черновика (провананс инфобокса, обязательный лид)."""

# ruff: noqa: TCH001

from __future__ import annotations

import re

from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    InfoboxRow,
    SourcedClaim,
)

_MIN_SUBSTRING_LEN = 4


def _aggregate_article_plain(draft: FandomCharacterArticleDraft) -> str:
    parts: list[str] = []
    if draft.lead:
        parts.append(draft.lead)
    for sec in draft.sections:
        _walk_section_text(sec, parts)
    return " ".join(parts).lower()


def _walk_section_text(node: ArticleSectionNode, parts: list[str]) -> None:
    if node.body_md:
        parts.append(node.body_md)
    for ch in node.children:
        _walk_section_text(ch, parts)


def _normalize_for_substring(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _value_supported_by_claims(slot_id: str, claims: list[SourcedClaim]) -> bool:
    sid = (slot_id or "").strip().lower()
    for c in claims:
        if (c.infobox_slot_id or "").strip().lower() != sid:
            continue
        if c.evidence_chunk_ids:
            return True
    return False


def _value_appears_in_text(value: str, haystack_lower: str) -> bool:
    v = _normalize_for_substring(value)
    if len(v) < _MIN_SUBSTRING_LEN:
        return False
    return v in haystack_lower


def collect_infobox_rows(ib: CharacterInfoboxDraft) -> list[InfoboxRow]:
    rows: list[InfoboxRow] = []
    for g in ib.groups:
        rows.extend(g.rows)
    rows.extend(ib.extra_rows)
    return rows


def validate_draft_warnings(
    draft: FandomCharacterArticleDraft,
    claims: list[SourcedClaim],
) -> list[str]:
    """Предупреждения для build_notes (не блокируют пайплайн)."""
    warnings: list[str] = []

    if not (draft.lead or "").strip():
        warnings.append(
            "[kirana] Пустой lead: для вики-страницы рекомендуется краткий вводный абзац.",
        )

    if draft.infobox is None:
        return warnings

    haystack = _aggregate_article_plain(draft)
    for row in collect_infobox_rows(draft.infobox):
        slot = (row.slot_id or "").strip()
        val = (row.value_text or "").strip()
        if not slot or not val:
            continue
        if _value_supported_by_claims(slot, claims):
            continue
        if _value_appears_in_text(val, haystack):
            continue
        warnings.append(
            f"[kirana] Инфобокс «{slot}» без claim и без явного следования в лиде/теле: проверьте факт.",
        )

    return warnings
