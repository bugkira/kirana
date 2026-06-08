# src/kirana/fandom_wiki/draft_normalize.py
"""Нормализация черновика перед сохранением / рендером (лид, порядок секций)."""

from __future__ import annotations

from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    FandomCharacterArticleDraft,
    SourcedClaim,
)
from kirana.fandom_wiki.section_titles import root_section_sort_key

_LEAD_FALLBACK_NOTE = (
    "[kirana] Лид заполнен постобработкой: модель вернула пустой lead."
)
_MAX_LEAD_FROM_CLAIM = 400


def ensure_non_empty_lead(
    draft: FandomCharacterArticleDraft,
    *,
    canonical_name: str,
    claims: list[SourcedClaim],
) -> tuple[FandomCharacterArticleDraft, str | None]:
    """Гарантирует непустой lead без новых фактов: имя + фрагмент claim или нейтральная формула."""
    if (draft.lead or "").strip():
        return draft, None

    name = (draft.character_title or canonical_name or "").strip() or "Персонаж"
    snippet = ""
    for c in claims:
        t = (c.text or "").strip()
        if not t:
            continue
        snippet = t[:_MAX_LEAD_FROM_CLAIM].strip()
        if len(t) > _MAX_LEAD_FROM_CLAIM:
            snippet = f"{snippet}…"
        break

    if snippet:
        lead = f"{name} — {snippet}"
    else:
        lead = (
            f"{name} — персонаж художественного текста; карточка собрана Kirana "
            "по фрагментам книги."
        )

    return draft.model_copy(update={"lead": lead}), _LEAD_FALLBACK_NOTE


def _merge_lead_sections(sections: list[ArticleSectionNode], lead_acc: list[str]) -> list[ArticleSectionNode]:
    out: list[ArticleSectionNode] = []
    for node in sections:
        if node.intent == "lead":
            parts: list[str] = []
            if (node.body_md or "").strip():
                parts.append(node.body_md.strip())
            parts.extend(
                ch.body_md.strip() for ch in node.children if (ch.body_md or "").strip()
            )
            if parts:
                lead_acc.append("\n\n".join(parts))
            continue
        out.append(
            ArticleSectionNode(
                intent=node.intent,
                heading_display=node.heading_display,
                body_md=node.body_md,
                children=_merge_lead_sections(node.children, lead_acc),
            ),
        )
    return out


def normalize_fandom_character_draft(draft: FandomCharacterArticleDraft) -> FandomCharacterArticleDraft:
    """Склеивает ошибочные корневые секции с intent=lead в поле lead; сортирует корни по v0.1."""
    lead_parts: list[str] = []
    if (draft.lead or "").strip():
        lead_parts.append(draft.lead.strip())

    new_sections = _merge_lead_sections(list(draft.sections), lead_parts)
    new_sections.sort(key=lambda n: root_section_sort_key(n.intent))

    new_lead = "\n\n".join(p for p in lead_parts if p).strip()

    return draft.model_copy(
        update={
            "lead": new_lead,
            "sections": new_sections,
        },
    )
