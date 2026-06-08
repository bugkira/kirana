# ruff: noqa: TCH001, TCH003
# src/kirana/mediawiki/book_navbox.py
"""Нижний блок «Персонажи книги»: wikitext без параметров шаблона (избегаем | в аргументах {{…}})."""

from __future__ import annotations

from uuid import UUID

from kirana.fandom_wiki.wiki_book_context import BookCharacterLinkTarget, BookLinkContext


def _format_link(c: BookCharacterLinkTarget, resolved_title: str) -> str:
    """Piped wikitext в теле страницы (не внутри аргумента шаблона)."""
    disp = (c.canonical_name or resolved_title).strip()
    if disp == resolved_title or resolved_title.replace("_", " ") == disp:
        return f"[[{resolved_title}]]"
    return f"[[{resolved_title}|{disp}]]"


def render_book_characters_nav_wikitext(
    *,
    context: BookLinkContext,
    current_entity_id: UUID,
    resolved_titles: dict[str, str],
    top_k: int = 5,
    include_category: bool = True,
) -> str:
    """Таблица «Часто упоминаемые» / «Остальные»; текущая страница не входит в списки.

    ``resolved_titles``: исходный ``wiki_title`` из контекста → канонический заголовок после редиректов.
    """
    others = [c for c in context.characters if c.entity_id != current_entity_id]
    if not others:
        return ""

    by_freq = sorted(others, key=lambda c: (-c.mention_count, c.canonical_name.lower()))
    frequent_pool = by_freq[:top_k]
    frequent_sorted = sorted(frequent_pool, key=lambda c: c.canonical_name.lower())
    frequent_set = {c.entity_id for c in frequent_pool}
    rest_sorted = sorted((c for c in others if c.entity_id not in frequent_set), key=lambda c: c.canonical_name.lower())

    def line(cs: list[BookCharacterLinkTarget]) -> str:
        parts: list[str] = []
        for c in cs:
            raw = c.wiki_title
            resolved = resolved_titles.get(raw, raw)
            parts.append(_format_link(c, resolved))
        return ", ".join(parts)

    freq_wt = line(frequent_sorted) if frequent_sorted else "—"
    rest_wt = line(rest_sorted) if rest_sorted else "—"

    lines = [
        "=== Персонажи этой книги ===",
        '{| class="wikitable kirana-book-nav" style="width:100%; font-size:92%; margin-top:0.8em;"',
        "|+ Персонажи",
        "|-",
        "! Часто упоминаемые",
        f"| {freq_wt}",
        "|-",
        "! Остальные",
        f"| {rest_wt}",
        "|}",
    ]
    if include_category:
        lines.append("[[Category:Персонажи]]")
    return "\n".join(lines)
