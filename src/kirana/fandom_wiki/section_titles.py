# src/kirana/fandom_wiki/section_titles.py
"""Заголовки секций по SectionIntent и locale (рендер вики без произвольных heading_display у корня)."""

from __future__ import annotations

# Порядок корневых секций v0.1 (см. architecture/.../v0_1_character_skeleton.md)
ROOT_SECTION_RENDER_ORDER: tuple[str, ...] = (
    "biography",
    "appearance",
    "personality",
    "abilities",
    "relationships",
    "canon_in_books",
    "etymology",
    "trivia",
    "gallery",
    "references",
    "meta",
    "custom",
)

_SECTION_TITLES: dict[str, dict[str, str]] = {
    "biography": {"ru": "Биография", "en": "Biography"},
    "appearance": {"ru": "Внешность", "en": "Appearance"},
    "personality": {"ru": "Личность", "en": "Personality"},
    "abilities": {"ru": "Способности", "en": "Abilities"},
    "relationships": {"ru": "Отношения", "en": "Relationships"},
    "canon_in_books": {"ru": "Появления в тексте", "en": "Appearances in the text"},
    "etymology": {"ru": "Этимология и имя", "en": "Etymology"},
    "meta": {"ru": "Мета", "en": "Meta"},
    "trivia": {"ru": "Интересные факты", "en": "Trivia"},
    "gallery": {"ru": "Галерея", "en": "Gallery"},
    "references": {"ru": "Примечания", "en": "References"},
    "custom": {"ru": "Дополнительно", "en": "Additional"},
    "lead": {"ru": "Введение", "en": "Introduction"},
}


def section_title_for_intent(intent: str, locale: str) -> str:
    """Человекочитаемый заголовок секции по intent (корень или fallback для вложенных)."""
    lang = (locale or "ru").split("-")[0].lower()
    if lang not in ("ru", "en"):
        lang = "en"
    per_intent = _SECTION_TITLES.get(intent)
    if per_intent:
        return per_intent.get(lang) or per_intent["en"]
    return intent.replace("_", " ").title()


def root_section_sort_key(intent: str) -> int:
    """Меньше — выше в выводе; неизвестные в конец."""
    try:
        return ROOT_SECTION_RENDER_ORDER.index(intent)
    except ValueError:
        return len(ROOT_SECTION_RENDER_ORDER) + 1
