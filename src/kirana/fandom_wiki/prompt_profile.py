# src/kirana/fandom_wiki/prompt_profile.py
"""Выбор профиля промптов Phase A/B/C: энциклопедия (вики) vs художественный текст."""

from __future__ import annotations

from typing import Literal

WikiPromptProfile = Literal["encyclopedia", "narrative"]


def resolve_prompt_profile(
    *,
    processed_format: str | None,
    explicit_setting: str | None,
    narrative_formats: list[str],
) -> WikiPromptProfile:
    """Явная настройка перекрывает авто: narrative для форматов из narrative_formats."""
    if explicit_setting:
        s = explicit_setting.strip().lower()
        if s == "narrative":
            return "narrative"
        if s == "encyclopedia":
            return "encyclopedia"
    nf = {x.strip().lower() for x in narrative_formats if x and str(x).strip()}
    fmt = (processed_format or "").strip().lower().lstrip(".")
    if fmt in nf:
        return "narrative"
    return "encyclopedia"
