# src/kirana/processing/canonical_name_validation.py
"""Валидация canonical_name: не LLM-id, а форма из текста документа (кириллица)."""

from __future__ import annotations

import re

# Суффиксы вида _1, _2 — типичный «второй ключ» structured output, не из художественного текста.
_MACHINE_NUMERIC_SUFFIX = re.compile(r"_\d+$")
# Латиница в каноне русскоязычного документа.
_LATIN_LETTERS = re.compile(r"[A-Za-z]")


def has_cyrillic(text: str) -> bool:
    return any("\u0400" <= ch <= "\u04ff" for ch in text)


def looks_like_machine_canonical(name: str) -> bool:
    """True, если строка похожа на технический id, а не имя из книги."""
    n = (name or "").strip()
    if not n:
        return True
    if _MACHINE_NUMERIC_SUFFIX.search(n):
        return True
    if "_" in n:
        return True
    if _LATIN_LETTERS.search(n) and not has_cyrillic(n):
        return True
    return False


def _surface_score(surface: str) -> tuple[int, int, int]:
    """Выше — лучше кандидат в canonical (кириллица, без _1, информативнее)."""
    s = surface.strip()
    if not s:
        return (0, 0, 0)
    cyr = 1 if has_cyrillic(s) else 0
    clean = 0 if looks_like_machine_canonical(s) else 1
    parts = len(s.split())
    return (cyr, clean, parts * 100 + len(s))


def pick_best_canonical_surface(surfaces: list[str]) -> str:
    """Лучшая поверхность из NER/алиасов для русскоязычного канона."""
    candidates = [s.strip() for s in surfaces if isinstance(s, str) and s.strip()]
    if not candidates:
        return ""
    cyrillic = [c for c in candidates if has_cyrillic(c) and not looks_like_machine_canonical(c)]
    pool = cyrillic if cyrillic else [c for c in candidates if not looks_like_machine_canonical(c)]
    if not pool:
        pool = candidates
    pool.sort(key=_surface_score, reverse=True)
    return pool[0]


def sanitize_entity_canonical_fields(
    canonical_name: str,
    first_mention_text: str,
    aliases: list[str],
    *,
    enabled: bool = True,
) -> tuple[str, str, list[str]]:
    """Нормализует canonical_name; отбракованное suggested уходит в aliases.

    Returns:
        (canonical_name, first_mention_text, aliases)
    """
    if not enabled:
        return canonical_name.strip(), first_mention_text, list(aliases)

    suggested = canonical_name.strip()
    fm = (first_mention_text or "").strip()
    alias_list = [a.strip() for a in aliases if isinstance(a, str) and a.strip()]

    surfaces = [suggested, fm, *alias_list]
    if looks_like_machine_canonical(suggested):
        resolved = pick_best_canonical_surface(surfaces)
        if not resolved:
            resolved = suggested
        extra_aliases: list[str] = []
        if suggested and suggested.casefold() != resolved.casefold():
            extra_aliases.append(suggested)
        merged_aliases = list(dict.fromkeys([*alias_list, *extra_aliases, fm]))
        merged_aliases = [a for a in merged_aliases if a and a.casefold() != resolved.casefold()]
        if not fm:
            fm = pick_best_canonical_surface(alias_list) or resolved
        return resolved, fm, merged_aliases

    return suggested, fm or suggested, alias_list
