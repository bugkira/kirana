"""Сбор текста из чанков для glossary cold_select."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kirana.processing.common.models import TextFragment


def fragments_to_plaintext(
    fragments: list[TextFragment],
    *,
    use_resolved: bool = False,
    separator: str = "\n",
) -> str:
    """Склеивает тексты чанков в один поток (как «сырой» файл для токенизации).

    Порядок: сортировка по ``(parent_unit_db_id или nil, sequence_order_in_unit)``,
    затем ``separator`` между фрагментами (по умолчанию одна newline).
    """
    if not fragments:
        return ""

    def sort_key(f: TextFragment) -> tuple:
        return (str(f.parent_unit_db_id or ""), f.sequence_order_in_unit)

    ordered = sorted(fragments, key=sort_key)
    parts: list[str] = []
    for fr in ordered:
        t = fr.text_resolved if use_resolved and fr.text_resolved else fr.text
        if t.strip():
            parts.append(t)
    return separator.join(parts)
