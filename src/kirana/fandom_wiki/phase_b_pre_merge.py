# src/kirana/fandom_wiki/phase_b_pre_merge.py
"""Детерминированный pre-merge фактов перед LLM Phase B (уменьшение дублей из overlap чанков)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from rapidfuzz import fuzz


def _normalize_premerge_key(s: str) -> str:
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", t).strip()


def _fact_key(fact: dict[str, Any]) -> tuple[str, str]:
    st = fact.get("statement") or ""
    eq = fact.get("evidence_quote") or ""
    return (_normalize_premerge_key(str(st)), _normalize_premerge_key(str(eq)))


def apply_phase_b_pre_merge_exact(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Удаляет дубликаты с одинаковым (statement, evidence_quote) после нормализации ключа.

    Порядок ``items`` и порядок фактов внутри элемента сохраняются; первое вхождение ключа остаётся.
    """
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        facts_in = list(item.get("facts") or [])
        new_facts: list[dict[str, Any]] = []
        for fact in facts_in:
            if not isinstance(fact, dict):
                continue
            k = _fact_key(fact)
            if k in seen:
                continue
            seen.add(k)
            new_facts.append(fact)
        out.append({**item, "facts": new_facts})
    return out


def _reading_index_int(item: dict[str, Any]) -> int:
    try:
        return int(item.get("reading_index", 0))
    except (TypeError, ValueError):
        return 0


def _flatten_fact_entries(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": item.get("chunk_id"),
            "reading_index": _reading_index_int(item),
            "fact": fact,
        }
        for item in items
        for fact in item.get("facts") or []
        if isinstance(fact, dict)
    ]


def _rebuild_items_from_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Собирает обратно список items с тем же порядком ключей (chunk_id, reading_index), что при обходе."""
    from collections import OrderedDict

    order: list[tuple[Any, int]] = []
    by_key: OrderedDict[tuple[Any, int], list[dict[str, Any]]] = OrderedDict()
    for e in entries:
        cid = e["chunk_id"]
        ri = int(e["reading_index"])
        k = (cid, ri)
        if k not in by_key:
            order.append(k)
            by_key[k] = []
        by_key[k].append(e["fact"])
    return [
        {"chunk_id": k[0], "reading_index": k[1], "facts": by_key[k]}
        for k in order
    ]


def apply_phase_b_pre_merge_fuzzy(
    items: list[dict[str, Any]],
    *,
    threshold: int,
) -> list[dict[str, Any]]:
    """Сравнивает **последовательные** факты в глобальном порядке (как в ``items``).

    Если ``|reading_index_a - reading_index_b| <= 1`` и ``fuzz.ratio`` нормализованных statement >= threshold —
    второй факт отбрасывается (как правило дублирующий пересказ на стыке чанков).
    """
    min_flat_for_fuzzy = 2
    flat = _flatten_fact_entries(items)
    if len(flat) < min_flat_for_fuzzy:
        return items
    kept: list[dict[str, Any]] = [flat[0]]
    for curr in flat[1:]:
        prev = kept[-1]
        ri_p = int(prev["reading_index"])
        ri_c = int(curr["reading_index"])
        if abs(ri_p - ri_c) > 1:
            kept.append(curr)
            continue
        sp = _normalize_premerge_key(str(prev["fact"].get("statement") or ""))
        sc = _normalize_premerge_key(str(curr["fact"].get("statement") or ""))
        if not sp or not sc:
            kept.append(curr)
            continue
        if fuzz.ratio(sp, sc) >= threshold:
            continue
        kept.append(curr)
    return _rebuild_items_from_entries(kept)


def apply_phase_b_pre_merge(
    items: list[dict[str, Any]],
    *,
    exact: bool,
    fuzzy: bool,
    fuzzy_threshold: int,
) -> list[dict[str, Any]]:
    """Цепочка exact → fuzzy по флагам."""
    out = apply_phase_b_pre_merge_exact(items) if exact else list(items)
    if fuzzy:
        out = apply_phase_b_pre_merge_fuzzy(out, threshold=fuzzy_threshold)
    return out
