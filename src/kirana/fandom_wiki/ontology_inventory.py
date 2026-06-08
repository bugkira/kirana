# src/kirana/fandom_wiki/ontology_inventory.py
"""Инвентарь O0 для семантического слияния O1."""

from __future__ import annotations

from collections import Counter

from kirana.fandom_wiki.ontology_schemas import EntityOntologySchema


def format_o0_inventory_for_semantic_merge(
    schemas: list[EntityOntologySchema],
) -> str:
    """Текстовый инвентарь «персонаж → слоты / предикаты» (как вход простого аудита)."""
    lines: list[str] = ["Инвентарь O0 по персонажам:", ""]
    all_slots: Counter[str] = Counter()
    for sch in schemas:
        slots = [s.slot_id.strip().lower() for s in sch.attribute_slots if s.slot_id.strip()]
        preds = [p.pred_id.strip().lower() for p in sch.relation_kinds if p.pred_id.strip()]
        for sid in slots:
            all_slots[sid] += 1
        slot_part = ", ".join(slots) if slots else "(нет)"
        pred_part = ", ".join(preds) if preds else "(нет)"
        lines.append(f"• {sch.canonical_name}")
        lines.append(f"  attribute_slots: {slot_part}")
        lines.append(f"  relation_kinds: {pred_part}")
        lines.append("")
    lines.append("Сводка частот slot_id (сколько персонажей O0 предложили слот):")
    for sid, cnt in all_slots.most_common():
        lines.append(f"  {sid}: {cnt}/{len(schemas)}")
    return "\n".join(lines)
