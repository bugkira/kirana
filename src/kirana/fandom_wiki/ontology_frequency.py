# src/kirana/fandom_wiki/ontology_frequency.py
"""Детерминированное слияние Schema_e -> черновик O_d (без LLM)."""

from __future__ import annotations

from collections import Counter, defaultdict
from uuid import UUID

from kirana.fandom_wiki.ontology_schemas import (
    EntityOntologySchema,
    OntologyPredicateDefinition,
    OntologySlotDefinition,
    SlotGroup,
)


def _pick_label(
    proposals: list[tuple[str, str, SlotGroup]],
) -> tuple[str, SlotGroup]:
    """label_ru и group по наиболее частой паре."""
    label_counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    for _sid, label, grp in proposals:
        label_counts[label] += 1
        group_counts[grp] += 1
    label = label_counts.most_common(1)[0][0]
    group = group_counts.most_common(1)[0][0]  # type: ignore[assignment]
    return label, group  # type: ignore[return-value]


def frequency_merge_schemas(
    schemas: list[EntityOntologySchema],
    *,
    core_min_entities: int,
    core_fraction: float,
    n_entities: int,
) -> tuple[
    list[str],
    list[str],
    dict[str, list[str]],
    list[str],
    list[str],
    list[OntologySlotDefinition],
    list[OntologyPredicateDefinition],
]:
    """Возвращает s_core, s_book, s_spec, p_core, p_book, slot_catalog, predicate_catalog."""
    if not schemas:
        return [], [], {}, [], [], [], []

    n = max(1, n_entities)
    core_cut = max(core_min_entities, int(core_fraction * n + 0.999))

    slot_entity_ids: dict[str, set[UUID]] = defaultdict(set)
    slot_proposals: dict[str, list[tuple[str, str, SlotGroup]]] = defaultdict(list)
    pred_entity_ids: dict[str, set[UUID]] = defaultdict(set)
    pred_labels: dict[str, list[str]] = defaultdict(list)
    per_entity_slots: dict[str, list[str]] = {}

    for sch in schemas:
        eid = sch.entity_id
        ekey = str(eid)
        slots_for_entity: list[str] = []
        for slot in sch.attribute_slots:
            sid = slot.slot_id.strip().lower()
            if not sid:
                continue
            slots_for_entity.append(sid)
            slot_entity_ids[sid].add(eid)
            slot_proposals[sid].append((sid, slot.label_ru, slot.group))
        per_entity_slots[ekey] = list(dict.fromkeys(slots_for_entity))
        for rel in sch.relation_kinds:
            pid = rel.pred_id.strip().lower()
            if not pid:
                continue
            pred_entity_ids[pid].add(eid)
            pred_labels[pid].append(rel.label_ru)

    slot_counts = {sid: len(eids) for sid, eids in slot_entity_ids.items()}
    pred_counts = {pid: len(eids) for pid, eids in pred_entity_ids.items()}

    s_core: list[str] = []
    s_book: list[str] = []
    s_spec: dict[str, list[str]] = {}

    for sid, cnt in sorted(slot_counts.items(), key=lambda x: (-x[1], x[0])):
        if cnt >= core_cut:
            s_core.append(sid)
        elif cnt >= 2:
            s_book.append(sid)
        else:
            for ekey, slots in per_entity_slots.items():
                if sid in slots:
                    s_spec.setdefault(ekey, []).append(sid)

    p_core = [pid for pid, cnt in pred_counts.items() if cnt >= core_cut]
    p_book = [pid for pid, cnt in pred_counts.items() if 2 <= cnt < core_cut]

    slot_catalog: list[OntologySlotDefinition] = []
    for sid in sorted(slot_counts.keys()):
        label, group = _pick_label(slot_proposals[sid])
        if sid in s_core:
            tier = "core"
        elif sid in s_book:
            tier = "book"
        else:
            tier = "spec"
        slot_catalog.append(
            OntologySlotDefinition(
                slot_id=sid,
                label_ru=label,
                group=group,
                tier=tier,  # type: ignore[arg-type]
                entity_count=slot_counts[sid],
            ),
        )

    predicate_catalog: list[OntologyPredicateDefinition] = []
    for pid in sorted(pred_counts.keys()):
        labels = pred_labels[pid]
        label = Counter(labels).most_common(1)[0][0] if labels else pid
        tier = "core" if pid in p_core else "book"
        predicate_catalog.append(
            OntologyPredicateDefinition(
                pred_id=pid,
                label_ru=label,
                tier=tier,  # type: ignore[arg-type]
                entity_count=pred_counts[pid],
            ),
        )

    return s_core, s_book, s_spec, p_core, p_book, slot_catalog, predicate_catalog
