# src/kirana/fandom_wiki/ontology_o1_build.py
"""Сборка DocumentOntology из ответа O1."""

from __future__ import annotations

from collections import Counter
from uuid import UUID

from kirana.fandom_wiki.ontology_llm_schemas import DocumentOntologyMergeLLMResponse
from kirana.fandom_wiki.ontology_schemas import (
    ONTOLOGY_SCHEMA_VERSION,
    DocumentOntology,
    EntityOntologySchema,
    OntologyPredicateDefinition,
    OntologySlotDefinition,
)


def _slot_entity_counts(schemas: list[EntityOntologySchema]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sch in schemas:
        seen: set[str] = set()
        for slot in sch.attribute_slots:
            sid = slot.slot_id.strip().lower()
            if sid and sid not in seen:
                seen.add(sid)
                counts[sid] += 1
    return counts


def _pred_entity_counts(schemas: list[EntityOntologySchema]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sch in schemas:
        seen: set[str] = set()
        for pred in sch.relation_kinds:
            pid = pred.pred_id.strip().lower()
            if pid and pid not in seen:
                seen.add(pid)
                counts[pid] += 1
    return counts


def build_document_from_o1_merge(
    *,
    processed_doc_id: UUID,
    o1: DocumentOntologyMergeLLMResponse,
    entity_schemas: list[EntityOntologySchema],
    entities_in_o0: int,
    merge_notes_prefix: list[str],
) -> DocumentOntology:
    """Собирает O_d из ответа LLM O1 (семантическое или гибридное слияние)."""
    slot_counts = _slot_entity_counts(entity_schemas)
    pred_counts = _pred_entity_counts(entity_schemas)
    name_to_id = {sch.canonical_name.strip().lower(): sch.entity_id for sch in entity_schemas}

    s_core: list[str] = []
    s_book: list[str] = []
    slot_catalog: list[OntologySlotDefinition] = []
    for slot in o1.slots:
        sid = slot.slot_id.strip().lower()
        if not sid:
            continue
        tier = (slot.tier or "book").strip().lower()
        if tier == "core":
            s_core.append(sid)
        elif tier == "book":
            s_book.append(sid)
        slot_catalog.append(
            OntologySlotDefinition(
                slot_id=sid,
                label_ru=slot.label_ru,
                group=slot.group,
                tier="core" if tier == "core" else ("spec" if tier == "spec" else "book"),  # type: ignore[arg-type]
                entity_count=slot_counts.get(sid, 0),
            ),
        )

    s_spec: dict[str, list[str]] = {}
    for item in o1.entity_spec:
        eid = name_to_id.get(item.entity_name.strip().lower())
        if eid is None:
            continue
        ids = [x.strip().lower() for x in item.spec_slot_ids if x.strip()]
        if ids:
            s_spec[str(eid)] = list(dict.fromkeys(ids))

    p_core: list[str] = []
    p_book: list[str] = []
    pred_catalog: list[OntologyPredicateDefinition] = []
    for pred in o1.predicates:
        pid = pred.pred_id.strip().lower()
        if not pid:
            continue
        tier = (pred.tier or "book").strip().lower()
        if tier == "core":
            p_core.append(pid)
        else:
            p_book.append(pid)
        pred_catalog.append(
            OntologyPredicateDefinition(
                pred_id=pid,
                label_ru=pred.label_ru,
                tier="core" if tier == "core" else "book",  # type: ignore[arg-type]
                entity_count=pred_counts.get(pid, 0),
            ),
        )

    notes = [*merge_notes_prefix, *o1.merge_notes]
    if o1.semantic_groups:
        notes.append(
            f"semantic_groups: {len(o1.semantic_groups)} кластеров",
        )

    return DocumentOntology(
        schema_version=ONTOLOGY_SCHEMA_VERSION,
        processed_doc_id=processed_doc_id,
        s_core=s_core,
        s_book=s_book,
        s_spec=s_spec,
        p_core=p_core,
        p_book=p_book,
        slot_catalog=slot_catalog,
        predicate_catalog=pred_catalog,
        slot_aliases=dict(o1.slot_aliases),
        entities_in_o0=entities_in_o0,
        merge_notes=notes,
    )
