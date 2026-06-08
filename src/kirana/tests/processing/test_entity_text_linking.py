# src/kirana/tests/processing/test_entity_text_linking.py
from __future__ import annotations

from uuid import UUID

from kirana.processing.entity_text_linking import (
    normalized_levenshtein_distance,
    resolve_entity_id_for_ner_mention,
    surface_matches_canonical,
)
from kirana.processing.steps.coreference_step import DocumentEntityRegistry


def test_resolve_by_exact_canonical() -> None:
    eid = UUID("00000000-0000-4000-8000-000000000001")
    reg = DocumentEntityRegistry()
    reg.register_entity("Германн", "PERSON", "Германн", [])
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="x",
            entity_type="персонаж",
            canonical_from_coref="Германн",
            canonical_to_entity_id={"Германн": eid},
            entity_registry=reg,
        )
        == eid
    )


def test_resolve_by_surface_when_coref_canonical_missing() -> None:
    eid = UUID("00000000-0000-4000-8000-000000000002")
    reg = DocumentEntityRegistry()
    reg.register_entity("Германн", "PERSON", "Германн", ["Германна"])
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="Германна",
            entity_type="персонаж",
            canonical_from_coref=None,
            canonical_to_entity_id={"Германн": eid},
            entity_registry=reg,
        )
        == eid
    )


def test_strict_mode_disables_surface_matching() -> None:
    eid = UUID("00000000-0000-4000-8000-000000000004")
    reg = DocumentEntityRegistry()
    reg.register_entity("Германн", "PERSON", "Германн", ["Германна"])
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="Германна",
            entity_type="персонаж",
            canonical_from_coref=None,
            canonical_to_entity_id={"Германн": eid},
            entity_registry=reg,
            strict_canonical_only=True,
        )
        is None
    )


def test_no_cross_link_wrong_ner_type() -> None:
    eid = UUID("00000000-0000-4000-8000-000000000003")
    reg = DocumentEntityRegistry()
    reg.register_entity("Петербург", "LOC", "Петербург", [])
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="Петербург",
            entity_type="персонаж",
            canonical_from_coref=None,
            canonical_to_entity_id={"Петербург": eid},
            entity_registry=reg,
        )
        is None
    )


def test_levenshtein_thresholds() -> None:
    assert surface_matches_canonical("Германна", "Германн")
    assert not surface_matches_canonical("Владислава", "Владимир")
    assert surface_matches_canonical("Владислава", "Владислав")
    assert normalized_levenshtein_distance("Владимир", "Владислав") > 0.15


def test_levenshtein_rejects_similar_different_names() -> None:
    eid_v = UUID("00000000-0000-4000-8000-000000000006")
    eid_s = UUID("00000000-0000-4000-8000-000000000007")
    reg = DocumentEntityRegistry()
    reg.register_entity("Владимир", "PERSON", "Владимир", [])
    reg.register_entity("Владислав", "PERSON", "Владислав", [])
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="Владислава",
            entity_type="персонаж",
            canonical_from_coref=None,
            canonical_to_entity_id={"Владимир": eid_v, "Владислав": eid_s},
            entity_registry=reg,
        )
        == eid_s
    )
    assert (
        resolve_entity_id_for_ner_mention(
            entity_text="Владимира",
            entity_type="персонаж",
            canonical_from_coref=None,
            canonical_to_entity_id={"Владимир": eid_v, "Владислав": eid_s},
            entity_registry=reg,
        )
        == eid_v
    )
