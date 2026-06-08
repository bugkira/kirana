# src/kirana/fandom_wiki/tests/test_ontology_frequency.py
"""Юнит-тесты частотного слияния без LLM."""

from uuid import uuid4

from kirana.fandom_wiki.ontology_frequency import frequency_merge_schemas
from kirana.fandom_wiki.ontology_schemas import (
    EntityOntologySchema,
    OntologyRelationProposal,
    OntologySlotProposal,
)


def test_frequency_merge_core_and_book() -> None:
    e1, e2, e3 = uuid4(), uuid4(), uuid4()
    schemas = [
        EntityOntologySchema(
            entity_id=e1,
            canonical_name="A",
            attribute_slots=[
                OntologySlotProposal(slot_id="name", label_ru="Имя", group="identity_bio"),
                OntologySlotProposal(slot_id="age", label_ru="Возраст", group="identity_bio"),
            ],
            relation_kinds=[
                OntologyRelationProposal(pred_id="parent_of", label_ru="Родитель"),
            ],
        ),
        EntityOntologySchema(
            entity_id=e2,
            canonical_name="B",
            attribute_slots=[
                OntologySlotProposal(slot_id="name", label_ru="Имя", group="identity_bio"),
                OntologySlotProposal(slot_id="age", label_ru="Возраст", group="identity_bio"),
            ],
        ),
        EntityOntologySchema(
            entity_id=e3,
            canonical_name="C",
            attribute_slots=[
                OntologySlotProposal(slot_id="rare_trait", label_ru="Редкое", group="special"),
            ],
        ),
    ]
    s_core, s_book, s_spec, p_core, p_book, cat, _pred = frequency_merge_schemas(
        schemas,
        core_min_entities=2,
        core_fraction=0.35,
        n_entities=3,
    )
    assert "name" in s_core
    assert "age" in s_core
    assert str(e3) in s_spec or any("rare_trait" in v for v in s_spec.values())
