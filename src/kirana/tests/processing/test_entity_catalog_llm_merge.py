# src/kirana/tests/processing/test_entity_catalog_llm_merge.py

from __future__ import annotations

from uuid import uuid4

from kirana.processing.entity_catalog_llm_merge import (
    EntityCatalogMergeGroup,
    EntityCatalogMergeLLMResponse,
    _format_catalog_block,
    apply_llm_merge_groups_to_registry,
    merge_entity_group_into_registry,
    remap_fragment_canonical_names,
)
from kirana.processing.common.models import TextFragment
from kirana.processing.steps.coreference_step import DocumentEntityRegistry


def test_format_catalog_block_all_includes_every_person() -> None:
    reg = DocumentEntityRegistry()
    reg.register_entity("A", "PERSON", "a", [])
    reg.register_entity("B", "PERSON", "b", [])
    reg.register_entity("Замок", "LOC", "замок", [])
    block, included = _format_catalog_block(
        reg,
        {"A": 1, "B": 0},
        top_n=1,
        entity_types={"PERSON"},
        scope="all",
    )
    assert set(included) == {"A", "B"}
    assert "Замок" not in block


def test_merge_entity_group_combines_aliases() -> None:
    reg = DocumentEntityRegistry()
    reg.register_entity(
        canonical_name="Дрейк_1",
        entity_type="персонаж",
        first_mention_text="граф",
        aliases=["василиск"],
    )
    reg.register_entity(
        canonical_name="Василиск_1",
        entity_type="персонаж",
        first_mention_text="василиск",
        aliases=["граф Дрейк"],
    )
    merged, survivor = merge_entity_group_into_registry(
        reg,
        member_canonical_names=["Дрейк_1", "Василиск_1"],
        survivor_canonical_name="Дрейк_1",
    )
    assert len(merged.list_all_canonical_names()) == 1
    meta = merged.get_entity_metadata(survivor)
    assert meta is not None
    assert "Василиск_1" in meta.aliases or "василиск" in [a.casefold() for a in meta.aliases]


def test_apply_llm_groups_and_remap_fragments() -> None:
    reg = DocumentEntityRegistry()
    reg.register_entity("Пых", "персонаж", "мышь", ["Пыхторий"])
    reg.register_entity("Pykh", "персонаж", "Пых", [])
    frag = TextFragment(
        parent_unit_db_id=None,
        processed_doc_id=uuid4(),
        text="x",
        sequence_order_in_unit=0,
        entities=[{"entity_text": "мышь", "entity_type": "PERSON", "canonical_name": "Pykh"}],
    )
    resp = EntityCatalogMergeLLMResponse(
        merge_groups=[
            EntityCatalogMergeGroup(
                survivor_canonical_name="Пых",
                member_canonical_names=["Пых", "Pykh"],
                rationale="один спутник",
            ),
        ],
    )
    merged, remap = apply_llm_merge_groups_to_registry(reg, resp.merge_groups)
    assert remap.get("Pykh") == "Пых"
    n = remap_fragment_canonical_names([frag], remap)
    assert n == 1
    assert frag.entities[0]["canonical_name"] == "Пых"
