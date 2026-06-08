from __future__ import annotations

from uuid import uuid4

from kirana.processing.common.models import TextFragment
from kirana.processing.steps.character_extraction_v2.matcher import match_dictionary_to_fragments
from kirana.processing.steps.coreference_step import DocumentEntityRegistry


def test_dictionary_matcher_offsets_and_morphology() -> None:
    reg = DocumentEntityRegistry()
    reg.register_entity(
        canonical_name="Боря",
        entity_type="PERSON",
        first_mention_text="Боря",
        aliases=["Боря"],
        titles=[],
        first_mention_chunk_idx=0,
    )

    text = "— Чего тебе? — Боре пришлось отозваться."
    start = text.index("Боре")
    end = start + len("Боре")

    frag = TextFragment(
        parent_unit_db_id=None,
        processed_doc_id=uuid4(),
        text=text,
        sequence_order_in_unit=0,
        chunk_db_id=uuid4(),
    )

    mentions = match_dictionary_to_fragments(
        fragments=[frag],
        entity_registry=reg,
        canonical_to_entity_id={"Боря": uuid4()},
        morph_forms_cap=50,
    )
    assert any(
        m.entity_text == "Боре"
        and m.start_offset_in_chunk == start
        and m.end_offset_in_chunk == end
        and m.entity_id is not None
    for m in mentions)


def test_dictionary_matcher_maximum_munch() -> None:
    reg = DocumentEntityRegistry()
    reg.register_entity(
        canonical_name="Иван Петров",
        entity_type="PERSON",
        first_mention_text="Иван Петров",
        aliases=["Иван"],
        titles=[],
        first_mention_chunk_idx=0,
    )

    text = "Иван Петров пришёл."
    frag = TextFragment(
        parent_unit_db_id=None,
        processed_doc_id=uuid4(),
        text=text,
        sequence_order_in_unit=0,
        chunk_db_id=uuid4(),
    )

    mentions = match_dictionary_to_fragments(
        fragments=[frag],
        entity_registry=reg,
        canonical_to_entity_id={"Иван Петров": uuid4()},
        morph_forms_cap=0,
    )

    # Должен остаться только самый длинный матч, а не вложенный "Иван".
    assert [m.entity_text for m in mentions] == ["Иван Петров"]

