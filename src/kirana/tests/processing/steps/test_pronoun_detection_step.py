# tests/processing/steps/test_pronoun_detection_step.py

from uuid import uuid4

import pytest

from kirana.processing.common.models import TextFragment
from kirana.processing.steps.pronoun_detection_step import (
    PRONOUN_DETECTOR_MODEL,
    detect_pronouns,
)


@pytest.fixture()
def make_fragment():
    """Factory для фрагментов с заданным текстом и entities."""
    doc_id = uuid4()
    unit_id = uuid4()

    def _make(text: str, entities: list | None = None, seq: int = 0) -> TextFragment:
        return TextFragment(
            parent_unit_db_id=unit_id,
            processed_doc_id=doc_id,
            text=text,
            sequence_order_in_unit=seq,
            entities=list(entities) if entities else [],
        )

    return _make


class TestDetectPronouns:
    def test_finds_third_person_pronouns(self, make_fragment):
        frag = make_fragment("Он встретил Марию. Она улыбнулась ему.")
        added = detect_pronouns([frag])

        pronoun_texts = {e["entity_text"] for e in frag.entities}
        assert "Он" in pronoun_texts
        assert "Она" in pronoun_texts
        assert "ему" in pronoun_texts
        assert added == 3

    def test_all_entities_have_required_fields(self, make_fragment):
        frag = make_fragment("Она ушла.")
        detect_pronouns([frag])

        assert len(frag.entities) == 1
        ent = frag.entities[0]
        assert ent["entity_text"] == "Она"
        assert ent["entity_type"] == "PERSON"
        assert ent["start_offset_in_chunk"] == 0
        assert ent["end_offset_in_chunk"] == 3
        assert ent["ner_model_used"] == PRONOUN_DETECTOR_MODEL
        assert ent["confidence_score"] == 1.0

    def test_no_first_or_second_person_pronouns(self, make_fragment):
        frag = make_fragment("Я пошёл, а ты остался. Мы ушли. Вы пришли.")
        added = detect_pronouns([frag])
        assert added == 0
        assert len(frag.entities) == 0

    def test_deduplication_with_existing_ner(self, make_fragment):
        existing = [
            {
                "entity_text": "Он",
                "entity_type": "PERSON",
                "start_offset_in_chunk": 0,
                "end_offset_in_chunk": 2,
                "confidence_score": 0.85,
                "ner_model_used": "gliner",
            },
        ]
        frag = make_fragment("Он встретил её.", entities=existing)
        added = detect_pronouns([frag])

        assert added == 1
        assert len(frag.entities) == 2
        assert frag.entities[0]["ner_model_used"] == "gliner"
        pronoun_ents = [e for e in frag.entities if e["ner_model_used"] == PRONOUN_DETECTOR_MODEL]
        assert len(pronoun_ents) == 1
        assert pronoun_ents[0]["entity_text"] == "её"

    def test_empty_text(self, make_fragment):
        frag = make_fragment("")
        added = detect_pronouns([frag])
        assert added == 0

    def test_empty_fragments_list(self):
        added = detect_pronouns([])
        assert added == 0

    def test_multiple_fragments(self, make_fragment):
        frags = [
            make_fragment("Он пришёл.", seq=0),
            make_fragment("Она ушла.", seq=1),
            make_fragment("Текст без местоимений.", seq=2),
        ]
        added = detect_pronouns(frags)
        assert added == 2

    def test_case_insensitive(self, make_fragment):
        frag = make_fragment("ОН УШЁЛ. ОНА ПРИШЛА.")
        added = detect_pronouns([frag])
        assert added == 2

    def test_various_cases_of_pronouns(self, make_fragment):
        frag = make_fragment("Его не было. К ней пришли. С ними поговорили. О нём забыли.")
        detect_pronouns([frag])
        pronoun_texts = {e["entity_text"].lower() for e in frag.entities}
        assert "его" in pronoun_texts
        assert "ней" in pronoun_texts
        assert "ними" in pronoun_texts
        assert "нём" in pronoun_texts

    def test_text_without_pronouns(self, make_fragment):
        frag = make_fragment("Иван ударил Мишу. Антон засмеялся.")
        added = detect_pronouns([frag])
        assert added == 0

    def test_offsets_are_correct(self, make_fragment):
        text = "Вот он стоит."
        frag = make_fragment(text)
        detect_pronouns([frag])

        assert len(frag.entities) == 1
        ent = frag.entities[0]
        assert text[ent["start_offset_in_chunk"]:ent["end_offset_in_chunk"]] == "он"
