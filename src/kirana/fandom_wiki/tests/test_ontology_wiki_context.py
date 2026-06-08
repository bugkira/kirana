# src/kirana/fandom_wiki/tests/test_ontology_wiki_context.py
"""Тесты подмешивания wiki merged в O0."""

from kirana.fandom_wiki.ontology_wiki_context import format_wiki_claims_for_o0
from kirana.fandom_wiki.schemas import SourcedClaim


def test_format_wiki_claims_includes_text_and_slot_hint() -> None:
    claims = [
        SourcedClaim(text="Инженер морской артиллерии", infobox_slot_id="profession"),
        SourcedClaim(text="Одержим тройкой", section_intent="personality"),
    ]
    block = format_wiki_claims_for_o0(claims, max_claims=10, max_chars=5000)
    assert "Phase B" in block
    assert "Инженер морской артиллерии" in block
    assert "slot_hint=profession" in block
