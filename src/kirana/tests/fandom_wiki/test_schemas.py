# src/kirana/tests/fandom_wiki/test_schemas.py

from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    InfoboxGroup,
    InfoboxRow,
    SourcedClaim,
)


def test_fandom_character_article_draft_roundtrip() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Test Hero",
        lead="Кратко о герое.",
        sections=[
            ArticleSectionNode(
                intent="biography",
                heading_display="Биография",
                body_md="Длинный текст.",
                children=[
                    ArticleSectionNode(
                        intent="biography",
                        heading_display="Книга I",
                        body_md="События первой книги.",
                    ),
                ],
            ),
        ],
        infobox=CharacterInfoboxDraft(
            title="Test Hero",
            groups=[
                InfoboxGroup(
                    kind="identity_bio",
                    header_display="Основное",
                    rows=[InfoboxRow(slot_id="gender", value_text="—")],
                ),
            ],
            extra_rows=[InfoboxRow(slot_id="custom_lore", value_text="факт")],
        ),
        entity_id=uuid4(),
        processed_doc_id=uuid4(),
    )
    raw = draft.model_dump_json()
    restored = FandomCharacterArticleDraft.model_validate_json(raw)
    assert restored.character_title == "Test Hero"
    assert len(restored.sections) == 1
    assert restored.sections[0].children[0].heading_display == "Книга I"
    assert restored.infobox is not None
    assert restored.infobox.extra_rows[0].slot_id == "custom_lore"


def test_sourced_claim_roundtrip() -> None:
    cid = uuid4()
    claim = SourcedClaim(
        text="Герой родился в деревне.",
        evidence_chunk_ids=[cid],
        evidence_quotes=["родился в деревне у реки"],
        section_intent="biography",
        infobox_slot_id="born",
        note=None,
    )
    restored = SourcedClaim.model_validate_json(claim.model_dump_json())
    assert restored.text == claim.text
    assert restored.evidence_chunk_ids == [cid]
    assert restored.evidence_quotes == ["родился в деревне у реки"]
    assert restored.section_intent == "biography"
