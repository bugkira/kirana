# src/kirana/tests/fandom_wiki/test_draft_normalize_validation.py
from uuid import uuid4

from kirana.fandom_wiki.draft_normalize import (
    ensure_non_empty_lead,
    normalize_fandom_character_draft,
)
from kirana.fandom_wiki.draft_validation import validate_draft_warnings
from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    InfoboxGroup,
    InfoboxRow,
    SourcedClaim,
)


def test_normalize_merges_lead_section_and_sorts_roots() -> None:
    d = FandomCharacterArticleDraft(
        character_title="A",
        lead="Из поля.",
        sections=[
            ArticleSectionNode(intent="appearance", body_md="Глаза", children=[]),
            ArticleSectionNode(
                intent="lead",
                body_md="Из секции.",
                children=[],
            ),
            ArticleSectionNode(intent="biography", body_md="Жил", children=[]),
        ],
    )
    n = normalize_fandom_character_draft(d)
    assert "Из поля." in n.lead and "Из секции." in n.lead
    assert [s.intent for s in n.sections] == ["biography", "appearance"]


def test_ensure_non_empty_lead_from_claim() -> None:
    d = FandomCharacterArticleDraft(character_title="Герой", lead="", sections=[])
    claims = [
        SourcedClaim(text="Страж у ворот.", evidence_chunk_ids=[]),
    ]
    out, note = ensure_non_empty_lead(d, canonical_name="Герой", claims=claims)
    assert out.lead.strip()
    assert "Страж" in out.lead
    assert note is not None


def test_ensure_non_empty_lead_fallback_no_claims() -> None:
    d = FandomCharacterArticleDraft(character_title="X", lead="", sections=[])
    out, note = ensure_non_empty_lead(d, canonical_name="X", claims=[])
    assert "X" in out.lead
    assert "Kirana" in out.lead or "карточка" in out.lead.lower()
    assert note is not None


def test_validate_warns_empty_lead() -> None:
    d = FandomCharacterArticleDraft(character_title="B", lead="", sections=[])
    w = validate_draft_warnings(d, [])
    assert any("lead" in x.lower() for x in w)


def test_validate_warns_orphan_infobox_row() -> None:
    cid = uuid4()
    d = FandomCharacterArticleDraft(
        character_title="C",
        lead="Про героя.",
        sections=[],
        infobox=CharacterInfoboxDraft(
            title="C",
            groups=[
                InfoboxGroup(
                    kind="identity_bio",
                    rows=[InfoboxRow(slot_id="age", value_text="99 лет ниоткуда")],
                ),
            ],
        ),
    )
    claims = [
        SourcedClaim(
            text="Герой молод.",
            evidence_chunk_ids=[cid],
            infobox_slot_id="gender",
        ),
    ]
    w = validate_draft_warnings(d, claims)
    assert any("Инфобокс" in x for x in w)
