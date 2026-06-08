# src/kirana/tests/mediawiki/test_wikitext.py
"""Тесты рендера черновика → wikitext (без HTTP)."""

from uuid import uuid4

from kirana.fandom_wiki.schemas import (
    ArticleSectionNode,
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    InfoboxGroup,
    InfoboxRow,
    SourcedClaim,
)
from kirana.mediawiki.wikitext import (
    draft_infobox_to_template_invocation,
    draft_to_wikitext,
    sanitize_mediawiki_title,
)


def test_sanitize_mediawiki_title_strips_forbidden() -> None:
    assert sanitize_mediawiki_title("  Алиса#x  ") == "Алисаx"
    assert sanitize_mediawiki_title("[[link]]") == "link"
    assert sanitize_mediawiki_title("") == "Untitled"


def test_draft_to_wikitext_lead_and_section_dictionary_heading() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Герой",
        locale="ru",
        lead="Вводный **абзац**.",
        sections=[
            ArticleSectionNode(
                intent="biography",
                heading_display="Неправильный заголовок",
                body_md="Строка один.\n\nСтрока два.",
                children=[],
            ),
        ],
    )
    out = draft_to_wikitext(draft, infobox_format="embedded")
    assert "Вводный" in out
    assert "== Биография ==" in out
    assert "Неправильный" not in out
    assert "Строка один." in out


def test_draft_root_section_order_biography_before_appearance() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="X",
        locale="ru",
        lead="Лид.",
        sections=[
            ArticleSectionNode(intent="appearance", body_md="Глаза.", children=[]),
            ArticleSectionNode(intent="biography", body_md="Жил.", children=[]),
        ],
    )
    out = draft_to_wikitext(draft, infobox_format="embedded")
    assert out.index("== Биография ==") < out.index("== Внешность ==")


def test_draft_to_wikitext_preserves_wikilink_syntax_in_body() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="X",
        lead="См. [[другое|текст]] в лиде.",
        sections=[],
    )
    out = draft_to_wikitext(draft, infobox_format="embedded")
    assert "[[другое|текст]]" in out


def test_draft_to_wikitext_infobox_embedded_no_float_skips_float_right() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Y",
        locale="ru",
        lead="Текст лида.",
        infobox=CharacterInfoboxDraft(
            title="Карточка",
            groups=[
                InfoboxGroup(
                    kind="identity_bio",
                    rows=[InfoboxRow(slot_id="role", value_text="Страж")],
                ),
            ],
        ),
    )
    out = draft_to_wikitext(draft, infobox_format="embedded", infobox_float_right=False)
    assert "float:right" not in out
    assert "float:none" in out
    assert "clear:none" in out


def test_draft_to_wikitext_infobox_embedded_float_table_no_toc_heading() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Y",
        locale="ru",
        lead="Текст лида.",
        infobox=CharacterInfoboxDraft(
            title="Карточка",
            groups=[
                InfoboxGroup(
                    kind="identity_bio",
                    header_display="Личность",
                    rows=[InfoboxRow(slot_id="role", value_text="Страж")],
                ),
            ],
        ),
    )
    out = draft_to_wikitext(draft, infobox_format="embedded")
    assert "== Инфобокс ==" not in out
    assert "float:right" in out
    assert "clear:right" in out
    assert "<caption><b>" in out
    assert "Личные данные" in out
    assert 'class="kirana-infobox-wrap"' in out
    assert out.startswith("<div")
    assert "<table" in out
    assert "Текст лида." in out
    assert out.index("kirana-infobox-wrap") < out.index("Текст лида.")


def test_draft_to_wikitext_infobox_template_invocation() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Z",
        locale="ru",
        lead="Лид.",
        infobox=CharacterInfoboxDraft(
            title="Имя",
            groups=[
                InfoboxGroup(
                    kind="identity_bio",
                    rows=[InfoboxRow(slot_id="gender", value_text="женский")],
                ),
            ],
        ),
    )
    out = draft_to_wikitext(draft, infobox_format="template")
    assert 'class="kirana-infobox-wrap"' in out
    assert "{{Kirana character infobox" in out
    assert "|gender=женский" in out.replace(" ", "")
    assert out.index("{{") < out.index("Лид.")
    # Нет wikitext-переводов строк внутри обёртки (иначе MW → пустые <p><br />).
    assert 'kirana-infobox-wrap">{{' in out.replace(" ", "")


def test_draft_infobox_to_template_invocation_standalone() -> None:
    ib = CharacterInfoboxDraft(
        title="T",
        groups=[InfoboxGroup(kind="special", rows=[InfoboxRow(slot_id="age", value_text="30")])],
    )
    s = draft_infobox_to_template_invocation(ib)
    assert s.startswith("{{Kirana character infobox")
    assert "\n" not in s
    assert "|age=30" in s
    assert s.endswith("}}")
    s_no_float = draft_infobox_to_template_invocation(ib, float_right=False)
    assert "|float=no" in s_no_float


def test_draft_nested_sections_custom_child_heading_kept() -> None:
    draft = FandomCharacterArticleDraft(
        character_title="Z",
        locale="ru",
        lead="",
        sections=[
            ArticleSectionNode(
                intent="biography",
                heading_display="Игнор корня",
                body_md="",
                children=[
                    ArticleSectionNode(
                        intent="custom",
                        heading_display="Б",
                        body_md="Текст",
                        children=[],
                    ),
                ],
            ),
        ],
    )
    out = draft_to_wikitext(draft, infobox_format="embedded")
    assert "== Биография ==" in out
    assert "== Б ==" in out
    assert "Текст" in out


def test_draft_entity_ids_optional() -> None:
    eid = uuid4()
    pid = uuid4()
    draft = FandomCharacterArticleDraft(
        character_title="E",
        lead="L",
        entity_id=eid,
        processed_doc_id=pid,
    )
    assert "L" in draft_to_wikitext(draft, infobox_format="embedded")


def test_draft_to_wikitext_citation_markers_and_sources_section() -> None:
    cid = uuid4()
    claims = [
        SourcedClaim(
            text="fact",
            evidence_chunk_ids=[cid],
            evidence_quotes=["цитата"],
        ),
    ]
    draft = FandomCharacterArticleDraft(
        character_title="Герой",
        locale="ru",
        lead="Абзац.<!--CITE:0-->",
        sections=[],
    )
    out = draft_to_wikitext(
        draft,
        infobox_format="embedded",
        citation_claims=claims,
        chunk_reading_index={cid: 0},
        chunk_text_by_id={cid: "цитата"},
    )
    assert "<!--CITE:" not in out
    assert "kirana-c0" in out
    assert "== Источники ==" in out
    assert "<references />" in out
