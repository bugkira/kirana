# src/kirana/tests/fandom_wiki/test_citation_markers.py

from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.citation_markers import (
    CITE_MARKER_RE,
    expand_cite_markers_in_draft,
    expand_cite_markers_in_text,
)
from kirana.fandom_wiki.schemas import ArticleSectionNode, FandomCharacterArticleDraft, SourcedClaim


def test_cite_marker_regex() -> None:
    m = CITE_MARKER_RE.search("x <!--CITE:1, 2,3--> y")
    assert m is not None
    assert m.group(1).replace(" ", "") == "1,2,3"


def test_expand_cite_markers_replaces_and_sources_flag() -> None:
    cid = uuid4()
    claims = [
        SourcedClaim(
            text="a",
            evidence_chunk_ids=[cid],
            evidence_quotes=["hello"],
        ),
        SourcedClaim(
            text="b",
            evidence_chunk_ids=[cid],
            evidence_quotes=["world"],
        ),
    ]
    reading = {cid: 0}
    chunk_txt = {cid: "hello world"}
    first: set[int] = set()
    out = expand_cite_markers_in_text(
        "Параграф.<!--CITE:0,1-->",
        claims,
        reading_index_by_chunk=reading,
        chunk_text_by_id=chunk_txt,
        first_seen=first,
    )
    assert "<!--CITE:" not in out
    assert 'name="kirana-c0"' in out
    assert 'name="kirana-c1"' in out
    assert len(first) == 2


def test_expand_draft_appends_sources_detection() -> None:
    cid = uuid4()
    claims = [
        SourcedClaim(
            text="t",
            evidence_chunk_ids=[cid],
            evidence_quotes=["q"],
        ),
    ]
    draft = FandomCharacterArticleDraft(
        character_title="X",
        lead="Ввод <!--CITE:0-->",
        sections=[
            ArticleSectionNode(
                intent="biography",
                body_md="Текст <!--CITE:0-->",
            ),
        ],
    )
    d2, had = expand_cite_markers_in_draft(
        draft,
        claims,
        reading_index_by_chunk={cid: 0},
        chunk_text_by_id={cid: "q"},
    )
    assert had
    assert "<!--CITE:" not in d2.lead
    assert "kirana-c0" in d2.lead


def test_expand_inline_cite_markers_per_sentence() -> None:
    cid = uuid4()
    claims = [
        SourcedClaim(text="a", evidence_chunk_ids=[cid], evidence_quotes=["hello"]),
        SourcedClaim(text="b", evidence_chunk_ids=[cid], evidence_quotes=["world"]),
    ]
    reading = {cid: 0}
    chunk_txt = {cid: "hello world"}
    first: set[int] = set()
    out = expand_cite_markers_in_text(
        "Первое предложение.<!--CITE:0--> Второе предложение.<!--CITE:1-->",
        claims,
        reading_index_by_chunk=reading,
        chunk_text_by_id=chunk_txt,
        first_seen=first,
    )
    assert "<!--CITE:" not in out
    assert out.index('name="kirana-c0"') < out.index('name="kirana-c1"')
    assert len(first) == 2


    claims = [
        SourcedClaim(text="a", evidence_chunk_ids=[], evidence_quotes=[]),
    ]
    first: set[int] = set()
    out = expand_cite_markers_in_text(
        "x<!--CITE:9-->",
        claims,
        reading_index_by_chunk={},
        chunk_text_by_id=None,
        first_seen=first,
    )
    assert out == "x"
    assert not first
