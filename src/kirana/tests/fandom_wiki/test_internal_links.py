# src/kirana/tests/fandom_wiki/test_internal_links.py
from __future__ import annotations

from kirana.fandom_wiki.internal_links import (
    _apply_link_spans_one,
    _norm_wiki_title_for_compare,
    _wikilink_depth_at,
)
from kirana.fandom_wiki.llm_schemas import WikiInternalLinkSpan


def test_wikilink_depth_outside() -> None:
    t = "Ваня пришёл. [[Друг]] тоже."
    assert _wikilink_depth_at(t, 0) == 0
    assert _wikilink_depth_at(t, t.find("Друг")) > 0


def test_apply_link_spans_piped() -> None:
    text = "Встреча с Ваней в саду."
    spans = [
        WikiInternalLinkSpan(
            segment_id="lead",
            target_wiki_title="Иван_Петров",
            surface="Ваней",
            confidence=1.0,
        ),
    ]
    out = _apply_link_spans_one(text, spans, min_confidence=0.5)
    assert "[[Иван_Петров|Ваней]]" in out


def test_apply_link_spans_by_surface_first_occurrence_order() -> None:
    text = "Ваня и снова Ваня."
    spans = [
        WikiInternalLinkSpan(
            segment_id="lead",
            target_wiki_title="Иван",
            surface="Ваня",
            confidence=1.0,
        ),
        WikiInternalLinkSpan(
            segment_id="lead",
            target_wiki_title="Иван",
            surface="Ваня",
            confidence=1.0,
        ),
    ]
    out = _apply_link_spans_one(text, spans, min_confidence=0.5)
    assert out.count("[[Иван|Ваня]]") == 2


def test_norm_wiki_title_for_compare() -> None:
    assert _norm_wiki_title_for_compare("Иван_Петров") == _norm_wiki_title_for_compare("Иван Петров")


def test_apply_link_spans_skips_self_target() -> None:
    text = "Германн — студент."
    spans = [
        WikiInternalLinkSpan(
            segment_id="sec_1",
            target_wiki_title="Германн",
            surface="Германн",
            confidence=1.0,
        ),
    ]
    out = _apply_link_spans_one(
        text,
        spans,
        min_confidence=0.5,
        skip_target_norm=_norm_wiki_title_for_compare("Германн"),
    )
    assert "[[" not in out
    assert out == text
