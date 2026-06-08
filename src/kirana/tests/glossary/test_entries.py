"""Маппинг в строки для GlossaryRepository."""

from __future__ import annotations

from kirana.glossary.entries import glossary_entries_payload


def test_glossary_entries_cold_only_unclassified() -> None:
    raw = [
        {
            "norm": "жирх",
            "examples": ["…жирх…"],
            "surface_forms": [{"form": "жирх", "count": 3}],
            "reasons": ["oov"],
        },
    ]
    rows = glossary_entries_payload(raw, None)
    assert len(rows) == 1
    assert rows[0]["norm_key"] == "жирх"
    assert rows[0]["classification"] == "unclassified"
    assert rows[0]["definition"] == ""


def test_glossary_entries_with_llm() -> None:
    raw = [
        {
            "norm": "жирх",
            "examples": ["e1"],
            "surface_forms": [],
            "reasons": ["oov"],
        },
    ]
    classified = [
        {
            "norm": "жирх",
            "classification": "author_lexicon",
            "meaning_notes": "зверь",
            "nominative_singular": "жирх",
            "morphology_guess": {"gender": "м.р.", "declension_or_pattern": "", "plural_notes": ""},
        },
    ]
    rows = glossary_entries_payload(raw, classified)
    assert rows[0]["classification"] == "author_lexicon"
    assert rows[0]["definition"] == "зверь"
    assert rows[0]["morphology"] is not None


def test_common_russian_drops_morphology() -> None:
    raw = [{"norm": "x", "examples": [], "reasons": ["oov"]}]
    classified = [
        {
            "norm": "x",
            "classification": "common_russian",
            "meaning_notes": "n",
            "nominative_singular": "x",
            "morphology_guess": {"gender": "м.р.", "declension_or_pattern": "1", "plural_notes": ""},
        },
    ]
    rows = glossary_entries_payload(raw, classified)
    assert rows[0]["morphology"] is None
