"""Тесты кластеризации NER-поверхностей по pymorphy3."""

from __future__ import annotations

import pytest
import pymorphy3  # type: ignore[import-untyped]

from kirana.processing.ner_support.morph_entity_cluster import (
    build_clusters_from_ner_gliner_cache,
    clusters_to_jsonable,
    collect_ner_surface_type_counts,
    lemma_cluster_key,
    ner_surface_link_heads,
)


@pytest.fixture()
def pymorph() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


def test_lemma_cluster_key_inflections_same_lemma(pymorph: pymorphy3.MorphAnalyzer) -> None:
    assert lemma_cluster_key("кот", pymorph) == lemma_cluster_key("кота", pymorph)
    assert lemma_cluster_key("кот", pymorph) == "кот"


def test_lemma_cluster_key_multiword(pymorph: pymorphy3.MorphAnalyzer) -> None:
    a = lemma_cluster_key("красный кот", pymorph)
    b = lemma_cluster_key("красного кота", pymorph)
    assert a == b
    assert "кот" in a


def test_build_clusters_merges_case_inflections(pymorph: pymorphy3.MorphAnalyzer) -> None:
    payload = {
        "schema": "ner_gliner_cache_v1",
        "chunks": [
            {
                "entities": [
                    {"entity_text": "кота", "entity_type": "animal"},
                    {"entity_text": "кот", "entity_type": "animal"},
                ],
            },
        ],
    }
    clusters = build_clusters_from_ner_gliner_cache(payload, morph=pymorph)
    animal = [c for c in clusters if c.entity_type == "animal"]
    assert len(animal) == 1
    assert set(animal[0].surfaces) == {"кот", "кота"}


def test_build_clusters_same_surface_different_types(pymorph: pymorphy3.MorphAnalyzer) -> None:
    payload = {
        "schema": "ner_gliner_cache_v1",
        "chunks": [
            {
                "entities": [
                    {"entity_text": "Москва", "entity_type": "LOC"},
                    {"entity_text": "Москва", "entity_type": "ORG"},
                ],
            },
        ],
    }
    clusters = build_clusters_from_ner_gliner_cache(payload, morph=pymorph)
    assert len(clusters) == 2


def test_clusters_to_jsonable_surface_by_entity_type(pymorph: pymorphy3.MorphAnalyzer) -> None:
    payload = {
        "schema": "ner_gliner_cache_v1",
        "processed_doc_id": "uuid-here",
        "chunks": [{"entities": [{"entity_text": "кота", "entity_type": "x"}]}],
    }
    clusters = build_clusters_from_ner_gliner_cache(payload, morph=pymorph)
    doc = clusters_to_jsonable(
        clusters,
        source_processed_doc_id="uuid-here",
        source_schema="ner_gliner_cache_v1",
    )
    assert doc["schema"] == "ner_morph_cluster_v1"
    assert "кота" in doc["surface_by_entity_type"]["x"]
    assert doc["surface_by_entity_type"]["x"]["кота"]["representative_surface"] == "кота"


def test_build_clusters_rejects_wrong_schema() -> None:
    with pytest.raises(ValueError, match="ner_gliner_cache_v1"):
        build_clusters_from_ner_gliner_cache({"schema": "other"})


def test_dalayn_locative_merges_with_nominative(pymorph: pymorphy3.MorphAnalyzer) -> None:
    payload = {
        "schema": "ner_gliner_cache_v1",
        "chunks": [
            {
                "entities": [
                    {"entity_text": "далайна", "entity_type": "локация"},
                    {"entity_text": "далайне", "entity_type": "локация"},
                    {"entity_text": "далайн", "entity_type": "локация"},
                ],
            },
        ],
    }
    clusters = build_clusters_from_ner_gliner_cache(payload, morph=pymorph)
    loc = [c for c in clusters if c.entity_type == "локация"]
    assert len(loc) == 1
    assert set(loc[0].surfaces) == {"далайн", "далайна", "далайне"}


def test_verbal_only_surface_uses_casefold_not_infinitive_lemma(
    pymorph: pymorphy3.MorphAnalyzer,
) -> None:
    """ООВ-«глагол» из NER: не тянуть лемму inf, оставить поверхность."""
    h = ner_surface_link_heads("илбэчить", pymorph)
    assert h == frozenset({"илбэчить"})


def test_build_clusters_precomputed_counts_matches(pymorph: pymorphy3.MorphAnalyzer) -> None:
    payload = {
        "schema": "ner_gliner_cache_v1",
        "chunks": [{"entities": [{"entity_text": "кот", "entity_type": "t"}]}],
    }
    counts = collect_ner_surface_type_counts(payload)
    a = build_clusters_from_ner_gliner_cache(payload, morph=pymorph)
    b = build_clusters_from_ner_gliner_cache(
        payload,
        morph=pymorph,
        surface_type_counts=counts,
    )
    assert len(a) == len(b) == 1
    assert a[0].lemma_key == b[0].lemma_key
