from __future__ import annotations

from kirana.integrations.lightrag.graphml_aliases import PIKOVAYA_DAMA_ALIASES
from kirana.integrations.lightrag.graphml_clean import (
    GraphCleanConfig,
    build_label_remap,
    clean_lightrag_graph,
    is_noise_label,
)
from kirana.integrations.lightrag.graphml_io import LightRAGEdge, LightRAGNode


def test_is_noise_label() -> None:
    assert is_noise_label("Royallib.ru")
    assert not is_noise_label("Томский")


def test_merge_case_duplicates() -> None:
    nodes = [
        LightRAGNode("1", "Белая Мышка", "person"),
        LightRAGNode("2", "Белая мышка", "person"),
        LightRAGNode("3", "Пых", "person"),
    ]
    edges = [
        LightRAGEdge("Белая Мышка", "Пых", "дружба", "", "c1", "2"),
        LightRAGEdge("Белая мышка", "Пых", "дружба2", "", "c2", "1"),
    ]
    cfg = GraphCleanConfig(allowed_entity_types=frozenset({"person"}), min_degree=1)
    out_nodes, out_edges, report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Белая Мышка" in labels or "Белая мышка" in labels
    assert len(labels) == 2
    assert report.merged_label_groups == 1


def test_prune_isolated_only_by_default() -> None:
    nodes = [
        LightRAGNode("a", "Alice", "person"),
        LightRAGNode("b", "Bob", "person"),
        LightRAGNode("c", "Carol", "person"),
        LightRAGNode("d", "Портной", "person"),
    ]
    edges = [
        LightRAGEdge("Alice", "Bob", "knows", "", "c1", "3"),
        LightRAGEdge("Bob", "Carol", "knows", "", "c2", "2"),
    ]
    cfg = GraphCleanConfig(allowed_entity_types=frozenset({"person"}))
    out_nodes, _out_edges, report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Портной" not in labels
    assert {"Alice", "Bob", "Carol"} <= labels
    assert report.isolated_nodes_removed == 1


def test_alias_merge_countess_variants() -> None:
    nodes = [
        LightRAGNode("1", "Графиня", "person"),
        LightRAGNode("2", "Графиня ***", "person"),
        LightRAGNode("3", "Старая графиня", "person"),
        LightRAGNode("4", "Старуха", "person"),
        LightRAGNode("5", "Бабушка", "person"),
        LightRAGNode("6", "Анна Федотовна", "person"),
        LightRAGNode("7", "Старая графинна", "person"),
        LightRAGNode("8", "Германн", "person"),
        LightRAGNode("9", "Пиковая дама", "person"),
        LightRAGNode("10", "Дарья Петровна", "person"),
        LightRAGNode("11", "Томский", "person"),
    ]
    edges = [
        LightRAGEdge("Графиня ***", "Германн", "заговор", "", "c1", "3"),
        LightRAGEdge("Старая графиня", "Германн", "секрет", "", "c2", "2"),
        LightRAGEdge("Старуха", "Германн", "карты", "", "c3", "1"),
        LightRAGEdge("Графиня", "Германн", "приказ", "", "c4", "4"),
        LightRAGEdge("Бабушка", "Томский", "внук", "", "c5", "3"),
        LightRAGEdge("Анна Федотовна", "Томский", "бабушка", "", "c6", "2"),
        LightRAGEdge("Старая графинна", "Германн", "управитель", "", "c7", "1"),
        LightRAGEdge("Пиковая дама", "Германн", "призрак", "", "c8", "5"),
        LightRAGEdge("Дарья Петровна", "Германн", "бал", "", "c9", "2"),
    ]
    cfg = GraphCleanConfig(
        allowed_entity_types=frozenset({"person"}),
        label_alias_map=PIKOVAYA_DAMA_ALIASES,
        min_degree=1,
    )
    out_nodes, out_edges, report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Графиня" in labels
    for alias in (
        "Графиня ***",
        "Старая графиня",
        "Старуха",
        "Бабушка",
        "Анна Федотовна",
        "Старая графинна",
    ):
        assert alias not in labels
    assert "Пиковая дама" in labels
    assert "Дарья Петровна" in labels
    assert report.merged_label_groups >= 1
    assert all(
        e.source_label != "Графиня ***" and e.target_label != "Графиня ***"
        for e in out_edges
    )
    assert any(
        e.source_label == "Графиня" or e.target_label == "Графиня" for e in out_edges
    )


def test_build_label_remap_lise_to_lizaveta() -> None:
    nodes = [
        LightRAGNode("1", "Lise", "person"),
        LightRAGNode("2", "Лизавета Ивановна", "person"),
    ]
    edges = [LightRAGEdge("Lise", "Лизавета Ивановна", "служба", "", "c1", "2")]
    remap = build_label_remap(nodes, edges, alias_map={"Lise": "Лизавета Ивановна"})
    assert remap["Lise"] == "Лизавета Ивановна"


def test_min_degree_two_prunes_dangling_chain() -> None:
    nodes = [
        LightRAGNode("a", "Alice", "person"),
        LightRAGNode("b", "Bob", "person"),
        LightRAGNode("c", "Carol", "person"),
    ]
    edges = [
        LightRAGEdge("Alice", "Bob", "knows", "", "c1", "3"),
        LightRAGEdge("Bob", "Carol", "knows", "", "c2", "2"),
    ]
    cfg = GraphCleanConfig(allowed_entity_types=frozenset({"person"}), min_degree=2)
    out_nodes, out_edges, _report = clean_lightrag_graph(nodes, edges, cfg)
    assert not out_nodes
    assert not out_edges


def test_paul_merges_to_tomsky() -> None:
    nodes = [
        LightRAGNode("1", "Paul", "person"),
        LightRAGNode("2", "Томский", "person"),
        LightRAGNode("3", "Графиня", "person"),
    ]
    edges = [
        LightRAGEdge("Paul", "Графиня", "Paul, помоги мне встать", "", "c1", "2"),
        LightRAGEdge("Томский", "Графиня", "внук", "", "c2", "3"),
    ]
    cfg = GraphCleanConfig(
        allowed_entity_types=frozenset({"person"}),
        label_alias_map=PIKOVAYA_DAMA_ALIASES,
        min_degree=1,
    )
    out_nodes, _out_edges, report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Paul" not in labels
    assert "Томский" in labels
    assert report.merged_label_groups >= 1


def test_dom_grafini_variants_merge() -> None:
    nodes = [
        LightRAGNode("1", "Дом графини", "location"),
        LightRAGNode("2", "Дом Графини ***", "location"),
        LightRAGNode("3", "Графиня", "person"),
    ]
    edges = [
        LightRAGEdge("Дом Графини ***", "Графиня", "дом графини", "", "c1", "2"),
        LightRAGEdge("Дом графини", "Графиня", "хозяин", "", "c2", "3"),
    ]
    cfg = GraphCleanConfig(
        allowed_entity_types=frozenset({"person", "location"}),
        label_alias_map=PIKOVAYA_DAMA_ALIASES,
        min_degree=1,
    )
    out_nodes, _out_edges, _report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Дом графини" in labels
    assert "Дом Графини ***" not in labels


def test_molodoy_ofitser_paris_not_merged_with_chelovek() -> None:
    """Молодой офицер (Paris) → Томский; Молодой Человек и Молодой Офицер остаются отдельными."""
    nodes = [
        LightRAGNode("1", "Томский", "person"),
        LightRAGNode("2", "Молодой офицер", "person"),
        LightRAGNode("3", "Молодой Офицер", "person"),
        LightRAGNode("4", "Молодой Человек", "person"),
        LightRAGNode("5", "Лизавета Ивановна", "person"),
    ]
    edges = [
        LightRAGEdge("Молодой офицер", "Томский", "grand'maman", "", "c1", "2"),
        LightRAGEdge("Томский", "Лизавета Ивановна", "бал", "", "c4", "3"),
        LightRAGEdge("Молодой Офицер", "Лизавета Ивановна", "окно", "", "c2", "3"),
        LightRAGEdge("Молодой Человек", "Лизавета Ивановна", "сношения", "", "c3", "2"),
    ]
    cfg = GraphCleanConfig(
        allowed_entity_types=frozenset({"person"}),
        label_alias_map=PIKOVAYA_DAMA_ALIASES,
        min_degree=1,
    )
    out_nodes, _out_edges, _report = clean_lightrag_graph(nodes, edges, cfg)
    labels = {n.label for n in out_nodes}
    assert "Молодой офицер" not in labels
    assert "Томский" in labels
    assert "Молодой Офицер" in labels
    assert "Молодой Человек" in labels
