"""Очистка экспорта LightRAG GraphML: merge алиасов, шум, слабая связность."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

from kirana.integrations.lightrag.graphml_io import LightRAGEdge, LightRAGNode, normalize_graph_label

_NOISE_LABEL = re.compile(
    r"(?:^https?://|www\.|\.(?:ru|com|org|txt)\b|royallib|wikisource)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GraphCleanConfig:
    """Параметры очистки LightRAG-графа перед import / визуализацией."""

    allowed_entity_types: frozenset[str] = frozenset({"person"})
    merge_case_duplicates: bool = True
    label_alias_map: Mapping[str, str] = field(default_factory=dict)
    drop_noise_labels: bool = True
    min_edge_weight: float = 1.0
    min_degree: int = 1
    dedupe_parallel_edges: bool = True


@dataclass
class GraphCleanReport:
    nodes_in: int = 0
    edges_in: int = 0
    nodes_out: int = 0
    edges_out: int = 0
    merged_label_groups: int = 0
    merged_label_aliases: int = 0
    dropped_noise_edges: int = 0
    dropped_low_weight_edges: int = 0
    dropped_type_edges: int = 0
    dropped_weak_degree_edges: int = 0
    dropped_duplicate_edges: int = 0
    isolated_nodes_removed: int = 0
    label_remap: dict[str, str] = field(default_factory=dict)


def is_noise_label(label: str) -> bool:
    text = (label or "").strip()
    if len(text) < 2:
        return True
    return bool(_NOISE_LABEL.search(text))


def _edge_weight(edge: LightRAGEdge) -> float:
    try:
        return float(edge.weight) if edge.weight else 1.0
    except (TypeError, ValueError):
        return 1.0


def _label_degree(edges: list[LightRAGEdge]) -> Counter[str]:
    deg: Counter[str] = Counter()
    for edge in edges:
        w = _edge_weight(edge)
        deg[edge.source_label] += w
        deg[edge.target_label] += w
    return deg


def _all_graph_labels(nodes: list[LightRAGNode], edges: list[LightRAGEdge]) -> set[str]:
    labels = {node.label for node in nodes}
    for edge in edges:
        labels.add(edge.source_label)
        labels.add(edge.target_label)
    return labels


def _resolve_alias(label: str, alias_map: Mapping[str, str]) -> str:
    return alias_map.get(label, label)


def build_label_remap(
    nodes: list[LightRAGNode],
    edges: list[LightRAGEdge],
    alias_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Сливает семантические алиасы и узлы с одинаковым label после casefold."""
    alias_map = alias_map or {}
    degree = _label_degree(edges)
    aliased_degree: Counter[str] = Counter()
    for label, weight in degree.items():
        aliased_degree[_resolve_alias(label, alias_map)] += weight

    norm_to_labels: dict[str, list[str]] = defaultdict(list)
    for label in _all_graph_labels(nodes, edges):
        resolved = _resolve_alias(label, alias_map)
        norm_to_labels[normalize_graph_label(resolved)].append(label)

    remap: dict[str, str] = {}
    for labels in norm_to_labels.values():
        candidates = {_resolve_alias(label, alias_map) for label in labels}
        canonical = max(candidates, key=lambda name: (aliased_degree[name], len(name)))
        for label in labels:
            remap[label] = canonical
    return remap


def _apply_label_remap(edges: list[LightRAGEdge], remap: dict[str, str]) -> list[LightRAGEdge]:
    out: list[LightRAGEdge] = []
    for edge in edges:
        src = remap.get(edge.source_label, edge.source_label)
        tgt = remap.get(edge.target_label, edge.target_label)
        if src == tgt:
            continue
        out.append(
            LightRAGEdge(
                source_label=src,
                target_label=tgt,
                description=edge.description,
                keywords=edge.keywords,
                source_id=edge.source_id,
                weight=edge.weight,
            ),
        )
    return out


def _dedupe_edges(edges: list[LightRAGEdge]) -> tuple[list[LightRAGEdge], int]:
    best: dict[tuple[str, str, str], LightRAGEdge] = {}
    dropped = 0
    for edge in edges:
        key = (
            edge.source_label,
            edge.target_label,
            (edge.description or "").strip(),
        )
        prev = best.get(key)
        if prev is None or _edge_weight(edge) > _edge_weight(prev):
            if prev is not None:
                dropped += 1
            best[key] = edge
        else:
            dropped += 1
    return list(best.values()), dropped


def _prune_by_min_degree(edges: list[LightRAGEdge], min_degree: int) -> tuple[list[LightRAGEdge], int]:
    """Итеративно убирает узлы с числом рёбер < min_degree (k-core lite)."""
    if min_degree <= 1:
        return edges, 0
    removed = 0
    current = edges
    while True:
        deg: Counter[str] = Counter()
        for edge in current:
            deg[edge.source_label] += 1
            deg[edge.target_label] += 1
        weak = {label for label, count in deg.items() if count < min_degree}
        if not weak:
            break
        nxt = [
            edge
            for edge in current
            if edge.source_label not in weak and edge.target_label not in weak
        ]
        removed += len(current) - len(nxt)
        if len(nxt) == len(current):
            break
        current = nxt
    return current, removed


def clean_lightrag_graph(
    nodes: list[LightRAGNode],
    edges: list[LightRAGEdge],
    config: GraphCleanConfig | None = None,
) -> tuple[list[LightRAGNode], list[LightRAGEdge], GraphCleanReport]:
    """Возвращает очищенные nodes/edges и отчёт."""
    cfg = config or GraphCleanConfig()
    report = GraphCleanReport(nodes_in=len(nodes), edges_in=len(edges))

    label_remap: dict[str, str] = {}
    if cfg.merge_case_duplicates or cfg.label_alias_map:
        label_remap = build_label_remap(
            nodes,
            edges,
            alias_map=cfg.label_alias_map if cfg.label_alias_map else None,
        )
        report.label_remap = label_remap
        groups = defaultdict(set)
        for src, dst in label_remap.items():
            if src != dst:
                groups[dst].add(src)
        report.merged_label_groups = len(groups)
        report.merged_label_aliases = sum(len(v) for v in groups.values())
        edges = _apply_label_remap(edges, label_remap)

    allowed_labels = {n.label for n in nodes if n.entity_type in cfg.allowed_entity_types}
    if label_remap:
        allowed_canonical = {label_remap.get(l, l) for l in allowed_labels}
    else:
        allowed_canonical = allowed_labels

    filtered: list[LightRAGEdge] = []
    for edge in edges:
        if edge.source_label not in allowed_canonical or edge.target_label not in allowed_canonical:
            report.dropped_type_edges += 1
            continue
        if cfg.drop_noise_labels and (
            is_noise_label(edge.source_label) or is_noise_label(edge.target_label)
        ):
            report.dropped_noise_edges += 1
            continue
        if _edge_weight(edge) < cfg.min_edge_weight:
            report.dropped_low_weight_edges += 1
            continue
        filtered.append(edge)
    edges = filtered

    if cfg.dedupe_parallel_edges:
        edges, dropped_dup = _dedupe_edges(edges)
        report.dropped_duplicate_edges = dropped_dup

    edges, dropped_deg = _prune_by_min_degree(edges, cfg.min_degree)
    report.dropped_weak_degree_edges = dropped_deg

    active_labels = {edge.source_label for edge in edges} | {edge.target_label for edge in edges}
    report.isolated_nodes_removed = len(nodes) - len(active_labels)

    node_by_label = {n.label: n for n in nodes}
    if label_remap:
        for node in nodes:
            canonical = label_remap.get(node.label, node.label)
            if canonical not in node_by_label:
                node_by_label[canonical] = LightRAGNode(
                    node_id=canonical,
                    label=canonical,
                    entity_type=node.entity_type,
                )

    out_nodes = [
        node_by_label[label]
        for label in sorted(active_labels)
        if label in node_by_label
    ]
    report.nodes_out = len(out_nodes)
    report.edges_out = len(edges)
    return out_nodes, edges, report
