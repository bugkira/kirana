#!/usr/bin/env python3
"""Export LightRAG GraphML edges to CSV (person/location filter).

Usage:
  python scripts/export_lightrag_graphml_edges.py /path/to/graph_chunk_entity_relation.graphml -o edges.csv

Docker example:
  docker run --rm -v docker_lightrag_rag_storage:/data -v "$PWD":/out alpine \\
    cp /data/graph_chunk_entity_relation.graphml /out/pikovaya_dama_lightrag.graphml
  python scripts/export_lightrag_graphml_edges.py pikovaya_dama_lightrag.graphml -o pikovaya_edges.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

GRAPHML_NS = "http://graphml.graphdrawing.org/xmlns"


@dataclass(frozen=True)
class LightRAGNode:
    node_id: str
    label: str
    entity_type: str


@dataclass(frozen=True)
class LightRAGEdge:
    source_label: str
    target_label: str
    description: str
    keywords: str
    source_id: str
    weight: str


def _local(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _node_data(node: ET.Element) -> LightRAGNode | None:
    node_id = node.attrib.get("id", "")
    label = ""
    entity_type = ""
    for child in node:
        if _local(child.tag) != "data":
            continue
        key = child.attrib.get("key", "")
        text = (child.text or "").strip()
        if key.endswith("d0") or key.endswith("entity_id"):
            label = text
        elif "entity_type" in key or key.endswith("d1"):
            entity_type = text.lower()
    if not label and node_id:
        label = node_id
    return LightRAGNode(node_id=node_id, label=label, entity_type=entity_type)


def _edge_data(edge: ET.Element, id_to_node: dict[str, LightRAGNode]) -> LightRAGEdge | None:
    src = edge.attrib.get("source", "")
    tgt = edge.attrib.get("target", "")
    src_node = id_to_node.get(src)
    tgt_node = id_to_node.get(tgt)
    if not src_node or not tgt_node:
        return None
    description = ""
    keywords = ""
    source_id = ""
    weight = ""
    for child in edge:
        if _local(child.tag) != "data":
            continue
        key = child.attrib.get("key", "")
        text = (child.text or "").strip()
        if "description" in key or key.endswith("d2"):
            description = text
        elif "keywords" in key or key.endswith("d3"):
            keywords = text
        elif "source_id" in key or key.endswith("d4"):
            source_id = text
        elif "weight" in key:
            weight = text
    return LightRAGEdge(
        source_label=src_node.label,
        target_label=tgt_node.label,
        description=description,
        keywords=keywords,
        source_id=source_id,
        weight=weight,
    )


def parse_graphml(path: Path) -> tuple[list[LightRAGNode], list[LightRAGEdge]]:
    tree = ET.parse(path)
    root = tree.getroot()
    id_to_node: dict[str, LightRAGNode] = {}
    nodes: list[LightRAGNode] = []
    edges: list[LightRAGEdge] = []
    for elem in root.iter():
        tag = _local(elem.tag)
        if tag == "node":
            parsed = _node_data(elem)
            if parsed:
                nodes.append(parsed)
                id_to_node[parsed.node_id] = parsed
        elif tag == "edge":
            parsed = _edge_data(elem, id_to_node)
            if parsed:
                edges.append(parsed)
    return nodes, edges


def filter_person_location(nodes: list[LightRAGNode], edges: list[LightRAGEdge]) -> list[LightRAGEdge]:
    allowed = {n.label for n in nodes if n.entity_type in {"person", "location"}}
    out: list[LightRAGEdge] = []
    for e in edges:
        if e.source_label in allowed and e.target_label in allowed:
            out.append(e)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Export LightRAG GraphML edges to CSV")
    parser.add_argument("graphml", type=Path, help="Path to graph_chunk_entity_relation.graphml")
    parser.add_argument("-o", "--output", type=Path, default=Path("lightrag_edges.csv"))
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Do not filter to person/location only",
    )
    args = parser.parse_args()
    if not args.graphml.is_file():
        print(f"File not found: {args.graphml}", file=sys.stderr)
        return 1
    nodes, edges = parse_graphml(args.graphml)
    if not args.all_types:
        edges = filter_person_location(nodes, edges)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "target", "description", "keywords", "source_id", "weight"])
        for e in edges:
            w.writerow([e.source_label, e.target_label, e.description, e.keywords, e.source_id, e.weight])
    print(f"Wrote {len(edges)} edges to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
