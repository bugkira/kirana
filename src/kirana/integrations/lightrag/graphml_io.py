"""Parse LightRAG GraphML exports."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


def normalize_graph_label(label: str) -> str:
    return " ".join(label.strip().casefold().split())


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


def _build_key_attr_map(root: ET.Element) -> dict[str, str]:
    """Map GraphML key id (d7, d8, …) → attr.name (weight, description, …)."""
    mapping: dict[str, str] = {}
    for elem in root:
        if _local(elem.tag) != "key":
            continue
        key_id = elem.attrib.get("id", "")
        attr_name = elem.attrib.get("attr.name", "")
        if key_id and attr_name:
            mapping[key_id] = attr_name
    return mapping


def _assign_field(fields: dict[str, str], attr_name: str, text: str) -> None:
    if attr_name in {"entity_id", "description", "keywords", "source_id", "weight", "entity_type"}:
        fields[attr_name] = text


def _node_data(node: ET.Element, key_map: dict[str, str]) -> LightRAGNode | None:
    node_id = node.attrib.get("id", "")
    fields: dict[str, str] = {}
    for child in node:
        if _local(child.tag) != "data":
            continue
        key_id = child.attrib.get("key", "")
        text = (child.text or "").strip()
        attr_name = key_map.get(key_id, "")
        if attr_name:
            _assign_field(fields, attr_name, text)
        elif key_id.endswith("d0"):
            fields["entity_id"] = text
        elif key_id.endswith("d1"):
            fields["entity_type"] = text.lower()
    label = fields.get("entity_id", "") or node_id
    entity_type = fields.get("entity_type", "")
    return LightRAGNode(node_id=node_id, label=label, entity_type=entity_type)


def _edge_data(edge: ET.Element, id_to_node: dict[str, LightRAGNode], key_map: dict[str, str]) -> LightRAGEdge | None:
    src = edge.attrib.get("source", "")
    tgt = edge.attrib.get("target", "")
    src_node = id_to_node.get(src)
    tgt_node = id_to_node.get(tgt)
    if not src_node or not tgt_node:
        return None
    fields: dict[str, str] = {}
    for child in edge:
        if _local(child.tag) != "data":
            continue
        key_id = child.attrib.get("key", "")
        text = (child.text or "").strip()
        attr_name = key_map.get(key_id, "")
        if attr_name:
            _assign_field(fields, attr_name, text)
        elif key_id.endswith("d8") or key_id.endswith("d2"):
            fields["description"] = text
        elif key_id.endswith("d9") or key_id.endswith("d3"):
            fields["keywords"] = text
        elif key_id.endswith("d10") or key_id.endswith("d4"):
            fields["source_id"] = text
        elif key_id.endswith("d7") or "weight" in key_id:
            fields["weight"] = text
    return LightRAGEdge(
        source_label=src_node.label,
        target_label=tgt_node.label,
        description=fields.get("description", ""),
        keywords=fields.get("keywords", ""),
        source_id=fields.get("source_id", ""),
        weight=fields.get("weight", ""),
    )


def parse_graphml(path: Path) -> tuple[list[LightRAGNode], list[LightRAGEdge]]:
    tree = ET.parse(path)
    root = tree.getroot()
    key_map = _build_key_attr_map(root)
    id_to_node: dict[str, LightRAGNode] = {}
    nodes: list[LightRAGNode] = []
    edges: list[LightRAGEdge] = []
    for elem in root.iter():
        tag = _local(elem.tag)
        if tag == "node":
            parsed = _node_data(elem, key_map)
            if parsed:
                nodes.append(parsed)
                id_to_node[parsed.node_id] = parsed
        elif tag == "edge":
            parsed = _edge_data(elem, id_to_node, key_map)
            if parsed:
                edges.append(parsed)
    return nodes, edges


def write_graphml(path: Path, nodes: list[LightRAGNode], edges: list[LightRAGEdge]) -> None:
    """Минимальный writer для cleaned GraphML (совместим с LightRAG sidecar viewer)."""
    graphml = ET.Element(
        "graphml",
        xmlns="http://graphml.graphdrawing.org/xmlns",
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d0", "for": "node", "attr.name": "entity_id", "attr.type": "string"},
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d1", "for": "node", "attr.name": "entity_type", "attr.type": "string"},
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d8", "for": "edge", "attr.name": "description", "attr.type": "string"},
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d9", "for": "edge", "attr.name": "keywords", "attr.type": "string"},
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d10", "for": "edge", "attr.name": "source_id", "attr.type": "string"},
    )
    ET.SubElement(
        graphml,
        "key",
        {"id": "d7", "for": "edge", "attr.name": "weight", "attr.type": "double"},
    )
    graph = ET.SubElement(graphml, "graph", edgedefault="undirected")
    for node in nodes:
        elem = ET.SubElement(graph, "node", id=node.label)
        d0 = ET.SubElement(elem, "data", key="d0")
        d0.text = node.label
        d1 = ET.SubElement(elem, "data", key="d1")
        d1.text = node.entity_type
    for edge in edges:
        elem = ET.SubElement(
            graph,
            "edge",
            source=edge.source_label,
            target=edge.target_label,
        )
        if edge.description:
            d8 = ET.SubElement(elem, "data", key="d8")
            d8.text = edge.description
        if edge.keywords:
            d9 = ET.SubElement(elem, "data", key="d9")
            d9.text = edge.keywords
        if edge.source_id:
            d10 = ET.SubElement(elem, "data", key="d10")
            d10.text = edge.source_id
        if edge.weight:
            d7 = ET.SubElement(elem, "data", key="d7")
            d7.text = edge.weight
    tree = ET.ElementTree(graphml)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
