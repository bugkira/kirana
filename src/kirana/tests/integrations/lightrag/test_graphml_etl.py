from __future__ import annotations

import uuid
from pathlib import Path

from kirana.integrations.lightrag.etl import build_label_index, edges_to_relation_rows, match_label
from kirana.integrations.lightrag.graphml_io import parse_graphml


MINI_GRAPHML = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <graph edgedefault="directed">
    <node id="n1"><data key="d0">Alice</data><data key="d1">person</data></node>
    <node id="n2"><data key="d0">Bob</data><data key="d1">person</data></node>
    <edge source="n1" target="n2">
      <data key="d2">met at the ball</data>
      <data key="d3">meeting</data>
      <data key="d4">chunk-1</data>
    </edge>
  </graph>
</graphml>
"""


class _FakeEntity:
    def __init__(self, name: str) -> None:
        self.entity_id = uuid.uuid4()
        self.canonical_name = name
        self.aliases: list[str] | None = None
        self.first_mention_text = name


def test_parse_graphml_mini(tmp_path: Path) -> None:
    path = tmp_path / "g.graphml"
    path.write_text(MINI_GRAPHML, encoding="utf-8")
    nodes, edges = parse_graphml(path)
    assert len(nodes) == 2
    assert len(edges) == 1
    assert edges[0].description == "met at the ball"


def test_edges_to_relation_rows() -> None:
    from kirana.integrations.lightrag.graphml_io import LightRAGEdge

    alice = _FakeEntity("Alice")
    bob = _FakeEntity("Bob")
    index = build_label_index([alice, bob])  # type: ignore[list-item]
    assert match_label("alice", index) is not None
    edge = LightRAGEdge("Alice", "Bob", "met at the ball", "meeting", "chunk-1", "1.0")
    rows = edges_to_relation_rows(
        [edge],
        processed_doc_id=uuid.uuid4(),
        label_index=index,
    )
    assert len(rows) == 1
    assert rows[0]["source"] == "lightrag"
    assert rows[0]["predicate_text"] == "met at the ball"
