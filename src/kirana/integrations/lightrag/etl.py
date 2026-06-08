"""ETL: LightRAG GraphML -> entity_relations (G4)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kirana.integrations.lightrag.graphml_io import LightRAGEdge, LightRAGNode, normalize_graph_label, parse_graphml
from kirana.integrations.lightrag.graphml_clean import GraphCleanConfig, clean_lightrag_graph

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from kirana.database.postgres.models import Entity


@dataclass(frozen=True)
class EntityMatch:
    entity_id: uuid.UUID
    canonical_name: str


def _normalize_label(label: str) -> str:
    return normalize_graph_label(label)


def build_label_index(entities: list[Entity]) -> dict[str, EntityMatch]:
    index: dict[str, EntityMatch] = {}
    for ent in entities:
        match = EntityMatch(entity_id=ent.entity_id, canonical_name=ent.canonical_name)
        index[_normalize_label(ent.canonical_name)] = match
        for alias in ent.aliases or []:
            if isinstance(alias, str) and alias.strip():
                index[_normalize_label(alias)] = match
        if ent.first_mention_text:
            index[_normalize_label(ent.first_mention_text)] = match
    return index


def match_label(label: str, index: dict[str, EntityMatch]) -> EntityMatch | None:
    return index.get(_normalize_label(label))


def filter_person_location(nodes: list[LightRAGNode], edges: list[LightRAGEdge]) -> list[LightRAGEdge]:
    allowed = {n.label for n in nodes if n.entity_type in {"person", "location"}}
    return [e for e in edges if e.source_label in allowed and e.target_label in allowed]


def match_label_fuzzy(
    label: str,
    index: dict[str, EntityMatch],
    entities: list[Entity],
    *,
    max_distance: float = 0.15,
) -> EntityMatch | None:
    """Exact match по index, затем Levenshtein к canonical/aliases."""
    exact = match_label(label, index)
    if exact is not None:
        return exact
    from kirana.processing.entity_text_linking import surface_matches_canonical

    for ent in entities:
        surfaces: list[str] = [ent.canonical_name]
        surfaces.extend(str(a) for a in (ent.aliases or []) if a)
        if ent.first_mention_text:
            surfaces.append(ent.first_mention_text)
        for surface in surfaces:
            if surface and surface_matches_canonical(label, surface, max_distance=max_distance):
                return EntityMatch(entity_id=ent.entity_id, canonical_name=ent.canonical_name)
    return None


def edges_to_relation_rows(
    edges: list[LightRAGEdge],
    *,
    processed_doc_id: uuid.UUID,
    label_index: dict[str, EntityMatch],
    knowledge_run_id: uuid.UUID | None = None,
    entities: list[Entity] | None = None,
    fuzzy_label_match: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    matcher = (
        (lambda lbl: match_label_fuzzy(lbl, label_index, entities or []))
        if fuzzy_label_match and entities
        else (lambda lbl: match_label(lbl, label_index))
    )
    for edge in edges:
        subj = matcher(edge.source_label)
        obj = matcher(edge.target_label)
        if not subj or not obj or subj.entity_id == obj.entity_id:
            continue
        keywords = [k.strip() for k in edge.keywords.split(",") if k.strip()] if edge.keywords else None
        weight = float(edge.weight) if edge.weight else None
        rows.append(
            {
                "relation_id": uuid.uuid4(),
                "processed_doc_id": processed_doc_id,
                "subject_entity_id": subj.entity_id,
                "object_entity_id": obj.entity_id,
                "predicate_text": edge.description or f"{edge.source_label} — {edge.target_label}",
                "predicate_kind": None,
                "keywords": keywords,
                "evidence_chunk_ids": None,
                "weight": weight,
                "confidence": None,
                "source": "lightrag",
                "source_ref": {
                    "source_label": edge.source_label,
                    "target_label": edge.target_label,
                    "lightrag_source_id": edge.source_id,
                },
                "knowledge_run_id": knowledge_run_id,
            }
        )
    return rows


def import_graphml_file(
    session: Session,
    *,
    processed_doc_id: uuid.UUID,
    graphml_path: Path,
    entities: list[Entity],
    knowledge_run_id: uuid.UUID | None = None,
    person_location_only: bool = True,
    clean_graph: bool = True,
    clean_config: GraphCleanConfig | None = None,
    fuzzy_label_match: bool = True,
) -> int:
    """Parse GraphML and insert matched rows into entity_relations. Returns insert count."""
    from kirana.database.postgres.models import EntityRelation

    nodes, edges = parse_graphml(graphml_path)
    if clean_graph:
        cfg = clean_config
        if cfg is None:
            cfg = GraphCleanConfig(
                allowed_entity_types=frozenset({"person", "location"})
                if person_location_only
                else frozenset({"person"}),
            )
        _nodes, edges, _report = clean_lightrag_graph(nodes, edges, cfg)
    elif person_location_only:
        edges = filter_person_location(nodes, edges)
    label_index = build_label_index(entities)
    rows = edges_to_relation_rows(
        edges,
        processed_doc_id=processed_doc_id,
        label_index=label_index,
        knowledge_run_id=knowledge_run_id,
        entities=entities,
        fuzzy_label_match=fuzzy_label_match,
    )
    for row in rows:
        session.add(EntityRelation(**row))
    return len(rows)
