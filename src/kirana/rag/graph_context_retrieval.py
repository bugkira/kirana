"""Graph-context retrieval (LightRAG-inspired local + global legs on entity_relations)."""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from kirana.database.postgres.models import Entity, EntityRelation
from kirana.processing.vectorizers.base import BaseVectorizer
from kirana.rag.query_entity_linking import pick_entity_ids_from_query

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraphSearchResult:
    """Graph leg: ranked chunks + relation summaries for LLM prompt."""

    chunks: list[tuple[UUID, float, dict[str, Any]]]
    relation_triplets: list[str]


@dataclass(frozen=True)
class _RelationRow:
    relation_id: UUID
    subject_entity_id: UUID
    object_entity_id: UUID
    predicate_text: str
    weight: float | None
    evidence_chunk_ids: list[UUID] | None
    subject_name: str
    object_name: str


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _triplet_text(row: _RelationRow) -> str:
    pred = (row.predicate_text or "").strip()
    if pred:
        return f"{row.subject_name} — {pred} — {row.object_name}"
    return f"{row.subject_name} — {row.object_name}"


class GraphContextSearcher:
    """Local + global graph legs mapped to Kirana chunk_id for RRF merge."""

    def __init__(
        self,
        *,
        embedding_vectorizer: BaseVectorizer,
        relation_score_threshold: float = 0.25,
        max_relations: int = 40,
        dense_entity_threshold: float = 0.75,
        use_dense_entity_linking: bool = True,
    ) -> None:
        self._embedding = embedding_vectorizer
        self._relation_score_threshold = relation_score_threshold
        self._max_relations = max_relations
        self._dense_entity_threshold = dense_entity_threshold
        self._use_dense_entity_linking = use_dense_entity_linking

    async def _embed_query(self, query: str) -> list[float]:
        result = await self._embedding.vectorize(
            items_to_vectorize=[("query", query)],
            text_type="query",
        )
        return result.get("query") or []

    async def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        items = [(i, t) for i, t in enumerate(texts)]
        result = await self._embedding.vectorize(items_to_vectorize=items, text_type="passage")
        return [result[i] for i in range(len(texts)) if i in result]

    async def _resolve_entity_ids(
        self,
        session: AsyncSession,
        *,
        query: str,
        processed_doc_id: UUID,
        filter_entity_ids: list[UUID] | None,
    ) -> list[UUID]:
        if filter_entity_ids:
            return list(filter_entity_ids)
        result = await session.execute(
            select(Entity).where(Entity.processed_doc_id == processed_doc_id),
        )
        entities = list(result.scalars().all())
        if not entities:
            return []
        substring_ids = pick_entity_ids_from_query(query, entities, max_entities=8)
        if not self._use_dense_entity_linking:
            return substring_ids
        surfaces: list[str] = []
        id_by_surface: dict[str, UUID] = {}
        for ent in entities:
            for name in _entity_surface_strings(ent):
                key = name.casefold()
                if key not in id_by_surface:
                    id_by_surface[key] = ent.entity_id
                    surfaces.append(name)
        if not surfaces:
            return substring_ids
        q_vec = await self._embed_query(query)
        if not q_vec:
            return substring_ids
        doc_vecs = await self._embed_texts(surfaces)
        scored: list[tuple[float, UUID]] = []
        for name, vec in zip(surfaces, doc_vecs, strict=True):
            sim = _cosine(q_vec, vec)
            if sim >= self._dense_entity_threshold:
                scored.append((sim, id_by_surface[name.casefold()]))
        scored.sort(key=lambda t: (-t[0], str(t[1])))
        dense_ids: list[UUID] = []
        seen: set[UUID] = set()
        for _sim, eid in scored:
            if eid in seen:
                continue
            seen.add(eid)
            dense_ids.append(eid)
        merged: list[UUID] = []
        seen_merged: set[UUID] = set()
        for eid in substring_ids + dense_ids:
            if eid in seen_merged:
                continue
            seen_merged.add(eid)
            merged.append(eid)
        return merged[:8]

    async def _fetch_relations(
        self,
        session: AsyncSession,
        *,
        processed_doc_id: UUID,
        entity_ids: list[UUID],
    ) -> list[_RelationRow]:
        stmt = (
            select(
                EntityRelation,
                Entity.canonical_name.label("subject_name"),
            )
            .join(Entity, Entity.entity_id == EntityRelation.subject_entity_id)
            .where(EntityRelation.processed_doc_id == processed_doc_id)
        )
        if entity_ids:
            stmt = stmt.where(
                or_(
                    EntityRelation.subject_entity_id.in_(entity_ids),
                    EntityRelation.object_entity_id.in_(entity_ids),
                ),
            )
        result = await session.execute(stmt)
        partial = list(result.all())
        if not partial:
            return []
        object_ids = {row.EntityRelation.object_entity_id for row in partial}
        obj_result = await session.execute(
            select(Entity.entity_id, Entity.canonical_name).where(Entity.entity_id.in_(object_ids)),
        )
        obj_names = {eid: name for eid, name in obj_result.all()}
        rows: list[_RelationRow] = []
        for row in partial:
            rel = row.EntityRelation
            rows.append(
                _RelationRow(
                    relation_id=rel.relation_id,
                    subject_entity_id=rel.subject_entity_id,
                    object_entity_id=rel.object_entity_id,
                    predicate_text=rel.predicate_text,
                    weight=rel.weight,
                    evidence_chunk_ids=list(rel.evidence_chunk_ids) if rel.evidence_chunk_ids else None,
                    subject_name=row.subject_name,
                    object_name=obj_names.get(rel.object_entity_id, "?"),
                ),
            )
        return rows

    async def search(
        self,
        session: AsyncSession,
        *,
        query: str,
        processed_doc_id: UUID,
        filter_metadata: dict[str, Any] | None = None,
        top_k: int = 20,
    ) -> GraphSearchResult:
        """Return ranked chunks for RRF + relation triplets for the LLM prompt."""
        meta = filter_metadata or {}
        filter_entity_ids: list[UUID] | None = None
        raw_any = meta.get("entity_ids_any")
        if isinstance(raw_any, list) and raw_any:
            filter_entity_ids = [UUID(str(x)) for x in raw_any]

        entity_ids = await self._resolve_entity_ids(
            session,
            query=query,
            processed_doc_id=processed_doc_id,
            filter_entity_ids=filter_entity_ids,
        )

        # Local leg: incident relations; global leg: all doc relations (small corpus).
        local_rows = await self._fetch_relations(
            session,
            processed_doc_id=processed_doc_id,
            entity_ids=entity_ids,
        )
        global_rows = await self._fetch_relations(
            session,
            processed_doc_id=processed_doc_id,
            entity_ids=[],
        )
        by_id: dict[UUID, _RelationRow] = {r.relation_id: r for r in global_rows}
        for r in local_rows:
            by_id[r.relation_id] = r
        relations = list(by_id.values())
        if not relations:
            return GraphSearchResult(chunks=[], relation_triplets=[])

        q_vec = await self._embed_query(query)
        triplets = [_triplet_text(r) for r in relations]
        t_vecs = await self._embed_texts(triplets) if q_vec else [[] for _ in triplets]

        scored_relations: list[tuple[float, _RelationRow]] = []
        max_weight = max((r.weight or 1.0 for r in relations), default=1.0)
        for row, t_vec in zip(relations, t_vecs, strict=True):
            w_norm = (row.weight or 1.0) / max_weight if max_weight > 0 else 1.0
            sim = _cosine(q_vec, t_vec) if q_vec and t_vec else 0.0
            score = w_norm * sim
            if score >= self._relation_score_threshold or row.relation_id in {r.relation_id for r in local_rows}:
                scored_relations.append((score, row))
        scored_relations.sort(key=lambda t: (-t[0], str(t[1].relation_id)))
        scored_relations = scored_relations[: self._max_relations]

        relation_triplets: list[str] = []
        seen_triplet: set[str] = set()
        for _score, row in scored_relations:
            triplet = _triplet_text(row)
            if len(triplet) > 420:
                triplet = triplet[:417] + "…"
            if triplet in seen_triplet:
                continue
            seen_triplet.add(triplet)
            relation_triplets.append(triplet)
            if len(relation_triplets) >= 10:
                break

        chunk_scores: dict[UUID, float] = {}
        chunk_meta: dict[UUID, dict[str, Any]] = {}
        seen_relation_ids: set[UUID] = set()
        for score, row in scored_relations:
            if row.relation_id in seen_relation_ids:
                continue
            chunk_ids = list(row.evidence_chunk_ids or [])
            if not chunk_ids:
                continue
            seen_relation_ids.add(row.relation_id)
            cid = chunk_ids[0]
            prev = chunk_scores.get(cid, 0.0)
            if score > prev:
                chunk_scores[cid] = score
                chunk_meta[cid] = {
                    "graph_context": True,
                    "graph_relation_id": str(row.relation_id),
                    "graph_triplet": _triplet_text(row),
                    "graph_score": score,
                }

        ranked = sorted(chunk_scores.items(), key=lambda t: (-t[1], str(t[0])))
        out: list[tuple[UUID, float, dict[str, Any]]] = []
        for cid, score in ranked[:top_k]:
            meta = dict(chunk_meta.get(cid, {"graph_context": True}))
            meta["graph_relation_summaries"] = list(relation_triplets)
            out.append((cid, score, meta))
        return GraphSearchResult(chunks=out, relation_triplets=relation_triplets)


def _entity_surface_strings(ent: Entity) -> list[str]:
    names: list[str] = [ent.canonical_name]
    names.extend(str(a) for a in (ent.aliases or []) if a)
    names.extend(str(t) for t in (ent.titles or []) if t)
    if ent.first_mention_text:
        names.append(ent.first_mention_text)
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        s = raw.strip()
        if not s:
            continue
        key = s.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out
