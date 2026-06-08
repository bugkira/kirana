# src/kirana/fandom_wiki/document_snapshot.py
"""Загрузка снапшота документа: чанки (порядок чтения), текст из ES, упоминания, сущности."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import UUID

from kirana.database import schemas as db_schemas
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    NamedEntityMentionRepository,
    StructuralUnitRepository,
)
from kirana.fandom_wiki.document_snapshot_models import (
    DocumentWikiSnapshot,
    SnapshotChunkWithMentions,
    SnapshotEntityBrief,
    SnapshotMentionView,
)

logger = logging.getLogger(__name__)


def _unit_dfs_order(
    nodes: list[db_schemas.StructuralUnitReadWithChildren],
) -> dict[UUID, int]:
    """Порядок unit_id в обходе дерева (корни и дети по sequence_order)."""
    order: dict[UUID, int] = {}
    idx = 0

    def walk(unit_list: list[db_schemas.StructuralUnitReadWithChildren]) -> None:
        nonlocal idx
        for n in sorted(unit_list, key=lambda u: u.sequence_order):
            order[n.unit_id] = idx
            idx += 1
            if n.children:
                walk(list(n.children))

    walk(nodes)
    return order


@dataclass
class SnapshotLoaderDeps:
    """Зависимости для load_document_wiki_snapshot."""

    structural_unit_repo: StructuralUnitRepository
    chunk_repo: ChunkRepository
    ner_repo: NamedEntityMentionRepository
    entity_repo: EntityRepository
    es_client: ElasticsearchClient


async def load_document_wiki_snapshot(
    *,
    processed_doc_id: UUID,
    deps: SnapshotLoaderDeps,
    include_mentions_without_entity_id: bool = True,
) -> DocumentWikiSnapshot:
    """Собирает упорядоченные чанки с текстом из ES и упоминаниями."""
    hierarchy = await deps.structural_unit_repo.get_hierarchy(processed_doc_id=processed_doc_id)
    unit_order = _unit_dfs_order(hierarchy)

    if not unit_order:
        flat_units = await deps.structural_unit_repo.list_by_document(
            processed_doc_id=processed_doc_id,
        )
        unit_order = {u.unit_id: i for i, u in enumerate(flat_units)}

    chunks_meta = await deps.chunk_repo.list_by_document(processed_doc_id=processed_doc_id)
    chunks_meta.sort(
        key=lambda c: (unit_order.get(c.unit_id, 10**9), c.sequence_order_in_unit),
    )

    chunk_ids = [c.chunk_id for c in chunks_meta]
    texts: dict[UUID, str] = {}
    if chunk_ids:
        texts = await deps.es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)

    mentions_all = await deps.ner_repo.list_by_document(processed_doc_id=processed_doc_id)
    by_chunk: dict[UUID, list[db_schemas.NamedEntityMentionRead]] = {}
    for m in mentions_all:
        if not include_mentions_without_entity_id and m.entity_id is None:
            continue
        by_chunk.setdefault(m.chunk_id, []).append(m)

    entities_orm = await deps.entity_repo.list_by_document(processed_doc_id=processed_doc_id)
    entities = [
        SnapshotEntityBrief(
            entity_id=e.entity_id,
            canonical_name=e.canonical_name,
            entity_type=e.entity_type,
            aliases=e.aliases,
        )
        for e in entities_orm
    ]

    chunks_out: list[SnapshotChunkWithMentions] = []
    for c in chunks_meta:
        raw = texts.get(c.chunk_id) or ""
        if not raw.strip():
            logger.warning("Пустой или отсутствующий текст чанка в ES: %s", c.chunk_id)
        ments = by_chunk.get(c.chunk_id, [])
        ments_views = [
            SnapshotMentionView(
                mention_id=m.mention_id,
                entity_text=m.entity_text,
                entity_type=m.entity_type,
                entity_id=m.entity_id,
            )
            for m in sorted(
                ments,
                key=lambda x: (x.start_offset_in_chunk or 0, x.entity_text),
            )
        ]
        chunks_out.append(
            SnapshotChunkWithMentions(
                chunk_id=c.chunk_id,
                unit_id=c.unit_id,
                sequence_order_in_unit=c.sequence_order_in_unit,
                unit_reading_index=unit_order.get(c.unit_id, 10**9),
                text=raw,
                mentions=ments_views,
            ),
        )

    return DocumentWikiSnapshot(
        processed_doc_id=processed_doc_id,
        chunks=chunks_out,
        entities=entities,
    )
