# ruff: noqa: TCH001, TCH003
# src/kirana/fandom_wiki/chunk_reading_order.py
"""Порядок чтения чанков документа (как в document_snapshot) для сносок «фрагмент № k»."""

from __future__ import annotations

from uuid import UUID

from kirana.database import schemas as db_schemas
from kirana.database.postgres.repositories import ChunkRepository, StructuralUnitRepository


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


async def build_chunk_reading_index_by_chunk_id(
    *,
    structural_unit_repo: StructuralUnitRepository,
    chunk_repo: ChunkRepository,
    processed_doc_id: UUID,
) -> dict[UUID, int]:
    """chunk_id → индекс фрагмента 0..N-1 в порядке чтения книги."""
    hierarchy = await structural_unit_repo.get_hierarchy(processed_doc_id=processed_doc_id)
    if hierarchy:
        unit_order = _unit_dfs_order(hierarchy)
    else:
        flat_units = await structural_unit_repo.list_by_document(processed_doc_id=processed_doc_id)
        unit_order = {u.unit_id: i for i, u in enumerate(flat_units)}

    chunks_meta = await chunk_repo.list_by_document(processed_doc_id=processed_doc_id)
    chunks_meta.sort(
        key=lambda c: (unit_order.get(c.unit_id, 10**9), c.sequence_order_in_unit),
    )
    return {c.chunk_id: i for i, c in enumerate(chunks_meta)}
