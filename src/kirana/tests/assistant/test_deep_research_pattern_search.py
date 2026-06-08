from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest

from kirana.assistant.deep_research.tools.pattern_search import (
    build_pattern_research_notebook,
    cluster_hits,
    extract_search_patterns,
    search_patterns,
)
from kirana.database.schemas import ChunkRead


class _FakeES:
    def __init__(self, chunk_ids: list[UUID], unit_id: UUID) -> None:
        self.chunk_ids = chunk_ids
        self.unit_id = unit_id
        self.queries: list[str] = []

    async def search_chunk_patterns(
        self,
        *,
        pattern: str,
        filter_metadata: dict[str, object] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        _ = filter_metadata
        self.queries.append(pattern)
        return [
            {
                "pattern": pattern,
                "chunk_id": str(self.chunk_ids[0]),
                "score": 3.0,
                "matched_field": "text_content_original",
                "preview": f"<em>{pattern}</em>",
                "metadata": {
                    "chunk_id": str(self.chunk_ids[0]),
                    "unit_id": str(self.unit_id),
                    "sequence_order_in_unit": 10,
                    "source_id": str(uuid4()),
                },
            },
            {
                "pattern": pattern,
                "chunk_id": str(self.chunk_ids[1]),
                "score": 2.0,
                "matched_field": "text_content_original",
                "preview": f"<em>{pattern}</em> again",
                "metadata": {
                    "chunk_id": str(self.chunk_ids[1]),
                    "unit_id": str(self.unit_id),
                    "sequence_order_in_unit": 11,
                    "source_id": str(uuid4()),
                },
            },
        ][:limit]

    async def get_chunk_texts_bulk(self, *, chunk_ids: list[UUID]) -> dict[UUID, str]:
        return {cid: f"text for {cid}" for cid in chunk_ids}


class _FakeChunkRepo:
    def __init__(self, chunk_ids: list[UUID], unit_id: UUID, processed_doc_id: UUID) -> None:
        self.chunk_ids = chunk_ids
        self.unit_id = unit_id
        self.processed_doc_id = processed_doc_id

    async def get_chunks_by_unit_sequence_pairs(self, pairs: list[tuple[UUID, int]]) -> list[ChunkRead]:
        seqs = sorted(seq for _unit_id, seq in pairs if 9 <= seq <= 12)
        return [
            ChunkRead(
                chunk_id=uuid4() if idx >= len(self.chunk_ids) else self.chunk_ids[idx],
                unit_id=self.unit_id,
                processed_doc_id=self.processed_doc_id,
                sequence_order_in_unit=seq,
            )
            for idx, seq in enumerate(seqs)
        ]


def test_extract_search_patterns_handles_fiction_entities() -> None:
    patterns = extract_search_patterns("Как менялись отношения Дрейка и Кэт?")

    assert "Дрейка" in patterns
    assert "Дрейк" in patterns
    assert "Кэт" in patterns


@pytest.mark.asyncio()
async def test_pattern_search_clusters_and_reads_windows() -> None:
    unit_id = uuid4()
    processed_doc_id = uuid4()
    chunk_ids = [uuid4(), uuid4(), uuid4(), uuid4()]
    es = _FakeES(chunk_ids, unit_id)
    repo = _FakeChunkRepo(chunk_ids, unit_id, processed_doc_id)

    hits = await search_patterns(es_client=es, patterns=["дэймос"], filter_metadata=None)
    clusters = cluster_hits(hits)
    _hits, clusters2, notebook = await build_pattern_research_notebook(
        query="Кто такие дэймосы?",
        es_client=es,
        chunk_repo=repo,
        filter_metadata=None,
    )

    assert len(hits) == 2
    assert len(clusters) == 1
    assert clusters[0].sequence_start == 10
    assert clusters2
    assert notebook
    assert notebook[0].source_role == "pattern_cluster"
    assert notebook[0].chunk_ids
