# tests/rag/test_context_expander.py
# Unit tests for expand_and_merge_chunks: collapse, metadata, dedup.

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from kirana.rag.context_expander import expand_and_merge_chunks


def _make_config(add_neighbors=True, k=1, max_tokens=None):
    cfg = MagicMock()
    cfg.rag_add_neighbor_chunks = add_neighbors
    cfg.rag_neighbor_chunks_per_side = k
    cfg.rag_max_context_tokens = max_tokens
    return cfg


@pytest.mark.asyncio()
async def test_expand_disabled_returns_unchanged() -> None:
    """При rag_add_neighbor_chunks=False возвращаются те же документы."""
    docs = [
        Document(
            page_content="A",
            metadata={
                "chunk_id": str(uuid4()),
                "unit_id": str(uuid4()),
                "sequence_order_in_unit": 0,
            },
        ),
    ]
    result = await expand_and_merge_chunks(
        docs, _make_config(add_neighbors=False), chunk_repo=MagicMock(), es_client=MagicMock()
    )
    assert result is docs
    assert len(result) == 1


@pytest.mark.asyncio()
async def test_expand_empty_docs_returns_empty() -> None:
    """Пустой список документов — возвращается пустой список."""
    result = await expand_and_merge_chunks(
        [], _make_config(), chunk_repo=MagicMock(), es_client=MagicMock()
    )
    assert result == []


@pytest.mark.asyncio()
async def test_collapse_continuous_seqs_one_doc() -> None:
    """Непрерывные seq (1,2,3) в одном юните → один merged Document с chunk_ids и base_chunk_ids."""
    unit_id = uuid4()
    cid1, cid2, cid3 = uuid4(), uuid4(), uuid4()
    source_docs = [
        Document(
            page_content="hit",
            metadata={
                "chunk_id": str(cid2),
                "unit_id": str(unit_id),
                "sequence_order_in_unit": 2,
                "score": 0.9,
            },
        ),
    ]
    chunk_repo = MagicMock()
    chunk_repo.get_chunks_by_unit_sequence_pairs = AsyncMock(
        return_value=[
            MagicMock(chunk_id=cid1, unit_id=unit_id, sequence_order_in_unit=1),
            MagicMock(chunk_id=cid2, unit_id=unit_id, sequence_order_in_unit=2),
            MagicMock(chunk_id=cid3, unit_id=unit_id, sequence_order_in_unit=3),
        ]
    )
    es_client = MagicMock()
    es_client.get_chunk_text = AsyncMock(
        side_effect=lambda *, chunk_id: {
            cid1: "text1",
            cid2: "text2",
            cid3: "text3",
        }.get(chunk_id, "")
    )

    result = await expand_and_merge_chunks(
        source_docs, _make_config(k=1), chunk_repo=chunk_repo, es_client=es_client
    )

    assert len(result) == 1
    doc = result[0]
    assert "text1" in doc.page_content
    assert "text2" in doc.page_content
    assert "text3" in doc.page_content
    assert doc.metadata.get("chunk_ids") == [str(cid1), str(cid2), str(cid3)]
    assert str(cid2) in doc.metadata.get("base_chunk_ids", [])
    assert doc.metadata.get("score") == 0.9
    assert doc.metadata.get("context_tier") == "B"
    assert doc.metadata.get("context_tier_detail") == "B_neighbors"


@pytest.mark.asyncio()
async def test_gap_two_clusters_two_docs() -> None:
    """Разрыв в seq (1,2 и 5,6) → два merged Document."""
    unit_id = uuid4()
    cid1, cid2, cid5, cid6 = uuid4(), uuid4(), uuid4(), uuid4()
    source_docs = [
        Document(
            page_content="hit1",
            metadata={
                "chunk_id": str(cid1),
                "unit_id": str(unit_id),
                "sequence_order_in_unit": 1,
                "score": 0.8,
            },
        ),
        Document(
            page_content="hit2",
            metadata={
                "chunk_id": str(cid5),
                "unit_id": str(unit_id),
                "sequence_order_in_unit": 5,
                "score": 0.7,
            },
        ),
    ]
    chunk_repo = MagicMock()
    chunk_repo.get_chunks_by_unit_sequence_pairs = AsyncMock(
        return_value=[
            MagicMock(chunk_id=cid1, unit_id=unit_id, sequence_order_in_unit=1),
            MagicMock(chunk_id=cid2, unit_id=unit_id, sequence_order_in_unit=2),
            MagicMock(chunk_id=cid5, unit_id=unit_id, sequence_order_in_unit=5),
            MagicMock(chunk_id=cid6, unit_id=unit_id, sequence_order_in_unit=6),
        ]
    )
    texts = {cid1: "a1", cid2: "a2", cid5: "b5", cid6: "b6"}
    es_client = MagicMock()
    es_client.get_chunk_text = AsyncMock(side_effect=lambda *, chunk_id: texts.get(chunk_id, ""))

    result = await expand_and_merge_chunks(
        source_docs, _make_config(k=1), chunk_repo=chunk_repo, es_client=es_client
    )

    assert len(result) == 2
    contents = [d.page_content for d in result]
    assert any("a1" in c and "a2" in c for c in contents)
    assert any("b5" in c and "b6" in c for c in contents)
    chunk_ids_per_doc = [d.metadata.get("chunk_ids", []) for d in result]
    assert [str(cid1), str(cid2)] in chunk_ids_per_doc
    assert [str(cid5), str(cid6)] in chunk_ids_per_doc


@pytest.mark.asyncio()
async def test_dedup_two_hits_same_unit_one_merged() -> None:
    """Два хита из одного юнита с пересечением соседей (seq 2 и 3, K=1) → один merged doc."""
    unit_id = uuid4()
    cid1, cid2, cid3 = uuid4(), uuid4(), uuid4()
    source_docs = [
        Document(
            page_content="x",
            metadata={
                "chunk_id": str(cid2),
                "unit_id": str(unit_id),
                "sequence_order_in_unit": 2,
                "score": 0.95,
            },
        ),
        Document(
            page_content="y",
            metadata={
                "chunk_id": str(cid3),
                "unit_id": str(unit_id),
                "sequence_order_in_unit": 3,
                "score": 0.85,
            },
        ),
    ]
    chunk_repo = MagicMock()
    chunk_repo.get_chunks_by_unit_sequence_pairs = AsyncMock(
        return_value=[
            MagicMock(chunk_id=cid1, unit_id=unit_id, sequence_order_in_unit=1),
            MagicMock(chunk_id=cid2, unit_id=unit_id, sequence_order_in_unit=2),
            MagicMock(chunk_id=cid3, unit_id=unit_id, sequence_order_in_unit=3),
        ]
    )
    texts = {cid1: "t1", cid2: "t2", cid3: "t3"}
    es_client = MagicMock()
    es_client.get_chunk_text = AsyncMock(side_effect=lambda *, chunk_id: texts.get(chunk_id, ""))

    result = await expand_and_merge_chunks(
        source_docs, _make_config(k=1), chunk_repo=chunk_repo, es_client=es_client
    )

    assert len(result) == 1
    assert "t1" in result[0].page_content
    assert "t2" in result[0].page_content
    assert "t3" in result[0].page_content
    base = result[0].metadata.get("base_chunk_ids", [])
    assert str(cid2) in base
    assert str(cid3) in base


@pytest.mark.asyncio()
async def test_token_limit_trims_tail() -> None:
    """При rag_max_context_tokens обрезается хвост списка merged_docs (целые фрагменты)."""
    unit_a, unit_b = uuid4(), uuid4()
    ca, cb = uuid4(), uuid4()
    source_docs = [
        Document(
            page_content="short",
            metadata={
                "chunk_id": str(ca),
                "unit_id": str(unit_a),
                "sequence_order_in_unit": 0,
                "score": 0.9,
            },
        ),
        Document(
            page_content="short",
            metadata={
                "chunk_id": str(cb),
                "unit_id": str(unit_b),
                "sequence_order_in_unit": 0,
                "score": 0.8,
            },
        ),
    ]
    chunk_repo = MagicMock()
    chunk_repo.get_chunks_by_unit_sequence_pairs = AsyncMock(
        return_value=[
            MagicMock(chunk_id=ca, unit_id=unit_a, sequence_order_in_unit=0),
            MagicMock(chunk_id=cb, unit_id=unit_b, sequence_order_in_unit=0),
        ]
    )
    es_client = MagicMock()
    es_client.get_chunk_text = AsyncMock(return_value="x" * 100)

    result = await expand_and_merge_chunks(
        source_docs,
        _make_config(k=0, max_tokens=10),
        chunk_repo=chunk_repo,
        es_client=es_client,
    )
    assert len(result) >= 1
    assert all(d.metadata.get("context_tier") == "B" for d in result)
    assert all(d.metadata.get("context_tier_detail") == "B_neighbors" for d in result)
    total_chars = sum(len(d.page_content) for d in result)
    assert total_chars // 4 <= 30
