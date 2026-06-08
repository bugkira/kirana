# tests/rag/test_retriever.py

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from qdrant_client.http import models as rest_models

from kirana.database.exceptions import DatabaseError
from kirana.rag.retriever import (
    RRF_K,
    HybridRetriever,
    _filter_metadata_for_vector_text_search,
    _resolve_chunk_text_for_candidate,
    _resolve_processed_doc_id_from_filter,
)


def _make_retriever() -> HybridRetriever:
    """Минимальный HybridRetriever для тестов _merge_candidates (без реальных клиентов)."""
    return HybridRetriever(
        vector_db_client=MagicMock(),
        es_client=MagicMock(),
        embedding_vectorizer=MagicMock(),
        qdrant_collection_name="test",
        top_k_vector=5,
        top_k_text=5,
        top_k_candidates=20,
    )


def _assert_chunk_filter_first(must_list: list) -> None:
    """Первое условие в ``must`` — object_type chunk."""
    assert must_list[0].key == "object_type"
    assert must_list[0].match.value == "chunk"


def test_build_qdrant_filter_none_is_chunk_only() -> None:
    """Без scope: только object_type=chunk."""
    for meta in (None, {}):
        f = HybridRetriever._build_qdrant_filter(meta)
        assert isinstance(f, rest_models.Filter)
        assert f.must is not None and len(f.must) == 1
        _assert_chunk_filter_first(f.must)


def test_build_qdrant_filter_single_source_id() -> None:
    """Один source_id: chunk + source_id в must."""
    sid = str(uuid4())
    f = HybridRetriever._build_qdrant_filter({"source_id": sid})
    assert isinstance(f, rest_models.Filter)
    assert f.must is not None
    assert len(f.must) == 2
    _assert_chunk_filter_first(f.must)
    assert f.must[1].key == "source_id"
    assert f.must[1].match.value == sid


def test_build_qdrant_filter_source_ids_list() -> None:
    """Несколько source_ids: chunk + вложенный Filter(should)."""
    ids = [str(uuid4()), str(uuid4())]
    f = HybridRetriever._build_qdrant_filter({"source_ids": ids})
    assert isinstance(f, rest_models.Filter)
    assert f.must is not None and len(f.must) == 2
    _assert_chunk_filter_first(f.must)
    nested = f.must[1]
    assert isinstance(nested, rest_models.Filter)
    assert nested.should is not None
    assert len(nested.should) == 2
    assert [c.key for c in nested.should] == ["source_id", "source_id"]
    assert [c.match.value for c in nested.should] == ids


def test_build_qdrant_filter_source_id_none_maps_to_chunk_only() -> None:
    """source_id: None — scope не добавляем, остаётся только chunk."""
    f = HybridRetriever._build_qdrant_filter({"source_id": None})
    assert f.must is not None and len(f.must) == 1
    _assert_chunk_filter_first(f.must)


def test_build_qdrant_filter_source_ids_empty_list_chunk_only() -> None:
    """Пустой source_ids — только chunk (OR по книгам пустой)."""
    f = HybridRetriever._build_qdrant_filter({"source_ids": []})
    assert f.must is not None and len(f.must) == 1
    _assert_chunk_filter_first(f.must)


def test_build_qdrant_filter_entity_ids_any_with_source_id() -> None:
    """source_id + entity_ids_any: chunk + scope + MatchAny по entity_ids."""
    sid = str(uuid4())
    e1, e2 = str(uuid4()), str(uuid4())
    f = HybridRetriever._build_qdrant_filter({"source_id": sid, "entity_ids_any": [e1, e2]})
    assert f.must is not None and len(f.must) == 3
    _assert_chunk_filter_first(f.must)
    assert f.must[1].key == "source_id"
    assert f.must[2].key == "entity_ids"
    assert set(f.must[2].match.any) == {e1, e2}


def test_build_qdrant_filter_entity_ids_any_only() -> None:
    """Только entity_ids_any без scope: chunk + MatchAny."""
    e1 = str(uuid4())
    f = HybridRetriever._build_qdrant_filter({"entity_ids_any": [e1]})
    assert f.must is not None and len(f.must) == 2
    _assert_chunk_filter_first(f.must)
    assert f.must[1].key == "entity_ids"


def test_build_qdrant_filter_entity_ids_all() -> None:
    """entity_ids_all: chunk + AND по каждому entity_id."""
    e1, e2 = str(uuid4()), str(uuid4())
    f = HybridRetriever._build_qdrant_filter({"entity_ids_all": [e1, e2]})
    assert f.must is not None and len(f.must) == 3
    _assert_chunk_filter_first(f.must)
    assert f.must[1].key == "entity_ids"
    assert f.must[2].key == "entity_ids"
    assert f.must[1].match.value == e1
    assert f.must[2].match.value == e2


def test_filter_metadata_for_vector_text_search_passthrough() -> None:
    fm = {"source_id": str(uuid4()), "entity_ids_any": [str(uuid4())]}
    sub = _filter_metadata_for_vector_text_search(fm)
    assert sub is not None
    assert sub.get("entity_ids_any") == fm["entity_ids_any"]


@pytest.mark.asyncio()
async def test_resolve_processed_doc_id_prefers_processed_doc_id_key() -> None:
    pd_id = uuid4()
    session = AsyncMock()
    got = await _resolve_processed_doc_id_from_filter(
        session,
        {"processed_doc_id": str(pd_id), "source_id": str(uuid4())},
    )
    assert got == pd_id
    session.execute.assert_not_awaited()


@pytest.mark.asyncio()
async def test_resolve_processed_doc_id_looks_up_source_id() -> None:
    source_id = uuid4()
    processed_doc_id = uuid4()
    result_mock = MagicMock()
    result_mock.scalar_one_or_none.return_value = processed_doc_id
    session = AsyncMock()
    session.execute = AsyncMock(return_value=result_mock)
    got = await _resolve_processed_doc_id_from_filter(
        session,
        {"source_id": str(source_id)},
    )
    assert got == processed_doc_id
    session.execute.assert_awaited_once()


@pytest.mark.asyncio()
async def test_resolve_processed_doc_id_missing_source_returns_none() -> None:
    session = AsyncMock()
    assert await _resolve_processed_doc_id_from_filter(session, None) is None
    assert await _resolve_processed_doc_id_from_filter(session, {}) is None
    session.execute.assert_not_awaited()


# --- RRF _merge_candidates ---


def test_resolve_chunk_text_prefers_es_bulk() -> None:
    cid = UUID("00000000-0000-4000-8000-000000000001")
    assert (
        _resolve_chunk_text_for_candidate(
            cid,
            {cid: "from es"},
            {"text": "from qdrant"},
        )
        == "from es"
    )


def test_resolve_chunk_text_fallback_qdrant_payload() -> None:
    cid = UUID("00000000-0000-4000-8000-000000000002")
    assert (
        _resolve_chunk_text_for_candidate(
            cid,
            {},
            {"text": "payload text"},
        )
        == "payload text"
    )


def test_resolve_chunk_text_fallback_es_hit_source() -> None:
    cid = UUID("00000000-0000-4000-8000-000000000003")
    assert (
        _resolve_chunk_text_for_candidate(
            cid,
            {},
            {"text_content_original": "es multi_match source"},
        )
        == "es multi_match source"
    )


def test_merge_candidates_both_empty() -> None:
    """Оба списка пустые → пустой результат."""
    retriever = _make_retriever()
    out = retriever._merge_candidates([], [])
    assert out == []


def test_merge_candidates_vector_only() -> None:
    """Только векторный список: скоры = 1/(k+rank), порядок сохраняется."""
    retriever = _make_retriever()
    a, b = uuid4(), uuid4()
    vector = [(a, 0.9, {"s": "v1"}), (b, 0.7, {"s": "v2"})]
    out = retriever._merge_candidates(vector, [])
    assert len(out) == 2
    assert out[0][0] == a
    assert out[1][0] == b
    assert out[0][1] == pytest.approx(1.0 / (RRF_K + 1))
    assert out[1][1] == pytest.approx(1.0 / (RRF_K + 2))
    assert out[0][2] == {"s": "v1"}
    assert out[1][2] == {"s": "v2"}


def test_merge_candidates_text_only() -> None:
    """Только текстовый список: скоры = 1/(k+rank)."""
    retriever = _make_retriever()
    a = uuid4()
    text = [(a, 15.0, {"t": 1})]
    out = retriever._merge_candidates([], text)
    assert len(out) == 1
    assert out[0][0] == a
    assert out[0][1] == pytest.approx(1.0 / (RRF_K + 1))
    assert out[0][2] == {"t": 1}


def test_merge_candidates_same_chunk_both_lists() -> None:
    """Один чанк на ранге 1 в обоих списках → один элемент, rrf = 2/(k+1)."""
    retriever = _make_retriever()
    a = uuid4()
    vector = [(a, 0.99, {"from": "vec"})]
    text = [(a, 10.0, {"from": "text"})]
    out = retriever._merge_candidates(vector, text)
    assert len(out) == 1
    assert out[0][0] == a
    expected_rrf = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 1)
    assert out[0][1] == pytest.approx(expected_rrf)
    # merged meta: vec then text, so same key "from" overwritten → "text"
    assert out[0][2]["from"] == "text"


def test_merge_candidates_two_chunks_each_list() -> None:
    """A только в векторном (ранг 1), B только в текстовом (ранг 2) — у B ниже RRF."""
    retriever = _make_retriever()
    a, b = uuid4(), uuid4()
    vector = [(a, 0.8, {"v": 1})]
    text = [(uuid4(), 3.0, {}), (b, 5.0, {"t": 2})]  # B на ранге 2 в тексте
    out = retriever._merge_candidates(vector, text)
    # Три чанка: a, b и один из text. A и первый из text имеют RRF 1/(k+1), B — 1/(k+2).
    assert len(out) == 3
    by_id = {out[i][0]: (out[i][1], out[i][2]) for i in range(3)}
    assert a in by_id
    assert b in by_id
    assert by_id[a][0] == pytest.approx(1.0 / (RRF_K + 1))
    assert by_id[b][0] == pytest.approx(1.0 / (RRF_K + 2))
    assert by_id[b][1].get("t") == 2


def test_merge_candidates_rrf_sort_order() -> None:
    """Сортировка по RRF: A(1 вектор, 5 текст) vs B(2 вектор, 2 текст)."""
    retriever = _make_retriever()
    a, b = uuid4(), uuid4()
    # A: rank_vec=1, rank_text=5 -> 1/(k+1) + 1/(k+5)
    # B: rank_vec=2, rank_text=2 -> 1/(k+2) + 1/(k+2)
    vector = [(a, 0.9, {}), (b, 0.8, {})]
    text = [
        (b, 10.0, {}),
        (a, 8.0, {}),
    ]  # B rank 1, A rank 2 in text? No: order is B then A so B=1, A=2
    # So: A rank_vec=1 rank_text=2; B rank_vec=2 rank_text=1
    # RRF_A = 1/(k+1) + 1/(k+2), RRF_B = 1/(k+2) + 1/(k+1) => equal. So order might be arbitrary.
    # Make B clearly lower: B rank 2 in both.
    text = [(a, 8.0, {}), (b, 7.0, {})]  # A rank 1 text, B rank 2 text
    # A: vec 1, text 1 -> 2/(k+1). B: vec 2, text 2 -> 2/(k+2). A > B.
    out = retriever._merge_candidates(vector, text)
    assert len(out) == 2
    assert out[0][0] == a
    assert out[1][0] == b
    rrf_a = 1.0 / (RRF_K + 1) + 1.0 / (RRF_K + 1)
    rrf_b = 1.0 / (RRF_K + 2) + 1.0 / (RRF_K + 2)
    assert out[0][1] == pytest.approx(rrf_a)
    assert out[1][1] == pytest.approx(rrf_b)


@pytest.mark.asyncio()
async def test_vector_search_skips_stale_empty_redis_cache() -> None:
    """Старые ключи Redis со значением [] не отрезают живой поиск."""
    retriever = _make_retriever()
    retriever._embedding_vectorizer.vectorize = AsyncMock(return_value={0: [0.1, 0.2]})
    point = MagicMock()
    point.id = str(uuid4())
    point.score = 0.5
    point.payload = {"text": "x"}
    retriever._vector_db_client.search = AsyncMock(return_value=MagicMock(points=[point]))

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=[])),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, _sub = await retriever._vector_search("q", filter_metadata=None)

    assert len(out) == 1
    retriever._vector_db_client.search.assert_awaited_once()
    qf = retriever._vector_db_client.search.await_args.kwargs["query_filter"]
    assert qf.must and qf.must[0].key == "object_type"
    set_cache.assert_awaited_once()


@pytest.mark.asyncio()
async def test_text_search_skips_stale_empty_redis_cache() -> None:
    retriever = _make_retriever()
    cid = uuid4()
    retriever._es_client.search_chunks = AsyncMock(return_value=[(cid, 1.0, {"t": 1})])

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=[])),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, _sub = await retriever._text_search("q", filter_metadata=None)

    assert len(out) == 1
    retriever._es_client.search_chunks.assert_awaited_once()
    set_cache.assert_awaited_once()


@pytest.mark.asyncio()
async def test_vector_search_does_not_cache_empty_points() -> None:
    """Пустой ответ Qdrant не пишется в Redis (иначе «вечный ноль» до TTL)."""
    retriever = _make_retriever()
    retriever._embedding_vectorizer.vectorize = AsyncMock(return_value={0: [0.1, 0.2]})
    retriever._vector_db_client.search = AsyncMock(return_value=MagicMock(points=[]))

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, _sub = await retriever._vector_search("test query", filter_metadata=None)

    assert out == []
    qf = retriever._vector_db_client.search.await_args.kwargs["query_filter"]
    assert qf.must and qf.must[0].key == "object_type"
    set_cache.assert_not_awaited()


@pytest.mark.asyncio()
async def test_vector_search_caches_when_points_returned() -> None:
    retriever = _make_retriever()
    cid = uuid4()
    point = MagicMock()
    point.id = str(cid)
    point.score = 0.9
    point.payload = {"text": "chunk"}
    retriever._embedding_vectorizer.vectorize = AsyncMock(return_value={0: [0.1, 0.2]})
    retriever._vector_db_client.search = AsyncMock(return_value=MagicMock(points=[point]))

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, sub = await retriever._vector_search("q", filter_metadata=None)

    assert len(out) == 1
    assert sub.get("vector_embed_ms", 0) >= 0
    assert sub.get("vector_qdrant_ms", 0) >= 0
    assert "vector_cache_redis_get_ms" in sub
    assert "vector_cache_redis_set_ms" in sub
    assert sub.get("vector_search_wall_ms", 0) >= sub.get("vector_cache_redis_set_ms", 0)
    qf = retriever._vector_db_client.search.await_args.kwargs["query_filter"]
    assert qf.must and qf.must[0].key == "object_type"
    set_cache.assert_awaited_once()


@pytest.mark.asyncio()
async def test_vector_search_preserves_embed_ms_when_qdrant_raises() -> None:
    """При ошибке Qdrant после эмбеддинга не обнуляем vector_embed_ms (иначе wall вводит в заблуждение)."""
    retriever = _make_retriever()

    async def slow_vec(**_kw: Any) -> dict[int, list[float]]:
        await asyncio.sleep(0.06)
        return {0: [0.1, 0.2]}

    retriever._embedding_vectorizer.vectorize = slow_vec
    retriever._vector_db_client.search = AsyncMock(side_effect=DatabaseError("qdrant"))

    with patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)):
        out, sub = await retriever._vector_search("q", filter_metadata=None)

    assert out == []
    assert sub.get("vector_embed_ms", 0) >= 50
    assert sub.get("vector_qdrant_ms", 0) == 0
    assert sub.get("vector_search_wall_ms", 0) >= sub.get("vector_embed_ms", 0)


@pytest.mark.asyncio()
async def test_vector_search_slow_redis_set_increases_set_metric_not_qdrant_ms() -> None:
    """Медленный set_to_cache попадает в vector_cache_redis_set_ms и wall, не в vector_qdrant_ms."""
    retriever = _make_retriever()
    retriever._embedding_vectorizer.vectorize = AsyncMock(return_value={0: [0.1, 0.2]})
    point = MagicMock()
    point.id = str(uuid4())
    point.score = 0.5
    point.payload = {"text": "x"}
    retriever._vector_db_client.search = AsyncMock(return_value=MagicMock(points=[point]))

    async def slow_set(*_a: Any, **_k: Any) -> bool:
        await asyncio.sleep(0.08)
        return True

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)),
        patch("kirana.rag.retriever.set_to_cache", new=slow_set),
    ):
        _out, sub = await retriever._vector_search("q", filter_metadata=None)

    assert sub.get("vector_qdrant_ms", 0) < 500
    assert sub.get("vector_cache_redis_set_ms", 0) >= 70
    assert sub.get("vector_search_wall_ms", 0) >= sub.get("vector_cache_redis_set_ms", 0)


@pytest.mark.asyncio()
async def test_text_search_does_not_cache_empty_hits() -> None:
    retriever = _make_retriever()
    retriever._es_client.search_chunks = AsyncMock(return_value=[])

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, _sub = await retriever._text_search("q", filter_metadata=None)

    assert out == []
    set_cache.assert_not_awaited()


@pytest.mark.asyncio()
async def test_text_search_caches_when_hits_returned() -> None:
    retriever = _make_retriever()
    cid = uuid4()
    retriever._es_client.search_chunks = AsyncMock(return_value=[(cid, 1.0, {"a": 1})])

    with (
        patch("kirana.rag.retriever.get_from_cache", new=AsyncMock(return_value=None)),
        patch("kirana.rag.retriever.set_to_cache", new=AsyncMock()) as set_cache,
    ):
        out, sub = await retriever._text_search("q", filter_metadata=None)

    assert len(out) == 1
    assert sub.get("text_es_ms", 0) >= 0
    set_cache.assert_awaited_once()


@pytest.mark.asyncio()
async def test_fanout_retrieval_reranks_by_rerank_query_and_sets_fanout_metadata() -> None:
    retriever = _make_retriever()
    # Подменяем internal searches, чтобы не трогать реальные клиенты/кэш.
    a, b = uuid4(), uuid4()
    _vt = {"vector_embed_ms": 0, "vector_qdrant_ms": 0, "vector_cached": 0}
    _tt = {"text_es_ms": 0, "text_cached": 0}
    retriever._vector_search = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            ([(a, 0.9, {"v": 1})], _vt),
            ([(b, 0.8, {"v": 2})], _vt),
        ],
    )
    retriever._text_search = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            ([(b, 10.0, {"t": 1})], _tt),
            ([(a, 9.0, {"t": 2})], _tt),
        ],
    )
    # Тексты чанков из ES bulk
    with patch(
        "kirana.rag.retriever.fetch_chunk_texts_bulk",
        new=AsyncMock(return_value={a: "text A", b: "text B"}),
    ):
        mock_reranker = MagicMock()
        mock_reranker.rank = AsyncMock(return_value=[(1, 0.99), (0, 0.11)])
        retriever._reranker = mock_reranker
        docs = await retriever.aget_relevant_documents_fanout(
            ["q0", "q1"],
            top_k=2,
            pool_max_candidates=10,
            rerank_query="ORIGINAL",
        )

    mock_reranker.rank.assert_awaited_once()
    assert mock_reranker.rank.await_args.args[0] == "ORIGINAL"
    assert len(docs) == 2
    assert docs[0].metadata["fanout"] is True
    assert docs[0].metadata["fanout_projections"] == 2
    bd = docs[0].metadata["_retriever_timings_ms"].get("fanout_projection_breakdown")
    assert isinstance(bd, list) and len(bd) == 2
    assert bd[0]["index"] == 0 and bd[0]["query_preview"] == "q0"
    assert bd[1]["index"] == 1 and bd[1]["query_preview"] == "q1"
@pytest.mark.asyncio()
async def test_fanout_at_max_wall_timings_match_slowest_projection_leg() -> None:
    """max(embed) и max(wall) могут быть с разных проекций; at_max_wall_* — одна нога."""
    retriever = _make_retriever()
    a = uuid4()
    slow_wall_leg = {
        "vector_embed_ms": 10,
        "vector_qdrant_ms": 5,
        "vector_cached": 0,
        "vector_cache_redis_get_ms": 1,
        "vector_cache_redis_set_ms": 0,
        "vector_search_wall_ms": 50_000,
    }
    high_embed_leg = {
        "vector_embed_ms": 999,
        "vector_qdrant_ms": 1,
        "vector_cached": 0,
        "vector_cache_redis_get_ms": 2,
        "vector_cache_redis_set_ms": 0,
        "vector_search_wall_ms": 100,
    }
    retriever._vector_search = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            ([(a, 1.0, {})], slow_wall_leg),
            ([(a, 0.5, {})], high_embed_leg),
        ],
    )
    _tt = {
        "text_es_ms": 0,
        "text_cached": 0,
        "text_cache_redis_get_ms": 0,
        "text_cache_redis_set_ms": 0,
        "text_search_wall_ms": 0,
    }
    retriever._text_search = AsyncMock(  # type: ignore[method-assign]
        side_effect=[([], _tt), ([], _tt)],
    )
    with patch(
        "kirana.rag.retriever.fetch_chunk_texts_bulk",
        new=AsyncMock(return_value={a: "text A"}),
    ):
        retriever._reranker = None
        docs = await retriever.aget_relevant_documents_fanout(
            ["q0", "q1"],
            top_k=1,
            pool_max_candidates=5,
        )
    t = docs[0].metadata["_retriever_timings_ms"]
    assert t["fanout_vector_embed_max_ms"] == 999
    assert t["fanout_vector_search_wall_max_ms"] == 50_000
    assert t["fanout_vector_at_max_wall_embed_ms"] == 10
    assert t["fanout_vector_at_max_wall_qdrant_ms"] == 5
    assert t["fanout_vector_at_max_wall_redis_get_ms"] == 1
    assert t["fanout_vector_at_max_wall_accounted_ms"] == 16
    assert t["fanout_vector_at_max_wall_residual_ms"] == 50_000 - 16


def test_dedupe_graph_chunks_by_relation_keeps_best_score() -> None:
    a, b = uuid4(), uuid4()
    rel = "rel-1"
    rows = [
        (a, 0.2, {"graph_relation_id": rel}),
        (b, 0.9, {"graph_relation_id": rel}),
    ]
    out = HybridRetriever._dedupe_graph_chunks_by_relation(rows)
    assert len(out) == 1
    assert out[0][0] == b


def test_promote_graph_slots_in_candidates() -> None:
    a, b, c = uuid4(), uuid4(), uuid4()
    candidates = [(a, 1.0, {}), (b, 0.9, {}), (c, 0.8, {})]
    graph = [(c, 0.1, {"graph_relation_id": "g1"}), (b, 0.2, {"graph_relation_id": "g2"})]
    merged = HybridRetriever._promote_graph_slots_in_candidates(candidates, graph, min_slots=2)
    assert [x[0] for x in merged[:2]] == [b, c]
    assert merged[2][0] == a