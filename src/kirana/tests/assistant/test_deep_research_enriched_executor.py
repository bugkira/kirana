from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from kirana.assistant.deep_research.orchestrator import DeepResearchOrchestrator
from kirana.assistant.deep_research.schemas import (
    DeepResearchModeOptions,
    Plan,
    Task,
    VerificationReport,
)


@pytest.mark.asyncio()
async def test_deep_research_executor_uses_expander_when_enabled() -> None:
    """Deep research должен использовать ту же ветку expander, что и линейный RAG."""

    class _Cfg:
        rag_add_neighbor_chunks = True
        rag_enable_query_fanout = False
        rag_enable_hyde = False

    mock_chain = AsyncMock()
    mock_chain._postprocess_config = _Cfg()
    mock_chain.llm = AsyncMock()
    mock_chain.retriever = AsyncMock()
    mock_chain.retriever.aget_relevant_documents = AsyncMock(
        return_value=[
            Document(page_content="A", metadata={"chunk_id": str(uuid4()), "score": 0.9}),
        ],
    )

    async def planner(_state):
        task = Task(
            task_id="t1",
            kind="fact_search",
            goal="g",
            search_queries=["q1"],
            expected_evidence_type="summary_ok",
            done_when="d",
        )
        return Plan(tasks=[task])

    async def reader(_state):
        return []

    async def verifier(state, _started_at):
        return VerificationReport(
            iteration=state.iteration,
            coverage={},
            evidence_sufficiency=False,
            retrieval_grade="ambiguous",
            contradictions=[],
            next_action="stop_partial",
            replan_suggestions=[],
            final_context_chunk_ids=[],
            covered_task_ids=[],
        )

    es_client = AsyncMock()
    es_client.get_chunk_texts_bulk = AsyncMock(return_value={})

    orch = DeepResearchOrchestrator(
        rag_chain=mock_chain,
        es_client=es_client,
        options=DeepResearchModeOptions(max_iterations=1),
        planner=planner,
        reader=reader,
        verifier=verifier,
        expander_deps={"chunk_repo": AsyncMock(), "es_client": AsyncMock()},
        hierarchical_context_deps=None,
    )

    with patch(
        "kirana.rag.chain.expand_and_merge_chunks",
        new=AsyncMock(side_effect=lambda docs, _cfg, **_deps: docs),
    ) as expand_mock:
        await orch.run(user_query="Q", filter_metadata=None, top_k=5, debug=False)
        assert expand_mock.await_count >= 1


@pytest.mark.asyncio()
async def test_deep_research_executor_skips_retrieval_for_blocked_tasks() -> None:
    """При depends_on дочерняя задача не вызывает retrieve в той же итерации, что родитель."""

    class _Cfg:
        rag_add_neighbor_chunks = False
        rag_enable_query_fanout = False
        rag_enable_hyde = False

    mock_chain = AsyncMock()
    mock_chain._postprocess_config = _Cfg()
    mock_chain.llm = AsyncMock()
    mock_chain.retriever = AsyncMock()

    async def planner(_state):
        t1 = Task(
            task_id="t1",
            kind="fact_search",
            goal="g1",
            search_queries=["q1"],
            depends_on=[],
            expected_evidence_type="summary_ok",
            done_when="d",
        )
        t2 = Task(
            task_id="t2",
            kind="fact_search",
            goal="g2",
            search_queries=["q2"],
            depends_on=["t1"],
            expected_evidence_type="summary_ok",
            done_when="d",
        )
        return Plan(tasks=[t1, t2])

    async def reader(_state):
        return []

    async def verifier(state, _started_at):
        return VerificationReport(
            iteration=state.iteration,
            coverage={},
            evidence_sufficiency=False,
            retrieval_grade="ambiguous",
            contradictions=[],
            next_action="stop_partial",
            replan_suggestions=[],
            final_context_chunk_ids=[],
            covered_task_ids=[],
        )

    es_client = AsyncMock()
    es_client.get_chunk_texts_bulk = AsyncMock(return_value={})

    orch = DeepResearchOrchestrator(
        rag_chain=mock_chain,
        es_client=es_client,
        options=DeepResearchModeOptions(max_iterations=1),
        planner=planner,
        reader=reader,
        verifier=verifier,
        expander_deps=None,
        hierarchical_context_deps=None,
    )

    retrieve_calls: list[str] = []

    async def fake_retrieve(*, base_query: str, **kwargs):
        retrieve_calls.append(base_query)
        return (
            [Document(page_content="x", metadata={"chunk_id": str(uuid4())})],
            {},
        )

    with patch(
        "kirana.assistant.deep_research.orchestrator.retrieve_enriched_documents",
        new=AsyncMock(side_effect=fake_retrieve),
    ):
        result = await orch.run(user_query="Q", filter_metadata=None, top_k=5, debug=True)

    assert retrieve_calls == ["Q", "q1"]
    assert result["deep_research_baseline_digest"]["chunk_ids"]
    assert result["deep_research_aspect_plan"]["aspects"]
    assert result["deep_research_value_report"]["baseline_chunk_ids"]


@pytest.mark.asyncio()
async def test_deep_research_runs_pattern_first_before_semantic_loop() -> None:
    class _Cfg:
        rag_add_neighbor_chunks = False
        rag_enable_query_fanout = False
        rag_enable_hyde = False

    cid = uuid4()
    unit_id = uuid4()
    mock_chain = AsyncMock()
    mock_chain._postprocess_config = _Cfg()
    mock_chain.llm = AsyncMock()
    mock_chain.retriever = AsyncMock()

    async def planner(_state):
        return Plan(
            tasks=[
                Task(
                    task_id="t1",
                    kind="fact_search",
                    goal="g",
                    search_queries=["q1"],
                    expected_evidence_type="summary_ok",
                    done_when="d",
                ),
            ],
        )

    async def reader(_state):
        return []

    async def verifier(state, _started_at):
        return VerificationReport(
            iteration=state.iteration,
            coverage={},
            evidence_sufficiency=False,
            retrieval_grade="ambiguous",
            next_action="stop_partial",
            replan_suggestions=[],
            final_context_chunk_ids=[],
            covered_task_ids=[],
        )

    es_client = AsyncMock()
    es_client.search_chunk_patterns = AsyncMock(
        return_value=[
            {
                "pattern": "Дрейк",
                "chunk_id": str(cid),
                "score": 3.0,
                "matched_field": "text_content_original",
                "preview": "Дрейк",
                "metadata": {
                    "chunk_id": str(cid),
                    "unit_id": str(unit_id),
                    "sequence_order_in_unit": 1,
                },
            },
        ],
    )
    es_client.get_chunk_texts_bulk = AsyncMock(return_value={cid: "Дрейк появился в сцене."})
    chunk_repo = AsyncMock()
    chunk_repo.get_chunks_by_unit_sequence_pairs = AsyncMock(return_value=[])

    async def fake_retrieve(*, base_query: str, **kwargs):
        return ([Document(page_content="x", metadata={"chunk_id": str(uuid4())})], {})

    orch = DeepResearchOrchestrator(
        rag_chain=mock_chain,
        es_client=es_client,
        options=DeepResearchModeOptions(max_iterations=1),
        planner=planner,
        reader=reader,
        verifier=verifier,
        expander_deps={"chunk_repo": chunk_repo},
        hierarchical_context_deps=None,
    )

    with (
        patch(
            "kirana.assistant.deep_research.orchestrator.retrieve_enriched_documents",
            new=AsyncMock(side_effect=fake_retrieve),
        ),
        patch(
            "kirana.assistant.deep_research.orchestrator._run_synthesizer",
            new=AsyncMock(return_value={"status": "ok", "answer": "ok", "sources": []}),
        ),
    ):
        result = await orch.run(user_query="Расскажи о Дрейке", filter_metadata=None, top_k=5, debug=True)

    assert es_client.search_chunk_patterns.await_count >= 1
    assert result["deep_research_pattern_hits"]
    assert result["deep_research_corpus_clusters"]
    assert result["deep_research_notebook"]

