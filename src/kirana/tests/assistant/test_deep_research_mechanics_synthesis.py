# src/kirana/tests/assistant/test_deep_research_mechanics_synthesis.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from kirana.assistant.deep_research.orchestrator import _run_synthesizer_mechanics
from kirana.assistant.deep_research.schemas import DeepResearchModeOptions
from kirana.world_model.mechanics_fundamentals import (
    MechanicsFundamentalsAxes,
    MechanicsFundamentalsV0,
)


@pytest.mark.asyncio()
async def test_run_synthesizer_mechanics_empty_chunks() -> None:
    rag = MagicMock()
    es = MagicMock()
    out = await _run_synthesizer_mechanics(
        rag_chain=rag,
        es_client=es,
        user_query="q",
        chunk_ids=[],
    )
    assert out["status"] == "context_insufficient"
    assert out["mechanics_fundamentals"] is None
    assert out["synthesis_kind"] == "mechanics_fundamentals"


@pytest.mark.asyncio()
async def test_run_synthesizer_mechanics_calls_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    cid = uuid4()
    es = MagicMock()
    es.get_chunk_texts_bulk = AsyncMock(return_value={cid: "В мире действует мана."})

    axes = MechanicsFundamentalsAxes()
    mf = MechanicsFundamentalsV0(summary="Тестовое резюме механики.", axes=axes)

    async def fake_synth(_pile, *, llm=None):
        return mf

    monkeypatch.setattr(
        "kirana.assistant.deep_research.orchestrator.synthesize_mechanics_fundamentals",
        fake_synth,
    )

    rag = MagicMock()
    rag.llm = MagicMock()

    out = await _run_synthesizer_mechanics(
        rag_chain=rag,
        es_client=es,
        user_query="Как устроена магия?",
        chunk_ids=[cid],
    )
    assert out["status"] == "ok"
    assert out["result"] == "Тестовое резюме механики."
    assert out["mechanics_fundamentals"]["summary"] == "Тестовое резюме механики."
    assert out["synthesis_kind"] == "mechanics_fundamentals"
    assert len(out["source_documents"]) == 1


def test_deep_research_mode_options_synthesis_field() -> None:
    o = DeepResearchModeOptions.model_validate({"synthesis": "mechanics_fundamentals"})
    assert o.synthesis == "mechanics_fundamentals"
