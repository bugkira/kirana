# src/kirana/tests/assistant/test_deep_research_geography_synthesis.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from kirana.assistant.deep_research.orchestrator import _run_synthesizer_geography
from kirana.assistant.deep_research.schemas import DeepResearchModeOptions
from kirana.world_model.geography_fundamentals import (
    GeographyFundamentalsAxes,
    GeographyFundamentalsV0,
    GeographyMacroPhysicalSketch,
)


@pytest.mark.asyncio()
async def test_run_synthesizer_geography_empty_chunks() -> None:
    rag = MagicMock()
    es = MagicMock()
    out = await _run_synthesizer_geography(
        rag_chain=rag,
        es_client=es,
        user_query="q",
        chunk_ids=[],
    )
    assert out["status"] == "context_insufficient"
    assert out["geography_fundamentals"] is None
    assert out["synthesis_kind"] == "geography_fundamentals"


@pytest.mark.asyncio()
async def test_run_synthesizer_geography_calls_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    cid = uuid4()
    es = MagicMock()
    es.get_chunk_texts_bulk = AsyncMock(return_value={cid: "На западе лежит архипелаг."})

    macro = GeographyMacroPhysicalSketch(narrative="Запад омывается морем с островами.")
    gf = GeographyFundamentalsV0(
        summary="Тестовое резюме географии.",
        macro_physical_sketch=macro,
        axes=GeographyFundamentalsAxes(),
    )

    async def fake_synth(_pile, *, llm=None):
        return gf

    monkeypatch.setattr(
        "kirana.assistant.deep_research.orchestrator.synthesize_geography_fundamentals",
        fake_synth,
    )

    rag = MagicMock()
    rag.llm = MagicMock()

    out = await _run_synthesizer_geography(
        rag_chain=rag,
        es_client=es,
        user_query="Где острова?",
        chunk_ids=[cid],
    )
    assert out["status"] == "ok"
    assert out["result"] == "Тестовое резюме географии."
    assert out["geography_fundamentals"]["summary"] == "Тестовое резюме географии."
    assert out["synthesis_kind"] == "geography_fundamentals"
    assert len(out["source_documents"]) == 1


def test_deep_research_mode_options_geography_synthesis() -> None:
    o = DeepResearchModeOptions.model_validate({"synthesis": "geography_fundamentals"})
    assert o.synthesis == "geography_fundamentals"
