# src/kirana/tests/fandom_wiki/test_pipeline_expanded_context_helpers.py

from __future__ import annotations

from uuid import UUID

from kirana.fandom_wiki.llm_schemas import (
    ChunkWikiExtractionLLMResponse,
    EntityWikiExtractionForChunk,
    WikiFactFromChunk,
)
from kirana.fandom_wiki.pipeline import (
    _all_targets_have_empty_facts,
    _facts_count_for_target_entities,
    _trim_expanded_chunk_text,
)

_eid = UUID("00000000-0000-4000-8000-000000000001")


def test_trim_expanded_respects_max_chars() -> None:
    prev = "a" * 100
    cur = "CENTER"
    nxt = "b" * 100
    out = _trim_expanded_chunk_text(prev, cur, nxt, max_chars=40)
    assert "CENTER" in out
    assert len(out) <= 40


def test_all_targets_empty_facts() -> None:
    empty = ChunkWikiExtractionLLMResponse(
        entities=[
            EntityWikiExtractionForChunk(entity_id=_eid, canonical_name="X", facts=[]),
        ],
    )
    assert _all_targets_have_empty_facts(empty, {_eid}) is True

    with_fact = ChunkWikiExtractionLLMResponse(
        entities=[
            EntityWikiExtractionForChunk(
                entity_id=_eid,
                canonical_name="X",
                facts=[WikiFactFromChunk(statement="s", evidence_quote="q")],
            ),
        ],
    )
    assert _all_targets_have_empty_facts(with_fact, {_eid}) is False


def test_facts_count_for_targets() -> None:
    resp = ChunkWikiExtractionLLMResponse(
        entities=[
            EntityWikiExtractionForChunk(
                entity_id=_eid,
                canonical_name="X",
                facts=[WikiFactFromChunk(statement="a", evidence_quote="q")],
            ),
        ],
    )
    assert _facts_count_for_target_entities(resp, {_eid}) == 1
