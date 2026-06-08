# src/kirana/tests/fandom_wiki/test_evidence_quotes.py

from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.evidence_quotes import (
    backfill_claim_evidence_quotes_from_phase_a,
    strip_invalid_quote_facts,
)
from kirana.fandom_wiki.llm_schemas import (
    ChunkWikiExtractionLLMResponse,
    EntityWikiExtractionForChunk,
    WikiFactFromChunk,
)
from kirana.fandom_wiki.schemas import SourcedClaim


def test_strip_invalid_quote_facts_drops_bad_quote() -> None:
    eid = uuid4()
    chunk = "Иван ушёл домой рано."
    resp = ChunkWikiExtractionLLMResponse(
        entities=[
            EntityWikiExtractionForChunk(
                entity_id=eid,
                canonical_name="Иван",
                facts=[
                    WikiFactFromChunk(
                        statement="Иван ушёл.",
                        evidence_quote="нет такой цитаты",
                    ),
                    WikiFactFromChunk(
                        statement="Ушёл рано.",
                        evidence_quote="ушёл домой",
                    ),
                ],
            ),
        ],
    )
    dropped = strip_invalid_quote_facts(chunk, resp)
    assert dropped == 1
    assert len(resp.entities[0].facts) == 1
    assert resp.entities[0].facts[0].evidence_quote == "ушёл домой"


def test_backfill_claim_evidence_quotes_from_phase_a() -> None:
    cid = uuid4()
    chunk_text = "Она жила в комнате за лестницей."
    claims = [
        SourcedClaim(
            text="Жила в комнате.",
            evidence_chunk_ids=[cid],
            evidence_quotes=[],
        ),
    ]
    items = [
        {
            "chunk_id": str(cid),
            "facts": [
                {
                    "statement": "Жила в комнате.",
                    "evidence_quote": "жила в комнате за лестницей",
                },
            ],
        },
    ]
    out = backfill_claim_evidence_quotes_from_phase_a(
        claims,
        entity_serialized_items=items,
        chunk_text_by_id={cid: chunk_text},
    )
    assert len(out) == 1
    assert out[0].evidence_quotes == ["жила в комнате за лестницей"]


def test_backfill_skips_when_quotes_already_set() -> None:
    cid = uuid4()
    claims = [
        SourcedClaim(
            text="x",
            evidence_chunk_ids=[cid],
            evidence_quotes=["уже есть"],
        ),
    ]
    out = backfill_claim_evidence_quotes_from_phase_a(
        claims,
        entity_serialized_items=[{"chunk_id": str(cid), "facts": [{"evidence_quote": "другое"}]}],
        chunk_text_by_id={cid: "другое"},
    )
    assert out[0].evidence_quotes == ["уже есть"]
