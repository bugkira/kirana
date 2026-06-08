# src/kirana/tests/fandom_wiki/test_llm_schemas.py

from __future__ import annotations

from uuid import uuid4

from kirana.fandom_wiki.llm.calls import split_fact_batches
from kirana.fandom_wiki.llm_schemas import (
    CharacterDraftBuildResponse,
    ChunkWikiExtractionLLMResponse,
    EntityWikiExtractionForChunk,
    FANDOM_WIKI_LLM_SCHEMA_VERSION,
    MergedClaimsPackage,
    WikiFactFromChunk,
)
from kirana.fandom_wiki.schemas import FandomCharacterArticleDraft, SourcedClaim


def test_fandom_wiki_llm_schema_version_defined() -> None:
    assert FANDOM_WIKI_LLM_SCHEMA_VERSION == "1"


def test_chunk_wiki_extraction_roundtrip() -> None:
    eid = uuid4()
    raw = ChunkWikiExtractionLLMResponse(
        entities=[
            EntityWikiExtractionForChunk(
                entity_id=eid,
                canonical_name="Герой",
                facts=[
                    WikiFactFromChunk(
                        statement="Герой вошёл в комнату.",
                        evidence_quote="вошёл в комнату",
                        section_intent="biography",
                        infobox_slot_id=None,
                        confidence=0.9,
                        ambiguity_note=None,
                    ),
                ],
            ),
        ],
        other_mentioned_names=["Стражник"],
    )
    restored = ChunkWikiExtractionLLMResponse.model_validate_json(raw.model_dump_json())
    assert restored.entities[0].entity_id == eid
    assert restored.other_mentioned_names == ["Стражник"]


def test_merged_claims_package_roundtrip() -> None:
    cid = uuid4()
    pkg = MergedClaimsPackage(
        claims=[
            SourcedClaim(
                text="Факт один.",
                evidence_chunk_ids=[cid],
                section_intent="biography",
            ),
        ],
        merge_rationale="Объединены повторы.",
        conflict_notes=[],
        discarded_redundant_fact_indices=[2],
    )
    restored = MergedClaimsPackage.model_validate_json(pkg.model_dump_json())
    assert len(restored.claims) == 1
    assert restored.claims[0].evidence_chunk_ids == [cid]


def test_split_fact_batches_respects_max_chars() -> None:
    items = [{"a": "x" * 50} for _ in range(5)]
    batches = split_fact_batches(items, max_chars=120)
    assert len(batches) >= 2
    assert sum(len(b) for b in batches) == 5


def test_character_draft_build_response_roundtrip() -> None:
    eid = uuid4()
    doc_id = uuid4()
    resp = CharacterDraftBuildResponse(
        draft=FandomCharacterArticleDraft(
            character_title="Герой",
            entity_id=eid,
            processed_doc_id=doc_id,
            lead="Кратко.",
        ),
        build_notes="ok",
    )
    restored = CharacterDraftBuildResponse.model_validate_json(resp.model_dump_json())
    assert restored.draft.character_title == "Герой"
    assert restored.draft.entity_id == eid
