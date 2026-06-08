# src/kirana/tests/fandom_wiki/test_llm_calls_phase_prompts.py
"""Phase A/B/C передают выбранные system-промпты в structured-вызов."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest

from kirana.config import settings
from kirana.fandom_wiki.llm import calls as calls_mod
from kirana.fandom_wiki.llm.prompts import system_prompts_for_profile
from kirana.fandom_wiki.llm_schemas import (
    CharacterDraftBuildResponse,
    CharacterDraftStructurePlanResponse,
    ChunkWikiExtractionLLMResponse,
    InfoboxFinalLLMResponse,
    LeadFinalLLMResponse,
    MergedClaimsPackage,
    PlannedSectionNode,
    SectionBodyLLMResponse,
)
from kirana.fandom_wiki.schemas import SourcedClaim


@pytest.mark.asyncio
async def test_extract_chunk_wiki_facts_llm_passes_narrative_phase_a(monkeypatch: pytest.MonkeyPatch) -> None:
    last_system: list[str] = []

    async def fake_invoke(
        llm: Any,
        schema: type[Any],
        *,
        system: str,
        human: str,
        context: str,
    ) -> Any:
        last_system.append(system)
        return ChunkWikiExtractionLLMResponse(entities=[])

    monkeypatch.setattr(calls_mod, "_invoke_structured", fake_invoke)
    narrative = system_prompts_for_profile("narrative")
    doc_id = UUID("00000000-0000-4000-8000-000000000001")
    chunk_id = UUID("00000000-0000-4000-8000-000000000002")
    await calls_mod.extract_chunk_wiki_facts_llm(
        llm=object(),
        chunk_text="x",
        chunk_id=chunk_id,
        processed_doc_id=doc_id,
        target_entities=[],
        phase_prompts=narrative,
    )
    assert last_system == [narrative.phase_a]


@pytest.mark.asyncio
async def test_merge_entity_claims_llm_defaults_to_encyclopedia_when_prompts_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    last_system: list[str] = []

    async def fake_invoke(
        llm: Any,
        schema: type[Any],
        *,
        system: str,
        human: str,
        context: str,
    ) -> Any:
        last_system.append(system)
        return MergedClaimsPackage(claims=[])

    monkeypatch.setattr(calls_mod, "_invoke_structured", fake_invoke)
    enc = system_prompts_for_profile("encyclopedia")
    doc_id = UUID("00000000-0000-4000-8000-000000000003")
    eid = UUID("00000000-0000-4000-8000-000000000004")
    await calls_mod.merge_entity_claims_llm(
        llm=object(),
        processed_doc_id=doc_id,
        entity_id=eid,
        canonical_name="X",
        serialized_facts="[]",
        phase_prompts=None,
    )
    assert last_system == [enc.phase_b]


@pytest.mark.asyncio
async def test_build_character_draft_llm_passes_narrative_phase_c(monkeypatch: pytest.MonkeyPatch) -> None:
    from kirana.fandom_wiki.schemas import FandomCharacterArticleDraft

    last_system: list[str] = []

    async def fake_invoke(
        llm: Any,
        schema: type[Any],
        *,
        system: str,
        human: str,
        context: str,
    ) -> Any:
        last_system.append(system)
        draft = FandomCharacterArticleDraft(character_title="T")
        return CharacterDraftBuildResponse(draft=draft)

    monkeypatch.setattr(calls_mod, "_invoke_structured", fake_invoke)
    monkeypatch.setattr(settings, "fandom_wiki_phase_c_mode", "monolithic", raising=False)
    narrative = system_prompts_for_profile("narrative")
    doc_id = UUID("00000000-0000-4000-8000-000000000005")
    eid = UUID("00000000-0000-4000-8000-000000000006")
    await calls_mod.build_character_draft_llm(
        llm=object(),
        processed_doc_id=doc_id,
        entity_id=eid,
        canonical_name="Z",
        claims=[SourcedClaim(text="a")],
        phase_prompts=narrative,
    )
    assert last_system == [narrative.phase_c]


@pytest.mark.asyncio
async def test_build_character_draft_llm_monolithic_includes_conflict_notes_in_human(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kirana.fandom_wiki.schemas import FandomCharacterArticleDraft

    last_human: list[str] = []

    async def fake_invoke(
        llm: Any,
        schema: type[Any],
        *,
        system: str,
        human: str,
        context: str,
    ) -> Any:
        last_human.append(human)
        return CharacterDraftBuildResponse(draft=FandomCharacterArticleDraft(character_title="T"))

    monkeypatch.setattr(calls_mod, "_invoke_structured", fake_invoke)
    monkeypatch.setattr(settings, "fandom_wiki_phase_c_mode", "monolithic", raising=False)
    doc_id = UUID("00000000-0000-4000-8000-000000000009")
    eid = UUID("00000000-0000-4000-8000-00000000000a")
    note = "источники расходятся по дате"
    await calls_mod.build_character_draft_llm(
        llm=object(),
        processed_doc_id=doc_id,
        entity_id=eid,
        canonical_name="Z",
        claims=[SourcedClaim(text="a")],
        phase_prompts=system_prompts_for_profile("encyclopedia"),
        conflict_notes=[note],
    )
    assert len(last_human) == 1
    assert "Примечания слияния фактов" in last_human[0]
    assert note in last_human[0]


@pytest.mark.asyncio
async def test_build_character_draft_staged_invokes_plan_section_lead_infobox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kirana.fandom_wiki.schemas import FandomCharacterArticleDraft

    last_system: list[str] = []

    async def fake_invoke(
        llm: Any,
        schema: type[Any],
        *,
        system: str,
        human: str,
        context: str,
    ) -> Any:
        last_system.append(system)
        if schema is CharacterDraftStructurePlanResponse:
            return CharacterDraftStructurePlanResponse(
                character_title="Hero",
                roots=[PlannedSectionNode(intent="biography", claim_indices=[0])],
            )
        if schema is SectionBodyLLMResponse:
            return SectionBodyLLMResponse(body_md="Тело биографии.")
        if schema is LeadFinalLLMResponse:
            return LeadFinalLLMResponse(lead="Краткий лид.")
        if schema is InfoboxFinalLLMResponse:
            return InfoboxFinalLLMResponse(infobox=None)
        if schema is CharacterDraftBuildResponse:
            return CharacterDraftBuildResponse(draft=FandomCharacterArticleDraft(character_title="x"))
        msg = f"unexpected schema {schema}"
        raise AssertionError(msg)

    monkeypatch.setattr(calls_mod, "_invoke_structured", fake_invoke)
    monkeypatch.setattr(settings, "fandom_wiki_phase_c_mode", "staged", raising=False)
    enc = system_prompts_for_profile("encyclopedia")
    doc_id = UUID("00000000-0000-4000-8000-000000000007")
    eid = UUID("00000000-0000-4000-8000-000000000008")
    out = await calls_mod.build_character_draft_llm(
        llm=object(),
        processed_doc_id=doc_id,
        entity_id=eid,
        canonical_name="Hero",
        claims=[SourcedClaim(text="факт", infobox_slot_id="age")],
        phase_prompts=enc,
        conflict_notes=["возможное противоречие"],
    )
    assert last_system == [
        enc.phase_c_structure_plan,
        enc.phase_c_section_body,
        enc.phase_c_lead_final,
        enc.phase_c_infobox_final,
    ]
    assert out.draft.lead == "Краткий лид."
    assert out.draft.sections and out.draft.sections[0].body_md == "Тело биографии."
