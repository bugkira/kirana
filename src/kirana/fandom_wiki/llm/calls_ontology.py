# src/kirana/fandom_wiki/llm/calls_ontology.py
"""Structured LLM для O0/O1 онтологии документа."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models import BaseLanguageModel

from kirana.fandom_wiki.llm.calls import invoke_structured_llm
from kirana.fandom_wiki.ontology_llm_trace import save_ontology_llm_trace
from kirana.fandom_wiki.llm.prompts_ontology import SYSTEM_O0, SYSTEM_O1, SYSTEM_O1_SEMANTIC
from kirana.fandom_wiki.ontology_llm_schemas import (
    DocumentOntologyMergeLLMResponse,
    EntityOntologySchemaLLMResponse,
)
from kirana.fandom_wiki.ontology_schemas import EntityOntologySchema


async def propose_entity_schema_o0_llm(
    llm: BaseLanguageModel[Any],
    *,
    canonical_name: str,
    entity_type: str,
    excerpt: str,
    mention_count: int,
    wiki_claims_block: str = "",
) -> EntityOntologySchemaLLMResponse:
    wiki_part = f"\n\n{wiki_claims_block}" if wiki_claims_block.strip() else ""
    human = (
        f"Персонаж: {canonical_name}\n"
        f"Тип сущности (NER): {entity_type}\n"
        f"Число упоминаний в документе: {mention_count}\n\n"
        f"Фрагменты текста (для оценки уместных слотов; не извлекай биографию заново):\n"
        f"---\n{excerpt}\n---"
        f"{wiki_part}\n"
    )
    out = await invoke_structured_llm(
        llm,
        EntityOntologySchemaLLMResponse,
        system=SYSTEM_O0,
        human=human,
        context="ontology.o0",
    )
    save_ontology_llm_trace(
        stage=f"ontology.o0.{canonical_name}",
        system=SYSTEM_O0,
        human=human,
        response=out,
        extra={"canonical_name": canonical_name, "mention_count": mention_count},
    )
    return out


async def merge_ontology_o1_llm(
    llm: BaseLanguageModel[Any],
    *,
    frequency_draft: dict[str, Any],
    entity_names: list[str],
    o0_inventory: str | None = None,
    use_semantic_prompt: bool = False,
) -> DocumentOntologyMergeLLMResponse:
    names = ", ".join(entity_names[:40])
    if use_semantic_prompt and o0_inventory:
        freq_hint = json.dumps(frequency_draft, ensure_ascii=False, indent=0)[:20_000]
        human = (
            f"{o0_inventory}\n\n"
            "Частоты выше — только подсказка, tier назначай по **смыслу** (ядро книги vs уникальные), "
            "не копируй пороги автоматически.\n\n"
            f"Персонажи ({len(entity_names)}): {names}\n"
            f"Частотный черновик (JSON, опционально):\n{freq_hint}\n"
        )
        system = SYSTEM_O1_SEMANTIC
        ctx = "ontology.o1.semantic"
    else:
        payload = json.dumps(frequency_draft, ensure_ascii=False, indent=0)[:80_000]
        human = (
            "Частотный черновик (JSON):\n"
            f"{payload}\n\n"
            f"Персонажи в O0 ({len(entity_names)}): {names}\n"
        )
        system = SYSTEM_O1
        ctx = "ontology.o1"
    out = await invoke_structured_llm(
        llm,
        DocumentOntologyMergeLLMResponse,
        system=system,
        human=human,
        context=ctx,
    )
    save_ontology_llm_trace(
        stage="ontology.o1.semantic" if use_semantic_prompt else "ontology.o1",
        system=system,
        human=human,
        response=out,
        extra={"entity_names": entity_names[:20]},
    )
    return out


def llm_response_to_entity_schema(
    entity_id: Any,
    canonical_name: str,
    resp: EntityOntologySchemaLLMResponse,
    *,
    mention_count: int,
    excerpt_chars: int,
    wiki_claim_count: int = 0,
) -> EntityOntologySchema:
    from uuid import UUID

    return EntityOntologySchema(
        entity_id=UUID(str(entity_id)),
        canonical_name=canonical_name,
        attribute_slots=resp.attribute_slots,
        relation_kinds=resp.relation_kinds,
        avoid_slots=resp.avoid_slots,
        source_mention_count=mention_count,
        source_chunk_excerpt_chars=excerpt_chars,
        source_wiki_claim_count=wiki_claim_count,
    )
