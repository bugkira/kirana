# src/kirana/fandom_wiki/llm/calls.py
"""Вызовы LLM со structured output для фаз A/B/C."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import Any, TypeVar
from uuid import UUID

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import HumanMessage, SystemMessage
from openai import RateLimitError
from pydantic import BaseModel, ValidationError

from kirana.config import settings
from kirana.core.metrics import inc_llm_request
from kirana.fandom_wiki.llm.phase_c_staged import (
    dedupe_plan_claim_indices_first_wins,
    flatten_sections_for_lead_context,
    merge_unassigned_claim_indices,
    normalize_plan_intents,
    planned_sections_to_article_nodes,
)
from kirana.fandom_wiki.llm.prompts import WikiPhaseSystemPrompts, system_prompts_for_profile
from kirana.fandom_wiki.llm_schemas import (
    CharacterDraftBuildResponse,
    CharacterDraftStructurePlanResponse,
    ChunkWikiExtractionLLMResponse,
    InfoboxFinalLLMResponse,
    LeadFinalLLMResponse,
    MergedClaimsPackage,
    PlannedSectionNode,
    SectionBodyLLMResponse,
    WikiFactFromChunk,
)
from kirana.fandom_wiki.schemas import (
    FANDOM_WIKI_SCHEMA_VERSION,
    FandomCharacterArticleDraft,
    SourcedClaim,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _strip_markdown_json_fence(text: str) -> str:
    """Убирает обёртку ```json ... ``` если шлюз вернул markdown вместо чистого JSON."""
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _bind_structured_llm(llm: BaseLanguageModel[Any], schema: type[T]) -> Any:
    """OpenAI json_schema + strict; при несовместимости LangChain — fallback без strict."""
    use_strict = getattr(settings, "fandom_wiki_structured_json_schema_strict", True)
    if use_strict:
        try:
            return llm.with_structured_output(
                schema,
                method="json_schema",
                strict=True,
            )
        except TypeError:
            logger.debug(
                "with_structured_output(json_schema, strict=True) недоступен для %s, fallback",
                schema.__name__,
            )
    return llm.with_structured_output(schema)


def _coerce_structured_result(out: Any, schema: type[T]) -> T:
    if isinstance(out, schema):
        return out
    if isinstance(out, dict):
        return schema.model_validate(out)
    if isinstance(out, str):
        return schema.model_validate_json(_strip_markdown_json_fence(out))
    msg = f"Unexpected structured output type: {type(out)}"
    raise TypeError(msg)


def _phase_c_conflict_notes_human_suffix(conflict_notes: list[str] | None) -> str:
    """Общий блок human для monolithic Phase C и для шага лида в staged."""
    lines_parts = [x.strip() for x in (conflict_notes or []) if (x or "").strip()]
    if not lines_parts:
        return ""
    lines = "\n".join(f"- {x}" for x in lines_parts)
    return (
        "\n\nПримечания слияния фактов (не добавлять новых фактов; при противоречиях можно кратко "
        f"отразить неопределённость в лиде или в тексте секций, оставаясь in-universe):\n{lines}\n"
    )


async def _sleep_after_rate_limit(exc: RateLimitError, attempt: int) -> None:
    """Пауза после 429: Retry-After из ответа или экспоненциальный backoff с потолком."""
    retry_after_sec: float | None = None
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            h = resp.headers.get("retry-after")
            if h is not None:
                retry_after_sec = float(h)
        except (TypeError, ValueError):
            retry_after_sec = None
    if retry_after_sec is not None and retry_after_sec > 0:
        base = min(120.0, retry_after_sec)
    else:
        base = min(120.0, 5.0 * (2**attempt))
    delay = base + random.uniform(0.0, 2.0)  # noqa: S311
    logger.info("fandom_wiki: sleeping %.1fs after RateLimitError (attempt=%s)", delay, attempt + 1)
    await asyncio.sleep(delay)


async def _invoke_structured(
    llm: BaseLanguageModel[Any],
    schema: type[T],
    *,
    system: str,
    human: str,
    context: str,
) -> T:
    """Вызывает LLM с with_structured_output и повторными попытками.

    Повтор включает OpenAI ``RateLimitError`` (HTTP 429): backoff по Retry-After или экспонента.
    Клиентский RPM-лимит (``LLM_RPM`` + Redis) настраивается отдельно в ``make_openai_compatible_httpx_clients``.
    """
    if not hasattr(llm, "with_structured_output"):
        msg = "LLM does not support with_structured_output"
        raise RuntimeError(msg)
    structured = _bind_structured_llm(llm, schema)
    last_exc: BaseException | None = None
    attempts = 1 + max(0, settings.fandom_wiki_llm_retries)
    for attempt in range(attempts):
        stage = f"fandom_wiki.{(context.split()[0] if context else 'structured')}"
        try:
            inc_llm_request(stage=stage, kind="structured", status="attempt", llm=llm)
            out = await structured.ainvoke(
                [SystemMessage(content=system), HumanMessage(content=human)],
            )
            inc_llm_request(stage=stage, kind="structured", status="ok", llm=llm)
            return _coerce_structured_result(out, schema)
        except (TimeoutError, TypeError, ValueError, ValidationError) as e:
            inc_llm_request(stage=stage, kind="structured", status="error", llm=llm)
            last_exc = e
            logger.warning(
                "fandom_wiki LLM attempt %s/%s failed (%s): %s",
                attempt + 1,
                attempts,
                context,
                e,
            )
            if attempt + 1 < attempts:
                await asyncio.sleep(1.5 * (attempt + 1))
        except RateLimitError as e:
            inc_llm_request(stage=stage, kind="structured", status="error", llm=llm)
            last_exc = e
            logger.warning(
                "fandom_wiki LLM rate limited attempt %s/%s (%s): %s",
                attempt + 1,
                attempts,
                context,
                e,
            )
            if attempt + 1 < attempts:
                await _sleep_after_rate_limit(e, attempt)
    assert last_exc is not None
    raise last_exc


async def invoke_structured_llm(
    llm: BaseLanguageModel[Any],
    schema: type[T],
    *,
    system: str,
    human: str,
    context: str,
) -> T:
    """Публичная обёртка structured-вызова (O0/O1 онтология и др.)."""
    return await _invoke_structured(
        llm,
        schema,
        system=system,
        human=human,
        context=context,
    )


async def extract_chunk_wiki_facts_llm(
    llm: BaseLanguageModel[Any],
    *,
    chunk_text: str,
    chunk_id: UUID,
    processed_doc_id: UUID,
    target_entities: list[dict[str, Any]],
    phase_prompts: WikiPhaseSystemPrompts | None = None,
    human_suffix: str | None = None,
) -> ChunkWikiExtractionLLMResponse:
    """Phase A: извлечение фактов по списку сущностей для одного чанка."""
    ps = phase_prompts or system_prompts_for_profile("encyclopedia")
    entities_json = json.dumps(target_entities, ensure_ascii=False, default=str)
    human = (
        f"processed_doc_id: {processed_doc_id}\n"
        f"chunk_id: {chunk_id}\n\n"
        f"Целевые сущности (JSON):\n{entities_json}\n\n"
        f"Текст чанка:\n---\n{chunk_text}\n---\n"
    )
    if human_suffix:
        human = f"{human}\n{human_suffix.strip()}\n"
    return await _invoke_structured(
        llm,
        ChunkWikiExtractionLLMResponse,
        system=ps.phase_a,
        human=human,
        context=f"phase_a chunk={chunk_id}",
    )


async def merge_entity_claims_llm(
    llm: BaseLanguageModel[Any],
    *,
    processed_doc_id: UUID,
    entity_id: UUID,
    canonical_name: str,
    serialized_facts: str,
    phase_prompts: WikiPhaseSystemPrompts | None = None,
) -> MergedClaimsPackage:
    """Phase B: слияние всех фрагментов фактов по сущности (один или часть батча)."""
    ps = phase_prompts or system_prompts_for_profile("encyclopedia")
    human = (
        f"processed_doc_id: {processed_doc_id}\n"
        f"entity_id: {entity_id}\n"
        f"canonical_name: {canonical_name}\n\n"
        f"Входные факты (JSON, по чанкам в порядке чтения):\n{serialized_facts}\n"
    )
    return await _invoke_structured(
        llm,
        MergedClaimsPackage,
        system=ps.phase_b,
        human=human,
        context=f"phase_b entity={entity_id}",
    )


async def combine_merged_claim_packages_llm(
    llm: BaseLanguageModel[Any],
    *,
    processed_doc_id: UUID,
    entity_id: UUID,
    canonical_name: str,
    partial_packages_json: str,
    phase_prompts: WikiPhaseSystemPrompts | None = None,
) -> MergedClaimsPackage:
    """Phase B (финал): склейка промежуточных MergedClaimsPackage."""
    ps = phase_prompts or system_prompts_for_profile("encyclopedia")
    human = (
        f"processed_doc_id: {processed_doc_id}\n"
        f"entity_id: {entity_id}\n"
        f"canonical_name: {canonical_name}\n\n"
        f"Промежуточные пакеты claims (JSON-массив объектов с полем claims):\n"
        f"{partial_packages_json}\n"
    )
    return await _invoke_structured(
        llm,
        MergedClaimsPackage,
        system=ps.phase_b_combine,
        human=human,
        context=f"phase_b_combine entity={entity_id}",
    )


async def _staged_infobox_llm(
    llm: BaseLanguageModel[Any],
    *,
    entity_id: UUID,
    char_title: str,
    body_for_lead: str,
    claims: list[SourcedClaim],
    system: str,
) -> InfoboxFinalLLMResponse:
    ib_claims = [c for c in claims if (c.infobox_slot_id or "").strip()]
    if not ib_claims:
        return InfoboxFinalLLMResponse(infobox=None, build_notes=None)
    ib_json = json.dumps([c.model_dump(mode="json") for c in ib_claims], ensure_ascii=False)
    body_snip = body_for_lead[:12_000] if body_for_lead else ""
    human_ib = (
        f"character_title: {char_title}\n\n"
        f"Тело статьи (фрагмент для согласования формулировок):\n---\n{body_snip or '(пусто)'}\n---\n\n"
        f"Claims с infobox_slot_id (JSON):\n{ib_json}\n"
    )
    return await _invoke_structured(
        llm,
        InfoboxFinalLLMResponse,
        system=system,
        human=human_ib,
        context=f"phase_c_infobox entity={entity_id}",
    )


async def _build_character_draft_staged_llm(
    llm: BaseLanguageModel[Any],
    *,
    processed_doc_id: UUID,
    entity_id: UUID,
    canonical_name: str,
    claims: list[SourcedClaim],
    phase_prompts: WikiPhaseSystemPrompts,
    conflict_notes: list[str],
) -> CharacterDraftBuildResponse:
    """Phase C по шагам: план → проза секций → лид → инфобокс."""
    if not claims:
        title = (canonical_name or "").strip() or "Персонаж"
        draft = FandomCharacterArticleDraft(
            schema_version=FANDOM_WIKI_SCHEMA_VERSION,
            character_title=title,
            lead="",
            sections=[],
            infobox=None,
        )
        return CharacterDraftBuildResponse(draft=draft, build_notes="[staged] нет claims")

    claims_indexed = [{**c.model_dump(mode="json"), "index": i} for i, c in enumerate(claims)]
    n = len(claims)
    human_plan = (
        f"processed_doc_id: {processed_doc_id}\n"
        f"entity_id: {entity_id}\n"
        f"canonical_name: {canonical_name}\n\n"
        f"N_claims={n}. Каждый index от 0 до {n - 1} должен встретиться ровно один раз в дереве roots.\n\n"
        f"claims (JSON, у каждого элемента есть поле index):\n"
        f"{json.dumps(claims_indexed, ensure_ascii=False)}\n"
    )
    plan = await _invoke_structured(
        llm,
        CharacterDraftStructurePlanResponse,
        system=phase_prompts.phase_c_structure_plan,
        human=human_plan,
        context=f"phase_c_plan entity={entity_id}",
    )
    roots = normalize_plan_intents(list(plan.roots))
    roots = dedupe_plan_claim_indices_first_wins(roots)
    roots = merge_unassigned_claim_indices(roots, n)
    if not roots:
        roots = [PlannedSectionNode(intent="biography", claim_indices=list(range(n)), children=[])]

    char_title = (plan.character_title or "").strip() or canonical_name.strip()

    async def invoke_section_body(
        *,
        path: str,
        intent: str,
        heading_display: str | None,
        claims_subset: list[SourcedClaim],
        claim_indices: list[int],
        context_tail: str,
    ) -> SectionBodyLLMResponse:
        subset_with_global = [
            {**c.model_dump(mode="json"), "global_claim_index": idx}
            for c, idx in zip(claims_subset, claim_indices, strict=True)
        ]
        sub_json = json.dumps(subset_with_global, ensure_ascii=False)
        human_sec = (
            f"character_title: {char_title}\n"
            f"processed_doc_id: {processed_doc_id}\n"
            f"entity_id: {entity_id}\n"
            f"Секция (путь): {path}\n"
            f"intent: {intent}\n"
            f"heading_display: {heading_display or ''}\n"
            f"claim_indices (глобальные, для <!--CITE:...-->): {claim_indices}\n\n"
            f"Уже написанные фрагменты (хвост для согласованности; не копируй дословно):\n"
            f"---\n{context_tail or '(пока пусто)'}\n---\n\n"
            f"Только эти claims (JSON):\n{sub_json}\n"
        )
        return await _invoke_structured(
            llm,
            SectionBodyLLMResponse,
            system=phase_prompts.phase_c_section_body,
            human=human_sec,
            context=f"phase_c_section entity={entity_id} {path[:80]}",
        )

    sections, _, section_notes = await planned_sections_to_article_nodes(
        planned_roots=roots,
        claims=claims,
        invoke_section_body=invoke_section_body,
    )
    body_for_lead = flatten_sections_for_lead_context(sections)
    conflict_block = _phase_c_conflict_notes_human_suffix(conflict_notes)

    human_lead = (
        f"character_title: {char_title}\n"
        f"canonical_name: {canonical_name}\n\n"
        f"Уже написанное тело статьи — составь лид как краткое резюме (1–4 предложения), in-universe:\n"
        f"---\n{body_for_lead or '(секции без текста — кратко по имени персонажа)'}\n---"
        f"{conflict_block}"
    )
    lead_resp = await _invoke_structured(
        llm,
        LeadFinalLLMResponse,
        system=phase_prompts.phase_c_lead_final,
        human=human_lead,
        context=f"phase_c_lead entity={entity_id}",
    )

    infobox_resp = await _staged_infobox_llm(
        llm,
        entity_id=entity_id,
        char_title=char_title,
        body_for_lead=body_for_lead,
        claims=claims,
        system=phase_prompts.phase_c_infobox_final,
    )

    note_parts: list[str] = ["[staged Phase C]"]
    if plan.build_notes and plan.build_notes.strip():
        note_parts.append(plan.build_notes.strip())
    note_parts.extend(section_notes)
    if lead_resp.build_notes and str(lead_resp.build_notes).strip():
        note_parts.append(str(lead_resp.build_notes).strip())
    if infobox_resp.build_notes and str(infobox_resp.build_notes).strip():
        note_parts.append(str(infobox_resp.build_notes).strip())
    build_notes = "\n".join(note_parts).strip()

    draft = FandomCharacterArticleDraft(
        schema_version=FANDOM_WIKI_SCHEMA_VERSION,
        character_title=char_title,
        lead=(lead_resp.lead or "").strip(),
        sections=sections,
        infobox=infobox_resp.infobox,
    )
    return CharacterDraftBuildResponse(draft=draft, build_notes=build_notes)


async def build_character_draft_llm(
    llm: BaseLanguageModel[Any],
    *,
    processed_doc_id: UUID,
    entity_id: UUID,
    canonical_name: str,
    claims: list[SourcedClaim],
    phase_prompts: WikiPhaseSystemPrompts | None = None,
    conflict_notes: list[str] | None = None,
) -> CharacterDraftBuildResponse:
    """Phase C: сборка FandomCharacterArticleDraft (monolithic или staged — см. settings.fandom_wiki_phase_c_mode)."""
    ps = phase_prompts or system_prompts_for_profile("encyclopedia")
    if settings.fandom_wiki_phase_c_mode == "staged":
        return await _build_character_draft_staged_llm(
            llm,
            processed_doc_id=processed_doc_id,
            entity_id=entity_id,
            canonical_name=canonical_name,
            claims=claims,
            phase_prompts=ps,
            conflict_notes=list(conflict_notes or []),
        )
    claims_data = [{**c.model_dump(mode="json"), "index": i} for i, c in enumerate(claims)]
    human = (
        f"processed_doc_id: {processed_doc_id}\n"
        f"entity_id: {entity_id}\n"
        f"canonical_name: {canonical_name}\n\n"
        f"claims (JSON, у каждого элемента поле index — глобальный индекс для <!--CITE:i,j,k-->):\n"
        f"{json.dumps(claims_data, ensure_ascii=False)}\n"
        f"{_phase_c_conflict_notes_human_suffix(conflict_notes)}"
    )
    return await _invoke_structured(
        llm,
        CharacterDraftBuildResponse,
        system=ps.phase_c,
        human=human,
        context=f"phase_c entity={entity_id}",
    )


def wiki_facts_to_serializable(
    *,
    chunk_id: UUID,
    reading_index: int,
    facts: list[WikiFactFromChunk],
) -> dict[str, Any]:
    """Один элемент списка для Phase B."""
    return {
        "chunk_id": str(chunk_id),
        "reading_index": reading_index,
        "facts": [f.model_dump(mode="json") for f in facts],
    }


def split_fact_batches(
    items: list[dict[str, Any]],
    max_chars: int,
) -> list[list[dict[str, Any]]]:
    """Делит список сериализуемых блоков по приблизительному лимиту символов."""
    if not items:
        return []
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_len = 0
    for it in items:
        piece = json.dumps(it, ensure_ascii=False)
        if current and current_len + len(piece) > max_chars:
            batches.append(current)
            current = []
            current_len = 0
        current.append(it)
        current_len += len(piece)
    if current:
        batches.append(current)
    return batches
