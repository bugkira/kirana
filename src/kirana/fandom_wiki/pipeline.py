# src/kirana/fandom_wiki/pipeline.py
"""Оркестрация Phase A → B → C для одного processed_doc_id."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.language_models import BaseLanguageModel
from pydantic import ValidationError

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import FandomWikiRepository
from kirana.fandom_wiki.document_snapshot import SnapshotLoaderDeps, load_document_wiki_snapshot
from kirana.fandom_wiki.draft_normalize import (
    ensure_non_empty_lead,
    normalize_fandom_character_draft,
)
from kirana.fandom_wiki.draft_validation import validate_draft_warnings
from kirana.fandom_wiki.evidence_quotes import (
    backfill_claim_evidence_quotes_from_phase_a,
    strip_invalid_quote_facts,
)
from kirana.fandom_wiki.llm.calls import (
    build_character_draft_llm,
    combine_merged_claim_packages_llm,
    extract_chunk_wiki_facts_llm,
    merge_entity_claims_llm,
    split_fact_batches,
    wiki_facts_to_serializable,
)
from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm, resolve_fandom_wiki_model_id
from kirana.fandom_wiki.llm.prompts import system_prompts_for_profile
from kirana.fandom_wiki.llm_schemas import (
    FANDOM_WIKI_LLM_SCHEMA_VERSION,
    ChunkWikiExtractionLLMResponse,
    MergedClaimsPackage,
)
from kirana.fandom_wiki.mediawiki_publish import publish_fandom_wiki_drafts_to_mediawiki
from kirana.fandom_wiki.phase_b_pre_merge import apply_phase_b_pre_merge
from kirana.fandom_wiki.prompt_profile import WikiPromptProfile, resolve_prompt_profile
from kirana.processing.entity_text_linking import surface_matches_canonical

logger = logging.getLogger(__name__)

STATUS_OK = "ok"
STATUS_FAILED = "failed"

_PHASE_A_RETRY_INVALID_QUOTES_SUFFIX = (
    "ВАЖНО (повтор запроса): у каждого факта поле evidence_quote должно быть ТОЧНОЙ подстрокой "
    "текста чанка между маркерами --- выше — скопируй дословно из чанка. Иначе факт будет отброшен."
)

_PHASE_A_EXPANDED_CONTEXT_SUFFIX = (
    "Контекст расширен: фрагмент включает соседние части текста. Извлекай факты только из фактов, "
    "поддерживаемых дословной цитатой evidence_quote, являющейся подстрокой текста между --- ниже; "
    "предпочитай центральную часть, если сомневаешься."
)


def _effective_wiki_entity_types(allowlist: set[str]) -> set[str]:
    """Типы сущностей в PG, считающиеся персонажами для wiki (NER даёт «персонаж», coref — PERSON)."""
    out = set(allowlist)
    if "персонаж" in out:
        out.update({"PERSON", "PER"})
    return out


def _resolve_wiki_entity_from_mention_surface(
    mention_text: str,
    entity_map: dict[UUID, Any],
    allowlist: set[str],
) -> tuple[UUID, Any] | None:
    """Если в PG не проставлен entity_id у mention, сопоставляем с каноном/алиасами сущностей документа."""
    eff_types = _effective_wiki_entity_types(allowlist)
    candidates: list[Any] = [e for e in entity_map.values() if e.entity_type in eff_types]
    names_ranked: list[tuple[int, UUID, Any, str]] = []
    for e in candidates:
        names = [e.canonical_name]
        if getattr(e, "aliases", None):
            names.extend(a for a in e.aliases if a)
        for n in names:
            names_ranked.append((len(n), e.entity_id, e, n))
    names_ranked.sort(key=lambda t: -t[0])
    for _ln, eid, ent, name in names_ranked:
        if surface_matches_canonical(mention_text, name):
            return (eid, ent)
    return None


@dataclass
class FandomWikiPipelineDeps:
    """Зависимости для run_fandom_wiki_for_document (репозитории + ES)."""

    snapshot_deps: SnapshotLoaderDeps
    wiki_repo: FandomWikiRepository


def _targets_for_chunk(
    chunk: Any,
    entity_map: dict[UUID, Any],
    allowlist: set[str],
) -> list[dict[str, Any]]:
    seen: set[UUID] = set()
    targets: list[dict[str, Any]] = []
    eff_types = _effective_wiki_entity_types(allowlist)
    for m in chunk.mentions:
        if m.entity_type not in allowlist:
            continue
        resolved_id: UUID | None = m.entity_id
        e = entity_map.get(resolved_id) if resolved_id is not None else None
        if e is None:
            hit = _resolve_wiki_entity_from_mention_surface(m.entity_text, entity_map, allowlist)
            if hit is None:
                continue
            resolved_id, e = hit
        elif e.entity_type not in eff_types:
            continue
        if resolved_id in seen:
            continue
        seen.add(resolved_id)
        eff_type = m.entity_type if m.entity_type in allowlist else e.entity_type
        targets.append(
            {
                "entity_id": str(resolved_id),
                "canonical_name": e.canonical_name,
                "entity_type": eff_type,
            },
        )
    return targets


def _validate_quotes(chunk_text: str, response: ChunkWikiExtractionLLMResponse) -> None:
    for ent in response.entities:
        for fact in ent.facts:
            if fact.evidence_quote and fact.evidence_quote not in chunk_text:
                logger.warning(
                    "evidence_quote not substring of chunk (entity_id=%s): %r",
                    ent.entity_id,
                    fact.evidence_quote[:80],
                )


def _facts_count_for_target_entities(
    response: ChunkWikiExtractionLLMResponse,
    target_ids: set[UUID],
) -> int:
    by_id = {e.entity_id: e for e in response.entities}
    return sum(len(by_id[tid].facts) for tid in target_ids if tid in by_id)


def _all_targets_have_empty_facts(response: ChunkWikiExtractionLLMResponse, target_ids: set[UUID]) -> bool:
    by_id = {e.entity_id: e for e in response.entities}
    for tid in target_ids:
        ent = by_id.get(tid)
        if ent is not None and ent.facts:
            return False
    return True


def _trim_expanded_chunk_text(prev: str, cur: str, nxt: str, max_chars: int) -> str:  # noqa: PLR0911
    prev = (prev or "").strip()
    cur = (cur or "").strip()
    nxt = (nxt or "").strip()
    if not cur:
        return ""
    inner_budget = max_chars - 4
    if inner_budget <= 0:
        return cur[:max_chars]
    if len(prev) + len(cur) + len(nxt) + 4 <= max_chars:
        return "\n\n".join(p for p in (prev, cur, nxt) if p)
    if len(cur) >= inner_budget:
        return cur[:max_chars]
    side = max(0, (inner_budget - len(cur)) // 2)
    pr = prev[-side:] if prev else ""
    nx = nxt[:side] if nxt else ""
    return "\n\n".join(p for p in (pr, cur, nx) if p)[:max_chars]


async def _maybe_phase_a_expanded_retry(  # noqa: PLR0911
    llm_a: BaseLanguageModel[Any],
    raw: ChunkWikiExtractionLLMResponse,
    *,
    chunk: Any,
    targets: list[dict[str, Any]],
    phase_prompts: Any,
    processed_doc_id: UUID,
    chunks_ordered: list[Any],
    chunk_index_by_id: dict[UUID, int],
) -> ChunkWikiExtractionLLMResponse:
    """Повторный Phase A на склейке соседних чанков, если включено в settings и первый проход пуст."""
    if not settings.fandom_wiki_phase_a_expanded_context:
        return raw
    target_id_set = {UUID(t["entity_id"]) for t in targets}
    idx = chunk_index_by_id.get(chunk.chunk_id)
    has_neighbor = idx is not None and (idx > 0 or idx + 1 < len(chunks_ordered))
    if not has_neighbor or not _all_targets_have_empty_facts(raw, target_id_set):
        return raw
    prev_txt = chunks_ordered[idx - 1].text if idx is not None and idx > 0 else ""
    next_txt = (
        chunks_ordered[idx + 1].text if idx is not None and idx + 1 < len(chunks_ordered) else ""
    )
    exp_text = _trim_expanded_chunk_text(
        prev_txt,
        chunk.text,
        next_txt,
        settings.fandom_wiki_phase_a_expanded_context_max_chars,
    )
    if not exp_text.strip():
        return raw
    try:
        raw_exp = await extract_chunk_wiki_facts_llm(
            llm_a,
            chunk_text=exp_text,
            chunk_id=chunk.chunk_id,
            processed_doc_id=processed_doc_id,
            target_entities=targets,
            phase_prompts=phase_prompts,
            human_suffix=_PHASE_A_EXPANDED_CONTEXT_SUFFIX,
        )
        strip_invalid_quote_facts(exp_text, raw_exp)
        _validate_quotes(exp_text, raw_exp)
        if _facts_count_for_target_entities(
            raw_exp,
            target_id_set,
        ) > _facts_count_for_target_entities(raw, target_id_set):
            return raw_exp
    except Exception:
        logger.exception(
            "fandom_wiki Phase A expanded context failed chunk=%s",
            chunk.chunk_id,
        )
    return raw


async def run_fandom_wiki_for_document(  # noqa: C901, PLR0912, PLR0915
    *,
    processed_doc_id: UUID,
    deps: FandomWikiPipelineDeps,
    llm_phase_a: BaseLanguageModel[Any] | None = None,
    llm_phase_b: BaseLanguageModel[Any] | None = None,
    llm_phase_c: BaseLanguageModel[Any] | None = None,
    prompt_profile: WikiPromptProfile = "encyclopedia",
    fail_fast_override: bool | None = None,
) -> dict[str, Any]:
    """Полный прогон слоя фандом-вики. Возвращает сводку (счётчики)."""
    eff_fail_fast = (
        settings.fandom_wiki_fail_fast if fail_fast_override is None else fail_fast_override
    )
    phase_prompts = system_prompts_for_profile(prompt_profile)
    llm_a = llm_phase_a or create_fandom_wiki_llm(phase="a")
    llm_b = llm_phase_b or create_fandom_wiki_llm(phase="b")
    llm_c = llm_phase_c or create_fandom_wiki_llm(phase="c")
    if llm_a is None or llm_b is None or llm_c is None:
        logger.error("fandom_wiki: LLM not configured, abort document=%s", processed_doc_id)
        return {"status": "skipped", "reason": "llm_unavailable"}

    model_a = resolve_fandom_wiki_model_id("a")
    model_b = resolve_fandom_wiki_model_id("b")
    model_c = resolve_fandom_wiki_model_id("c")

    snap = await load_document_wiki_snapshot(
        processed_doc_id=processed_doc_id,
        deps=deps.snapshot_deps,
        include_mentions_without_entity_id=True,
    )
    entity_map = snap.entity_map()
    allowlist = set(settings.fandom_wiki_entity_types)
    reading_index_by_chunk: dict[UUID, int] = {
        c.chunk_id: c.unit_reading_index for c in snap.chunks
    }
    chunk_text_by_id: dict[UUID, str] = {c.chunk_id: c.text for c in snap.chunks}

    sem = asyncio.Semaphore(max(1, settings.fandom_wiki_max_concurrent_llm))
    wiki_repo = deps.wiki_repo
    phase_a_errors = 0
    chunks_ordered = sorted(snap.chunks, key=lambda c: (c.unit_reading_index, str(c.chunk_id)))
    chunk_index_by_id: dict[UUID, int] = {c.chunk_id: i for i, c in enumerate(chunks_ordered)}

    async def one_chunk(chunk: Any) -> None:
        nonlocal phase_a_errors
        targets = _targets_for_chunk(chunk, entity_map, allowlist)
        if not targets:
            return
        async with sem:
            try:
                raw = await extract_chunk_wiki_facts_llm(
                    llm_a,
                    chunk_text=chunk.text,
                    chunk_id=chunk.chunk_id,
                    processed_doc_id=processed_doc_id,
                    target_entities=targets,
                    phase_prompts=phase_prompts,
                )
                dropped = strip_invalid_quote_facts(chunk.text, raw)
                if dropped > 0 and settings.fandom_wiki_phase_a_retry_invalid_quotes:
                    raw = await extract_chunk_wiki_facts_llm(
                        llm_a,
                        chunk_text=chunk.text,
                        chunk_id=chunk.chunk_id,
                        processed_doc_id=processed_doc_id,
                        target_entities=targets,
                        phase_prompts=phase_prompts,
                        human_suffix=_PHASE_A_RETRY_INVALID_QUOTES_SUFFIX,
                    )
                    strip_invalid_quote_facts(chunk.text, raw)
                _validate_quotes(chunk.text, raw)
                raw = await _maybe_phase_a_expanded_retry(
                    llm_a,
                    raw,
                    chunk=chunk,
                    targets=targets,
                    phase_prompts=phase_prompts,
                    processed_doc_id=processed_doc_id,
                    chunks_ordered=chunks_ordered,
                    chunk_index_by_id=chunk_index_by_id,
                )
                await wiki_repo.upsert_chunk_extraction(
                    processed_doc_id=processed_doc_id,
                    chunk_id=chunk.chunk_id,
                    schema_version=FANDOM_WIKI_LLM_SCHEMA_VERSION,
                    model_id=model_a,
                    payload=raw.model_dump(mode="json"),
                    status=STATUS_OK,
                    error=None,
                )
            except Exception as exc:
                phase_a_errors += 1
                logger.exception("fandom_wiki Phase A failed chunk=%s", chunk.chunk_id)
                await wiki_repo.upsert_chunk_extraction(
                    processed_doc_id=processed_doc_id,
                    chunk_id=chunk.chunk_id,
                    schema_version=FANDOM_WIKI_LLM_SCHEMA_VERSION,
                    model_id=model_a,
                    payload={},
                    status=STATUS_FAILED,
                    error=str(exc)[:8000],
                )
                if eff_fail_fast:
                    raise

    await asyncio.gather(*[one_chunk(c) for c in snap.chunks])

    # --- Phase B: aggregate facts per entity ---
    rows = await wiki_repo.list_chunk_extractions_for_document(
        processed_doc_id=processed_doc_id,
        status=STATUS_OK,
    )
    by_entity: dict[UUID, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        try:
            parsed = ChunkWikiExtractionLLMResponse.model_validate(row.payload)
        except ValidationError:
            logger.warning("skip malformed chunk extraction chunk_id=%s", row.chunk_id)
            continue
        rid = reading_index_by_chunk.get(row.chunk_id, 10**9)
        for ent in parsed.entities:
            if not ent.facts:
                continue
            by_entity[ent.entity_id].append(
                wiki_facts_to_serializable(
                    chunk_id=row.chunk_id,
                    reading_index=rid,
                    facts=ent.facts,
                ),
            )

    for entity_id in by_entity:
        ent_items = by_entity[entity_id]
        ent_items.sort(key=lambda x: (x["reading_index"], str(x["chunk_id"])))
        by_entity[entity_id] = apply_phase_b_pre_merge(
            ent_items,
            exact=settings.fandom_wiki_phase_b_pre_merge_exact,
            fuzzy=settings.fandom_wiki_phase_b_pre_merge_fuzzy,
            fuzzy_threshold=settings.fandom_wiki_phase_b_pre_merge_fuzzy_threshold,
        )

    phase_b_errors = 0
    merged_by_entity: dict[UUID, MergedClaimsPackage] = {}

    for entity_id, items in by_entity.items():
        ent = entity_map.get(entity_id)
        canonical_name = ent.canonical_name if ent else str(entity_id)
        try:
            serialized = json.dumps(items, ensure_ascii=False)
            max_c = settings.fandom_wiki_phase_b_max_input_chars
            if len(serialized) <= max_c:
                merged = await merge_entity_claims_llm(
                    llm_b,
                    processed_doc_id=processed_doc_id,
                    entity_id=entity_id,
                    canonical_name=canonical_name,
                    serialized_facts=serialized,
                    phase_prompts=phase_prompts,
                )
            else:
                batches = split_fact_batches(items, max_c)
                partials: list[MergedClaimsPackage] = []
                for batch in batches:
                    ser_b = json.dumps(batch, ensure_ascii=False)
                    partial = await merge_entity_claims_llm(
                        llm_b,
                        processed_doc_id=processed_doc_id,
                        entity_id=entity_id,
                        canonical_name=canonical_name,
                        serialized_facts=ser_b,
                        phase_prompts=phase_prompts,
                    )
                    partials.append(partial)
                if len(partials) == 1:
                    merged = partials[0]
                else:
                    combine_json = json.dumps(
                        [p.model_dump(mode="json") for p in partials],
                        ensure_ascii=False,
                    )
                    merged = await combine_merged_claim_packages_llm(
                        llm_b,
                        processed_doc_id=processed_doc_id,
                        entity_id=entity_id,
                        canonical_name=canonical_name,
                        partial_packages_json=combine_json,
                        phase_prompts=phase_prompts,
                    )
            filled_claims = backfill_claim_evidence_quotes_from_phase_a(
                merged.claims,
                entity_serialized_items=items,
                chunk_text_by_id=chunk_text_by_id,
            )
            merged = merged.model_copy(update={"claims": filled_claims})
            merged_by_entity[entity_id] = merged
            await wiki_repo.upsert_entity_merged(
                processed_doc_id=processed_doc_id,
                entity_id=entity_id,
                schema_version=FANDOM_WIKI_LLM_SCHEMA_VERSION,
                model_id=model_b,
                payload=merged.model_dump(mode="json"),
            )
        except Exception:
            phase_b_errors += 1
            logger.exception("fandom_wiki Phase B failed entity=%s", entity_id)
            if eff_fail_fast:
                raise

    # --- Phase C ---
    phase_c_errors = 0
    for entity_id, merged in merged_by_entity.items():
        ent = entity_map.get(entity_id)
        canonical_name = ent.canonical_name if ent else str(entity_id)
        try:
            built = await build_character_draft_llm(
                llm_c,
                processed_doc_id=processed_doc_id,
                entity_id=entity_id,
                canonical_name=canonical_name,
                claims=merged.claims,
                phase_prompts=phase_prompts,
                conflict_notes=list(merged.conflict_notes) if merged.conflict_notes else None,
            )
            draft = normalize_fandom_character_draft(built.draft)
            draft.entity_id = entity_id
            draft.processed_doc_id = processed_doc_id
            if not (draft.character_title or "").strip():
                draft.character_title = canonical_name
            draft, lead_note = ensure_non_empty_lead(
                draft,
                canonical_name=canonical_name,
                claims=merged.claims,
            )
            note_parts: list[str] = []
            if built.build_notes:
                note_parts.append(built.build_notes)
            if lead_note:
                note_parts.append(lead_note)
            note_parts.extend(validate_draft_warnings(draft, merged.claims))
            merged_notes = "\n".join(n for n in note_parts if n).strip() or None
            payload_out: dict[str, Any] = {
                "draft": draft.model_dump(mode="json"),
                "build_notes": merged_notes,
            }
            await wiki_repo.upsert_entity_draft(
                processed_doc_id=processed_doc_id,
                entity_id=entity_id,
                schema_version=FANDOM_WIKI_LLM_SCHEMA_VERSION,
                model_id=model_c,
                payload=payload_out,
            )
        except Exception:
            phase_c_errors += 1
            logger.exception("fandom_wiki Phase C failed entity=%s", entity_id)
            if eff_fail_fast:
                raise

    result: dict[str, Any] = {
        "status": "done",
        "processed_doc_id": str(processed_doc_id),
        "prompt_profile": prompt_profile,
        "chunks_total": len(snap.chunks),
        "phase_a_errors": phase_a_errors,
        "phase_b_errors": phase_b_errors,
        "phase_c_errors": phase_c_errors,
        "entities_merged": len(merged_by_entity),
    }
    if settings.mediawiki_publish_after_fandom_wiki:
        try:
            pub = await publish_fandom_wiki_drafts_to_mediawiki(
                session=wiki_repo.session,
                processed_doc_id=processed_doc_id,
                all_drafts=False,
                dry_run=False,
            )
            result["mediawiki_publish"] = pub
        except Exception:
            if settings.mediawiki_publish_fail_soft:
                logger.exception(
                    "fandom_wiki: автоматическая публикация в MediaWiki не удалась "
                    "(processed_doc_id=%s)",
                    processed_doc_id,
                )
                result["mediawiki_publish"] = {"fatal": "exception", "note": "see logs"}
            else:
                raise
        else:
            if (
                isinstance(result.get("mediawiki_publish"), dict)
                and result["mediawiki_publish"].get("fatal")
                and not settings.mediawiki_publish_fail_soft
            ):
                mw_err = str(result["mediawiki_publish"].get("fatal"))
                raise RuntimeError(mw_err)

    pub = result.get("mediawiki_publish")
    if (
        settings.mediawiki_publish_hub_after_fandom_wiki
        and isinstance(pub, dict)
        and not pub.get("fatal")
        and int(pub.get("published") or 0) > 0
    ):
        try:
            from kirana.fandom_wiki.hub_main_page import publish_hub_main_page

            hub = await publish_hub_main_page(
                session=wiki_repo.session,
                processed_doc_id=processed_doc_id,
                dry_run=False,
            )
            result["mediawiki_hub"] = hub
        except Exception:
            if settings.mediawiki_publish_hub_fail_soft:
                logger.exception(
                    "fandom_wiki: публикация главной (хаб) в MediaWiki не удалась "
                    "(processed_doc_id=%s)",
                    processed_doc_id,
                )
                result["mediawiki_hub"] = {"fatal": "exception", "note": "see logs"}
            else:
                raise
        else:
            if (
                isinstance(result.get("mediawiki_hub"), dict)
                and result["mediawiki_hub"].get("fatal")
                and not settings.mediawiki_publish_hub_fail_soft
            ):
                hub_err = str(result["mediawiki_hub"].get("fatal"))
                raise RuntimeError(hub_err)
    return result


async def run_fandom_wiki_for_document_with_clients(
    *,
    processed_doc_id: UUID,
    session: Any,  # AsyncSession
    es_client: ElasticsearchClient,
    prompt_profile: WikiPromptProfile | None = None,
    processed_format: str | None = None,
    fail_fast_override: bool | None = None,
) -> dict[str, Any]:
    """Удобная обёртка: собирает репозитории из сессии и ES-клиента.

    Если ``prompt_profile`` не задан, выбирается по ``character_profile_prompt_profile``
    и ``character_profile_narrative_formats`` (и ``processed_format``).
    """
    from kirana.database.postgres.repositories import (
        ChunkRepository,
        EntityRepository,
        NamedEntityMentionRepository,
        StructuralUnitRepository,
    )

    su = StructuralUnitRepository(session=session)
    ch = ChunkRepository(session=session)
    ner = NamedEntityMentionRepository(session=session)
    ent = EntityRepository(session=session)
    wiki = FandomWikiRepository(session=session)
    snap_deps = SnapshotLoaderDeps(
        structural_unit_repo=su,
        chunk_repo=ch,
        ner_repo=ner,
        entity_repo=ent,
        es_client=es_client,
    )
    deps = FandomWikiPipelineDeps(snapshot_deps=snap_deps, wiki_repo=wiki)
    resolved_profile = prompt_profile or resolve_prompt_profile(
        processed_format=processed_format,
        explicit_setting=settings.character_profile_prompt_profile,
        narrative_formats=settings.character_profile_narrative_formats,
    )
    return await run_fandom_wiki_for_document(
        processed_doc_id=processed_doc_id,
        deps=deps,
        prompt_profile=resolved_profile,
        fail_fast_override=fail_fast_override,
    )
