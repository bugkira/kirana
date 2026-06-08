# src/kirana/fandom_wiki/ontology_compile.py
"""Компиляция O_d: O0 (Schema_e per entity) -> частотное слияние -> опционально O1 (LLM)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from kirana.config import settings
from kirana.database.postgres.repositories import DocumentOntologyRepository, FandomWikiRepository
from kirana.fandom_wiki.document_snapshot import SnapshotLoaderDeps, load_document_wiki_snapshot
from kirana.fandom_wiki.document_snapshot_models import (
    DocumentWikiSnapshot,
    SnapshotEntityBrief,
    SnapshotMentionView,
)
from kirana.processing.entity_text_linking import surface_matches_canonical
from kirana.fandom_wiki.llm.calls_ontology import (
    llm_response_to_entity_schema,
    merge_ontology_o1_llm,
    propose_entity_schema_o0_llm,
)
from kirana.fandom_wiki.llm.factory import create_ontology_llm, resolve_ontology_model_id
from kirana.fandom_wiki.ontology_frequency import frequency_merge_schemas
from kirana.fandom_wiki.ontology_schemas import (
    ONTOLOGY_SCHEMA_VERSION,
    DocumentOntology,
    EntityOntologySchema,
    OntologyPredicateDefinition,
    OntologySlotDefinition,
)
from kirana.fandom_wiki.ontology_inventory import format_o0_inventory_for_semantic_merge
from kirana.fandom_wiki.ontology_o1_build import build_document_from_o1_merge
from kirana.fandom_wiki.ontology_wiki_context import (
    format_wiki_claims_for_o0,
    load_merged_claims_by_entity,
)
from kirana.fandom_wiki.schemas import SourcedClaim

logger = logging.getLogger(__name__)


def _effective_entity_types(allowlist: set[str]) -> set[str]:
    out = set(allowlist)
    if "персонаж" in out:
        out.update({"PERSON", "PER"})
    return out


def _names_for_entity(ent: SnapshotEntityBrief) -> list[str]:
    names = [ent.canonical_name]
    if ent.aliases:
        names.extend(a for a in ent.aliases if a)
    return names


def _mention_hits_entity(m: SnapshotMentionView, ent: SnapshotEntityBrief) -> bool:
    """Как в wiki Phase A: entity_id или сопоставление поверхности с каноном/алиасами."""
    if m.entity_id == ent.entity_id:
        return True
    if m.entity_id is not None:
        return False
    return any(surface_matches_canonical(m.entity_text, name) for name in _names_for_entity(ent))


def _rank_entities(snapshot: DocumentWikiSnapshot, allowlist: set[str]) -> list[SnapshotEntityBrief]:
    eff = _effective_entity_types(allowlist)
    candidates = [e for e in snapshot.entities if e.entity_type in eff]
    mention_counts: dict[UUID, int] = {}
    for ch in snapshot.chunks:
        for m in ch.mentions:
            for ent in candidates:
                if _mention_hits_entity(m, ent):
                    mention_counts[ent.entity_id] = mention_counts.get(ent.entity_id, 0) + 1
                    break
    candidates.sort(
        key=lambda e: (-mention_counts.get(e.entity_id, 0), e.canonical_name.lower()),
    )
    cap = max(1, settings.document_ontology_max_entities_o0)
    return candidates[:cap]


def _excerpt_for_entity(
    snapshot: DocumentWikiSnapshot,
    ent: SnapshotEntityBrief,
    *,
    max_chars: int,
) -> tuple[str, int]:
    parts: list[str] = []
    total = 0
    for ch in snapshot.chunks:
        if not any(_mention_hits_entity(m, ent) for m in ch.mentions):
            continue
        block = ch.text.strip()
        if not block:
            continue
        if total + len(block) + 2 > max_chars:
            remain = max_chars - total
            if remain > 200:
                parts.append(block[:remain])
                total = max_chars
            break
        parts.append(block)
        total += len(block) + 2
    text = "\n\n".join(parts)
    return text, len(text)


@dataclass
class OntologyCompileDeps:
    snapshot_deps: SnapshotLoaderDeps
    ontology_repo: DocumentOntologyRepository
    wiki_repo: FandomWikiRepository | None = None


@dataclass
class OntologyCompileResult:
    processed_doc_id: UUID
    document_ontology: DocumentOntology
    entity_schemas: list[EntityOntologySchema]
    model_o0: str
    model_o1: str | None


async def run_document_ontology_compile(
    *,
    processed_doc_id: UUID,
    deps: OntologyCompileDeps,
    model_o0_override: str | None = None,
    model_o1_override: str | None = None,
    skip_llm_o1: bool | None = None,
    merge_mode_override: str | None = None,
) -> OntologyCompileResult:
    """Полный прогон O0 + слияние O1 (частотное / семантическое / hybrid)."""
    snapshot = await load_document_wiki_snapshot(
        processed_doc_id=processed_doc_id,
        deps=deps.snapshot_deps,
    )
    allow = set(settings.document_ontology_entity_types)
    targets = _rank_entities(snapshot, allow)
    if not targets:
        empty = DocumentOntology(
            processed_doc_id=processed_doc_id,
            merge_notes=["нет сущностей выбранного типа для O0"],
        )
        return OntologyCompileResult(
            processed_doc_id=processed_doc_id,
            document_ontology=empty,
            entity_schemas=[],
            model_o0=resolve_ontology_model_id("o0", override=model_o0_override),
            model_o1=None,
        )

    llm_o0 = create_ontology_llm(phase="o0", model_override=model_o0_override)
    if llm_o0 is None:
        msg = "LLM для O0 не сконфигурирован (llm_provider / API key / langchain-openai)"
        raise RuntimeError(msg)

    model_o0 = resolve_ontology_model_id("o0", override=model_o0_override)
    max_chars = settings.document_ontology_max_chars_per_entity
    sem = asyncio.Semaphore(max(1, settings.fandom_wiki_max_concurrent_llm))

    wiki_claims_by_entity: dict[UUID, list[SourcedClaim]] = {}
    if settings.document_ontology_use_wiki_merged and deps.wiki_repo is not None:
        target_ids = {e.entity_id for e in targets}
        wiki_claims_by_entity = await load_merged_claims_by_entity(
            deps.wiki_repo,
            processed_doc_id=processed_doc_id,
            entity_ids=target_ids,
        )
        logger.info(
            "document_ontology: wiki merged для %s/%s персонажей O0",
            len(wiki_claims_by_entity),
            len(targets),
        )

    async def one_entity(ent: SnapshotEntityBrief) -> EntityOntologySchema:
        excerpt, excerpt_len = _excerpt_for_entity(
            snapshot,
            ent,
            max_chars=max_chars,
        )
        mention_count = sum(
            1
            for ch in snapshot.chunks
            for m in ch.mentions
            if _mention_hits_entity(m, ent)
        )
        entity_wiki = wiki_claims_by_entity.get(ent.entity_id, [])
        wiki_block = format_wiki_claims_for_o0(
            entity_wiki,
            max_claims=settings.document_ontology_wiki_max_claims_per_entity,
            max_chars=settings.document_ontology_wiki_max_chars_per_entity,
        )
        if not excerpt.strip() and not wiki_block.strip():
            return EntityOntologySchema(
                entity_id=ent.entity_id,
                canonical_name=ent.canonical_name,
                source_mention_count=mention_count,
                source_wiki_claim_count=len(entity_wiki),
            )
        async with sem:
            resp = await propose_entity_schema_o0_llm(
                llm_o0,
                canonical_name=ent.canonical_name,
                entity_type=ent.entity_type,
                excerpt=excerpt or "(фрагменты текста не собраны; опирайся на утверждения wiki ниже)",
                mention_count=mention_count,
                wiki_claims_block=wiki_block,
            )
        return llm_response_to_entity_schema(
            ent.entity_id,
            ent.canonical_name,
            resp,
            mention_count=mention_count,
            excerpt_chars=excerpt_len,
            wiki_claim_count=len(entity_wiki),
        )

    entity_schemas = await asyncio.gather(*[one_entity(e) for e in targets])

    n_ent = len(targets)
    s_core, s_book, s_spec, p_core, p_book, slot_cat, pred_cat = frequency_merge_schemas(
        list(entity_schemas),
        core_min_entities=settings.document_ontology_core_min_entities,
        core_fraction=settings.document_ontology_core_fraction,
        n_entities=n_ent,
    )
    merge_mode = (merge_mode_override or settings.document_ontology_merge_mode or "semantic").strip().lower()
    if merge_mode not in ("frequency", "semantic", "hybrid"):
        merge_mode = "semantic"

    merge_prefix = [f"частотный черновик (режим merge={merge_mode})"]
    doc = DocumentOntology(
        schema_version=ONTOLOGY_SCHEMA_VERSION,
        processed_doc_id=processed_doc_id,
        s_core=s_core,
        s_book=s_book,
        s_spec=s_spec,
        p_core=p_core,
        p_book=p_book,
        slot_catalog=slot_cat,
        predicate_catalog=pred_cat,
        entities_in_o0=n_ent,
        merge_notes=merge_prefix,
    )

    use_o1 = (
        settings.document_ontology_use_llm_o1
        if skip_llm_o1 is None
        else (not skip_llm_o1)
    )
    model_o1: str | None = None
    if merge_mode == "frequency":
        use_o1 = False
    if use_o1:
        llm_o1 = create_ontology_llm(phase="o1", model_override=model_o1_override)
        if llm_o1 is not None:
            model_o1 = resolve_ontology_model_id("o1", override=model_o1_override)
            freq_draft = {
                "s_core": s_core,
                "s_book": s_book,
                "s_spec": s_spec,
                "slot_catalog": [s.model_dump() for s in slot_cat],
                "predicate_catalog": [p.model_dump() for p in pred_cat],
            }
            inventory = format_o0_inventory_for_semantic_merge(list(entity_schemas))
            o1_resp = await merge_ontology_o1_llm(
                llm_o1,
                frequency_draft=freq_draft,
                entity_names=[e.canonical_name for e in targets],
                o0_inventory=inventory,
                use_semantic_prompt=merge_mode in ("semantic", "hybrid"),
            )
            doc = build_document_from_o1_merge(
                processed_doc_id=processed_doc_id,
                o1=o1_resp,
                entity_schemas=list(entity_schemas),
                entities_in_o0=n_ent,
                merge_notes_prefix=[*merge_prefix, f"LLM O1 ({merge_mode})"],
            )
        else:
            logger.warning("document_ontology: O1 LLM недоступен, оставлен частотный черновик")

    await deps.ontology_repo.upsert_entity_schemas_batch(
        processed_doc_id=processed_doc_id,
        schema_version=ONTOLOGY_SCHEMA_VERSION,
        model_id=model_o0,
        schemas=entity_schemas,
    )
    await deps.ontology_repo.upsert_document_ontology(
        processed_doc_id=processed_doc_id,
        schema_version=ONTOLOGY_SCHEMA_VERSION,
        model_id_o0=model_o0,
        model_id_o1=model_o1,
        payload=doc.model_dump(mode="json"),
    )

    return OntologyCompileResult(
        processed_doc_id=processed_doc_id,
        document_ontology=doc,
        entity_schemas=list(entity_schemas),
        model_o0=model_o0,
        model_o1=model_o1,
    )
