# src/kirana/processing/entity_catalog_llm_merge.py
"""LLM-слияние дублей в каталоге персонажей (post-merge после coref)."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Literal

from langchain_core.language_models import BaseLanguageModel
from pydantic import BaseModel, Field, field_validator

from kirana.config import settings
from kirana.fandom_wiki.llm.calls import invoke_structured_llm
from kirana.processing.common.models import TextFragment
from kirana.processing.steps.coreference_step import (
    DocumentEntityRegistry,
    EntityMetadata,
    _pick_preferred_canonical_name,
    document_entity_registry_to_serializable_list,
)

logger = logging.getLogger(__name__)

ENTITY_CATALOG_LLM_MERGE_SCHEMA_VERSION = "2"

EntityCatalogMergeScope = Literal["top_n", "all"]


def _has_cyrillic(text: str) -> bool:
    return any("\u0400" <= ch <= "\u04ff" for ch in text)


class EntityCatalogMergeGroup(BaseModel):
    """Одна группа: несколько canonical_name — один и тот же персонаж."""

    survivor_canonical_name: str = Field(
        description="Каноническое имя, которое оставить (должно быть среди member_canonical_names).",
    )
    member_canonical_names: list[str] = Field(
        min_length=2,
        description="Все canonical_name этой группы, включая survivor.",
    )
    rationale: str = ""
    confidence: Literal["high", "medium", "low"] = "medium"

    @field_validator("member_canonical_names")
    @classmethod
    def _strip_members(cls, v: list[str]) -> list[str]:
        return [x.strip() for x in v if isinstance(x, str) and x.strip()]


class EntityCatalogMergeLLMResponse(BaseModel):
    """Ответ LLM: только группы, которые нужно склеить."""

    merge_groups: list[EntityCatalogMergeGroup] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=list,
        description="Краткие замечания (сомнительные пары, оставленные раздельно).",
    )


SYSTEM_ENTITY_CATALOG_LLM_MERGE = """\
Ты проверяешь каталог персонажей одного художественного документа после NER/coref.

Задача: найти записи, которые описывают **одного и того же** именованного персонажа, \
но попали в каталог под разными canonical_name (дубли entity resolution).

Правила:
- Склеивай только если уверен, что это один человек/персонаж в сюжете.
- Типичные дубли: имя + фамилия/титул («Дрейк» и «граф Василевский»), имя + вид («василиск» и «Дрейк»), \
  опечатки/варианты написания, «Пых» и «Пыхторий», «Кэрт» и «Кэрта_1».
- **Не** склеивай разных персонажей, даже если одна сцена (Кэт и баронесса — одно лицо только если это маска).
- **Не** склеивай родственников или пары, если это разные люди.
- survivor_canonical_name — лучшее полное имя для профиля (предпочитай имя+роль, не суффикс _1).
- member_canonical_names — **все** canonical_name группы, включая survivor (минимум 2).
- Если дублей нет — верни пустой merge_groups.
- Ответ только JSON по схеме, без markdown.
"""

SYSTEM_ENTITY_CATALOG_LLM_MERGE_ALL = """\
Ты проверяешь **полный** список персонажей одного художественного документа после NER/coref.

Задача: найти **все** группы записей с разными canonical_name, которые описывают **одного** персонажа.

Правила — как в базовой инструкции, плюс:
- Просмотри **каждое** имя в списке; не ограничивайся только самыми частыми.
- Типичные пропуски: «Дрейк» / «Дрейк_1» / «Drake» / «Василиск» / «василиск»; «Граф» / «Граф Василевский» / «Граф_1»; латиница vs кириллица.
- В merge_groups включай только группы из 2+ имён с confidence high или medium.
- Сомнительные пары опиши в notes, но **не** включай в merge_groups.
- Ответ только JSON по схеме, без markdown.
"""


def count_canonical_mentions_in_fragments(
    fragments: list[TextFragment],
    *,
    registry: DocumentEntityRegistry | None = None,
) -> dict[str, int]:
    """Число упоминаний с заполненным canonical_name по чанкам."""
    allowed: set[str] | None = None
    if registry is not None:
        allowed = set(registry.list_all_canonical_names())
    counts: dict[str, int] = defaultdict(int)
    for frag in fragments:
        for ent in frag.entities or []:
            cn = ent.get("canonical_name")
            if not isinstance(cn, str) or not cn.strip():
                continue
            name = cn.strip()
            if allowed is not None and name not in allowed:
                continue
            counts[name] += 1
    return dict(counts)


def _format_catalog_block(
    registry: DocumentEntityRegistry,
    mention_counts: dict[str, int],
    *,
    top_n: int,
    entity_types: set[str] | None,
    scope: EntityCatalogMergeScope = "top_n",
) -> tuple[str, list[str]]:
    """Текст для промпта и список canonical_name, попавших в выборку."""
    rows: list[tuple[str, EntityMetadata, int]] = []
    for name in registry.list_all_canonical_names():
        meta = registry.get_entity_metadata(name)
        if meta is None:
            continue
        if entity_types and meta.entity_type.strip() not in entity_types:
            continue
        cnt = mention_counts.get(name, 0)
        rows.append((name, meta, cnt))
    rows.sort(key=lambda x: (-x[2], x[0].casefold()))
    if scope == "all":
        selected = rows
        alias_cap = 8
    else:
        selected = rows[: max(1, top_n)]
        alias_cap = 12
    lines: list[str] = []
    included: list[str] = []
    for name, meta, cnt in selected:
        included.append(name)
        al = ", ".join(meta.aliases[:alias_cap]) if meta.aliases else "—"
        if len(meta.aliases or []) > alias_cap:
            al += ", …"
        lines.append(
            f"- {name!r} | тип={meta.entity_type} | упоминаний≈{cnt} | "
            f"первое={meta.first_mention_text!r} | алиасы: {al}",
        )
    return ("\n".join(lines) if lines else "(пусто)", included)


def merge_entity_group_into_registry(
    registry: DocumentEntityRegistry,
    *,
    member_canonical_names: list[str],
    survivor_canonical_name: str | None = None,
) -> tuple[DocumentEntityRegistry, str]:
    """Принудительно сливает перечисленные canonical_name в одну запись.

    Returns:
        (новый реестр, выбранный survivor)
    """
    metas: list[EntityMetadata] = []
    for name in member_canonical_names:
        m = registry.get_entity_metadata(name)
        if m is not None:
            metas.append(m)
    if len(metas) < 2:
        return registry, survivor_canonical_name or (metas[0].canonical_name if metas else "")

    all_surfaces: list[str] = []
    for m in metas:
        all_surfaces.append(m.canonical_name)
        all_surfaces.append(m.first_mention_text)
        all_surfaces.extend(m.aliases or [])

    survivor = (survivor_canonical_name or "").strip()
    if not survivor or registry.get_entity_metadata(survivor) is None:
        survivor = _pick_preferred_canonical_name(all_surfaces)
    if not survivor:
        survivor = metas[0].canonical_name
    preferred = _pick_preferred_canonical_name(all_surfaces)
    if preferred:
        if survivor.endswith("_1") and not preferred.endswith("_1"):
            survivor = preferred
        elif not _has_cyrillic(survivor) and _has_cyrillic(preferred):
            survivor = preferred

    alias_set: set[str] = set()
    for s in all_surfaces:
        t = (s or "").strip()
        if t and t.casefold() != survivor.casefold():
            alias_set.add(t)

    chunk_idxs = [m.first_mention_chunk_idx for m in metas if m.first_mention_chunk_idx is not None]
    first_idx = min(chunk_idxs) if chunk_idxs else None
    first_mention = metas[0].first_mention_text
    for m in sorted(
        metas,
        key=lambda x: (x.first_mention_chunk_idx is None, x.first_mention_chunk_idx or 10**9),
    ):
        if m.first_mention_chunk_idx == first_idx:
            first_mention = m.first_mention_text
            break

    titles_out: list[str] = []
    for m in metas:
        titles_out.extend(list(getattr(m, "titles", []) or []))

    merged_meta = EntityMetadata(
        canonical_name=survivor,
        entity_type=metas[0].entity_type,
        first_mention_text=first_mention.strip() if isinstance(first_mention, str) else survivor,
        aliases=sorted(alias_set, key=lambda x: str(x).casefold()),
        titles=titles_out,
        first_mention_chunk_idx=first_idx,
    )

    remove = {m.canonical_name for m in metas}
    out = DocumentEntityRegistry()
    for name in registry.list_all_canonical_names():
        if name in remove:
            continue
        m = registry.get_entity_metadata(name)
        if m is None:
            continue
        out.register_entity(
            canonical_name=m.canonical_name,
            entity_type=m.entity_type,
            first_mention_text=m.first_mention_text,
            aliases=list(m.aliases),
            titles=list(getattr(m, "titles", []) or []),
            first_mention_chunk_idx=m.first_mention_chunk_idx,
        )
    out.register_entity(
        canonical_name=merged_meta.canonical_name,
        entity_type=merged_meta.entity_type,
        first_mention_text=merged_meta.first_mention_text,
        aliases=list(merged_meta.aliases),
        titles=list(merged_meta.titles),
        first_mention_chunk_idx=merged_meta.first_mention_chunk_idx,
    )
    return out, survivor


def apply_llm_merge_groups_to_registry(
    registry: DocumentEntityRegistry,
    groups: list[EntityCatalogMergeGroup],
) -> tuple[DocumentEntityRegistry, dict[str, str]]:
    """Применяет группы слияния; возвращает реестр и карту old_canonical -> survivor."""
    remap: dict[str, str] = {}
    current = registry
    used: set[str] = set()

    for g in groups:
        members = list(dict.fromkeys(g.member_canonical_names))
        survivor_hint = g.survivor_canonical_name.strip()
        existing = [m for m in members if current.get_entity_metadata(m) is not None]
        if len(existing) < 2:
            continue
        overlap = used.intersection(existing)
        if overlap:
            logger.warning(
                "LLM entity merge: пропуск группы %s — пересечение с уже слитым %s",
                existing,
                overlap,
            )
            continue
        current, survivor = merge_entity_group_into_registry(
            current,
            member_canonical_names=existing,
            survivor_canonical_name=survivor_hint,
        )
        for m in existing:
            if m != survivor:
                remap[m] = survivor
            used.add(m)
        used.add(survivor)

    return current, remap


def remap_fragment_canonical_names(
    fragments: list[TextFragment],
    canonical_remap: dict[str, str],
) -> int:
    """Подменяет canonical_name в чанках; возвращает число обновлённых упоминаний."""
    if not canonical_remap:
        return 0
    updated = 0
    for frag in fragments:
        for ent in frag.entities or []:
            cn = ent.get("canonical_name")
            if not isinstance(cn, str):
                continue
            new = canonical_remap.get(cn.strip())
            if new and new != cn:
                ent["canonical_name"] = new
                updated += 1
    return updated


def registry_from_serializable(entries: list[dict[str, Any]]) -> DocumentEntityRegistry:
    reg = DocumentEntityRegistry()
    for e in entries:
        reg.register_entity(
            canonical_name=str(e["canonical_name"]),
            entity_type=str(e.get("entity_type") or "персонаж"),
            first_mention_text=str(e.get("first_mention_text") or e["canonical_name"]),
            aliases=list(e.get("aliases") or []),
            titles=list(e.get("titles") or []),
            first_mention_chunk_idx=e.get("first_mention_chunk_idx"),
        )
    return reg


def _resolve_merge_scope(
    scope: EntityCatalogMergeScope | None,
) -> EntityCatalogMergeScope:
    raw = (scope or settings.coref_llm_entity_merge_scope or "top_n").strip().casefold()
    return "all" if raw == "all" else "top_n"


async def llm_suggest_entity_catalog_merges(
    llm: BaseLanguageModel[Any],
    *,
    registry: DocumentEntityRegistry,
    mention_counts: dict[str, int],
    top_n: int | None = None,
    entity_types: set[str] | None = None,
    scope: EntityCatalogMergeScope | None = None,
) -> EntityCatalogMergeLLMResponse:
    """Один LLM-вызов: предложить группы склейки (топ-N или весь каталог персонажей)."""
    resolved_scope = _resolve_merge_scope(scope)
    cap = top_n if top_n is not None else settings.coref_llm_entity_merge_top_n
    types = entity_types if entity_types is not None else set(settings.coref_llm_entity_merge_entity_types)
    block, included = _format_catalog_block(
        registry,
        mention_counts,
        top_n=cap,
        entity_types=types,
        scope=resolved_scope,
    )
    if resolved_scope == "all":
        human = (
            f"Документ: художественная проза. Полный каталог персонажей: {len(included)} записей "
            f"(типы: {', '.join(sorted(types))}).\n\n"
            f"Каталог (canonical_name | тип | упоминаний | первое упоминание | алиасы):\n{block}\n\n"
            "Верни merge_groups для всех уверенных дублей; сомнительное — только в notes."
        )
        system = SYSTEM_ENTITY_CATALOG_LLM_MERGE_ALL
        ctx = "processing.entity_catalog_llm_merge.all"
    else:
        human = (
            f"Документ: художественная проза. Проверь топ-{cap} персонажей по числу упоминаний.\n\n"
            f"Каталог (canonical_name | тип | упоминаний | первое упоминание | алиасы):\n{block}\n\n"
            "Верни merge_groups только для уверенных склеек."
        )
        system = SYSTEM_ENTITY_CATALOG_LLM_MERGE
        ctx = "processing.entity_catalog_llm_merge"
    return await invoke_structured_llm(
        llm,
        EntityCatalogMergeLLMResponse,
        system=system,
        human=human,
        context=ctx,
    )


async def apply_optional_llm_entity_catalog_merge(
    *,
    registry: DocumentEntityRegistry | None,
    fragments: list[TextFragment],
    llm: BaseLanguageModel[Any] | None,
    top_n: int | None = None,
    scope: EntityCatalogMergeScope | None = None,
) -> tuple[DocumentEntityRegistry | None, dict[str, Any] | None]:
    """Если включено в settings — LLM merge + remap canonical_name в фрагментах."""
    if registry is None or llm is None:
        return registry, None
    if not settings.coref_llm_entity_merge_enabled:
        return registry, None
    if not registry.list_all_canonical_names():
        return registry, None

    before = len(registry.list_all_canonical_names())
    mention_counts = count_canonical_mentions_in_fragments(fragments, registry=registry)
    resolved_scope = _resolve_merge_scope(scope)

    try:
        suggestion = await llm_suggest_entity_catalog_merges(
            llm,
            registry=registry,
            mention_counts=mention_counts,
            top_n=top_n,
            scope=resolved_scope,
        )
    except Exception:
        logger.exception("LLM entity catalog merge: сбой вызова LLM, пропуск")
        return registry, None

    merged_registry, remap = apply_llm_merge_groups_to_registry(registry, suggestion.merge_groups)
    remap_count = remap_fragment_canonical_names(fragments, remap)
    after = len(merged_registry.list_all_canonical_names())

    audit: dict[str, Any] = {
        "schema_version": ENTITY_CATALOG_LLM_MERGE_SCHEMA_VERSION,
        "enabled": True,
        "scope": resolved_scope,
        "top_n": top_n or settings.coref_llm_entity_merge_top_n,
        "before_count": before,
        "after_count": after,
        "merge_groups": [g.model_dump(mode="json") for g in suggestion.merge_groups],
        "notes": list(suggestion.notes),
        "canonical_remap": remap,
        "fragment_mentions_remapped": remap_count,
        "entities_after": document_entity_registry_to_serializable_list(merged_registry),
    }
    logger.info(
        "LLM entity catalog merge: %s -> %s entities, groups=%s, remapped_mentions=%s",
        before,
        after,
        len(suggestion.merge_groups),
        remap_count,
    )
    return merged_registry, audit
