# src/kirana/fandom_wiki/llm_schemas.py
"""Pydantic-схемы ответов LLM для слоя фандом-вики (отдельно от контракта хранения черновика)."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from kirana.fandom_wiki.schemas import (
    CharacterInfoboxDraft,
    FandomCharacterArticleDraft,
    SectionIntent,
    SourcedClaim,
)

FANDOM_WIKI_LLM_SCHEMA_VERSION = "1"


class WikiFactFromChunk(BaseModel):
    """Один извлечённый факт из чанка (до слияния по документу)."""

    statement: str = Field(description="Утверждение на естественном языке, опирающееся на чанк")
    evidence_quote: str = Field(
        description="Короткая цитата из чанка, подтверждающая утверждение (подстрока исходного текста)",
    )
    section_intent: SectionIntent | None = Field(
        None,
        description="Предлагаемая секция статьи",
    )
    infobox_slot_id: str | None = Field(
        None,
        description="Предлагаемый слот инфобокса (латиница), если уместно",
    )
    confidence: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Уверенность модели",
    )
    ambiguity_note: str | None = Field(
        None,
        description="Неоднозначность, оговорки",
    )


class EntityWikiExtractionForChunk(BaseModel):
    """Факты по одной сущности в рамках одного чанка."""

    entity_id: UUID
    canonical_name: str = Field(description="Имя сущности из входа; для сверки")
    facts: list[WikiFactFromChunk] = Field(default_factory=list)


class ChunkWikiExtractionLLMResponse(BaseModel):
    """Structured output Phase A: один чанк, список целевых персонажей."""

    entities: list[EntityWikiExtractionForChunk] = Field(
        default_factory=list,
        description="По каждой переданной сущности — факты из текста чанка",
    )
    other_mentioned_names: list[str] = Field(
        default_factory=list,
        description="Другие имена в тексте без привязки к entity_id (не создавать страницы)",
    )


class MergedClaimsPackage(BaseModel):
    """Phase B (и промежуточные пакеты при батчинге): итог слияния по сущности в документе."""

    claims: list[SourcedClaim] = Field(default_factory=list)
    merge_rationale: str | None = Field(
        None,
        description="Краткое пояснение слияния для аудита",
    )
    conflict_notes: list[str] = Field(
        default_factory=list,
        description="Зафиксированные противоречия или сомнения",
    )
    discarded_redundant_fact_indices: list[int] = Field(
        default_factory=list,
        description="Индексы исходных фактов, отброшенные как дубли (по порядку во входном списке)",
    )


class CharacterDraftBuildResponse(BaseModel):
    """Phase C: финальный черновик статьи из списка SourcedClaim."""

    draft: FandomCharacterArticleDraft
    build_notes: str | None = Field(
        None,
        description="Заметки сборки (без новых фактов)",
    )


class PlannedSectionNode(BaseModel):
    """Узел плана Phase C (staged): intent, опциональный подзаголовок, индексы claims, дети."""

    intent: SectionIntent
    heading_display: str | None = Field(
        None,
        description="Для подразделов (например глава); у корневых секций обычно пусто",
    )
    claim_indices: list[int] = Field(
        default_factory=list,
        description="Индексы (0-based) в массиве claims из запроса планирования",
    )
    children: list[PlannedSectionNode] = Field(default_factory=list)


class CharacterDraftStructurePlanResponse(BaseModel):
    """Staged Phase C, шаг 1: только структура и распределение claims по секциям (без прозы)."""

    character_title: str = Field(description="Каноническое имя персонажа")
    roots: list[PlannedSectionNode] = Field(
        default_factory=list,
        description="Корневые секции статьи в порядке вывода; дерево через children",
    )
    build_notes: str | None = Field(None, description="Служебные заметки без новых фактов")


class SectionBodyLLMResponse(BaseModel):
    """Staged Phase C: тело одной секции (markdown)."""

    body_md: str = Field(description="Текст секции in-universe, только из переданных claims")
    build_notes: str | None = None


class LeadFinalLLMResponse(BaseModel):
    """Staged Phase C: лид после написания тела."""

    lead: str = Field(description="1–4 предложения, резюме уже написанного тела, in-universe")
    build_notes: str | None = None


class InfoboxFinalLLMResponse(BaseModel):
    """Staged Phase C: инфобокс после тела (слоты из claims)."""

    infobox: CharacterInfoboxDraft | None = None
    build_notes: str | None = None


class WikiInternalLinkSpan(BaseModel):
    """Одна ссылка: точная подстрока surface в сегменте → [[target|surface]] (позиция ищется в коде)."""

    segment_id: str = Field(description="lead или sec_N в порядке обхода DFS секций")
    target_wiki_title: str = Field(description="Заголовок страницы из списка допустимых (wiki_title)")
    surface: str = Field(description="Точная подстрока сегмента, как в тексте (падеж, пробелы)")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class WikiInternalLinkingLLMResponse(BaseModel):
    """Ответ модели на задачу проставления внутренних ссылок по сегментам."""

    links: list[WikiInternalLinkSpan] = Field(default_factory=list)
