# src/kirana/world_model/geography_fundamentals.py
"""Синтез GeographyFundamentalsV0 по куче домена geography_space (structured output)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm
from kirana.world_model.extractor import invoke_structured_world_model
from kirana.world_model.piles import PileEntry  # noqa: TCH001

GEOGRAPHY_FUNDAMENTALS_SCHEMA_VERSION = "geography_fundamentals_v0"


class GeographyEvidenceItem(BaseModel):
    """Одна опора для тезиса по полю или оси."""

    quote: str = Field(description="Короткая дословная цитата из переданных фрагментов")
    chunk_id: str | None = Field(None, description="Идентификатор чанка, если известен")
    epistemic_note: str | None = Field(
        None,
        description="Кратко: чей голос / легенда / карта персонажа (если отличается от факта повествования)",
    )


class GeographyStringAxis(BaseModel):
    """Поле с текстовым значением или пробелом в знаниях."""

    value: str | None = Field(
        None,
        description=(
            "Сжатая формулировка; null если unknown. "
            "Можно явно указать «not_applicable», если вопрос к тексту неприменим."
        ),
    )
    evidence: list[GeographyEvidenceItem] = Field(
        default_factory=list,
        description="Цитаты из кучи; пусто, если value=null и данных нет",
    )


class GeographyMacroPhysicalSketch(BaseModel):
    """Макро-местность: «карта словами», без геодезии. См. GEOGRAPHY_PILE_DEEP_RESEARCH_BRIEF.md."""

    narrative: str = Field(
        ...,
        min_length=1,
        description="Один связный абзац: где что лежит относительно друг друга (крупные куски мира)",
    )
    major_landforms: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Материк(и), островные группы, горные цепи, крупные леса/пустыни — как в тексте",
    )
    hydrography: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Океаны, моря, заливы, крупные реки — если есть сигнал в тексте",
    )
    climate_or_biome_hints: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Климатические пояса, биомы, сезонность — если есть сигнал",
    )
    coarse_orientation: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="«На западе острова», «под материком», «сбоку по четвёртому измерению» — только из текста",
    )


class GeographyFundamentalsAxes(BaseModel):
    """Оси из architecture/world_model/GEOGRAPHY_PILE_DEEP_RESEARCH_BRIEF.md."""

    spatial_model: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Планета, плоский мир, мультимир, «этажерка» планов, иное",
    )
    scale_and_topology: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Непрерывная карта vs изолированные куски; границы мира",
    )
    mobility_between_parts: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Как ходят между частями: дорога, портал, ритуал, смерть-сон, запреты",
    )
    layers_and_dimensions: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Подземелья, небесные слои, зеркальные миры — если в тексте есть сигнал",
    )
    local_taxonomy: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Как в мире группируют и именуют места (официально / народ / миф)",
    )
    cartography_in_world: GeographyStringAxis = Field(
        default_factory=GeographyStringAxis,
        description="Карты в сюжете; кто рисует; расхождение карта vs реальность",
    )


class GeographyCrossDomainHooks(BaseModel):
    """Зацепки для соседних доменов."""

    needs_mechanics_link: bool = False
    needs_polities_factions: bool = False
    notes: str | None = None


class GeographyFundamentalsV0(BaseModel):
    """Черновик географии и местной таксономии по куче geography_space."""

    schema_version: str = Field(default=GEOGRAPHY_FUNDAMENTALS_SCHEMA_VERSION)
    summary: str = Field(
        ...,
        min_length=1,
        description="2–5 предложений: как устроено пространство мира (топология + макро-местность в целом)",
    )
    macro_physical_sketch: GeographyMacroPhysicalSketch
    axes: GeographyFundamentalsAxes
    unresolved: list[str] = Field(
        default_factory=list,
        description="Явные лакуны («в тексте не ясно …»)",
    )
    cross_domain_hooks: GeographyCrossDomainHooks = Field(default_factory=GeographyCrossDomainHooks)


GEOGRAPHY_SYNTHESIS_SYSTEM = """Ты аналитик художественного мира. Тебе дана КУЧА фрагментов домена
«geography_space» (цитаты и метаданные из chunk-scan). Задача — собрать черновик
«как устроено пространство и местность»: топология (один мир / несколько / планы-слои),
макро-местность (крупные суши и воды, рельеф, климат/биомы по тексту, грубая ориентация),
перемещения между частями, таксономия названий мест, карты внутри сюжета.

Правила:
- Опирайся только на переданные фрагменты. Не подставляй жанровые карты без опоры в тексте.
- Различай факт повествования, мнение персонажа и внутриигровую легенду: при необходимости epistemic_note у evidence.
- Поле value у осей и у полей macro_physical_sketch.* может быть null, если данных нет; evidence тогда пустой.
- Не строй детальную геодезию (км, точные координаты). Нужен «макро-скетч словами»: материк, море, горы,
  второй материк, россыпь островов, слои «внизу/наверху/сбоку по измерению» — только если это следует из текста.
- macro_physical_sketch.narrative — один абзац, связывающий крупные куски; не дублируй весь summary дословно,
  но и не оставляй narrative пустым при явных якорях местности в куче.
- summary — связный обзор без перечисления жанра («это типичное фэнтези»).
"""


def format_pile_entries_for_geography_human(pile_entries: list[PileEntry]) -> str:
    """Текст пользовательского сообщения: перечень вкладов кучи."""
    if not pile_entries:
        return "Фрагментов нет.\n"

    parts: list[str] = [
        "Ниже — куча домена geography_space. Собери GeographyFundamentalsV0.\n\n",
    ]
    for i, e in enumerate(pile_entries, 1):
        parts.append(f"### Вклад {i} (chunk_id={e.chunk_id})\n")
        if e.routing_hint:
            parts.append(f"routing_hint: {e.routing_hint}\n")
        if e.evidence_quote:
            parts.append(f"evidence_quote: {e.evidence_quote}\n")
        if e.epistemic_source:
            parts.append(f"epistemic_source: {e.epistemic_source}\n")
        if e.source_character_name:
            parts.append(f"source_character_name: {e.source_character_name}\n")
        if e.epistemic_form:
            parts.append(f"epistemic_form: {e.epistemic_form}\n")
        if e.chunk_excerpt:
            parts.append("chunk_excerpt:\n---\n")
            parts.append(e.chunk_excerpt)
            parts.append("\n---\n")
        parts.append("\n")
    return "".join(parts)


async def synthesize_geography_fundamentals(
    pile_entries: list[PileEntry],
    *,
    llm: Any | None = None,
) -> GeographyFundamentalsV0:
    """Один structured-вызов: куча → GeographyFundamentalsV0."""
    resolved = llm or create_fandom_wiki_llm(phase="a")
    if resolved is None:
        msg = "synthesize_geography_fundamentals: LLM не сконфигурирован"
        raise RuntimeError(msg)
    human = format_pile_entries_for_geography_human(pile_entries)
    return await invoke_structured_world_model(
        resolved,
        GeographyFundamentalsV0,
        system=GEOGRAPHY_SYNTHESIS_SYSTEM,
        human=human,
        stage_context="geography_fundamentals_synthesis",
    )
