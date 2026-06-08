# src/kirana/world_model/mechanics_fundamentals.py
"""Синтез MechanicsFundamentalsV0 по куче домена mechanics_reality (structured output)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from kirana.fandom_wiki.llm.factory import create_fandom_wiki_llm
from kirana.world_model.extractor import invoke_structured_world_model
from kirana.world_model.piles import PileEntry
from kirana.world_model.schemas import EpistemicSourceKind, EpistemicStatementForm

MECHANICS_FUNDAMENTALS_SCHEMA_VERSION = "mechanics_fundamentals_v0"


class MechanicsEvidenceItem(BaseModel):
    """Одна опора для тезиса по оси."""

    quote: str = Field(description="Короткая дословная цитата из переданных фрагментов")
    chunk_id: str | None = Field(None, description="Идентификатор чанка, если известен")
    epistemic_note: str | None = Field(
        None,
        description="Кратко: чей голос / как подано (если отличается от факта повествования)",
    )


class MechanicsStringAxis(BaseModel):
    """Ось с текстовым значением или пробелом в знаниях."""

    value: str | None = Field(
        None,
        description="Сжатая формулировка по оси; null если unknown или недостаточно текста",
    )
    evidence: list[MechanicsEvidenceItem] = Field(
        default_factory=list,
        description="Цитаты из кучи; пусто, если value=null и данных нет",
    )


class MechanicsRuleHardnessAxis(BaseModel):
    """Предсказуемость правил (hard/soft magic и аналоги)."""

    value: Literal["hard", "soft", "mixed", "unknown"] = Field(
        default="unknown",
        description="hard — явные правила; soft — каприз/метафора; mixed; unknown",
    )
    evidence: list[MechanicsEvidenceItem] = Field(default_factory=list)


class MechanicsFundamentalsAxes(BaseModel):
    """Оси из architecture/world_model/MECHANICS_PILE_DEEP_RESEARCH_BRIEF.md."""

    impulse_source: MechanicsStringAxis = Field(
        default_factory=MechanicsStringAxis,
        description="Откуда импульс изменения реальности (энергия, техника, вера, …)",
    )
    access: MechanicsStringAxis = Field(
        default_factory=MechanicsStringAxis,
        description="Кто и как получает доступ к силе/технике",
    )
    modality: MechanicsStringAxis = Field(
        default_factory=MechanicsStringAxis,
        description="Как воля превращается в эффект: слово, ритуал, инструмент, тело, …",
    )
    costs_and_limits: MechanicsStringAxis = Field(
        default_factory=MechanicsStringAxis,
        description="Цена, лимиты, масштаб, необратимость",
    )
    rule_hardness: MechanicsRuleHardnessAxis = Field(
        default_factory=lambda: MechanicsRuleHardnessAxis(value="unknown"),
    )
    biosphere_interface: MechanicsStringAxis = Field(
        default_factory=MechanicsStringAxis,
        description="Связь необычной флоры/фауны с правилами мира; может быть пусто",
    )


class CrossDomainHooks(BaseModel):
    """Зацепки для следующих доменов (не глубокое заполнение)."""

    needs_geography: bool = False
    needs_meanings_laws: bool = False
    notes: str | None = None


class MechanicsFundamentalsV0(BaseModel):
    """Черновик фундаментальной механики мира по куче mechanics_reality."""

    schema_version: str = Field(default=MECHANICS_FUNDAMENTALS_SCHEMA_VERSION)
    summary: str = Field(
        description="2–5 предложений: как устроены сила/энергия/техника и отличия от обычной физики",
    )
    axes: MechanicsFundamentalsAxes
    unresolved: list[str] = Field(
        default_factory=list,
        description="Явные лакуны («в тексте не ясно …»)",
    )
    cross_domain_hooks: CrossDomainHooks = Field(default_factory=CrossDomainHooks)


MECHANICS_SYNTHESIS_SYSTEM = """Ты аналитик художественного мира. Тебе дана КУЧА фрагментов домена
«mechanics_reality» (цитаты и метаданные из chunk-scan). Задача — собрать черновик
«как устроена реальность на фундаментальном уровне»: сила, энергия, технология, отличия от бытовой физики,
необычная биота, если она задаёт правила.

Правила:
- Опирайся только на переданные фрагменты. Не подставляй жанровые клише без опоры в тексте.
- Различай факт повествования и мнение персонажа: если сигнал только из речи — отрази это в epistemic_note у evidence.
- Поле value у осей может быть null, если данных нет; тогда evidence может быть пустым для этой оси.
- rule_hardness: hard если правила явные и предсказуемые; soft если магия/сила капризна или метафорична; mixed; unknown.
- summary — связный текст без перечисления жанра («это уся»).
"""


def format_pile_entries_for_mechanics_human(pile_entries: list[PileEntry]) -> str:
    """Текст пользовательского сообщения: перечень вкладов кучи."""
    if not pile_entries:
        return "Фрагментов нет.\n"

    parts: list[str] = [
        "Ниже — куча домена mechanics_reality. Собери MechanicsFundamentalsV0.\n\n",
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


def pile_entry_from_mapping(raw: dict[str, Any]) -> PileEntry:
    """Десериализация вклада кучи из JSON (скрипт, тесты)."""
    es_raw = raw.get("epistemic_source")
    ef_raw = raw.get("epistemic_form")
    es: EpistemicSourceKind | None = None
    ef: EpistemicStatementForm | None = None
    if es_raw is not None and str(es_raw).strip():
        es = EpistemicSourceKind(str(es_raw))
    if ef_raw is not None and str(ef_raw).strip():
        ef = EpistemicStatementForm(str(ef_raw))
    return PileEntry(
        chunk_id=str(raw.get("chunk_id", "")),
        routing_hint=raw.get("routing_hint"),
        evidence_quote=raw.get("evidence_quote"),
        chunk_excerpt=raw.get("chunk_excerpt"),
        epistemic_source=es,
        source_character_name=raw.get("source_character_name"),
        epistemic_form=ef,
    )


async def synthesize_mechanics_fundamentals(
    pile_entries: list[PileEntry],
    *,
    llm: Any | None = None,
) -> MechanicsFundamentalsV0:
    """Один structured-вызов: куча → MechanicsFundamentalsV0."""
    resolved = llm or create_fandom_wiki_llm(phase="a")
    if resolved is None:
        msg = "synthesize_mechanics_fundamentals: LLM не сконфигурирован"
        raise RuntimeError(msg)
    human = format_pile_entries_for_mechanics_human(pile_entries)
    return await invoke_structured_world_model(
        resolved,
        MechanicsFundamentalsV0,
        system=MECHANICS_SYNTHESIS_SYSTEM,
        human=human,
        stage_context="mechanics_fundamentals_synthesis",
    )
