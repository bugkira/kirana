# src/kirana/fandom_wiki/ontology_llm_schemas.py
"""Structured output для LLM: O0 (Schema_e) и O1 (слияние в O_d)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

from kirana.fandom_wiki.ontology_schemas import (
    OntologyAvoidSlot,
    OntologyRelationProposal,
    OntologySlotProposal,
    SlotGroup,
)

ONTOLOGY_LLM_SCHEMA_VERSION = "1"


class EntityOntologySchemaLLMResponse(BaseModel):
    """Structured output Phase O0 (entity_id задаётся снаружи)."""

    attribute_slots: list[OntologySlotProposal] = Field(default_factory=list)
    relation_kinds: list[OntologyRelationProposal] = Field(default_factory=list)
    avoid_slots: list[OntologyAvoidSlot] = Field(default_factory=list)
    build_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _unwrap_attribute_slots_list_root(cls, data: object) -> object:
        """Иногда модель возвращает корневой JSON-массив attribute_slots вместо объекта."""
        if isinstance(data, list) and data and isinstance(data[0], dict) and "slot_id" in data[0]:
            return {"attribute_slots": data}
        return data

    @field_validator("avoid_slots", mode="before")
    @classmethod
    def _coerce_avoid_slots(cls, value: object) -> object:
        """Qwen при strict JSON иногда отдаёт avoid_slots как список slot_id-строк."""
        if not isinstance(value, list):
            return value
        out: list[object] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append({"slot_id": item.strip().lower(), "rationale": ""})
            else:
                out.append(item)
        return out


class MergedSlotLLM(BaseModel):
    slot_id: str
    label_ru: str
    group: SlotGroup = "identity_bio"
    tier: str = Field(description="core | book | spec")
    aliases: list[str] = Field(default_factory=list)


class MergedPredicateLLM(BaseModel):
    pred_id: str
    label_ru: str
    tier: str = "core"
    aliases: list[str] = Field(default_factory=list)


class EntitySpecSlotsLLM(BaseModel):
    """Слоты, семантически уникальные для одного персонажа (как в аудите O_d)."""

    entity_name: str
    spec_slot_ids: list[str] = Field(default_factory=list)


class SemanticGroupNoteLLM(BaseModel):
    """Смысловой кластер слотов (для отчёта, не обязателен)."""

    group_label: str
    slot_ids: list[str] = Field(default_factory=list)


class DocumentOntologyMergeLLMResponse(BaseModel):
    """Structured output Phase O1: слияние в O_d (частотное и/или семантическое)."""

    slots: list[MergedSlotLLM] = Field(default_factory=list)
    predicates: list[MergedPredicateLLM] = Field(default_factory=list)
    slot_aliases: dict[str, str] = Field(default_factory=dict)
    entity_spec: list[EntitySpecSlotsLLM] = Field(
        default_factory=list,
        description="Уникальные для персонажа slot_id (не дублировать core/book)",
    )
    semantic_groups: list[SemanticGroupNoteLLM] = Field(
        default_factory=list,
        description="Опциональная группировка по смыслу (идентификация, биография, …)",
    )
    merge_notes: list[str] = Field(default_factory=list)
