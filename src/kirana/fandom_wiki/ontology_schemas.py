# src/kirana/fandom_wiki/ontology_schemas.py
"""Доменные схемы компиляции онтологии документа O_d (не LLM-output)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

ONTOLOGY_SCHEMA_VERSION = "1"

Applicability = Literal["high", "medium", "low"]
_SLOT_GROUPS = frozenset({
    "identity_bio",
    "physical",
    "family",
    "social",
    "affiliation",
    "special",
    "canon_placement",
    "ungrouped",
})
SlotGroup = Literal[
    "identity_bio",
    "physical",
    "family",
    "social",
    "affiliation",
    "special",
    "canon_placement",
    "ungrouped",
]


class OntologySlotProposal(BaseModel):
    """Слот атрибута, который уместно раскрыть по персонажу (O0)."""

    slot_id: str = Field(
        ...,
        description="Стабильный snake_case идентификатор, латиница, без пробелов",
        min_length=1,
        max_length=64,
    )
    label_ru: str = Field(..., min_length=1, max_length=120)
    group: SlotGroup = "identity_bio"
    applicability: Applicability = "medium"
    rationale: str = Field(default="", max_length=400)

    @field_validator("group", mode="before")
    @classmethod
    def _coerce_group(cls, value: object) -> object:
        """LLM иногда подставляет magic_system, skills и т.п. вместо enum group."""
        if isinstance(value, str) and value.strip().lower() in _SLOT_GROUPS:
            return value.strip().lower()
        return "special"


class OntologyRelationProposal(BaseModel):
    """Тип связи с другими сущностями, релевантный персонажу (O0)."""

    pred_id: str = Field(..., min_length=1, max_length=64)
    label_ru: str = Field(..., min_length=1, max_length=120)
    applicability: Applicability = "medium"
    rationale: str = Field(default="", max_length=400)


class OntologyAvoidSlot(BaseModel):
    """Слот, который для этого персонажа вводит в заблуждение."""

    slot_id: str
    rationale: str = Field(default="", max_length=300)


class EntityOntologySchema(BaseModel):
    """Локальная схема персонажа Schema_e (результат O0)."""

    entity_id: UUID
    canonical_name: str
    attribute_slots: list[OntologySlotProposal] = Field(default_factory=list)
    relation_kinds: list[OntologyRelationProposal] = Field(default_factory=list)
    avoid_slots: list[OntologyAvoidSlot] = Field(default_factory=list)
    source_mention_count: int = 0
    source_chunk_excerpt_chars: int = 0
    source_wiki_claim_count: int = 0


class OntologySlotDefinition(BaseModel):
    """Каноническое описание слота в O_d после слияния."""

    slot_id: str
    label_ru: str
    group: SlotGroup = "identity_bio"
    tier: Literal["core", "book", "spec"] = "book"
    entity_count: int = Field(
        default=0,
        description="Число персонажей в Schema_e, где встретился slot_id",
    )


class OntologyPredicateDefinition(BaseModel):
    pred_id: str
    label_ru: str
    tier: Literal["core", "book"] = "book"
    entity_count: int = 0


class DocumentOntology(BaseModel):
    """Скомпилированная онтология книги O_d."""

    schema_version: str = ONTOLOGY_SCHEMA_VERSION
    processed_doc_id: UUID
    s_core: list[str] = Field(default_factory=list)
    s_book: list[str] = Field(default_factory=list)
    s_spec: dict[str, list[str]] = Field(
        default_factory=dict,
        description="entity_id (str) -> slot_id только для этого персонажа",
    )
    p_core: list[str] = Field(default_factory=list)
    p_book: list[str] = Field(default_factory=list)
    slot_catalog: list[OntologySlotDefinition] = Field(default_factory=list)
    predicate_catalog: list[OntologyPredicateDefinition] = Field(default_factory=list)
    slot_aliases: dict[str, str] = Field(
        default_factory=dict,
        description="синоним slot_id -> канонический slot_id",
    )
    entities_in_o0: int = 0
    merge_notes: list[str] = Field(default_factory=list)
