# src/kirana/world_model/schemas.py
"""Pydantic-схемы: семь доменов онтологии мира (chunk-level scan)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

WORLD_MODEL_ONTOLOGY_SCHEMA_VERSION = "2"


class EpistemicSourceKind(str, Enum):
    """Откуда в чанке берётся информация по домену (грубая классификация для последующей верификации)."""

    NARRATOR = "narrator"  # авторский голос, без явного говорящего
    CHARACTER = "character"  # речь/мысли одного персонажа → source_character_name
    DIALOGUE = "dialogue"  # несколько говорящих; при необходимости имя в source_character_name
    IN_WORLD_DOCUMENT = "in_world_document"  # письмо, свиток, вывеска, цитата кодекса
    COLLECTIVE = "collective"  # «говорят», хор, безлично
    UNKNOWN = "unknown"


class EpistemicStatementForm(str, Enum):
    """В каком виде подана информация (не путать с истиной мира)."""

    AS_WORLD_FACT = "as_world_fact"
    AS_BELIEF = "as_belief"
    AS_RUMOR = "as_rumor"
    AS_UNCERTAIN = "as_uncertain"
    AS_QUOTED_RULE = "as_quoted_rule"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class WorldOntologyDomainId(str, Enum):
    """Семь доменов (см. architecture/world_model/expert_opinion_about_ontology.md)."""

    SUBJECTS = "subjects"
    SPACE = "space"
    MECHANICS_REALITY = "mechanics_reality"
    OBJECTS = "objects"
    MEANINGS_LAWS = "meanings_laws"
    EVENTS = "events"
    SYSTEM_VARIABLES = "system_variables"


WORLD_ONTOLOGY_DOMAIN_IDS: tuple[WorldOntologyDomainId, ...] = tuple(WorldOntologyDomainId)


class DomainPresenceSlice(BaseModel):
    """Сигнал по одному домену для одного чанка."""

    has_information: bool = Field(
        description=(
            "Есть ли в этом чанке сведения, относящиеся к данному домену онтологии мира "
            "(не выдумывать; опираться только на текст чанка)"
        ),
    )
    routing_hint: str | None = Field(
        None,
        description=(
            "Если has_information=true: одна короткая строка — что отнести в «кучу» домена "
            "(для последующего углублённого извлечения)"
        ),
    )
    evidence_quote: str | None = Field(
        None,
        description="Если has_information=true: короткая дословная подстрока из чанка как опора",
    )
    epistemic_source: EpistemicSourceKind | None = Field(
        None,
        description=(
            "Если has_information=true: откуда сведения по этому домену (голос повествования, персонаж, диалог и т.д.)"
        ),
    )
    source_character_name: str | None = Field(
        None,
        description=(
            "Если источник — персонаж (character/dialogue): имя или устойчивое обращение как в тексте; иначе null"
        ),
    )
    epistemic_form: EpistemicStatementForm | None = Field(
        None,
        description="Если has_information=true: в каком виде подана информация (факт, мнение, слух и т.д.)",
    )


class ChunkOntologyScanResponse(BaseModel):
    """Structured output: один чанк — семь доменов."""

    chunk_summary: str = Field(
        description="1–2 предложения: о чём фрагмент (только по тексту чанка)",
    )
    subjects: DomainPresenceSlice = Field(
        description=(
            "Субъекты: персонажи, фракции/организации, расы/народы — кто действует и в каких группах"
        ),
    )
    space: DomainPresenceSlice = Field(
        description="Пространство: география, локации, измерения/планеты/миры — где происходит действие",
    )
    mechanics_reality: DomainPresenceSlice = Field(
        description=(
            "Механика реальности: магия/способности, технологии, бестиарий, ботаника — как устроен мир"
        ),
    )
    objects: DomainPresenceSlice = Field(
        description="Объекты: артефакты, снаряжение, материалы/ресурсы — чем пользуются",
    )
    meanings_laws: DomainPresenceSlice = Field(
        description="Смыслы и законы: религия, право, идеологии, лексикон/глоссарий",
    )
    events: DomainPresenceSlice = Field(
        description="События: хронология, фабула, поворотные точки — что произошло",
    )
    system_variables: DomainPresenceSlice = Field(
        description=(
            "Системные переменные мира: глобальные состояния (сезоны, радиация, «зима близко» и т.п.)"
        ),
    )

    def slice_for_domain(self, domain: WorldOntologyDomainId) -> DomainPresenceSlice:
        return getattr(self, domain.value)


def domain_field_descriptions() -> dict[str, str]:
    """Человекочитаемые подписи доменов (для логов/UI)."""
    return {
        WorldOntologyDomainId.SUBJECTS: "Субъекты (кто)",
        WorldOntologyDomainId.SPACE: "Пространство (где)",
        WorldOntologyDomainId.MECHANICS_REALITY: "Механика реальности (как устроен мир)",
        WorldOntologyDomainId.OBJECTS: "Объекты (чем пользуются)",
        WorldOntologyDomainId.MEANINGS_LAWS: "Смыслы и законы",
        WorldOntologyDomainId.EVENTS: "События",
        WorldOntologyDomainId.SYSTEM_VARIABLES: "Системные переменные мира",
    }
