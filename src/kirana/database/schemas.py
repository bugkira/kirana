from __future__ import annotations

# ruff: noqa: I001, TCH003

from datetime import datetime
from typing import Any, ClassVar

from typing_extensions import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ==============================================================================
# Базовая конфигурация для Read-схем (для совместимости с ORM)
# ==============================================================================


class BaseReadSchema(BaseModel):
    """Базовая модель для чтения с поддержкой ORM."""

    model_config: ClassVar[ConfigDict] = {"from_attributes": True}


# ==============================================================================
# SourceDocument Schemas
# ==============================================================================


class SourceDocumentBase(BaseModel):
    """Базовая схема для исходного документа."""

    filepath: str
    original_filename: str | None = None
    original_format: str | None = None


class SourceDocumentCreate(SourceDocumentBase):
    """Схема для создания записи об исходном документе."""

    # Все поля берем из Base


class SourceDocumentRead(SourceDocumentBase, BaseReadSchema):
    """Схема для чтения данных об исходном документе."""

    source_id: UUID
    processing_status: str
    added_timestamp: datetime
    error_message: str | None = None
    indexing_status: str | None = None
    indexing_error: str | None = None
    indexing_updated_at: datetime | None = None
    pipeline_stage: str | None = None


class SourceDocumentUpdate(BaseModel):
    """Схема для обновления SourceDocument (частичное обновление)."""

    processing_status: str | None = None
    error_message: str | None = None
    indexing_status: str | None = None
    indexing_error: str | None = None
    indexing_updated_at: datetime | None = None
    pipeline_stage: str | None = None


# ==============================================================================
# ProcessedDocument Schemas
# ==============================================================================


class ProcessedDocumentBase(BaseModel):
    """Базовая схема для обработанного документа (без ID)."""

    title: str
    authors: list[str] = Field(default_factory=list)
    series_title: str | None = None
    series_number: int | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    processed_filepath: str | None = None
    processed_format: str | None = None
    detected_language: str | None = None


class ProcessedDocumentCreate(ProcessedDocumentBase):
    """Схема для создания записи об обработанном документе."""

    source_id: UUID  # Ссылка на исходный документ обязательна при создании


class ProcessedDocumentRead(ProcessedDocumentBase, BaseReadSchema):
    """Схема для чтения данных об обработанном документе."""

    processed_doc_id: UUID
    source_id: UUID

    @field_validator("authors", mode="before")
    @classmethod
    def _authors_from_db_null(cls, v: list[str] | None) -> list[str]:
        return v if v is not None else []

    @field_validator("raw_metadata", mode="before")
    @classmethod
    def _raw_metadata_from_db_null(cls, v: dict[str, Any] | None) -> dict[str, Any]:
        return v if v is not None else {}


class ProcessedDocumentUpdate(BaseModel):
    """Схема для обновления ProcessedDocument (частичное обновление)."""

    title: str | None = None
    authors: list[str] | None = None
    series_title: str | None = None
    series_number: int | None = None
    raw_metadata: dict[str, Any] | None = None
    processed_filepath: str | None = None
    processed_format: str | None = None
    detected_language: str | None = None


# ==============================================================================
# StructuralUnit Schemas
# ==============================================================================


class StructuralUnitBase(BaseModel):
    """Базовая схема для структурной единицы (без ID)."""

    unit_type: str  # e.g., 'chapter', 'section', 'paragraph'
    sequence_order: int
    title: str | None = None
    parsing_method: str | None = None
    parent_unit_id: UUID | None = None


class StructuralUnitCreate(StructuralUnitBase):
    """Схема для создания структурной единицы."""

    processed_doc_id: UUID


class StructuralUnitRead(StructuralUnitBase, BaseReadSchema):
    """Схема для чтения данных о структурной единице."""

    unit_id: UUID
    processed_doc_id: UUID


class StructuralUnitUpdate(BaseModel):
    """Схема для обновления StructuralUnit (частичное обновление)."""

    unit_type: str | None = None
    sequence_order: int | None = None
    title: str | None = None
    parsing_method: str | None = None
    parent_unit_id: UUID | None = None


class StructuralUnitReadWithChildren(StructuralUnitRead):
    """StructuralUnit, дополненный деревом дочерних элементов."""

    children: list[StructuralUnitReadWithChildren] = Field(default_factory=list)


# ==============================================================================
# Chunk Schemas
# ==============================================================================


class ChunkBase(BaseModel):
    """Базовая схема для фрагмента (чанка) (без ID)."""

    sequence_order_in_unit: int
    chunking_method: str | None = None
    token_count: int | None = None


class ChunkCreate(ChunkBase):
    """Схема для создания метаданных чанка."""

    unit_id: UUID
    processed_doc_id: UUID


class ChunkRead(ChunkBase, BaseReadSchema):
    """Схема для чтения метаданных чанка."""

    chunk_id: UUID
    unit_id: UUID
    processed_doc_id: UUID
    # Важно: Текст чанка не хранится здесь, его нужно получать отдельно из ES


class ChunkUpdate(BaseModel):
    """Схема для обновления Chunk (частичное обновление)."""

    sequence_order_in_unit: int | None = None
    chunking_method: str | None = None
    token_count: int | None = None


# ==============================================================================
# NamedEntityMention Schemas
# ==============================================================================


class NamedEntityMentionBase(BaseModel):
    """Базовая схема для упоминания именной сущности (без ID)."""

    entity_text: str
    entity_type: str  # e.g., 'PERSON', 'LOCATION', 'ORG'
    start_offset_in_chunk: int | None = None
    end_offset_in_chunk: int | None = None
    ner_model_used: str | None = None
    confidence_score: float | None = None


class NamedEntityMentionCreate(NamedEntityMentionBase):
    """Схема для создания записи об именованной сущности."""

    chunk_id: UUID
    entity_id: UUID | None = None  # Ссылка на каноническую сущность (заполняется после Coref)


class NamedEntityMentionRead(NamedEntityMentionBase, BaseReadSchema):
    """Схема для чтения данных об именованной сущности."""

    mention_id: UUID
    chunk_id: UUID
    entity_id: UUID | None = None


class NamedEntityMentionUpdate(BaseModel):
    """Схема для обновления NamedEntityMention (частичное обновление)."""

    entity_text: str | None = None
    entity_type: str | None = None
    start_offset_in_chunk: int | None = None
    end_offset_in_chunk: int | None = None
    ner_model_used: str | None = None
    confidence_score: float | None = None
    entity_id: UUID | None = None


class AggregatedEntityMention(BaseModel):
    """Схема для агрегированной сущности с информацией о множественных
    упоминаниях."""

    entity_text: str
    entity_type: str
    mention_count: int  # Общее количество упоминаний
    chunk_ids: list[UUID]  # Список chunk_id, где найдена сущность
    avg_confidence_score: float | None = None  # Средний confidence score
    ner_model_used: str | None = None  # Модель NER (если одинаковая для всех)


# ==============================================================================
# Entity Schemas (Coreference Resolution)
# ==============================================================================


class EntityBase(BaseModel):
    """Базовая схема для канонической сущности (без ID)."""

    canonical_name: str = Field(description="Каноническое имя сущности")
    entity_type: str = Field(description="Тип сущности (PERSON, LOC, ORG и т.д.)")
    first_mention_text: str = Field(description="Текст первого упоминания")
    aliases: list[str] = Field(
        default_factory=list,
        description="Альтернативные имена, местоимения, прозвища",
    )
    titles: list[str] = Field(
        default_factory=list,
        description="Титулы/роли персонажа (например: граф, капитан, профессор).",
    )


class EntityCreate(EntityBase):
    """Схема для создания канонической сущности."""

    processed_doc_id: UUID = Field(description="ID обработанного документа")
    first_mention_chunk_id: UUID | None = Field(None, description="ID чанка с первым упоминанием")


class EntityRead(EntityBase, BaseReadSchema):
    """Схема для чтения данных о канонической сущности."""

    entity_id: UUID
    processed_doc_id: UUID
    first_mention_chunk_id: UUID | None
    created_at: datetime

    @field_validator("aliases", "titles", mode="before")
    @classmethod
    def _entity_read_lists_from_db_null(cls, v: list[str] | None) -> list[str]:
        return v if v is not None else []


class EntityUpdate(BaseModel):
    """Схема для обновления Entity (частичное обновление)."""

    canonical_name: str | None = None
    entity_type: str | None = None
    first_mention_text: str | None = None
    aliases: list[str] | None = None
    titles: list[str] | None = None
    first_mention_chunk_id: UUID | None = None


# ==============================================================================
# InternalLink Schemas
# ==============================================================================


class InternalLinkBase(BaseModel):
    """Базовая схема для внутренней ссылки (без ID)."""

    link_context: str | None = None
    link_type: str | None = None  # e.g., 'explicit', 'semantic'


class InternalLinkCreate(InternalLinkBase):
    """Схема для создания записи о внутренней ссылке."""

    source_chunk_id: UUID
    target_chunk_id: UUID

    @model_validator(mode="after")
    def check_different_chunks(self: Self) -> Self:
        """Убедиться, что ссылка не ведет на саму себя."""
        if self.source_chunk_id == self.target_chunk_id:
            msg = "source_chunk_id and target_chunk_id cannot be the same"
            raise ValueError(msg)
        return self


class InternalLinkRead(InternalLinkBase, BaseReadSchema):
    """Схема для чтения данных о внутренней ссылке."""

    link_id: UUID
    source_chunk_id: UUID
    target_chunk_id: UUID


class InternalLinkUpdate(BaseModel):
    """Схема для обновления InternalLink (частичное обновление)."""

    link_context: str | None = None
    link_type: str | None = None


# ==============================================================================
# Summary Schemas (Предполагаем, что текст резюме нужен для передачи/чтения)
# ==============================================================================


class SummaryBase(BaseModel):
    """Базовая схема для резюме (без ID)."""

    summary_text: str
    summary_model_name: str | None = None


class SummaryCreate(SummaryBase):
    """Схема для создания резюме."""

    summarized_object_id: UUID  # ID unit'а или chunk'а
    summarized_object_type: str  # 'unit' or 'chunk'


class SummaryRead(SummaryBase, BaseReadSchema):
    """Схема для чтения резюме (может приходить из ES или VectorDB Payload)."""

    summary_id: UUID  # Должен быть сгенерирован и храниться где-то (в ES?)
    summarized_object_id: UUID
    summarized_object_type: str
    # Важно: Этот 'Read' может использоваться для данных, приходящих НЕ из PG,
    # поэтому наследование от BaseReadSchema может быть избыточным или требовать настройки.


# ==============================================================================
# Дополнительные схемы для Поиска / RAG (примеры)
# ==============================================================================


class SearchResultItem(BaseModel):
    """Элемент результата поиска."""

    chunk_id: UUID
    processed_doc_id: UUID
    source_id: UUID
    unit_id: UUID
    content: str  # Извлеченный текст чанка
    score: float  # Релевантность (из ES или VectorDB)
    metadata: dict[str, Any] = Field(default_factory=dict)  # Доп. метаданные


# ==============================================================================
# NerEntityCategory Schemas
# ==============================================================================


class NerEntityCategoryBase(BaseModel):
    """Базовая схема для категории NER (без ID)."""

    category_name: str = Field(..., max_length=100, description="Название категории сущности")
    description: str | None = Field(None, description="Описание категории")
    is_active: bool = Field(default=True, description="Активна ли категория")


class NerEntityCategoryCreate(NerEntityCategoryBase):
    """Схема для создания категории NER."""


class NerEntityCategoryRead(NerEntityCategoryBase, BaseReadSchema):
    """Схема для чтения данных о категории NER."""

    category_id: UUID
    created_at: datetime
    updated_at: datetime


class NerEntityCategoryUpdate(BaseModel):
    """Схема для обновления категории NER (частичное обновление)."""

    category_name: str | None = Field(None, max_length=100)
    description: str | None = None
    is_active: bool | None = None
