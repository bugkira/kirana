# src/kirana/database/elasticsearch/models.py

from __future__ import annotations  # Для возможной связи моделей

from uuid import UUID

from pydantic import BaseModel, Field

# --- Внутренняя модель документа Chunk в Elasticsearch ---


class ChunkDocES(BaseModel):
    """Pydantic модель для документа в индексе 'chunks' Elasticsearch."""

    # --- ID и Связи ---
    chunk_id: UUID  # Должен совпадать с _id документа и PG.chunk_id
    unit_id: UUID
    processed_doc_id: UUID
    source_id: UUID

    # --- Текстовый Контент ---
    text_content_original: str
    text_content_resolved: str | None = None

    # --- Метаданные для Фильтрации/Сортировки ---
    sequence_order_in_unit: int
    chunking_method: str | None = None
    token_count: int | None = None
    detected_language: str | None = None
    entity_ids: list[UUID] = Field(
        default_factory=list,
    )  # Для entity-aware поиска (маппинг: keyword)

    # Важно: Pydantic v2+ .model_dump() (вместо .dict()) используется для сериализации


# --- Внутренняя модель документа Summary в Elasticsearch ---


class SummaryDocES(BaseModel):
    """Pydantic модель для документа в индексе 'summaries' Elasticsearch."""

    # --- ID и Связи ---
    summary_id: UUID  # Должен совпадать с _id документа
    summarized_object_id: UUID  # unit_id или chunk_id
    summarized_object_type: str  # 'unit' или 'chunk'

    # --- Текст ---
    summary_text: str

    # --- Метаданные ---
    summary_model_name: str | None = None

    # --- Для юнитов (RAPTOR): опциональные поля для RAG (фильтр по уровню, переход к цитатам) ---
    document_id: UUID | None = None  # processed_doc_id
    hierarchy_level: int | None = None  # глубина ноды (0 = корень/глава)
    child_chunk_ids: list[UUID] | None = None  # ID чанков, входящих в этот юнит (для citation)


# --- (Опционально) Внутренняя модель документа StructuralUnit в Elasticsearch ---


class StructuralUnitDocES(BaseModel):
    """Pydantic модель для документа в индексе 'structural_units_text'
    Elasticsearch."""

    # --- ID и Связи ---
    unit_id: UUID  # Должен совпадать с _id документа
    processed_doc_id: UUID
    source_id: UUID
    parent_unit_id: UUID | None = None

    # --- Текст и Заголовок ---
    unit_text_content: str
    title: str | None = None

    # --- Метаданные ---
    unit_type: str
    sequence_order: int
    detected_language: str | None = None


# --- Внутренняя модель документа Entity в Elasticsearch ---


class EntityDocES(BaseModel):
    """Pydantic модель для документа в индексе 'entities' Elasticsearch."""

    # --- ID и Связи ---
    mention_id: UUID  # Должен совпадать с _id документа
    chunk_id: UUID
    unit_id: UUID
    processed_doc_id: UUID

    # --- Сущность ---
    entity_text: str  # Текст сущности (для полнотекстового поиска)
    entity_type: str  # Тип сущности (keyword для фильтрации)

    # --- Позиция и метаданные ---
    start_offset_in_chunk: int | None = None
    end_offset_in_chunk: int | None = None
    confidence_score: float | None = None
    ner_model_used: str | None = None

    # Важно: Pydantic v2+ .model_dump() (вместо .dict()) используется для сериализации
