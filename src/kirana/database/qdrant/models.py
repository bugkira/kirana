# src/kirana/database/qdrant/models.py

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel

# --- Модели для Payload ---


class BasePayload(BaseModel):
    """Базовая Pydantic модель для payload точки в Qdrant (минималистичный)."""

    model_name: str
    # Убрали 'index=True' из Field. Индексация настраивается в Qdrant.

    model_config = {"extra": "ignore"}


class ChunkPayload(BasePayload):
    """Payload для вектора чанка (object_type, text, ID, источник, entity_ids
    для RAG)."""

    object_type: Literal["chunk"] = "chunk"
    text: str  # подставлять явно (в т.ч. "" если текста нет — не через дефолт модели)
    document_id: UUID | None  # processed_doc_id; None допустим до финального saved state
    chunk_id: UUID
    source_id: UUID  # Для фильтрации поиска по документу
    unit_id: UUID | None  # Для context merging (соседние чанки по unit)
    sequence_order_in_unit: int | None  # Порядок внутри юнита
    entity_ids: list[UUID]  # явно [] если упоминаний нет


class UnitPayload(BasePayload):
    """Payload для вектора юнита (RAPTOR); та же коллекция Qdrant.

    Канон текста резюме для генерации — Elasticsearch (``summaries``), не
    payload Qdrant. Поле ``text`` в Qdrant не заполняем: передавайте явно ``""``
    в шаге upsert; вектор считается по полному тексту в памяти."""

    object_type: Literal["unit"]
    text: str  # явно (для Qdrant — см. UNIT_SUMMARY_TEXT_NOT_STORED_IN_QDRANT_PAYLOAD)
    document_id: UUID
    source_id: UUID
    structural_unit_id: UUID
    hierarchy_level: int
    child_chunk_ids: list[UUID] | None = None


class SummaryPayload(BasePayload):
    """Payload для вектора резюме (только ID и модель)."""

    summary_id: UUID
    summarized_object_id: UUID
    summarized_object_type: str


# --- Модель Точки для Передачи в Qdrant ---


class VectorPoint(BaseModel):
    """Представление точки (вектор + payload) для передачи в Qdrant."""

    id: UUID
    vector: list[float] | dict[str, list[float]]  # Один вектор или named vectors
    payload: BasePayload  # Тип payload зависит от сущности
