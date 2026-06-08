# src/kirana/processing/common/models.py

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

# Можно использовать Pydantic или Dataclasses. Выберем Dataclasses для легковесности,
# так как строгая валидация между внутренними шагами может быть избыточна,
# но Pydantic тоже хороший вариант.


class ProcessingStatus(Enum):
    """Возможные статусы обработки документа."""

    PENDING = "pending"
    PROCESSING = "processing"
    INCOMPLETE = "incomplete"  # После initial, до завершения векторизации/сохранения
    FAILED = "failed"
    COMPLETED = "completed"
    COMPLETED_WITH_WARNINGS = (
        "completed_with_warnings"  # Успешно, но некоторые шаги (NER/Coref/Enrichment) завершились с ошибками
    )
    PARTIAL_TREE_ONLY = "partial_tree_only"  # Нет чанков при наличии юнитов (структура вытянута)


class IndexingStatus(Enum):
    """Статусы записи в хранилища (PG -> ES -> Qdrant)."""

    CREATED = "created"
    METADATA_SAVED = "metadata_saved"
    VECTORS_SAVED = "vectors_saved"
    COMPLETED = "completed"
    FAILED = "failed"


class PipelineStage(str, Enum):
    """Этап пайплайна для UI и отладки (колонка ``source_documents.pipeline_stage``)."""

    WORKER_RECEIVED = "worker_received"
    PARSE_AND_STRUCTURE = "parse_and_structure"
    CHUNKING = "chunking"
    VECTORIZATION_ENRICHMENT = "vectorization_enrichment"
    PERSIST_STORAGE = "persist_storage"
    INDEXING_ELASTICSEARCH = "indexing_elasticsearch"
    INDEXING_QDRANT = "indexing_qdrant"


@dataclass(frozen=True)  # Делаем неизменяемым
class RawFileInfo:
    """Информация о файле на входе в пайплайн."""

    filepath: str  # Путь к файлу
    original_filename: str | None = None  # Исходное имя файла
    detected_format: str | None = None  # Определенный формат (pdf, fb2...)
    source_id: UUID | None = None  # UUID, присвоенный в PG (может быть None в самом начале)


@dataclass(frozen=True)
class ExtractedMetadata:
    """Метаданные, извлеченные из документа."""

    title: str | None = None
    authors: list[str] = field(default_factory=list)
    language: str | None = None  # Определенный язык
    series_title: str | None = None
    series_number: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)  # Сырые метаданные


@dataclass
class ProcessedDocContext:
    """Контекстный объект, передаваемый между шагами пайплайна.

    Содержит основную информацию о текущем обрабатываемом документе.
    Делаем изменяемым, т.к. он наполняется по ходу пайплайна.
    """

    source_id: UUID  # ID из PG (присваивается на шаге Initialization)
    filepath: str  # Путь к файлу (исходному или конвертированному)
    correlation_id: UUID | None = None  # Для логов/телеметрии; по умолчанию равен source_id
    processed_doc_id: UUID | None = None  # ID обработанного документа из PG (присваивается позже)
    detected_format: str | None = None  # Формат, используемый для парсинга
    extracted_metadata: ExtractedMetadata | None = None  # Метаданные после шага Preprocessing
    language: str | None = None  # Язык, используемый для анализаторов/моделей


@dataclass
class StructuredUnitInternal:
    """Внутреннее представление структурной единицы (до сохранения в БД)."""

    # Данные, которые пойдут в schemas.StructuralUnitCreate:
    unit_type: str
    sequence_order: int
    title: str | None
    parsing_method: str | None
    # Содержимое (важно для следующих шагов)
    text_content: str
    # Для корректного проброса source_id в ошибки/логи чанкеров и дальнейших шагов
    source_id: UUID | None = None
    # Иерархия
    level: int = 0  # Уровень вложенности (для информации)
    internal_id: str = field(
        default_factory=lambda: f"temp_unit_{uuid4().hex[:6]}",
    )  # Временный ID до сохранения в PG
    parent_internal_id: str | None = None  # Ссылка на временный ID родителя
    vector: list[float] | None = field(
        default=None,
        repr=False,
    )  # repr=False чтобы не выводить вектор в логах
    vector_model_name: str | None = field(default=None, repr=False)
    # Сохраненный в БД ID (присваивается после шага db_logging)
    db_id: UUID | None = None


@dataclass
class UnitSummaryRecord:
    """Запись резюме юнита для передачи из RAPTOR в шаг 8.5 (векторизация и
    запись в Qdrant)."""

    unit_id: UUID
    text: str
    hierarchy_level: int
    child_chunk_ids: list[UUID] | None = None


@dataclass
class TextFragment:
    """Внутреннее представление фрагмента текста (чанка) до
    векторизации/сохранения."""

    parent_unit_db_id: UUID | None
    processed_doc_id: UUID  # ID документа
    # Текст
    text: str
    sequence_order_in_unit: int
    text_resolved: str | None = None  # Текст после разрешения кореференций
    # Метаданные чанка
    token_count: int | None = None
    chunking_method: str | None = None

    # Обогащение (результаты добавляются на шаге Enrichment)
    entities: list[dict[str, Any]] = field(
        default_factory=list,
    )  # Список словарей для NamedEntityMentionCreate
    summary: str | None = None  # Резюме, если генерируется на уровне чанка

    # Вектор (добавляется на шаге Vectorization)
    vector: list[float] | None = None
    vector_model_name: str | None = None  # Имя модели, создавшей вектор

    # Сохраненный в БД ID (присваивается после шага storage)
    chunk_db_id: UUID | None = None
