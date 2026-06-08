# src/kirana/api/schemas.py

from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from kirana.config.ingest_path import normalize_ingest_filepath
from kirana.config.settings import settings

# ==============================================================================
# Request Schemas
# ==============================================================================


def validate_ingest_filepath_for_api(v: str) -> str:
    """Проверяет, что файл есть на диске процесса API (после rewrite хост→контейнер)."""
    raw = Path(v)
    normalized_str = normalize_ingest_filepath(
        v,
        host_prefix=settings.ingest_filepath_host_prefix,
        container_prefix=settings.ingest_filepath_container_prefix,
    )
    normalized = Path(normalized_str)

    candidates: list[Path] = []
    seen_keys: set[str] = set()
    for cand in (raw, normalized):
        key = str(cand)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append(cand)

    resolved: Path | None = None
    for cand in candidates:
        try:
            if cand.exists() and cand.is_file():
                resolved = cand.resolve()
                break
        except OSError:
            continue

    if resolved is None:
        msg = f"Файл не найден: {v}"
        raise ValueError(msg)

    file_size_mb = resolved.stat().st_size / (1024 * 1024)
    max_mb = settings.max_upload_file_size_mb
    if file_size_mb > max_mb:
        msg = f"Файл слишком большой: {file_size_mb:.2f}MB (максимум {max_mb}MB)"
        raise ValueError(msg)
    return str(resolved)


class ProcessDocumentRequest(BaseModel):
    """Схема запроса для обработки документа.

    Пример запроса::

        {
            "filepath": "/path/to/document.fb2",
            "chunk_size": 1000,
            "chunk_overlap": 200,
            "chunker_strategy": "recursive_character",
            "embedding_model": null,
            "qdrant_collection_name": null,
        }

    Если ``chunk_size`` / ``chunk_overlap`` не переданы в JSON, подставляются значения из
    настроек приложения (в т.ч. ``CHUNK_SIZE`` / ``CHUNK_OVERLAP`` из ``.env``).
    """

    filepath: str = Field(
        ...,
        description="Путь к файлу для обработки (MVP: валидный FB2; путь должен быть доступен процессу API и Celery worker)",
        examples=["/path/to/document.fb2", "/app/src/kirana/library/raw/mvp_golden.fb2"],
    )
    chunk_size: int | None = Field(
        default=None,
        ge=100,
        le=10_000,
        description="Размер чанка; если null — из настроек (CHUNK_SIZE)",
        examples=[500, 1000, 2000],
    )
    chunk_overlap: int | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Перекрытие; если null — из настроек (CHUNK_OVERLAP)",
        examples=[0, 100, 200],
    )
    chunker_strategy: str = Field(
        "recursive_character",
        pattern="^(recursive_character|token_overlap)$",
        description="Стратегия чанкинга: 'recursive_character' (по символам) или 'token_overlap' (по токенам)",
        examples=["recursive_character", "token_overlap"],
    )
    embedding_model: str | None = Field(
        None,
        description="Модель для векторизации (если None, используется дефолтная)",
        examples=[
            None,
            "sentence-transformers/all-MiniLM-L6-v2",
            "Qwen/Qwen3-Embedding-0.6B",
        ],
    )
    qdrant_collection_name: str | None = Field(
        None,
        description="Имя коллекции Qdrant (если None, используется дефолтная)",
        examples=[None, "my_collection"],
    )
    process_only_chunks: bool = Field(
        default=False,
        description="False = полный пайплайн с RAPTOR (по умолчанию); True = только чанки (без RAPTOR и LLM-coref)",
        examples=[False, True],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "filepath": "/path/to/document.fb2",
                    "chunk_size": 1000,
                    "chunk_overlap": 200,
                    "chunker_strategy": "recursive_character",
                },
                {
                    "filepath": "/app/src/kirana/library/raw/mvp_golden.fb2",
                    "chunk_size": 500,
                    "chunk_overlap": 50,
                    "chunker_strategy": "recursive_character",
                    "process_only_chunks": False,
                },
            ],
        },
    }

    @field_validator("filepath")
    @classmethod
    def validate_filepath(cls, v: str) -> str:
        """Проверяет, что файл есть на диске процесса API (и после rewrite хост→контейнер).

        Клиент (pytest, Streamlit на хосте) часто шлёт абсолютный путь хоста, а API в Docker
        видит тот же файл под ``/app/src/kirana/...`` (см. ``ingest_filepath_*`` и compose).
        """
        return validate_ingest_filepath_for_api(v)

    @model_validator(mode="after")
    def validate_chunk_params(self) -> "ProcessDocumentRequest":
        """Дефолты чанкинга из настроек окружения и проверка overlap < size."""
        size = settings.chunk_size if self.chunk_size is None else self.chunk_size
        overlap = settings.chunk_overlap if self.chunk_overlap is None else self.chunk_overlap
        if overlap >= size:
            msg = f"chunk_overlap ({overlap}) должен быть меньше chunk_size ({size})"
            raise ValueError(msg)
        object.__setattr__(self, "chunk_size", size)
        object.__setattr__(self, "chunk_overlap", overlap)
        return self


class ReprocessDocumentRequest(BaseModel):
    """Повторный прогон пайплайна для уже существующего ``source_id`` (новые параметры чанкинга и т.д.)."""

    filepath: str | None = Field(
        None,
        description="Необязательно: другой путь к файлу; иначе используется путь из БД (должен быть виден API и worker)",
        examples=[None, "/app/src/kirana/library/raw/mvp_golden.fb2"],
    )
    chunk_size: int | None = Field(
        default=None,
        ge=100,
        le=10_000,
        description="Размер чанка; если не указано — из настроек (CHUNK_SIZE)",
        examples=[500, 1000, 2000],
    )
    chunk_overlap: int | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Перекрытие; если не указано — из настроек (CHUNK_OVERLAP)",
        examples=[0, 100, 200],
    )
    chunker_strategy: str = Field(
        "recursive_character",
        pattern="^(recursive_character|token_overlap)$",
        description="Стратегия чанкинга: 'recursive_character' (по символам) или 'token_overlap' (по токенам)",
        examples=["recursive_character", "token_overlap"],
    )
    embedding_model: str | None = Field(
        None,
        description="Модель для векторизации (если None, используется дефолтная)",
        examples=[
            None,
            "sentence-transformers/all-MiniLM-L6-v2",
            "Qwen/Qwen3-Embedding-0.6B",
        ],
    )
    qdrant_collection_name: str | None = Field(
        None,
        description="Имя коллекции Qdrant (если None, используется дефолтная)",
        examples=[None, "my_collection"],
    )
    process_only_chunks: bool = Field(
        default=False,
        description="False = полный пайплайн с RAPTOR (по умолчанию); True = только чанки (без RAPTOR и LLM-coref)",
        examples=[False, True],
    )

    @field_validator("filepath")
    @classmethod
    def validate_filepath_optional(cls, v: str | None) -> str | None:
        if v is None:
            return None
        stripped = v.strip()
        if not stripped:
            return None
        return validate_ingest_filepath_for_api(stripped)

    @model_validator(mode="after")
    def validate_chunk_params(self) -> "ReprocessDocumentRequest":
        size = settings.chunk_size if self.chunk_size is None else self.chunk_size
        overlap = settings.chunk_overlap if self.chunk_overlap is None else self.chunk_overlap
        if overlap >= size:
            msg = f"chunk_overlap ({overlap}) должен быть меньше chunk_size ({size})"
            raise ValueError(msg)
        object.__setattr__(self, "chunk_size", size)
        object.__setattr__(self, "chunk_overlap", overlap)
        return self


class ProcessDocumentResponse(BaseModel):
    """Схема ответа для обработки документа.

    Пример ответа::

        {
            "source_id": "123e4567-e89b-12d3-a456-426614174000",
            "status": "processing",
            "message": "Документ принят в обработку. Task ID: abc123",
        }
    """

    source_id: UUID = Field(
        ...,
        description="ID исходного документа",
        examples=["123e4567-e89b-12d3-a456-426614174000"],
    )
    status: str = Field(
        ...,
        description="Статус обработки: 'pending', 'processing', 'completed', 'failed'",
        examples=["processing", "pending"],
    )
    message: str | None = Field(
        None,
        description="Дополнительное сообщение с информацией о задаче",
        examples=["Документ принят в обработку. Task ID: abc123"],
    )


class ChatMessage(BaseModel):
    """Один элемент диалога (OpenAI-совместимый формат)."""

    role: Literal["user", "assistant", "system"] = Field(..., description="Роль отправителя")
    content: str = Field(..., min_length=1, description="Текст сообщения")


class RAGQueryRequest(BaseModel):
    """Схема запроса для RAG. Либо один запрос (query), либо диалог (messages)
    в формате OpenAI.

    При передаче messages принимающая сторона сама формирует запрос для
    поиска и передаёт контекст в LLM; склеивать строки на клиенте не
    нужно.
    """

    # Нельзя задавать min_length/max_length на Field вместе с default=None — в Pydantic v2
    # поле тогда считается обязательным, и запросы только с messages падают с 422.
    query: str | None = Field(
        None,
        description="Текст запроса (если без диалога)",
        examples=["Кто главный герой?"],
    )
    messages: list[ChatMessage] | None = Field(
        None,
        description="Диалог в формате OpenAI (role + content). Бэкенд сам решит, как использовать для поиска и LLM.",
        examples=[None],
    )
    top_k: int = Field(
        5,
        ge=1,
        le=20,
        description="Количество результатов для контекста",
        examples=[3, 5, 10],
    )
    filter_metadata: dict[str, Any] | None = Field(
        None,
        description="Фильтры по метаданным (source_id, processed_doc_id, etc.)",
        examples=[None, {"source_id": "123e4567-e89b-12d3-a456-426614174000"}],
    )
    source_ids: list[UUID] | None = Field(
        None,
        description="Ограничить поиск несколькими документами (цикл/серия). При наличии подменяет source_id в filter_metadata.",
    )
    entity_ids_any: list[UUID] | None = Field(
        None,
        description=(
            "Сузить гибридный поиск (Qdrant + ES) до чанков, где есть хотя бы один из этих entity_id (OR)."
        ),
    )
    entity_ids_all: list[UUID] | None = Field(
        None,
        description=(
            "Сузить гибридный поиск до чанков, где присутствуют все перечисленные entity_id (AND). "
            "Взаимоисключимо с entity_ids_any."
        ),
    )
    mode: Literal["rag", "deep_research"] = Field(
        "rag",
        description="Режим ответа: обычный линейный RAG или deep research (агентный контур поверх RAG).",
        examples=["rag", "deep_research"],
    )
    deep_research_options: dict[str, Any] | None = Field(
        None,
        description=(
            "Опции режима deep_research (лимиты, параллелизм, synthesis). "
            "Игнорируется при mode=rag. "
            "synthesis: rag_answer | mechanics_fundamentals | geography_fundamentals — итоговый синтез "
            "(см. DeepResearchModeOptions)."
        ),
        examples=[
            None,
            {"max_iterations": 4, "deadline_sec": 60},
            {"synthesis": "mechanics_fundamentals"},
            {"synthesis": "geography_fundamentals"},
        ],
    )
    deep_research_debug: bool = Field(
        default=False,
        description="Если true, сервер может вернуть debug/trace deep research (только для dev/qa).",
        examples=[False],
    )
    deep_research_trace_level: Literal["none", "light", "full"] | None = Field(
        default=None,
        description=(
            "Уровень trace для deep_research. "
            "none — без trace; light — компактный timeline; full — полный state dump. "
            "Если не задан, используется deep_research_debug (legacy): false→none, true→full."
        ),
        examples=[None, "none", "light", "full"],
    )

    @model_validator(mode="after")
    def query_or_messages(self) -> "RAGQueryRequest":
        if not self.query and not self.messages:
            msg = "Нужен либо query, либо messages"
            raise ValueError(msg)
        if self.query and self.messages:
            msg = "Укажите что-то одно: query или messages"
            raise ValueError(msg)
        if self.messages is not None and len(self.messages) == 0:
            msg = "messages не должен быть пустым"
            raise ValueError(msg)
        if self.entity_ids_any is not None and self.entity_ids_all is not None:
            msg = "Укажите только entity_ids_any или entity_ids_all, не оба."
            raise ValueError(msg)
        if self.entity_ids_any is not None and not list(dict.fromkeys(self.entity_ids_any)):
            msg = "entity_ids_any не должен быть пустым"
            raise ValueError(msg)
        if self.entity_ids_all is not None and not list(dict.fromkeys(self.entity_ids_all)):
            msg = "entity_ids_all не должен быть пустым"
            raise ValueError(msg)
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "Кто главный герой?", "top_k": 5},
                {
                    "messages": [
                        {"role": "user", "content": "Какая цель главного героя?"},
                        {"role": "user", "content": "Отвечай с опорой на документы."},
                    ],
                    "top_k": 5,
                },
            ],
        },
    }


class ChunkUsed(BaseModel):
    """Один чанк, попавший в контекст RAG (для UI «Источники и чанки»)."""

    id: str = Field(..., description="Номер фрагмента «1», «2» (соответствует [1], [2] в ответе)")
    content: str = Field(..., description="Текст чанка")
    source: str = Field(default="", description="Источник документа")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Метаданные чанка")


class RAGQueryResponse(BaseModel):
    """Схема ответа для RAG запроса."""

    answer: str = Field(..., description="Ответ модели")
    sources: list["RAGSource"] = Field(default_factory=list, description="Исходные документы")
    query: str = Field(..., description="Исходный запрос")
    status: Literal["ok", "format_error", "logic_error", "context_insufficient"] = Field(
        ...,
        description="Статус качества ответа по контракту RAG и/или валидации (контракт vs логика vs недостаток контекста).",
    )
    quality_gate_status: Literal["ok", "stagnation", "failed"] | None = Field(
        default=None,
        description="Статус quality gate refine-цикла: удалось ли улучшение (ok), была ли стагнация (stagnation) или неудача (failed).",
    )
    refine_attempts: int | None = Field(
        default=None,
        description="Сколько refine-попыток было сделано после первичной валидации.",
    )
    refine_used: bool | None = Field(
        default=None,
        description="Было ли выполнено хотя бы одно self-refine улучшение (хотя бы попытка refine).",
    )
    validation_report: dict[str, Any] | None = Field(
        None,
        description="Отчёт валидации (ссылки, цитаты, consistency) при включённом флаге",
    )
    validation_warning: dict[str, Any] | None = Field(
        None,
        description="Плашка и список проблемных мест при провале валидации",
    )
    chunks_used: list[ChunkUsed] | None = Field(
        None,
        description="Чанки, попавшие в контекст (id, content, source)",
    )
    deep_research_trace: dict[str, Any] | None = Field(
        None,
        description=(
            "Debug/trace для режима deep_research при deep_research_debug=true "
            "(крупный JSON: план/стадии/verification; только для dev/qa)."
        ),
    )
    deep_research_trace_light: list[dict[str, Any]] | None = Field(
        None,
        description=(
            "Компактный timeline deep_research (на итерацию: summary/summary_dict), "
            "для UI. Возвращается при deep_research_trace_level=light|full."
        ),
    )
    deep_research_pattern_hits: list[dict[str, Any]] | None = Field(
        None,
        description="Debug: literal pattern hits, найденные pattern-first фазой Deep Research.",
    )
    deep_research_corpus_clusters: list[dict[str, Any]] | None = Field(
        None,
        description="Debug: кластеры упоминаний по корпусу для pattern-first Deep Research.",
    )
    deep_research_notebook: list[dict[str, Any]] | None = Field(
        None,
        description="Debug: прочитанные cluster windows / research notebook Deep Research.",
    )
    deep_research_decisions: list[dict[str, Any]] | None = Field(
        None,
        description="Debug: решения adaptive research controller Deep Research.",
    )
    mechanics_fundamentals: dict[str, Any] | None = Field(
        None,
        description=(
            "Если deep_research_options.synthesis=mechanics_fundamentals — structured MechanicsFundamentalsV0 "
            "(ось мира по финальным чанкам)."
        ),
    )
    geography_fundamentals: dict[str, Any] | None = Field(
        None,
        description=(
            "Если deep_research_options.synthesis=geography_fundamentals — structured GeographyFundamentalsV0 "
            "(география и макро-местность по финальным чанкам)."
        ),
    )
    timings_ms: dict[str, Any] | None = Field(
        None,
        description=(
            "Тайминги этапов (debug/perf). Значения обычно int (мс); при fan-out может быть "
            "``retriever_fanout_projection_breakdown``: список словарей по каждой проекции."
        ),
    )


class RAGSource(BaseModel):
    """Информация об исходном документе в RAG ответе."""

    chunk_id: UUID = Field(..., description="ID чанка")
    content: str = Field(..., description="Текст чанка")
    score: float = Field(..., description="Релевантность")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Метаданные")


class RAGRetrieveResponse(BaseModel):
    """Ответ retrieval-only для RAG: без генерации ответа LLM.

    Нужен для A/B экспериментов retriever/reranker и диагностики поиска.
    """

    sources: list[RAGSource] = Field(default_factory=list, description="Результаты retrieval в порядке ранжирования")
    total: int = Field(0, ge=0, description="Число результатов")
    timings_ms: dict[str, float] | None = Field(
        default=None,
        description="Опционально: тайминги retriever (агрегированные) в миллисекундах",
    )


# Обновляем forward references
RAGQueryResponse.model_rebuild()


# ==============================================================================
# Search Schemas
# ==============================================================================


class SearchRequest(BaseModel):
    """Схема запроса для поиска.

    Пример запроса::

        {"query": "главный герой", "limit": 10, "filter_metadata": null}
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Текст для поиска",
        examples=["главный герой", "любовная линия", "философские вопросы"],
    )
    limit: int = Field(
        10,
        ge=1,
        le=100,
        description="Количество результатов",
        examples=[5, 10, 20, 50],
    )
    filter_metadata: dict[str, Any] | None = Field(
        None,
        description="Фильтры по метаданным (source_id, processed_doc_id, unit_id, etc.)",
        examples=[None, {"source_id": "123e4567-e89b-12d3-a456-426614174000"}],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"query": "главный герой", "limit": 10},
                {
                    "query": "любовная линия",
                    "limit": 20,
                    "filter_metadata": {"source_id": "123e4567-e89b-12d3-a456-426614174000"},
                },
            ],
        },
    }


class SearchResponse(BaseModel):
    """Схема ответа для поиска."""

    results: list["SearchResult"] = Field(default_factory=list, description="Результаты поиска")
    total: int = Field(0, description="Общее количество результатов")


class SearchResult(BaseModel):
    """Один результат поиска."""

    chunk_id: UUID = Field(..., description="ID чанка")
    processed_doc_id: UUID = Field(..., description="ID обработанного документа")
    source_id: UUID = Field(..., description="ID исходного документа")
    unit_id: UUID = Field(..., description="ID структурной единицы")
    content: str = Field(..., description="Текст чанка")
    score: float = Field(..., description="Релевантность")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Метаданные")


# Обновляем forward references
SearchResponse.model_rebuild()


# ==============================================================================
# Document Management Schemas
# ==============================================================================


class DocumentStatusRequest(BaseModel):
    """Схема запроса для получения статуса документа."""

    source_id: UUID = Field(..., description="ID исходного документа")


class DocumentStatusResponse(BaseModel):
    """Схема ответа со статусом документа."""

    source_id: UUID = Field(..., description="ID исходного документа")
    status: str = Field(..., description="Статус обработки")
    error_message: str | None = Field(None, description="Сообщение об ошибке")
    added_timestamp: str = Field(..., description="Время добавления (ISO format)")
    pipeline_stage: str | None = Field(
        None,
        description="Текущий этап пайплайна (parse, vectorization, indexing_es, …)",
    )
    indexing_status: str | None = Field(
        None,
        description="Статус записи в хранилища (metadata_saved, completed, failed, …)",
    )
    indexing_error: str | None = Field(
        None,
        description="Ошибка индексации (Elasticsearch/Qdrant/PG на шаге сохранения)",
    )
    indexing_updated_at: str | None = Field(
        None,
        description="Время последнего обновления indexing_status (ISO)",
    )


class DocumentListRequest(BaseModel):
    """Схема запроса для списка документов."""

    skip: int = Field(0, ge=0, description="Количество пропущенных записей")
    limit: int = Field(100, ge=1, le=1000, description="Количество записей")
    status: str | None = Field(
        None,
        pattern="^(pending|processing|completed|failed)$",
        description="Фильтр по статусу",
    )


class DocumentListResponse(BaseModel):
    """Схема ответа со списком документов."""

    documents: list["DocumentListItem"] = Field(
        default_factory=list,
        description="Список документов",
    )
    total: int = Field(0, description="Общее количество документов")
    skip: int = Field(0, description="Количество пропущенных")
    limit: int = Field(100, description="Лимит записей")


class DocumentStatsResponse(BaseModel):
    """Агрегированная статистика документов для Dashboard."""

    total: int = Field(0, description="Общее количество документов в БД")
    counts: dict[str, int] = Field(
        default_factory=dict,
        description="Число документов по статусу (pending, processing, completed, failed, …)",
    )


class DocumentListItem(BaseModel):
    """Элемент списка документов."""

    source_id: UUID = Field(..., description="ID исходного документа")
    original_filename: str | None = Field(None, description="Исходное имя файла")
    status: str = Field(..., description="Статус обработки")
    added_timestamp: str = Field(..., description="Время добавления")


# Обновляем forward references
DocumentListResponse.model_rebuild()


# ==============================================================================
# Summary Schemas
# ==============================================================================


class SummaryResponse(BaseModel):
    """Схема ответа с резюме."""

    summary_id: UUID = Field(..., description="ID резюме")
    summarized_object_id: UUID = Field(..., description="ID объекта (chunk_id или unit_id)")
    summarized_object_type: str = Field(..., description="Тип объекта ('chunk' или 'unit')")
    summary_text: str = Field(..., description="Текст резюме")
    summary_model_name: str | None = Field(
        None,
        description="Модель, использованная для генерации резюме",
    )


class StructuralUnitNode(BaseModel):
    """Узел в дереве структурных единиц."""

    unit_id: UUID = Field(..., description="ID структурной единицы")
    unit_type: str = Field(..., description="Тип единицы")
    title: str | None = Field(None, description="Заголовок")
    sequence_order: int = Field(..., description="Порядок в документе")
    parent_unit_id: UUID | None = Field(None, description="ID родительской единицы")
    summary: SummaryResponse | None = Field(None, description="Резюме единицы")
    children: list["StructuralUnitNode"] = Field(
        default_factory=list,
        description="Дочерние единицы",
    )


class DocumentStructureResponse(BaseModel):
    """Схема ответа с деревом структуры документа и резюме."""

    processed_doc_id: UUID = Field(..., description="ID обработанного документа")
    structure: list[StructuralUnitNode] = Field(..., description="Корневые узлы дерева структуры")


# Обновляем forward references
StructuralUnitNode.model_rebuild()
DocumentStructureResponse.model_rebuild()


# ==============================================================================
# Error Schemas
# ==============================================================================


class ErrorResponse(BaseModel):
    """Схема ответа об ошибке.

    Используется для всех типов ошибок API. Содержит тип ошибки, сообщение и опциональные детали.

    Примеры ошибок:

    ValidationError (400)::

        {
            "error": "ValidationError",
            "message": "chunk_overlap (300) должен быть меньше chunk_size (200)",
            "details": null,
        }

    ProcessingError (500)::

        {
            "error": "ProcessingError",
            "message": "Ошибка при парсинге документа",
            "details": {"source_id": "123e4567-e89b-12d3-a456-426614174000"},
        }

    NotFoundError (404)::

        {"error": "NotFoundError", "message": "Документ с ID ... не найден", "details": null}

    RateLimitExceeded (429)::

        {
            "error": "RateLimitExceeded",
            "message": "Rate limit exceeded: 10 per 1 minute",
            "details": {"retry_after": 30},
        }
    """

    error: str = Field(
        ...,
        description="Тип ошибки: ValidationError, ProcessingError, NotFoundError, RateLimitExceeded, InternalServerError",
        examples=["ValidationError", "ProcessingError", "NotFoundError"],
    )
    message: str = Field(
        ...,
        description="Человекочитаемое сообщение об ошибке",
        examples=["chunk_overlap должен быть меньше chunk_size", "Документ не найден"],
    )
    details: dict[str, Any] | None = Field(
        None,
        description="Дополнительные детали об ошибке (source_id, retry_after, etc.)",
        examples=[{"source_id": "123e4567-e89b-12d3-a456-426614174000"}, {"retry_after": 30}],
    )


# ==============================================================================
# Entity Search Schemas
# ==============================================================================


class EntitySearchRequest(BaseModel):
    """Схема запроса для поиска сущностей."""

    entity_text: str | None = Field(
        None,
        description="Поиск по имени сущности (частичное совпадение)",
        examples=["Воланд", "Москва"],
    )
    entity_type: str | None = Field(
        None,
        description="Фильтр по типу сущности",
        examples=["персонаж", "локация", "организация"],
    )
    processed_doc_id: UUID | None = Field(
        None,
        description="Фильтр по документу",
    )
    unit_id: UUID | None = Field(
        None,
        description="Фильтр по структурной единице",
    )
    limit: int = Field(
        50,
        ge=1,
        le=500,
        description="Максимальное количество результатов",
    )
    skip: int = Field(
        0,
        ge=0,
        description="Количество результатов для пропуска (пагинация)",
    )


class EntitySearchResult(BaseModel):
    """Результат поиска сущности."""

    mention_id: UUID
    entity_text: str
    entity_type: str
    chunk_id: UUID
    unit_id: UUID
    processed_doc_id: UUID
    start_offset_in_chunk: int | None = None
    end_offset_in_chunk: int | None = None
    confidence_score: float | None = None
    ner_model_used: str | None = None


class EntitySearchResponse(BaseModel):
    """Схема ответа для поиска сущностей."""

    results: list[EntitySearchResult]
    total: int
    limit: int
    skip: int


# ==============================================================================
# Research (read-only): entity filter + chunk texts
# ==============================================================================


class ResearchChunksByEntitiesRequest(BaseModel):
    """Чанки документа по фильтру канонических сущностей (mentions с entity_id)."""

    processed_doc_id: UUID
    entity_ids: list[UUID] | None = Field(
        None,
        description="Минимум один UUID; взаимоисключение с canonical_names",
    )
    canonical_names: list[str] | None = Field(
        None,
        description="Минимум одно непустое имя; взаимоисключение с entity_ids",
    )
    entity_match: Literal["any", "all"] = Field(
        "all",
        description="any — хотя бы одна сущность в чанке; all — все перечисленные в одном чанке",
    )
    max_chunks: int = Field(
        50,
        ge=1,
        le=200,
        description="Максимум chunk_id в ответе",
    )

    @model_validator(mode="after")
    def _entity_keys_xor(self) -> "ResearchChunksByEntitiesRequest":
        ids = list(self.entity_ids or [])
        raw_names = list(self.canonical_names or [])
        names = [n.strip() for n in raw_names if isinstance(n, str) and n.strip()]
        has_ids = bool(ids)
        has_names = bool(names)
        if has_ids and has_names:
            msg = "Укажите только entity_ids или только canonical_names, не оба."
            raise ValueError(msg)
        if not has_ids and not has_names:
            msg = "Нужны entity_ids или canonical_names (минимум один элемент)."
            raise ValueError(msg)
        self.entity_ids = list(dict.fromkeys(ids)) if has_ids else None
        self.canonical_names = list(dict.fromkeys(names)) if has_names else None
        return self


class ResearchChunksByEntitiesResponse(BaseModel):
    """Список чанков по фильтру сущностей."""

    chunk_ids: list[UUID]
    resolved_entity_ids: list[UUID] = Field(
        default_factory=list,
        description="Порядок соответствует входу (entity_ids или разрешённые canonical_names)",
    )
    truncated: bool = Field(
        default=False,
        description="True, если совпадений больше max_chunks",
    )


class ResearchChunkTextsRequest(BaseModel):
    """Тексты чанков из Elasticsearch в рамках одного processed_doc_id."""

    processed_doc_id: UUID
    chunk_ids: list[UUID] = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Идентификаторы чанков (максимум 32 за запрос)",
    )
    max_chars_per_chunk: int | None = Field(
        None,
        ge=256,
        le=500_000,
        description="Если задано — обрезка текста каждого чанка с сохранением префикса",
    )


class ResearchChunkTextItem(BaseModel):
    """Текст одного чанка."""

    chunk_id: UUID
    text: str = Field(
        "",
        description="Пусто, если в ES нет документа или поля текста",
    )


class ResearchChunkTextsResponse(BaseModel):
    """Тексты в том же порядке, что chunk_ids (пропуски — пустая строка)."""

    chunks: list[ResearchChunkTextItem]


class FandomWikiDraftSummary(BaseModel):
    """Краткая информация о черновике фандом-вики по сущности."""

    entity_id: UUID
    canonical_name: str | None = None
    character_title: str | None = None
    updated_at: datetime | None = None


class FandomWikiDraftsListResponse(BaseModel):
    """Список черновиков для документа."""

    processed_doc_id: UUID
    drafts: list[FandomWikiDraftSummary]


class FandomWikiDraftDetailResponse(BaseModel):
    """Полный JSON черновика (draft + build_notes) из БД."""

    processed_doc_id: UUID
    entity_id: UUID
    payload: dict[str, Any]
    schema_version: str
    model_id: str
    updated_at: datetime | None = None
