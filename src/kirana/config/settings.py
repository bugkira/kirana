# src/kirana/config/settings.py

import contextlib
import json
from typing import Any, Literal, cast

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _env_truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return False
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _default_ner_fixed_entity_types() -> list[str]:
    """Ярлыки GLiNER для MVP (художественный текст, русский)."""
    return ["персонаж", "локация", "организация", "произведение", "событие"]


class Settings(BaseSettings):
    """Централизованная конфигурация приложения Kirana.

    Новые параметры окружения добавлять только сюда (поля + дефолты), не через os.getenv в коде.
    """

    # === Database Configuration ===
    postgres_url: str = Field(
        default="postgresql+asyncpg://admin:admin@localhost:5433/db",
        validation_alias=AliasChoices("POSTGRES_URL"),
    )
    postgres_pool_size: int = 10
    postgres_max_overflow: int = 20
    postgres_echo_sql: bool = False
    # Альтернативное имя DSN в тестах/наследии (если задано — фикстуры могут использовать вместе с postgres_url)
    database_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL"),
    )
    test_database_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("TEST_DATABASE_URL"),
    )

    # === Elasticsearch Configuration ===
    elasticsearch_hosts: str | list[str] = "http://localhost:9200"
    elasticsearch_timeout: int = 30
    elasticsearch_max_retries: int = 3

    @field_validator("elasticsearch_hosts", mode="before")
    @classmethod
    def parse_elasticsearch_hosts(cls, v: Any) -> list[str]:
        """Парсит elasticsearch_hosts из строки или списка."""
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            # Если это JSON-массив, парсим его
            if v.strip().startswith("["):
                try:
                    parsed_value = json.loads(v)
                    return cast("list[str]", parsed_value)
                except json.JSONDecodeError:
                    pass
            # Иначе используем как один элемент
            return [v]
        return ["http://localhost:9200"]

    # Optional Elasticsearch auth credentials
    elasticsearch_api_key: str | None = None
    elasticsearch_username: str | None = None
    elasticsearch_password: str | None = None
    elasticsearch_verify_certs: bool = True
    elasticsearch_ca_certs: str | None = None
    # Один URL для интеграционных тестов/скриптов (если не задан — берётся elasticsearch_hosts[0])
    elasticsearch_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ELASTICSEARCH_URL"),
    )

    # Bulk-индексация чанков (раньше только os.getenv)
    kirana_es_chunk_bulk_size: int = 75
    kirana_es_chunk_bulk_retries: int = 5
    kirana_es_chunk_bulk_min_wait_sec: float = 1.0
    kirana_es_chunk_bulk_max_wait_sec: float = 30.0
    kirana_es_chunk_bulk_inter_batch_sleep_sec: float = 0.05
    kirana_es_delete_by_query_rps: float = 500.0

    # === Qdrant Configuration ===
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333  # HTTP API порт (gRPC на 6334)
    qdrant_api_key: str | None = None
    qdrant_timeout: int = 30
    qdrant_collection_name: str = "kirana_chunks_default"

    # === Processing Configuration ===
    chunk_size: int = 1000
    chunk_overlap: int = 200
    process_only_chunks: bool = False  # False = полный пайплайн (coref, RAPTOR, …); True = только чанки
    chunker_strategy: str = "recursive_character"  # "recursive_character" or "token_overlap"
    chunker_keep_separator: bool = False
    embedding_model: str = Field(
        default="Qwen/Qwen3-Embedding-4B",
        description=(
            "HF id или путь. Qwen3-Embedding: Qwen/Qwen3-Embedding-0.6B / 4B / 8B "
            "(через sentence-transformers; после смены модели — переиндексация, другая размерность вектора)."
        ),
    )
    embedding_device: str | None = Field(
        default=None,
        description=(
            'Устройство для эмбеддингов: "cpu", "cuda", "mps" или None (авто). '
            "Для Qwen3-Embedding-4B и 8B допускается только CUDA."
        ),
    )
    embedding_batch_size: int = 32
    embedding_normalize: bool = True
    embedding_provider: str = Field(
        default="local",
        description='Источник эмбеддингов: "local" (HF/ST на хосте) или "openai" (remote /embeddings).',
    )
    embedding_vector_size_hint: int | None = Field(
        default=None,
        description=(
            "Опциональная размерность вектора для remote embeddings, если не удаётся вывести по model id."
        ),
    )
    # Кэш векторов (эмбеддингов) в Redis: повтор тот же текст+модель+text_type не вызывает внутренний vectorize.
    # Включать на API при подборе настроек Qdrant; ключи с префиксом kirana:emb:v1: (можно вынести в другой Redis DB).
    embedding_vector_cache_enabled: bool = False
    embedding_vector_cache_ttl_sec: int = 604800  # 7 суток; 0 = без TTL (ключи не истекают)

    # === NER Configuration ===
    ner_model_name: str = "urchade/gliner_large-v2.1"  # Модель GLiNER
    ner_batch_size: int = 12  # Размер батча для обработки
    ner_threshold: float = 0.3  # Порог уверенности для сущностей
    # Непустой список подменяет ner_fixed_entity_types (оверрайд из env без смены кода).
    ner_entity_types: list[str] = Field(default_factory=list)
    # При False пайплайн не читает NerEntityCategory из БД (CRUD в API остаётся для будущего).
    ner_use_db_categories: bool = False
    ner_fixed_entity_types: list[str] = Field(default_factory=_default_ner_fixed_entity_types)
    ner_device: str | None = None  # Устройство (cuda/cpu, None = автоопределение)

    # === Pronoun Detection ===
    pronoun_detection_enabled: bool = True

    @field_validator("ner_fixed_entity_types", "ner_entity_types", mode="before")
    @classmethod
    def parse_ner_type_lists(cls, v: Any) -> list[str]:
        """Парсит списки типов NER из JSON-массива в .env."""
        if isinstance(v, list):
            return cast("list[str]", v)
        if isinstance(v, str) and v.strip().startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return cast("list[str]", parsed)
        if isinstance(v, str) and v.strip():
            return [v]
        return []

    @field_validator(
        "rag_fanout_llm_provider",
        "rag_fanout_llm_model_name",
        mode="before",
    )
    @classmethod
    def empty_strings_to_none_for_fanout_llm(cls, v: Any) -> Any:
        """В docker-compose легко получить VAR="".

        Для optional полей в Settings это должно трактоваться как None,
        иначе downstream логика воспринимает это как явное значение.
        """
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("rag_fanout_top_k_vector", "rag_fanout_top_k_text", mode="before")
    @classmethod
    def empty_strings_to_none_for_optional_ints(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v

    # === Coreference Resolution Configuration ===
    coref_context_chunks: int = 2  # Количество предыдущих чанков для контекста
    # Второй проход: глобальный каталог сущностей после phase 1 (см. OVERVIEW §9.1)
    coref_phase2_enabled: bool = False
    # Strategy: сначала извлечь глобальный каталог сущностей (1 LLM-вызов),
    # затем связывать упоминания строго с canonical_name из этого каталога.
    coref_global_catalog_first_enabled: bool = False
    # После coref: LLM проверяет топ-N персонажей каталога на дубли (склейка entity_id).
    coref_llm_entity_merge_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("COREF_LLM_ENTITY_MERGE_ENABLED"),
    )
    coref_llm_entity_merge_top_n: int = Field(
        default=20,
        ge=3,
        le=80,
        validation_alias=AliasChoices("COREF_LLM_ENTITY_MERGE_TOP_N"),
    )
    coref_llm_entity_merge_entity_types: list[str] = Field(
        default_factory=lambda: ["персонаж", "PERSON"],
        validation_alias=AliasChoices("COREF_LLM_ENTITY_MERGE_ENTITY_TYPES"),
    )
    # top_n — только частые персонажи; all — весь каталог отфильтрованных типов.
    coref_llm_entity_merge_scope: str = Field(
        default="top_n",
        validation_alias=AliasChoices("COREF_LLM_ENTITY_MERGE_SCOPE"),
        description="top_n | all",
    )
    # Не сохранять в canonical_name латиницу, _1, snake_case — брать форму из NER/алиасов.
    coref_canonical_name_validation_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("COREF_CANONICAL_NAME_VALIDATION_ENABLED"),
    )

    # === Enrichment (chunk summaries) ===
    enrichment_use_entity_canonical_names: bool = Field(
        default=True,
        validation_alias=AliasChoices("ENRICHMENT_USE_ENTITY_CANONICAL_NAMES"),
        description="Включать канонические имена сущностей фрагмента в промпт суммаризации",
    )

    # === Character extraction v2 (streaming dictionary) ===
    character_extraction_v2_enabled: bool = False
    character_v2_fragments_per_window: int = 4
    character_v2_overlap_fragments: int = 1
    character_v2_state_top_k: int = 20
    character_v2_state_recency_windows: int = 3
    # Phase 3: dictionary matcher (offsets) for v2
    character_v2_matcher_enabled: bool = False
    character_v2_matcher_morph_forms_cap: int = 30

    # === RAG Configuration ===
    rag_top_k_vector: int = 5
    rag_top_k_text: int = 5
    rag_enable_reranker: bool = True
    rag_reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    rag_reranker_device: str | None = None  # cpu/cuda/mps, None = автоопределение
    rag_reranker_batch_size: int = 8
    # local — FlagEmbedding на CPU/GPU; http — POST /v1/rerank на том же стиле, что chat (vLLM и т.д.)
    rag_reranker_provider: Literal["local", "http"] = "local"
    rag_reranker_http_base_url: str | None = None  # None => использовать openai_base_url
    rag_reranker_http_timeout_sec: float = 120.0
    rag_reranker_http_max_documents: int = 10000
    rag_top_k_candidates: int = 20  # Кандидаты для reranker
    rag_chain_type: str = "stuff"  # "stuff", "map_reduce", "refine", "map_rerank"

    # === Deep Research audit (persist progress even on timeout/cancel) ===
    deep_research_audit_enabled: bool = Field(
        default=True,
        description="Если true, deep research пишет audit JSONL/snapshots на диск (для дебага таймаутов/отмен).",
    )
    deep_research_audit_dir: str = Field(
        default="/app/src/kirana/library/_artifacts/deep_research",
        description="Директория для deep research audit файлов внутри контейнера API (смонтирована в repo).",
    )

    # === Deep Research LLM overrides (planner/reader/synthesis) ===
    deep_research_planner_model_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_PLANNER_MODEL_NAME", "DR_PLANNER_MODEL_NAME"),
        description="Опционально: модель для deep research planner (JSON Plan). None => llm_model_name.",
    )
    deep_research_reader_model_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_READER_MODEL_NAME", "DR_READER_MODEL_NAME"),
        description="Опционально: модель для deep research reader (JSON ReaderResponse). None => llm_model_name.",
    )
    deep_research_synthesis_model_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_SYNTHESIS_MODEL_NAME", "DR_SYNTHESIS_MODEL_NAME"),
        description="Опционально: модель для финального синтеза в deep research. None => llm_model_name.",
    )

    deep_research_planner_enable_thinking: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_PLANNER_ENABLE_THINKING", "DR_PLANNER_ENABLE_THINKING"),
        description="Опционально: прокинуть enable_thinking для planner (None => llm_enable_thinking).",
    )
    deep_research_reader_enable_thinking: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_READER_ENABLE_THINKING", "DR_READER_ENABLE_THINKING"),
        description="Опционально: прокинуть enable_thinking для reader (None => llm_enable_thinking).",
    )
    deep_research_synthesis_enable_thinking: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEP_RESEARCH_SYNTHESIS_ENABLE_THINKING", "DR_SYNTHESIS_ENABLE_THINKING"),
        description="Опционально: прокинуть enable_thinking для synthesis (None => llm_enable_thinking).",
    )

    @field_validator(
        "deep_research_planner_enable_thinking",
        "deep_research_reader_enable_thinking",
        "deep_research_synthesis_enable_thinking",
        mode="before",
    )
    @classmethod
    def empty_strings_to_none_for_dr_optional_bools(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v

    # === RAG retrieval fan-out (multi-query) ===
    rag_enable_query_fanout: bool = False  # включить multi-query retrieval (парафразы/HyDE)
    rag_num_paraphrases: int = 1  # число парафраз запроса для retrieval (кроме базового)
    rag_enable_hyde: bool = False  # добавить HyDE-проекцию (hypothetical passage) для retrieval
    rag_hyde_max_sentences: int = 6  # максимальное число предложений в HyDE тексте
    rag_fanout_pool_max_candidates: int = 80  # cap на уникальные кандидаты (chunk_id) до rerank
    rag_fanout_top_k_vector: int | None = None  # если None — использовать rag_top_k_vector
    rag_fanout_top_k_text: int | None = None  # если None — использовать rag_top_k_text
    # Только для стенда/замеров: фиксированные 4 проекции без LLM (RAG_FANOUT_TIMING_REPRO=1).
    rag_fanout_timing_repro: bool = False

    # Отдельный LLM для генерации проекций (парафразы/HyDE)
    rag_fanout_use_separate_llm: bool = True
    rag_fanout_llm_provider: str | None = None  # None => наследовать llm_provider
    rag_fanout_llm_model_name: str | None = None  # None => наследовать llm_model_name / ollama_model
    rag_fanout_llm_temperature: float | None = 0.2
    rag_fanout_llm_max_tokens: int | None = 256

    @field_validator("rag_reranker_provider", mode="before")
    @classmethod
    def rag_reranker_provider_normalize(cls, v: Any) -> str:
        if v is None or (isinstance(v, str) and not str(v).strip()):
            return "local"
        s = str(v).strip().lower()
        if s not in ("local", "http"):
            msg = "rag_reranker_provider must be 'local' or 'http'"
            raise ValueError(msg)
        return s

    @field_validator("rag_reranker_http_base_url", mode="before")
    @classmethod
    def rag_reranker_http_base_url_empty_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("rag_reranker_http_timeout_sec", mode="before")
    @classmethod
    def rag_reranker_http_timeout_empty_to_default(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return 120.0
        return v

    # === RAG postprocessing (validation, self-refine) ===
    rag_validate_citations: bool = True  # проверять номера источников [1]..[N]
    rag_validate_quotes: bool = True  # проверять цитаты (fuzzy matching к чанкам)
    rag_quote_similarity_threshold: float = 0.95  # порог для fuzzy match (0..1)
    rag_validate_consistency: bool = False  # проверка противоречий (NLI, фаза 3)
    rag_extractor_use_separate_llm: bool = (
        False  # при True — отдельная модель для экстрактора (rag_extractor_model_name)
    )
    rag_extractor_model_name: str | None = None  # модель для экстрактора (если отдельная)
    rag_nli_model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"  # NLI для consistency (large лучше base)
    rag_nli_entailment_threshold: float = 0.6  # P(entailment) >= threshold → ок
    rag_nli_device: str = "cpu"  # "cpu" / "cuda" — NLI на CPU, если GPU занята LLM (OOM)
    rag_enable_self_refine: bool = False  # перезапрос LLM при провале валидации
    rag_max_refine_attempts: int = 1  # макс. попыток refine
    rag_validation_report_in_response: bool = False  # отдавать validation в ответе API
    rag_add_neighbor_chunks: bool = False  # подтягивать соседние чанки (Context Merging, вариант D)
    rag_auto_entity_linking: bool = Field(
        default=True,
        validation_alias=AliasChoices("RAG_AUTO_ENTITY_LINKING", "RAG_AUTO_GRAPH_COOCCURRENCE"),
        description=(
            "Если в /rag/query не переданы entity_ids_any/entity_ids_all: при одном документе в scope "
            "подобрать сущности по вхождению canonical/alias/title в текст запроса и выставить entity_ids_any."
        ),
    )
    rag_auto_entity_linking_max_entities: int = Field(
        default=8,
        ge=1,
        le=32,
        validation_alias=AliasChoices("RAG_AUTO_ENTITY_LINKING_MAX_ENTITIES"),
        description="Максимум entity_id при автолинковке из текста запроса.",
    )
    rag_use_graph_expansion: bool = Field(
        default=False,
        validation_alias=AliasChoices("RAG_USE_GRAPH_EXPANSION"),
        description="Подмешивать graph-context leg (entity_relations) в RRF merge.",
    )
    rag_graph_relation_score_threshold: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("RAG_GRAPH_RELATION_SCORE_THRESHOLD"),
    )
    rag_graph_min_guaranteed_slots: int = Field(
        default=3,
        ge=0,
        le=10,
        validation_alias=AliasChoices("RAG_GRAPH_MIN_GUARANTEED_SLOTS"),
        description="Минимум graph-чанков в пуле кандидатов при graph expansion.",
    )
    rag_graph_dense_entity_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("RAG_GRAPH_DENSE_ENTITY_THRESHOLD"),
    )
    rag_neighbor_chunks_per_side: int = (
        1  # K чанков слева/справа по unit_id + sequence_order_in_unit
    )
    rag_max_context_tokens: int | None = (
        None  # лимит токенов контекста (обрезка хвоста merged_docs)
    )
    rag_use_hierarchical_context: bool = (
        False  # иерархический Markdown-контекст (документ → раздел → фрагменты)
    )
    rag_hierarchical_context_max_chars: int | None = (
        None  # лимит длины контекста с учётом overhead заголовков/резюме
    )
    rag_max_query_length: int = 1000  # макс. длина query (символы)
    rag_max_messages: int = 50  # макс. число сообщений в messages (диалог)
    rag_max_messages_total_length: int | None = (
        None  # опционально: суммарная длина content (символы)
    )
    # User request cleaning (гигиена + экстрактор фактов/вопросов, standalone)
    rag_use_request_cleaning: bool = False  # включать слой очистки и LLM-экстрактора
    rag_cleaning_dialog_window: int = 6  # последних N сообщений для экстрактора
    rag_cleaning_max_consecutive_newlines: int = 2  # схлопывать переносы до этого числа

    # === LightRAG sidecar (optional) ===
    lightrag_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("LIGHTRAG_ENABLED"),
        description="Включить отдельный эндпоинт, проксирующий запросы в LightRAG (sidecar).",
    )
    lightrag_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LIGHTRAG_BASE_URL"),
        description="Базовый URL LightRAG, например http://lightrag:8080",
    )
    lightrag_timeout_sec: float = Field(
        default=20.0,
        validation_alias=AliasChoices("LIGHTRAG_TIMEOUT_SEC"),
        description="Таймаут HTTP запроса к LightRAG (сек).",
    )
    lightrag_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LIGHTRAG_API_KEY"),
        description="Bearer токен для LightRAG (если нужен).",
    )

    # === LLM Configuration ===
    llm_provider: str = "openai"  # "openai", "ollama", "local"
    llm_model_name: str = "gpt-4"  # Для OpenAI: "gpt-4", "gpt-3.5-turbo"
    llm_temperature: float = 0.7
    llm_max_tokens: int | None = None
    llm_enable_thinking: bool = Field(
        default=False,
        validation_alias=AliasChoices("LLM_ENABLE_THINKING"),
        description="Прокинуть enable_thinking в OpenAI-совместимый шлюз (если поддерживается).",
    )

    # === LLM Rate Limiting (distributed, RPM) ===
    # Глобальный лимит запросов в минуту к LLM (API + worker вместе).
    # None/0 => ограничение отключено.
    llm_rpm: int | None = Field(default=None, validation_alias=AliasChoices("LLM_RPM"))
    # Redis URL для rate limit state (по умолчанию можно наследовать от REDIS_URL).
    llm_rate_limit_redis_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LLM_RATE_LIMIT_REDIS_URL"),
    )
    # Кэш ответов LLM в Redis (LangChain AsyncRedisCache): повтор тот же prompt+модель
    # не ходит в шлюз — удобно для экспериментов с Qdrant/ES без онлайн-LLM.
    llm_response_cache_enabled: bool = False
    llm_response_cache_ttl_sec: int = 604800  # 7 суток

    # OpenAI specific
    openai_api_key: str | None = None
    openai_base_url: str | None = None  # Для совместимости с другими провайдерами
    # Плейсхолдер API-ключа для локальных OpenAI-совместимых серверов (LangChain), если openai_api_key пуст
    openai_api_key_placeholder_for_local: str = "dummy"
    # Ollama specific
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama2"  # Для Ollama

    # === API Configuration ===
    api_host: str = "0.0.0.0"  # noqa: S104 — привязка ко всем интерфейсам для Docker/локальной разработки
    api_port: int = 8000
    max_upload_file_size_mb: int = Field(
        default=100,
        validation_alias=AliasChoices(
            "MAX_UPLOAD_FILE_SIZE_MB",
            "KIRANA_MAX_UPLOAD_FILE_SIZE_MB",
        ),
        description="Лимит размера загружаемого файла (MB); API и Streamlit",
    )
    # Ingest: если API/worker в Docker, а клиент шлёт абсолютный путь хоста к смонтированному library
    ingest_filepath_host_prefix: str | None = None
    ingest_filepath_container_prefix: str | None = None
    api_reload: bool = False
    api_title: str = "Kirana API"
    api_description: str = "RAG система для обработки документов"
    api_version: str = "0.1.0"
    metrics_port: int = 8001  # Порт для Prometheus метрик
    mkdocs_url: str = "http://localhost:8000/docs/mkdocs"  # URL для MkDocs документации

    # === Streamlit UI (база URL API и опрос статуса; дефолты совпадают с прежними getenv) ===
    kirana_api_url: str = Field(
        default="http://localhost:8000",
        validation_alias=AliasChoices("KIRANA_API_URL"),
    )
    kirana_status_max_checks: int = Field(
        default=60,
        validation_alias=AliasChoices("KIRANA_STATUS_MAX_CHECKS"),
    )
    kirana_status_poll_interval_sec: int = Field(
        default=10,
        validation_alias=AliasChoices("KIRANA_STATUS_POLL_INTERVAL_SEC"),
    )
    public_api_port: int = Field(
        default=8000,
        validation_alias=AliasChoices("API_PORT"),
    )
    # Ссылки «сервисы» в UI (не смешивать с реальными клиентами — только отображение)
    rabbitmq_management_url: str = "http://localhost:15672"
    flower_url: str = "http://localhost:5555"

    # === MVP / E2E тесты и хелперы ===
    kirana_mvp_api_base: str = Field(
        default="http://localhost:8000",
        validation_alias=AliasChoices("KIRANA_MVP_API_BASE"),
    )
    kirana_mvp_poll_sec: float = Field(
        default=3.0,
        validation_alias=AliasChoices("KIRANA_MVP_POLL"),
    )
    kirana_mvp_timeout_sec: int = Field(
        default=600,
        validation_alias=AliasChoices("KIRANA_MVP_TIMEOUT"),
    )
    kirana_mvp_docker_filepath: str = Field(
        default="",
        validation_alias=AliasChoices("KIRANA_MVP_DOCKER_FILEPATH"),
    )
    kirana_mvp_fb2_path: str = Field(
        default="",
        validation_alias=AliasChoices("KIRANA_MVP_FB2_PATH"),
    )
    kirana_mvp_qdrant_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("KIRANA_MVP_QDRANT_URL"),
    )
    kirana_mvp_e2e_check_es: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E_CHECK_ES"),
    )
    kirana_mvp_e2e_check_qdrant: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E_CHECK_QDRANT"),
    )
    kirana_mvp_e2e_timing: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E_TIMING"),
    )
    kirana_mvp_e2e_verbose: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E_VERBOSE"),
    )
    kirana_mvp_e2e: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E"),
    )
    kirana_mvp_e2e_observable: bool = Field(
        default=False,
        validation_alias=AliasChoices("KIRANA_MVP_E2E_OBSERVABLE"),
    )
    kirana_filepath_for_api: str | None = Field(
        default=None,
        validation_alias=AliasChoices("KIRANA_FILEPATH_FOR_API"),
    )
    chatbot_demo_poll_interval_sec: int = Field(
        default=3,
        validation_alias=AliasChoices("KIRANA_CHATBOT_POLL_INTERVAL_SEC"),
    )
    chatbot_demo_poll_max_wait_sec: int = Field(
        default=300,
        validation_alias=AliasChoices("KIRANA_CHATBOT_POLL_MAX_WAIT_SEC"),
    )

    # Флаг процесса pytest (не обязателен для работы API)
    run_integration_tests: bool = Field(
        default=False,
        validation_alias=AliasChoices("RUN_INTEGRATION_TESTS"),
    )

    # === Rate Limiting Configuration ===
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 60  # Запросов в минуту по умолчанию
    rate_limit_per_hour: int = 1000  # Запросов в час

    # === Logging Configuration ===
    log_level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    json_logs: bool = False  # Использовать JSON формат логов (для production)
    log_file: str | None = None  # Путь к файлу логов (относительно log_dir или абсолютный)
    log_dir: str | None = None  # Директория для логов (по умолчанию logs/ в корне проекта)

    # === Celery Configuration ===
    celery_broker_url: str = "amqp://guest:guest@localhost:5672//"
    celery_result_backend: str = "redis://localhost:6379/0"
    celery_task_serializer: str = "json"
    celery_result_serializer: str = "json"

    # === Redis Configuration ===
    redis_url: str = "redis://localhost:6379/0"
    redis_cache_ttl: int = 3600  # Время жизни кэша в секундах (1 час)

    # === Fandom wiki layer (LLM Phase A/B/C после NER+coref) ===
    fandom_wiki_enabled: bool = False
    fandom_wiki_fail_fast: bool = False
    fandom_wiki_entity_types: list[str] = Field(
        default_factory=lambda: ["персонаж"],
        description="Типы NER/coref сущностей для wiki-страниц",
    )
    fandom_wiki_model_phase_a: str | None = None
    fandom_wiki_model_phase_b: str | None = None
    fandom_wiki_model_phase_c: str | None = None
    fandom_wiki_max_concurrent_llm: int = 4
    fandom_wiki_phase_b_max_input_chars: int = 120_000
    fandom_wiki_llm_retries: int = Field(
        default=2,
        ge=0,
        description=(
            "Повторы structured-вызовов при сбоях и при HTTP 429 (RateLimitError); "
            "дополнительно снизьте параллелизм (fandom_wiki_max_concurrent_llm) и/или включите LLM_RPM"
        ),
    )
    fandom_wiki_structured_json_schema_strict: bool = Field(
        default=True,
        validation_alias=AliasChoices("FANDOM_WIKI_STRUCTURED_JSON_SCHEMA_STRICT"),
        description=(
            "with_structured_output(method=json_schema, strict=True) для wiki/онтологии; "
            "иначе шлюз может вернуть markdown вместо JSON"
        ),
    )
    fandom_wiki_phase_a_retry_invalid_quotes: bool = Field(
        default=True,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_A_RETRY_INVALID_QUOTES"),
        description=(
            "Если после фильтрации остались факты с неверной evidence_quote, один повторный вызов Phase A "
            "с напоминанием про подстроку чанка"
        ),
    )
    fandom_wiki_phase_c_mode: Literal["monolithic", "staged"] = Field(
        default="monolithic",
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_C_MODE"),
        description=(
            "Phase C: monolithic — один structured-вызов на весь черновик; staged — план → тело по секциям → "
            "лид → инфобокс (несколько вызовов LLM)"
        ),
    )
    fandom_wiki_phase_b_pre_merge_exact: bool = Field(
        default=False,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_B_PRE_MERGE_EXACT"),
        description=(
            "Перед Phase B: детерминированно убрать дубли фактов с одинаковым нормализованным (statement, evidence_quote)"
        ),
    )
    fandom_wiki_phase_b_pre_merge_fuzzy: bool = Field(
        default=False,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_B_PRE_MERGE_FUZZY"),
        description=(
            "После exact (если включён) или на сырых items: fuzzy-дедуп подряд идущих фактов при соседних reading_index"
        ),
    )
    fandom_wiki_phase_b_pre_merge_fuzzy_threshold: int = Field(
        default=95,
        ge=50,
        le=100,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_B_PRE_MERGE_FUZZY_THRESHOLD"),
        description="Порог rapidfuzz.ratio для fuzzy pre-merge (выше — строже)",
    )
    fandom_wiki_phase_a_expanded_context: bool = Field(
        default=False,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_A_EXPANDED_CONTEXT"),
        description=(
            "Если извлечение по чанку для целевых сущностей пустое — повторный вызов Phase A с текстом prev+chunk+next (в лимите)"
        ),
    )
    fandom_wiki_phase_a_expanded_context_max_chars: int = Field(
        default=24_000,
        ge=2000,
        le=200_000,
        validation_alias=AliasChoices("FANDOM_WIKI_PHASE_A_EXPANDED_CONTEXT_MAX_CHARS"),
        description="Максимальная длина склеенного текста для расширенного Phase A",
    )

    # === Document ontology O_d (O0 Schema_e + частотное слияние + опционально LLM O1) ===
    document_ontology_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_ENABLED"),
    )
    document_ontology_entity_types: list[str] = Field(
        default_factory=lambda: ["персонаж"],
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_ENTITY_TYPES"),
        description="Типы NER/coref для O0 (как fandom_wiki_entity_types)",
    )
    document_ontology_model_o0: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_MODEL_O0"),
        description="Модель O0; smoke: Qwen/Qwen35-122B-A10B-FP8",
    )
    document_ontology_model_o1: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_MODEL_O1"),
        description="Модель O1; качество: Qwen/Qwen35-397B-A17B-FP8",
    )
    document_ontology_use_llm_o1: bool = Field(
        default=True,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_USE_LLM_O1"),
    )
    document_ontology_merge_mode: str = Field(
        default="semantic",
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_MERGE_MODE"),
        description=(
            "O1: frequency — только пороги; semantic — LLM по инвентарю O0 (как аудит); "
            "hybrid — semantic + частоты как подсказка"
        ),
    )
    document_ontology_max_entities_o0: int = Field(
        default=30,
        ge=1,
        le=200,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_MAX_ENTITIES_O0"),
    )
    document_ontology_max_chars_per_entity: int = Field(
        default=24_000,
        ge=1000,
        le=200_000,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_MAX_CHARS_PER_ENTITY"),
    )
    document_ontology_core_min_entities: int = Field(
        default=2,
        ge=1,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_CORE_MIN_ENTITIES"),
    )
    document_ontology_core_fraction: float = Field(
        default=0.35,
        ge=0.05,
        le=1.0,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_CORE_FRACTION"),
    )
    document_ontology_use_wiki_merged: bool = Field(
        default=True,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_USE_WIKI_MERGED"),
        description="Подмешивать fandom_wiki_entity_merged (Phase B) в промпт O0",
    )
    document_ontology_wiki_max_claims_per_entity: int = Field(
        default=40,
        ge=0,
        le=200,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_WIKI_MAX_CLAIMS_PER_ENTITY"),
    )
    document_ontology_wiki_max_chars_per_entity: int = Field(
        default=12_000,
        ge=0,
        le=80_000,
        validation_alias=AliasChoices("DOCUMENT_ONTOLOGY_WIKI_MAX_CHARS_PER_ENTITY"),
    )

    # === MediaWiki (публикация черновиков fandom_wiki через Action API) ===
    mediawiki_api_url: str = Field(
        default="http://localhost:8080/api.php",
        validation_alias=AliasChoices("MEDIAWIKI_API_URL"),
    )
    mediawiki_bot_user: str = Field(
        default="KiranaBot",
        validation_alias=AliasChoices("MEDIAWIKI_BOT_USER"),
    )
    mediawiki_bot_password: str = Field(
        default="kirana_mw_bot_dev",
        validation_alias=AliasChoices("MEDIAWIKI_BOT_PASSWORD"),
    )
    mediawiki_title_prefix: str = Field(
        default="",
        validation_alias=AliasChoices("MEDIAWIKI_TITLE_PREFIX"),
        description="Префикс заголовка страницы, напр. «Книга/»",
    )
    mediawiki_infobox_format: Literal["template", "embedded"] = Field(
        default="template",
        validation_alias=AliasChoices("MEDIAWIKI_INFOBOX_FORMAT"),
        description=(
            "embedded: плавающая wikitable из Kirana без Template в вики; "
            "template: {{Kirana character infobox|...}} (создайте шаблон в MediaWiki)"
        ),
    )
    mediawiki_infobox_float_right: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_INFOBOX_FLOAT_RIGHT"),
        description=(
            "Инфобокс с float:right (как на Fandom). false — таблица в потоке без обтекания; "
            "часто снимает огромный зазор из‑за clear у TOC/заголовков в Vector (см. expert_opinion_4)"
        ),
    )
    mediawiki_resolve_redirects_on_publish: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_RESOLVE_REDIRECTS_ON_PUBLISH"),
        description=(
            "Перед публикацией запрашивать API query+redirects и подставлять канонические заголовки страниц"
        ),
    )
    mediawiki_internal_links_on_publish: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_INTERNAL_LINKS_ON_PUBLISH"),
        description=(
            "Внутренние [[ссылки]] при публикации через LLM (phase=c). Если LLM недоступен — "
            "скрипт публикации завершается с ошибкой. false — не вызывать разметку ссылок"
        ),
    )
    mediawiki_navbox_on_publish: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_NAVBOX_ON_PUBLISH"),
        description="Добавлять в конец страницы {{Kirana book characters nav|...}}",
    )
    mediawiki_notoc_on_publish: bool = Field(
        default=False,
        validation_alias=AliasChoices("MEDIAWIKI_NOTOC_ON_PUBLISH"),
        description=(
            "Префикс __NOTOC__ к wikitext при публикации (убирает TOC; тест зазора float/clear, см. expert_opinion_4)"
        ),
    )
    mediawiki_linking_min_confidence: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("MEDIAWIKI_LINKING_MIN_CONFIDENCE"),
        description="Ниже порога при омонимии LLM не вставляет ссылку (лучше пропуск, чем неверная цель)",
    )
    mediawiki_publish_after_fandom_wiki: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_PUBLISH_AFTER_FANDOM_WIKI"),
        description=(
            "После успешного прогона fandom_wiki (Phase A/B/C) автоматически публиковать черновики "
            "в MediaWiki (как scripts/publish_fandom_wiki_to_mediawiki.py). Выключите, если вики нет в CI."
        ),
    )
    mediawiki_publish_fail_soft: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_PUBLISH_FAIL_SOFT"),
        description=(
            "Ошибка автоматической публикации в MediaWiki не прерывает пайплайн — только лог и поле "
            "mediawiki_publish в ответе"
        ),
    )
    mediawiki_hub_page_title: str = Field(
        default="Main Page",
        validation_alias=AliasChoices("MEDIAWIKI_HUB_PAGE_TITLE"),
        description=(
            "Заголовок страницы хаба (по умолчанию Main Page; для ru-интерфейса иногда «Заглавная страница»)"
        ),
    )
    mediawiki_publish_hub_after_fandom_wiki: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_PUBLISH_HUB_AFTER_FANDOM_WIKI"),
        description=(
            "После успешной публикации статей в MediaWiki обновлять главную (хаб) для того же документа"
        ),
    )
    mediawiki_publish_hub_fail_soft: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_PUBLISH_HUB_FAIL_SOFT"),
        description="Ошибка публикации хаба не прерывает пайплайн fandom_wiki",
    )
    mediawiki_hub_include_recent_changes_link: bool = Field(
        default=True,
        validation_alias=AliasChoices("MEDIAWIKI_HUB_INCLUDE_RECENT_CHANGES_LINK"),
        description="На главной — ссылка на Special:RecentChanges",
    )
    mediawiki_hub_navigation_categories: list[tuple[str, str]] = Field(
        default_factory=lambda: [("Персонажи", "Персонажи")],
        description="Блок «Навигация»: пары (подпись ссылки, имя категории без префикса Category:)",
    )

    # === Document glossary (cold OOV + опционально LLM, параллельно coref/enrich) ===
    glossary_pipeline_enabled: bool = False
    glossary_pipeline_llm_enabled: bool = False
    glossary_pipeline_fail_fast: bool = False
    glossary_llm_batch_size: int = 20
    glossary_llm_max_examples: int = 5
    glossary_llm_only_oov: bool = True
    glossary_llm_max_retries: int = 3
    glossary_cold_oov_mode: str = "known"
    glossary_cold_oov_threshold: float = 0.2
    glossary_cold_min_len: int = 3
    glossary_cold_examples_per_candidate: int = 5
    glossary_cold_drop_all_caps: bool = False
    glossary_cold_yo_to_e: bool = False
    glossary_cold_capitalized: bool = False
    glossary_cold_min_lower_start_ratio: float = 0.15
    glossary_cold_merge_oov_mode: str = "stem"
    glossary_cold_stem_min_len: int = 4
    glossary_cold_merge_oov_jw_distance_threshold: float = 0.12
    glossary_cold_merge_oov_jw_prefix_len: int = 3
    glossary_cold_merge_oov_lexeme_max_parses: int = 5
    glossary_cold_filter_oov_near_known: bool = True
    glossary_cold_oov_near_known_max_edits: int = 2
    glossary_cold_oov_near_known_check_all_surfaces: bool = False
    glossary_cold_filter_oov_hyphen_known_parts: bool = True
    glossary_cold_filter_oov_pol_prefix_known_base: bool = True
    glossary_cold_enable_hunspell_ru: bool = True
    glossary_cold_hunspell_aff_path: str | None = None
    glossary_cold_hunspell_dic_path: str | None = None
    glossary_cold_enable_aot_morph_dict: bool = True
    glossary_cold_aot_word_data_path: str | None = None
    glossary_cold_filter_oov_likely_typo: bool = False
    glossary_cold_oov_likely_typo_max_edits: int = 2
    glossary_cold_oov_likely_typo_max_suggestions: int = 5
    glossary_cold_min_occurrences: int = 2
    glossary_cold_min_occurrences_scope: str = "oov"

    # === Character profile (LLM Phase A/B/C после индексации чанков в ES) ===
    character_profile_pipeline_enabled: bool = False
    character_profile_fail_fast: bool = False
    character_profile_prompt_profile: str | None = Field(
        default=None,
        description="encyclopedia или narrative; пусто — авто по формату (character_profile_narrative_formats)",
    )
    character_profile_narrative_formats: list[str] = Field(
        default_factory=lambda: ["fb2", "txt", "epub", "md", "rtf"],
    )

    @field_validator("character_profile_narrative_formats", mode="before")
    @classmethod
    def parse_character_profile_narrative_formats(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return cast("list[str]", v)
        if isinstance(v, str) and v.strip().startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return cast("list[str]", parsed)
        if isinstance(v, str) and v.strip():
            return [s.strip() for s in v.split(",") if s.strip()]
        return ["fb2", "txt", "epub", "md", "rtf"]

    @field_validator("fandom_wiki_entity_types", mode="before")
    @classmethod
    def parse_fandom_wiki_entity_types(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return cast("list[str]", v)
        if isinstance(v, str) and v.strip().startswith("["):
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return cast("list[str]", parsed)
        if isinstance(v, str) and v.strip():
            return [v]
        return ["персонаж"]

    # === Sentry Configuration ===
    sentry_dsn: str | None = None
    sentry_environment: str = "development"
    sentry_traces_sample_rate: float = 0.1

    # === OpenTelemetry / Tracing (optional) ===
    #
    # В основном docker-compose Jaeger/collector не поднимаются, поэтому трейсинг
    # выключен по умолчанию, чтобы не засорять логи ретраями экспортера.
    otel_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("OTEL_ENABLED", "TELEMETRY_ENABLED", "KIRANA_OTEL_ENABLED"),
        description="Включить OpenTelemetry трейсинг (OTLP gRPC exporter).",
    )
    otel_otlp_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_OTLP_ENDPOINT",
            "KIRANA_OTEL_OTLP_ENDPOINT",
        ),
        description="OTLP gRPC endpoint (например, http://jaeger:4317). None => дефолт в коде.",
    )
    otel_exporter_insecure: bool = Field(
        default=True,
        validation_alias=AliasChoices(
            "OTEL_EXPORTER_OTLP_INSECURE",
            "OTEL_EXPORTER_INSECURE",
            "KIRANA_OTEL_EXPORTER_INSECURE",
        ),
        description="OTLP gRPC insecure (без TLS).",
    )

    @field_validator(
        "run_integration_tests",
        "kirana_mvp_e2e_check_es",
        "kirana_mvp_e2e_check_qdrant",
        "kirana_mvp_e2e_timing",
        "kirana_mvp_e2e_verbose",
        "kirana_mvp_e2e",
        "kirana_mvp_e2e_observable",
        "fandom_wiki_enabled",
        "fandom_wiki_fail_fast",
        "fandom_wiki_phase_a_retry_invalid_quotes",
        "fandom_wiki_phase_b_pre_merge_exact",
        "fandom_wiki_phase_b_pre_merge_fuzzy",
        "fandom_wiki_phase_a_expanded_context",
        "character_profile_pipeline_enabled",
        "character_profile_fail_fast",
        "glossary_pipeline_enabled",
        "glossary_pipeline_llm_enabled",
        "glossary_pipeline_fail_fast",
        "lightrag_enabled",
        "otel_enabled",
        "otel_exporter_insecure",
        mode="before",
    )
    @classmethod
    def parse_truthy_flags(cls, v: Any) -> bool:
        return _env_truthy(v)

    @field_validator("kirana_mvp_poll_sec", mode="before")
    @classmethod
    def parse_mvp_poll(cls, v: Any) -> float:
        if v is None or v == "":
            return 3.0
        return float(v)

    @field_validator("kirana_mvp_timeout_sec", mode="before")
    @classmethod
    def parse_mvp_timeout(cls, v: Any) -> int:
        if v is None or v == "":
            return 600
        return int(v)

    @field_validator("llm_max_tokens", mode="before")
    @classmethod
    def parse_llm_max_tokens(cls, v: Any) -> int | None:
        """Парсит llm_max_tokens, обрабатывая пустые строки как None."""
        out: int | None = None
        if v is not None and v != "":
            if isinstance(v, int):
                out = v
            elif isinstance(v, str) and v.strip():
                with contextlib.suppress(ValueError):
                    out = int(v)
        return out

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_nested_delimiter="__",  # Для вложенных настроек
    )

    def elasticsearch_base_url(self) -> str:
        """Первый хост ES или ELASTICSEARCH_URL, если задан."""
        if self.elasticsearch_url:
            return str(self.elasticsearch_url).rstrip("/")
        hosts = self.elasticsearch_hosts
        if isinstance(hosts, list) and hosts:
            return str(hosts[0]).rstrip("/")
        return str(hosts).rstrip("/")

    def qdrant_http_base_url(self) -> str:
        """Базовый HTTP URL Qdrant (override для E2E — kirana_mvp_qdrant_url)."""
        if self.kirana_mvp_qdrant_url:
            return str(self.kirana_mvp_qdrant_url).rstrip("/")
        return f"http://{self.qdrant_host}:{self.qdrant_port}".rstrip("/")


# Создаем глобальный экземпляр настроек
settings = Settings()
