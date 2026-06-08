"""Настройки CLI генерации датасета и (опционально) DeepEval-прогона Kirana."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class KiranaDatasetGenSettings(BaseSettings):
    """Переменные окружения для синтетического расширения golden_cases."""

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = Field(..., validation_alias=AliasChoices("LLM_BASE_URL", "OPENAI_BASE_URL"))
    llm_api_key: str | None = Field(default=None, validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY"))
    llm_model_name: str = Field(
        ...,
        validation_alias=AliasChoices("LLM_MODEL_NAME", "EVAL_LLM_MODEL_NAME", "LLM_MODEL"),
    )
    llm_timeout_sec: float = Field(default=300.0, validation_alias="LLM_TIMEOUT")

    qdrant_host: str = Field(default="localhost", validation_alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, validation_alias="QDRANT_PORT")
    qdrant_api_key: str | None = Field(default=None, validation_alias="QDRANT_API_KEY")
    qdrant_collection_name: str = Field(
        default="kirana_chunks_default",
        validation_alias=AliasChoices("QDRANT_COLLECTION_NAME", "QDRANT_COLLECTION"),
    )
    qdrant_https: bool = Field(default=False, validation_alias="QDRANT_HTTPS")

    source_id: str = Field(..., validation_alias="SOURCE_ID")
    book_label: str = Field(default="", validation_alias="BOOK_LABEL")
    questions_count: int = Field(default=5, ge=1, le=500, validation_alias="QUESTIONS_COUNT")
    output_path: Path = Field(..., validation_alias="OUTPUT_FILE")

    random_seed: int = Field(default=1111, validation_alias="RANDOM_SEED")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, validation_alias="TEMPERATURE")
    max_tokens: int = Field(default=8192, ge=256, validation_alias="MAX_TOKENS")
    scroll_oversampling_factor: int = Field(default=3, ge=1, le=20, validation_alias="SCROLL_OVERSAMPLING_FACTOR")

    generation_candidate_multiplier: int = Field(default=10, ge=1, le=50, validation_alias="GENERATION_CANDIDATE_MULTIPLIER")
    min_chunk_suitability_score: float = Field(default=0.72, ge=0.0, le=1.0, validation_alias="MIN_CHUNK_SUITABILITY_SCORE")
    min_qa_quality_score: float = Field(default=0.80, ge=0.0, le=1.0, validation_alias="MIN_QA_QUALITY_SCORE")
    context_window_chunks: int = Field(default=1, ge=0, le=2, validation_alias="CONTEXT_WINDOW_CHUNKS")
    max_generation_attempts: int | None = Field(default=None, validation_alias="MAX_GENERATION_ATTEMPTS")

    llm_max_retries: int = Field(default=6, validation_alias="LLM_MAX_RETRIES")
    llm_retry_base_delay: float = Field(default=1.0, validation_alias="LLM_RETRY_BASE_DELAY")
    llm_retry_max_delay: float = Field(default=60.0, validation_alias="LLM_RETRY_MAX_DELAY")


class KiranaDeepEvalSettings(BaseSettings):
    """Окружение для ``run_kirana_deepeval`` (требуется группа ``evaluation``)."""

    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    kirana_api_base: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias=AliasChoices("KIRANA_API_BASE", "API_BASE"),
    )
    eval_dataset_path: Path = Field(..., validation_alias="EVAL_DATASET_PATH")

    llm_base_url: str = Field(..., validation_alias=AliasChoices("LLM_BASE_URL", "OPENAI_BASE_URL"))
    llm_api_key: str | None = Field(default=None, validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY"))
    eval_llm_model_name: str = Field(
        ...,
        validation_alias=AliasChoices("EVAL_LLM_MODEL_NAME", "LLM_MODEL_NAME"),
    )
    embeddings_base_url: str | None = Field(default=None, validation_alias="EMBEDDINGS_BASE_URL")
    eval_embeddings_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        validation_alias="EVAL_EMBEDDINGS_MODEL_NAME",
    )

    with_default_llm_metrics: bool = Field(default=True, validation_alias="WITH_DEFAULT_LLM_METRICS")
    with_retrieval_metrics: bool = Field(default=True, validation_alias="WITH_RETRIEVAL_METRICS")
    with_ndcg_metric: bool = Field(default=False, validation_alias="WITH_NDCG_METRIC")
    ndcg_relevance_cache_path: Path | None = Field(default=None, validation_alias="NDCG_RELEVANCE_CACHE_PATH")

    rag_top_k: int = Field(default=10, ge=1, le=20, validation_alias="RAG_TOP_K")

    max_concurrent_requests: int = Field(default=4, validation_alias="MAX_CONCURRENT_REQUESTS")
    deepeval_throttle_value: float = Field(default=2.0, validation_alias="DEEPEVAL_THROTTLE_VALUE")

    mlflow_experiment_name: str = Field(default="kirana_rag_evaluation", validation_alias="MLFLOW_EXPERIMENT_NAME")
    mlflow_tracking_uri: str | None = Field(default=None, validation_alias="MLFLOW_TRACKING_URI")
    save_results_json: bool = Field(default=True, validation_alias="SAVE_RESULTS_JSON")
    eval_results_path: Path = Field(
        default=Path("kirana_pipeline_evaluation_results.json"),
        validation_alias="EVAL_RESULTS_PATH",
    )

    retrieval_k_values: tuple[int, ...] = Field(default=(1, 3, 5, 10), validation_alias="RETRIEVAL_K_VALUES")

    @field_validator("retrieval_k_values", mode="before")
    @classmethod
    def parse_k_values(cls, v: Any) -> tuple[int, ...]:
        if isinstance(v, str):
            parts = [int(x.strip()) for x in v.split(",") if x.strip()]
            return tuple(parts)
        if isinstance(v, (list, tuple)):
            return tuple(int(x) for x in v)
        return (1, 3, 5, 10)
