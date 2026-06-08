# src/kirana/core/metrics.py

import asyncio
import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from prometheus_client import (
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)

logger = logging.getLogger(__name__)

# ==============================================================================
# Метрики обработки документов
# ==============================================================================

processing_requests_total = Counter(
    "kirana_processing_requests_total",
    "Total number of document processing requests",
    ["status"],  # pending, processing, completed, failed
)

processing_duration_seconds = Histogram(
    "kirana_processing_duration_seconds",
    "Document processing duration in seconds",
    ["step"],  # initialization, parsing, chunking, vectorization, storage
    buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
)

active_documents = Gauge(
    "kirana_active_documents",
    "Number of documents currently being processed",
)

# ==============================================================================
# Метрики поиска
# ==============================================================================

search_requests_total = Counter(
    "kirana_search_requests_total",
    "Total number of search requests",
    ["type"],  # text, vector, hybrid
)

search_duration_seconds = Histogram(
    "kirana_search_duration_seconds",
    "Search request duration in seconds",
    ["type"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0),
)

search_results_count = Histogram(
    "kirana_search_results_count",
    "Number of results returned by search",
    ["type"],
    buckets=(1, 5, 10, 20, 50, 100),
)

# ==============================================================================
# Метрики RAG
# ==============================================================================

rag_requests_total = Counter(
    "kirana_rag_requests_total",
    "Total number of RAG queries",
    ["status"],  # success, error
)

rag_duration_seconds = Histogram(
    "kirana_rag_duration_seconds",
    "RAG query processing duration in seconds",
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

rag_sources_count = Histogram(
    "kirana_rag_sources_count",
    "Number of source documents used in RAG response",
    buckets=(1, 3, 5, 10, 20),
)

# ==============================================================================
# Метрики кэша
# ==============================================================================

cache_hits_total = Counter(
    "kirana_cache_hits_total",
    "Total number of cache hits",
    ["cache_type"],  # search, vector, text
)

cache_misses_total = Counter(
    "kirana_cache_misses_total",
    "Total number of cache misses",
    ["cache_type"],
)

cache_operations_total = Counter(
    "kirana_cache_operations_total",
    "Total number of cache operations",
    ["operation"],  # get, set, delete
)

# ==============================================================================
# Метрики базы данных
# ==============================================================================

db_operations_total = Counter(
    "kirana_db_operations_total",
    "Total number of database operations",
    ["operation", "table"],  # create, read, update, delete
)

db_operation_duration_seconds = Histogram(
    "kirana_db_operation_duration_seconds",
    "Database operation duration in seconds",
    ["operation", "table"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
)

db_connection_pool_size = Gauge(
    "kirana_db_connection_pool_size",
    "Current database connection pool size",
)

# ==============================================================================
# Метрики векторизации
# ==============================================================================

vectorization_requests_total = Counter(
    "kirana_vectorization_requests_total",
    "Total number of vectorization requests",
    ["model"],
)

vectorization_duration_seconds = Histogram(
    "kirana_vectorization_duration_seconds",
    "Vectorization duration in seconds",
    ["model"],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0),
)

vectorization_batch_size = Histogram(
    "kirana_vectorization_batch_size",
    "Size of batches for vectorization",
    ["model"],
    buckets=(1, 5, 10, 20, 32, 50, 100),
)

# ==============================================================================
# Метрики LLM
# ==============================================================================

llm_requests_total = Counter(
    "kirana_llm_requests_total",
    "Total number of LLM requests",
    ["stage", "kind", "status", "model"],
)


def _llm_model_label(llm: Any) -> str:
    """Пытается извлечь человеко-читаемое имя модели из объекта LLM."""
    for attr in ("model_name", "model"):
        v = getattr(llm, attr, None)
        if v:
            return str(v)
    return "unknown"


def inc_llm_request(*, stage: str, kind: str, status: str, llm: Any) -> None:
    """Инкрементирует счётчик LLM запросов. Best-effort (никогда не падает)."""
    try:
        llm_requests_total.labels(
            stage=stage or "unknown",
            kind=kind or "unknown",
            status=status or "unknown",
            model=_llm_model_label(llm),
        ).inc()
    except Exception:  # noqa: BLE001
        # Метрики не должны валить бизнес-логику.
        logger.debug("Failed to increment llm_requests_total", exc_info=True)

# ==============================================================================
# Метрики API
# ==============================================================================

api_requests_total = Counter(
    "kirana_api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status_code"],
)

api_request_duration_seconds = Histogram(
    "kirana_api_request_duration_seconds",
    "API request duration in seconds",
    ["method", "endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0),
)

# ==============================================================================
# Метрики Celery
# ==============================================================================

celery_tasks_total = Counter(
    "kirana_celery_tasks_total",
    "Total number of Celery tasks",
    ["task_name", "status"],  # status: success, failure, retry
)

celery_task_duration_seconds = Histogram(
    "kirana_celery_task_duration_seconds",
    "Celery task duration in seconds",
    ["task_name"],
    buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0),
)

celery_workers_active = Gauge(
    "kirana_celery_workers_active",
    "Number of active Celery workers",
)

celery_tasks_active = Gauge(
    "kirana_celery_tasks_active",
    "Number of currently active Celery tasks",
    ["task_name"],
)

# ==============================================================================
# Утилиты для метрик
# ==============================================================================


def track_duration(
    metric: Histogram,
    labels: dict[str, str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Декоратор для отслеживания длительности выполнения функции.

    Args:
    -----
        metric: Prometheus Histogram метрика
        labels: Дополнительные метки для метрики

    Example::

        @track_duration(processing_duration_seconds, labels={"step": "chunking"})
        async def chunk_document(...):
            pass
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                return await func(*args, **kwargs)
            finally:
                duration = time.time() - start_time
                if labels:
                    metric.labels(**labels).observe(duration)
                else:
                    metric.observe(duration)

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.time()
            try:
                return func(*args, **kwargs)
            finally:
                duration = time.time() - start_time
                if labels:
                    metric.labels(**labels).observe(duration)
                else:
                    metric.observe(duration)

        # Определяем, какая обертка использовать
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# Состояние сервера метрик (мутабельный контейнер вместо global)
_metrics_state: dict[str, Any] = {"server": None}


def start_metrics_server(port: int = 8001) -> None:
    """Запускает HTTP сервер для экспорта метрик Prometheus.

    Args:
    -----
        port: Порт для метрик сервера

    Note:
    -----
        Сервер метрик Prometheus запускается в отдельном потоке и автоматически
        останавливается при завершении процесса. Явная остановка не требуется,
        но может быть выполнена через stop_metrics_server().
    """
    try:
        # start_http_server запускает сервер в отдельном потоке
        # и возвращает объект ThreadingHTTPServer
        _metrics_state["server"] = start_http_server(port)
        logger.info("Prometheus metrics server started on port %s", port)
    except (OSError, RuntimeError):  # порт занят, ошибка потока и т.д.
        logger.exception("Failed to start metrics server")


def stop_metrics_server() -> None:
    """Останавливает HTTP сервер метрик Prometheus.

    Note:
    -----
        prometheus_client.start_http_server запускает сервер в отдельном потоке.
        Сервер автоматически останавливается при завершении процесса Python.
        Эта функция пытается явно остановить сервер, если это возможно.
    """
    server = _metrics_state.get("server")
    if server is not None:
        try:
            # Пытаемся остановить сервер, если у него есть метод shutdown
            if hasattr(server, "shutdown"):
                server.shutdown()
            elif hasattr(server, "server_close"):
                server.server_close()
            _metrics_state["server"] = None
            logger.info("Prometheus metrics server stopped")
        except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            # shutdown/server_close могут поднимать разные исключения; при выходе процесса сервер всё равно остановится.
            logger.warning("Error stopping metrics server (will stop on process exit): %s", e)
    else:
        logger.debug("Metrics server was not started or already stopped")


def get_metrics() -> bytes:
    """Возвращает метрики в формате Prometheus.

    Returns:
    --------
        Байты с метриками в формате Prometheus
    """
    return generate_latest(REGISTRY)
