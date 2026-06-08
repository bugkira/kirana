# src/kirana/tasks/app.py
# pylint: disable=import-outside-toplevel  # kirana.core.metrics, db_session_manager — циклические с API/celery

import asyncio
import time
from logging.config import dictConfig
from typing import Any

import structlog
from celery import Celery
from celery.signals import (
    setup_logging,
    task_failure,
    task_postrun,
    task_prerun,
    task_retry,
    task_success,
    worker_ready,
    worker_shutdown,
)
from prometheus_client import Counter, Gauge, Histogram

from kirana.config import settings

logger = structlog.get_logger(__name__)

# Метрики Celery — заполняются лениво в _init_metrics() (избегаем циклического импорта)
celery_tasks_total: Counter | None = None
celery_task_duration_seconds: Histogram | None = None
celery_tasks_active: Gauge | None = None
celery_workers_active: Gauge | None = None

# Создаем Celery приложение
celery_app = Celery(
    "kirana",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        "kirana.tasks.document_processing",
        "kirana.tasks.fandom_wiki_tasks",
    ],
)

# Конфигурация Celery
celery_app.conf.update(
    task_default_queue="celery",
    task_serializer=settings.celery_task_serializer,
    accept_content=[settings.celery_task_serializer],
    result_serializer=settings.celery_result_serializer,
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # Долгие пайплайны (NER/Coref/LLM enrichment) для больших документов могут
    # занимать часы, поэтому дефолтные лимиты 55–60 минут часто приводят к
    # SoftTimeLimitExceeded на этапе LLM.
    task_time_limit=6 * 60 * 60,  # 6 часов максимум на задачу
    task_soft_time_limit=5 * 60 * 60 + 50 * 60,  # 5ч50м мягкий лимит
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=50,  # Перезапуск воркера после 50 задач
    result_expires=3600,  # Результаты хранятся 1 час
    worker_send_task_events=True,
    task_acks_late=True,
    worker_disable_rate_limits=False,
    worker_shutdown_timeout=30,
)

# Конфигурация логирования для Celery (используется в config_loggers)
_CELERY_LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "[%(asctime)s: %(levelname)s/%(name)s] %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
        },
    },
    "root": {
        "level": settings.log_level,
        "handlers": ["console"],
    },
}

# Ленивая инициализация метрик Prometheus
_metrics_initialized = False
_task_start_times: dict[str, float] = {}


def _init_metrics() -> None:
    """Ленивая инициализация метрик Celery из kirana.core.metrics."""
    global _metrics_initialized, celery_tasks_total, celery_task_duration_seconds, celery_tasks_active, celery_workers_active  # noqa: PLW0603
    if _metrics_initialized:
        return
    try:
        from kirana.core.metrics import (
            celery_task_duration_seconds as _dur,
        )
        from kirana.core.metrics import (
            celery_tasks_active as _active,
        )
        from kirana.core.metrics import (
            celery_tasks_total as _total,
        )
        from kirana.core.metrics import (
            celery_workers_active as _workers,
        )

        celery_tasks_total = _total
        celery_task_duration_seconds = _dur
        celery_tasks_active = _active
        celery_workers_active = _workers
        _metrics_initialized = True
        logger.info("Celery metrics initialized")
    except ImportError as e:
        logger.warning("Failed to import Celery metrics: %s", e)


def _close_db_connections_sync() -> None:
    """Закрывает соединения с БД при shutdown воркера.

    Синхронная обёртка над async close.
    """
    from kirana.database.postgres.session import db_session_manager

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        asyncio.run(db_session_manager.close())
        return

    if loop.is_running():
        asyncio.create_task(db_session_manager.close())  # noqa: RUF006
    else:
        loop.run_until_complete(db_session_manager.close())


# ---------------------------------------------------------------------------
# Обработчики сигналов Celery
# ---------------------------------------------------------------------------


@setup_logging.connect
def config_loggers(*_args: Any, **_kwargs: Any) -> None:
    """Настройка логирования для Celery."""
    dictConfig(_CELERY_LOGGING_CONFIG)


@task_prerun.connect
def task_prerun_handler(
    sender: Any = None,
    task_id: Any = None,
    _task: Any = None,
    **_kwargs: Any,
) -> None:
    """Обработчик перед запуском задачи."""
    _init_metrics()
    if not _metrics_initialized or celery_tasks_active is None:
        return
    task_name = sender.name if sender else "unknown"
    _task_start_times[task_id] = time.time()
    celery_tasks_active.labels(task_name=task_name).inc()
    logger.debug("Task %s (%s) started", task_name, task_id)


@task_postrun.connect
def task_postrun_handler(
    sender: Any = None,
    task_id: Any = None,
    _task: Any = None,
    _retval: Any = None,
    state: Any = None,
    **_kwargs: Any,
) -> None:
    """Обработчик после завершения задачи."""
    if (
        not _metrics_initialized
        or task_id not in _task_start_times
        or celery_task_duration_seconds is None
        or celery_tasks_active is None
    ):
        return
    task_name = sender.name if sender else "unknown"
    duration = time.time() - _task_start_times.pop(task_id, time.time())
    celery_task_duration_seconds.labels(task_name=task_name).observe(duration)
    celery_tasks_active.labels(task_name=task_name).dec()
    logger.debug(
        "Task %s (%s) finished in %.2fs with state %s",
        task_name,
        task_id,
        duration,
        state,
    )


@task_success.connect
def task_success_handler(sender: Any = None, _result: Any = None, **_kwargs: Any) -> None:
    """Обработчик успешного завершения задачи."""
    if not _metrics_initialized or celery_tasks_total is None:
        return
    task_name = sender.name if sender else "unknown"
    celery_tasks_total.labels(task_name=task_name, status="success").inc()
    logger.debug("Task %s completed successfully", task_name)


@task_failure.connect
def task_failure_handler(
    sender: Any = None,
    task_id: Any = None,
    exception: Any = None,
    **_kwargs: Any,
) -> None:
    """Обработчик ошибки задачи."""
    if not _metrics_initialized or celery_tasks_total is None:
        return
    task_name = sender.name if sender else "unknown"
    celery_tasks_total.labels(task_name=task_name, status="failure").inc()
    logger.warning("Task %s (%s) failed: %s", task_name, task_id, exception)


@task_retry.connect
def task_retry_handler(
    sender: Any = None,
    task_id: Any = None,
    reason: Any = None,
    **_kwargs: Any,
) -> None:
    """Обработчик повтора задачи."""
    if not _metrics_initialized or celery_tasks_total is None:
        return
    task_name = sender.name if sender else "unknown"
    celery_tasks_total.labels(task_name=task_name, status="retry").inc()
    logger.info("Task %s (%s) retrying: %s", task_name, task_id, reason)


@worker_ready.connect
def worker_ready_handler(sender: Any = None, **_kwargs: Any) -> None:
    """Обработчик готовности воркера."""
    _init_metrics()
    if not _metrics_initialized or celery_workers_active is None:
        return
    celery_workers_active.inc()
    logger.info("Celery worker ready: %s", sender.hostname if sender else "unknown")


@worker_shutdown.connect
def worker_shutdown_handler(sender: Any = None, **_kwargs: Any) -> None:
    """Graceful shutdown воркера: метрики, закрытие БД, логирование."""
    hostname = sender.hostname if sender else "unknown"
    logger.info("Начало graceful shutdown Celery worker: %s", hostname)

    if _metrics_initialized and celery_workers_active is not None:
        celery_workers_active.dec()
        logger.info("Метрики обновлены: worker остановлен")

    try:
        _close_db_connections_sync()
        logger.info("Соединения с БД закрыты")
    except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        # При shutdown ловим любое исключение при закрытии соединений.
        logger.warning("Ошибка при закрытии соединений с БД: %s", e)

    logger.info("Graceful shutdown Celery worker завершен: %s", hostname)
