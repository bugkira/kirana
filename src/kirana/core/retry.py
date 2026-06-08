# src/kirana/core/retry.py

import asyncio
import logging
from collections.abc import Callable
from functools import wraps
from typing import Any

from elasticsearch import ApiError, TransportError
from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy.exc import DisconnectionError, OperationalError
from tenacity import (
    after_log,
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Конфигурация retry по умолчанию
DEFAULT_RETRY_CONFIG = {
    "stop": stop_after_attempt(3),
    "wait": wait_exponential(multiplier=1, min=1, max=10),
    "retry": retry_if_exception_type(
        (
            TransportError,  # Elasticsearch транспортные ошибки
            ApiError,  # Elasticsearch API ошибки (кроме 4xx)
            UnexpectedResponse,  # Qdrant ошибки
            OperationalError,  # PostgreSQL операционные ошибки
            DisconnectionError,  # PostgreSQL ошибки соединения
            ConnectionError,  # Общие ошибки соединения
            TimeoutError,  # Таймауты
        ),
    ),
    "before_sleep": before_sleep_log(logger, logging.WARNING),
    "after": after_log(logger, logging.INFO),
    "reraise": True,
}


def retry_on_failure(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
    multiplier: float = 1.0,
    exceptions: tuple[type[Exception], ...] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Декоратор для добавления retry логики к функциям.

    Args:
    -----
        max_attempts: Максимальное количество попыток
        min_wait: Минимальное время ожидания между попытками (секунды)
        max_wait: Максимальное время ожидания между попытками (секунды)
        multiplier: Множитель для экспоненциального backoff
        exceptions: Кортеж исключений, при которых нужно повторять (если None, используется дефолтный)

    Example::

        @retry_on_failure(max_attempts=5, min_wait=2.0)
        async def my_function():
            pass
    """
    retry_exceptions = exceptions or (
        TransportError,
        ApiError,
        UnexpectedResponse,
        OperationalError,
        DisconnectionError,
        ConnectionError,
        TimeoutError,
    )

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=multiplier, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(retry_exceptions),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            after=after_log(logger, logging.INFO),
            reraise=True,
        )
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **kwargs)

        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=multiplier, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(retry_exceptions),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            after=after_log(logger, logging.INFO),
            reraise=True,
        )
        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        # Определяем, какая обертка использовать
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def retry_elasticsearch(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Специализированный декоратор для Elasticsearch операций."""
    return retry_on_failure(
        max_attempts=max_attempts,
        min_wait=min_wait,
        max_wait=max_wait,
        exceptions=(TransportError, ApiError, ConnectionError, TimeoutError),
    )


def retry_qdrant(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Специализированный декоратор для Qdrant операций."""
    return retry_on_failure(
        max_attempts=max_attempts,
        min_wait=min_wait,
        max_wait=max_wait,
        exceptions=(UnexpectedResponse, ConnectionError, TimeoutError),
    )


def retry_postgres(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 10.0,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Специализированный декоратор для PostgreSQL операций."""
    return retry_on_failure(
        max_attempts=max_attempts,
        min_wait=min_wait,
        max_wait=max_wait,
        exceptions=(OperationalError, DisconnectionError, ConnectionError, TimeoutError),
    )
