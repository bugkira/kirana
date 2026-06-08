"""Circuit Breaker паттерн для защиты от каскадных сбоев."""

import time
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import TypeVar

import structlog

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    """Состояния circuit breaker."""

    CLOSED = "closed"  # Нормальная работа
    OPEN = "open"  # Сбой, запросы блокируются
    HALF_OPEN = "half_open"  # Тестовый режим


# Минимальное число успешных вызовов в HALF_OPEN для перехода в CLOSED
HALF_OPEN_SUCCESS_THRESHOLD = 2


class CircuitBreakerOpenError(Exception):
    """Поднимается, когда circuit breaker в состоянии OPEN и запрос не
    выполнен."""


class CircuitBreaker:
    """Circuit Breaker для защиты от повторяющихся сбоев.

    Паттерн Circuit Breaker предотвращает каскадные сбои, временно
    блокируя запросы к неработающему сервису после определенного
    количества ошибок.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: type[Exception] | tuple[type[Exception], ...] = Exception,
        name: str = "circuit_breaker",
    ):
        """Инициализация Circuit Breaker.

        Args:
        -----
            failure_threshold: Количество ошибок до открытия circuit
            recovery_timeout: Время в секундах до попытки восстановления
            expected_exception: Типы исключений, которые считаются ошибками
            name: Имя circuit breaker для логирования
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.name = name

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time: float | None = None
        self.success_count = 0

    def call(self, func: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Выполняет функцию с защитой circuit breaker.

        Args:
        -----
            func: Функция для выполнения
            \\*args: Позиционные аргументы
            \\*\\*kwargs: Именованные аргументы

        Returns:
        --------
            Результат выполнения функции

        Raises:
        -------
            CircuitBreakerOpenError: Если circuit открыт; иначе — ожидаемое исключение от функции
        """
        # Проверяем состояние circuit
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                logger.info(
                    "Circuit breaker %s переходит в HALF_OPEN состояние",
                    self.name,
                )
            else:
                msg = (
                    f"Circuit breaker {self.name} is OPEN. "
                    f"Service unavailable. Retry after {self.recovery_timeout}s"
                )
                raise CircuitBreakerOpenError(msg)

        # Выполняем функцию
        try:
            result = func(*args, **kwargs)
        except self.expected_exception:
            self._on_failure()
            raise
        self._on_success()
        return result

    async def call_async(
        self,
        func: Callable[..., Awaitable[T]],
        *args: object,
        **kwargs: object,
    ) -> T:
        """Выполняет асинхронную функцию с защитой circuit breaker.

        Args:
        -----
            func: Асинхронная функция для выполнения
            \\*args: Позиционные аргументы
            \\*\\*kwargs: Именованные аргументы

        Returns:
        --------
            Результат выполнения функции

        Raises:
        -------
            CircuitBreakerOpenError: Если circuit открыт; иначе — ожидаемое исключение от функции
        """
        # Проверяем состояние circuit
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                self.success_count = 0
                logger.info(
                    "Circuit breaker %s переходит в HALF_OPEN состояние",
                    self.name,
                )
            else:
                msg = (
                    f"Circuit breaker {self.name} is OPEN. "
                    f"Service unavailable. Retry after {self.recovery_timeout}s"
                )
                raise CircuitBreakerOpenError(msg)

        # Выполняем функцию
        try:
            result = await func(*args, **kwargs)
        except self.expected_exception:
            self._on_failure()
            raise
        self._on_success()
        return result

    def _should_attempt_reset(self) -> bool:
        """Проверяет, можно ли попытаться сбросить circuit."""
        if self.last_failure_time is None:
            return True
        return time.time() - self.last_failure_time >= self.recovery_timeout

    def _on_success(self) -> None:
        """Обработка успешного вызова."""
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= HALF_OPEN_SUCCESS_THRESHOLD:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
                self.success_count = 0
                logger.info("Circuit breaker %s закрыт (восстановлен)", self.name)
        elif self.state == CircuitState.CLOSED:
            # Сбрасываем счетчик ошибок при успешном вызове
            self.failure_count = 0

    def _on_failure(self) -> None:
        """Обработка ошибки."""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.state == CircuitState.HALF_OPEN:
            # В HALF_OPEN состоянии любая ошибка открывает circuit
            self.state = CircuitState.OPEN
            logger.warning(
                "Circuit breaker %s открыт (ошибка в HALF_OPEN)",
                self.name,
            )
        elif self.state == CircuitState.CLOSED and self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.warning(
                "Circuit breaker %s открыт (превышен порог ошибок: %d)",
                self.name,
                self.failure_count,
            )

    def reset(self) -> None:
        """Принудительно сбрасывает circuit breaker."""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        logger.info("Circuit breaker %s принудительно сброшен", self.name)

    def get_state(self) -> CircuitState:
        """Возвращает текущее состояние circuit breaker."""
        return self.state
