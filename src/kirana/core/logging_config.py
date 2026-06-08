# src/kirana/core/logging_config.py

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, cast

import structlog
from structlog.stdlib import BoundLogger, LoggerFactory


def _resolve_log_to_file(*, log_to_file: bool | None) -> bool:
    """Определяет, нужно ли писать логи в файл (False в контейнерах)."""
    if log_to_file is not None:
        return log_to_file

    is_container = Path("/.dockerenv").exists() or os.environ.get("DOCKER_CONTAINER") == "true"
    return not is_container


def _resolve_log_paths(
    *,
    log_to_file: bool,
    log_file: str | None,
    log_dir: str | None,
) -> tuple[Path | None, Path | None]:
    """Возвращает (resolved_log_dir, resolved_log_file); (None, None) если не в
    файл."""
    if not log_to_file:
        return None, None
    if log_dir is None:
        current_file = Path(__file__).resolve()
        project_root = current_file.parent.parent.parent
        if not (project_root / "pyproject.toml").exists():
            project_root = Path.cwd()
        resolved_log_dir = project_root / "logs"
    else:
        resolved_log_dir = Path(log_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    if log_file is None:
        resolved_log_file = resolved_log_dir / "kirana.log"
    else:
        resolved_log_file = Path(log_file)
        if not resolved_log_file.is_absolute():
            resolved_log_file = resolved_log_dir / resolved_log_file
    return resolved_log_dir, resolved_log_file


def _build_structlog_processors(
    *,
    json_logs: bool,
    include_timestamp: bool,
) -> list[Any]:
    """Собирает цепочку процессоров structlog."""
    processors: list[Any] = [
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
    ]
    if include_timestamp:
        processors.append(structlog.processors.TimeStamper(fmt="iso"))
    processors.extend(
        [
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
        ],
    )
    processors.append(
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=True),
    )
    return processors


def _configure_stdlib_handlers(
    log_level: str,
    *,
    log_to_file: bool,
    resolved_log_file: Path | None,
    json_logs: bool,
) -> list[logging.Handler]:
    """Создаёт список handlers для logging.basicConfig."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    handlers: list[logging.Handler] = []
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    handlers.append(console)
    if log_to_file and resolved_log_file is not None:
        file_handler = RotatingFileHandler(
            str(resolved_log_file),
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter(
                '{"timestamp": "%(asctime)s", "level": "%(levelname)s", "logger": "%(name)s", "message": "%(message)s"}'
                if json_logs
                else "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S" if not json_logs else None,
            ),
        )
        handlers.append(file_handler)
    return handlers


def _set_external_log_levels() -> None:
    """Приглушает шум от внешних библиотек."""
    logging.getLogger("elasticsearch").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def configure_logging(
    log_level: str = "INFO",
    *,
    json_logs: bool = False,
    include_timestamp: bool = True,
    log_file: str | None = None,
    log_dir: str | None = None,
    log_to_file: bool | None = None,
) -> None:
    """Настраивает структурированное логирование для приложения.

    Args:
    -----
        log_level: Уровень логирования (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        json_logs: Использовать JSON формат для логов (для production)
        include_timestamp: Включать временные метки в логи
        log_file: Путь к файлу логов (если None, используется stdout)
        log_dir: Директория для логов (по умолчанию logs/ в корне проекта)
        log_to_file: Включить файловое логирование. Если None: False в Docker, True локально.
    """
    use_file = _resolve_log_to_file(log_to_file=log_to_file)
    resolved_log_dir, resolved_log_file = _resolve_log_paths(
        log_to_file=use_file,
        log_file=log_file,
        log_dir=log_dir,
    )

    structlog.configure(
        processors=_build_structlog_processors(
            json_logs=json_logs,
            include_timestamp=include_timestamp,
        ),
        context_class=dict,
        logger_factory=LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    level = getattr(logging, log_level.upper(), logging.INFO)
    handlers = _configure_stdlib_handlers(
        log_level,
        log_to_file=use_file,
        resolved_log_file=resolved_log_file,
        json_logs=json_logs,
    )
    logging.basicConfig(format="%(message)s", level=level, handlers=handlers, force=True)
    logging.getLogger().setLevel(level)
    _set_external_log_levels()

    logger = structlog.get_logger(__name__)
    log_output = (
        "stdout only (container mode)"
        if not use_file
        else (str(resolved_log_file) or "stdout only")
    )
    logger.info(
        "Логирование настроено",
        log_level=log_level,
        log_output=log_output,
        json_logs=json_logs,
        log_to_file=use_file,
    )


def add_context(**kwargs: Any) -> BoundLogger:
    """Создает логгер с дополнительным контекстом.

    Args:
    -----
        \\*\\*kwargs: Ключ-значение пары для контекста

    Returns:
    --------
        Логгер с добавленным контекстом

    Example:
    --------
        logger = add_context(request_id="123", user_id="456")
        logger.info("Processing request")  # В логах будет request_id и user_id
    """
    return cast("BoundLogger", structlog.get_logger().bind(**kwargs))
