# src/kirana/processing/steps/initialization_step.py

import logging
from pathlib import Path
from uuid import UUID

from kirana.database import schemas as db_schemas
from kirana.database.exceptions import DatabaseError
from kirana.database.exceptions import NotFoundError as CustomNotFoundError

# Импортируем из общего места
from kirana.database.postgres.repositories import SourceDocumentRepository
from kirana.processing.common.models import PipelineStage, ProcessingStatus

# Если будете использовать наш enum
from kirana.processing.exceptions import FileAccessError, ProcessingError

logger = logging.getLogger(__name__)

# Ограничение длины сообщения об ошибке при сохранении в БД (ограничение колонки/интерфейса).
MAX_ERROR_MESSAGE_LENGTH = 1024


def _validate_created_source_doc(
    created_doc: db_schemas.SourceDocumentRead | None,
    filepath: str,
) -> None:
    """Проверяет, что запись SourceDocument создана и имеет source_id; иначе
    выбрасывает DatabaseError."""
    if not created_doc or not created_doc.source_id:
        logger.error(
            "Не удалось создать запись SourceDocument или получить source_id для %s",
            filepath,
        )
        msg = f"Failed to create SourceDocument or retrieve source_id for {filepath}"
        raise DatabaseError(msg)


def _validate_updated_doc_for_status(
    updated_doc: db_schemas.SourceDocumentRead | None,
    source_id: UUID,
    entity_name: str = "SourceDocument",
) -> None:
    """Проверяет, что статус обновлён; иначе выбрасывает
    CustomNotFoundError."""
    if not updated_doc:
        logger.error(
            "Не удалось обновить статус для %s ID: %s. Документ не найден?",
            entity_name,
            source_id,
        )
        raise CustomNotFoundError(entity_name=entity_name, entity_id=str(source_id))


async def initialize_processing(
    *,
    filepath: str,
    source_doc_repo: SourceDocumentRepository,
) -> tuple[UUID, str]:
    """Инициализирует обработку: создает запись SourceDocument (статус PENDING)
    и возвращает ее ID и подтвержденный путь.

    Args:
    ------
        filepath: Путь к файлу.
        source_doc_repo: Репозиторий для работы с SourceDocument.

    Returns:
    --------
        Кортеж (source_id, filepath).

    Raises:
    -------
        FileAccessError: Если файл не найден.
        DatabaseError: При ошибке создания записи в БД.
        ProcessingError: Другие ошибки.
    """
    logger.info("Инициализация обработки файла: %s", filepath)
    file_path_obj = Path(filepath)

    if not file_path_obj.exists() or not file_path_obj.is_file():
        logger.error("Файл не найден или не является файлом: %s", filepath)
        msg = f"File not found or is not a regular file: {filepath}"
        raise FileAccessError(msg)

    # Извлекаем имя файла и формат (если это возможно просто из пути)
    original_filename = file_path_obj.name
    original_format = file_path_obj.suffix.lstrip(".").lower()  # .pdf -> pdf

    doc_create_dto = db_schemas.SourceDocumentCreate(
        filepath=str(file_path_obj.resolve()),  # Сохраняем абсолютный путь
        original_filename=original_filename,
        original_format=original_format or None,
        # Статус будет обновлен сразу после создания
        # processing_status можно не указывать, т.к. он может иметь дефолт или быть необязательным в DTO/модели
    )

    try:
        logger.debug("Создание записи SourceDocument для файла: %s", filepath)
        created_doc = await source_doc_repo.create(doc_in=doc_create_dto)
        _validate_created_source_doc(created_doc, filepath)
        logger.info("SourceDocument создан с ID: %s для файла %s", created_doc.source_id, filepath)
        return created_doc.source_id, str(file_path_obj.resolve())

    except DatabaseError:  # Ловим наше кастомное исключение
        logger.exception("Ошибка БД при создании SourceDocument для %s", filepath)
        raise  # Пробрасываем дальше, т.к. это критическая ошибка для старта пайплайна
    except Exception as e:  # Ловим другие непредвиденные ошибки
        logger.exception("Неожиданная ошибка при инициализации обработки для %s", filepath)
        msg = f"Unexpected error during processing initialization for {filepath}"
        raise ProcessingError(msg) from e


async def update_pipeline_stage_best_effort(
    *,
    source_id: UUID,
    source_doc_repo: SourceDocumentRepository,
    stage: PipelineStage | str | None,
) -> None:
    """Обновляет ``pipeline_stage`` для UI; ошибки БД только логируются."""
    if isinstance(stage, PipelineStage):
        value: str | None = stage.value
    else:
        value = stage
    try:
        await source_doc_repo.update_pipeline_stage(
            source_id=source_id,
            pipeline_stage=value,
        )
    except Exception:  # noqa: BLE001 — best-effort для UI, не ломаем пайплайн
        logger.warning(
            "Не удалось обновить pipeline_stage для %s",
            source_id,
            exc_info=True,
        )


async def mark_as_processing(*, source_id: UUID, source_doc_repo: SourceDocumentRepository) -> None:
    """Обновляет статус документа на PROCESSING."""
    logger.info("Обновление статуса на 'PROCESSING' для SourceDocument ID: %s", source_id)
    try:
        updated_doc = await source_doc_repo.update_status(
            source_id=source_id,
            status=ProcessingStatus.PROCESSING.value,
        )
        _validate_updated_doc_for_status(updated_doc, source_id, "SourceDocument")
    except DatabaseError as e:
        logger.exception("Ошибка БД при обновлении статуса на PROCESSING для %s", source_id)
        msg = f"Failed to update status to PROCESSING for {source_id}"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        ) from e
    except Exception as e:
        logger.exception(
            "Неожиданная ошибка при обновлении статуса на PROCESSING для %s",
            source_id,
        )
        msg = f"Unexpected error updating status to PROCESSING for {source_id}"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        ) from e


async def mark_as_incomplete(*, source_id: UUID, source_doc_repo: SourceDocumentRepository) -> None:
    """Обновляет статус документа на INCOMPLETE (после initial, до завершения
    векторизации)."""
    logger.debug("Обновление статуса на 'INCOMPLETE' для SourceDocument ID: %s", source_id)
    try:
        updated_doc = await source_doc_repo.update_status(
            source_id=source_id,
            status=ProcessingStatus.INCOMPLETE.value,
        )
        if not updated_doc:
            logger.warning(
                "Не удалось обновить статус на INCOMPLETE для SourceDocument ID: %s",
                source_id,
            )
    except (DatabaseError, OSError, RuntimeError):
        logger.exception("Ошибка при обновлении статуса на INCOMPLETE для %s", source_id)


async def mark_as_completed(*, source_id: UUID, source_doc_repo: SourceDocumentRepository) -> None:
    """Обновляет статус документа на COMPLETED."""
    logger.info("Обновление статуса на 'COMPLETED' для SourceDocument ID: %s", source_id)
    try:
        updated_doc = await source_doc_repo.update_status(
            source_id=source_id,
            status=ProcessingStatus.COMPLETED.value,
        )
        _validate_updated_doc_for_status(updated_doc, source_id, "SourceDocument")
        await update_pipeline_stage_best_effort(
            source_id=source_id,
            source_doc_repo=source_doc_repo,
            stage=None,
        )
    except DatabaseError as e:
        logger.exception("Ошибка БД при обновлении статуса на COMPLETED для %s", source_id)
        # Можно обернуть в ProcessingError или просто залогировать,
        # т.к. основная работа сделана.
        # Пока пробрасываем, чтобы пайплайн видел ошибку.
        msg = f"Failed to update status to COMPLETED for {source_id}"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        ) from e
    except (OSError, RuntimeError, ValueError) as e:
        logger.exception("Неожиданная ошибка при обновлении статуса на COMPLETED для %s", source_id)
        msg = f"Unexpected error updating status to COMPLETED for {source_id}"
        raise ProcessingError(
            msg,
            source_id=str(source_id),
        ) from e


async def mark_as_completed_with_warnings(
    *,
    source_id: UUID,
    source_doc_repo: SourceDocumentRepository,
    warnings: list[str],
) -> None:
    """Обновляет статус документа на COMPLETED_WITH_WARNINGS и сохраняет список
    предупреждений."""
    warnings_text = "; ".join(warnings)
    truncated = warnings_text[:MAX_ERROR_MESSAGE_LENGTH]
    logger.warning(
        "Обновление статуса на 'COMPLETED_WITH_WARNINGS' для SourceDocument ID: %s. Предупреждения: %s",
        source_id,
        truncated[:200],
    )
    try:
        updated_doc = await source_doc_repo.update_status(
            source_id=source_id,
            status=ProcessingStatus.COMPLETED_WITH_WARNINGS.value,
            error_message=truncated,
        )
        if not updated_doc:
            logger.error(
                "Не удалось обновить статус на COMPLETED_WITH_WARNINGS для SourceDocument ID: %s.",
                source_id,
            )
        else:
            await update_pipeline_stage_best_effort(
                source_id=source_id,
                source_doc_repo=source_doc_repo,
                stage=None,
            )
    except DatabaseError:
        logger.exception(
            "Ошибка БД при обновлении статуса на COMPLETED_WITH_WARNINGS для %s",
            source_id,
        )
    except (OSError, RuntimeError, ValueError):
        logger.exception(
            "Неожиданная ошибка при обновлении статуса на COMPLETED_WITH_WARNINGS для %s",
            source_id,
        )


async def mark_as_failed(
    *,
    source_id: UUID,
    error_message: str,
    source_doc_repo: SourceDocumentRepository,
) -> None:
    """Обновляет статус документа на FAILED и записывает ошибку."""
    truncated = error_message[:MAX_ERROR_MESSAGE_LENGTH]
    logger.info(
        "Обновление статуса на 'FAILED' для SourceDocument ID: %s с ошибкой: %s...",
        source_id,
        truncated[:200],
    )
    try:
        updated_doc = await source_doc_repo.update_status(
            source_id=source_id,
            status=ProcessingStatus.FAILED.value,
            error_message=truncated,
        )
        if not updated_doc:
            # Еще более странная ситуация, если мы логируем ошибку для несуществующего ID.
            logger.error(
                "Не удалось обновить статус на FAILED для SourceDocument ID: %s. Документ не найден.",
                source_id,
            )
            # Не пробрасываем исключение, чтобы не маскировать исходную ошибку.
            # просто логгируем этот факт.
    except DatabaseError:
        # Если мы не можем даже записать ошибку в БД, это плохо, но основная ошибка важнее
        logger.exception(
            "КРИТИЧЕСКАЯ ОШИБКА: Не удалось записать статус FAILED в БД для %s "
            "после ошибки обработки",
            source_id,
        )
    except (OSError, RuntimeError, ValueError):
        logger.exception(
            "КРИТИЧЕСКАЯ ОШИБКА: Неожиданная ошибка при обновлении статуса на FAILED для %s",
            source_id,
        )
