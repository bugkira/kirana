# src/kirana/processing/steps/db_logging_step.py

import logging
from uuid import UUID

from kirana.database import schemas as db_schemas
from kirana.database.postgres.repositories import (
    ProcessedDocumentRepository,
    StructuralUnitRepository,
)
from kirana.processing.common.models import (
    ExtractedMetadata,
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import ProcessingError, StorageError

logger = logging.getLogger(__name__)


def _build_structural_unit_create_dtos(
    units: list[StructuredUnitInternal],
    units_by_internal_id: dict[str, StructuredUnitInternal],
    context: ProcessedDocContext,
) -> list[db_schemas.StructuralUnitCreate]:
    """Собирает DTO для создания структурных единиц с учётом
    parent_unit_db_id."""
    if context.processed_doc_id is None:
        msg = "processed_doc_id is required to build structural units"
        raise ProcessingError(
            msg,
            source_id=str(context.source_id) if context.source_id else None,
        )
    doc_id = context.processed_doc_id
    result: list[db_schemas.StructuralUnitCreate] = []
    for unit in units:
        parent_unit_db_id: UUID | None = None
        if unit.parent_internal_id:
            parent_unit = units_by_internal_id.get(unit.parent_internal_id)
            if parent_unit and parent_unit.db_id:
                parent_unit_db_id = parent_unit.db_id
            else:
                logger.warning(
                    "Родительская единица %s не найдена или не сохранена для единицы %s",
                    unit.parent_internal_id,
                    unit.internal_id,
                )
        result.append(
            db_schemas.StructuralUnitCreate(
                processed_doc_id=doc_id,
                parent_unit_id=parent_unit_db_id,
                unit_type=unit.unit_type,
                sequence_order=unit.sequence_order,
                title=unit.title,
                parsing_method=unit.parsing_method,
            ),
        )
    return result


def _assign_saved_unit_ids_to_units(
    units: list[StructuredUnitInternal],
    saved_units: list[db_schemas.StructuralUnitRead],
) -> None:
    """Обновляет db_id в объектах units по сохранённым записям (по индексу или
    по ключу)."""
    saved_by_key: dict[tuple[int, str, str | None], db_schemas.StructuralUnitRead] = {}
    for su in saved_units:
        saved_by_key[(su.sequence_order, su.unit_type, su.title)] = su
    for i, unit in enumerate(units):
        if i < len(saved_units):
            unit.db_id = saved_units[i].unit_id
        else:
            key = (unit.sequence_order, unit.unit_type, unit.title)
            if key in saved_by_key:
                unit.db_id = saved_by_key[key].unit_id
            else:
                logger.warning(
                    "Не удалось сопоставить сохраненную единицу для %s",
                    unit.internal_id,
                )


async def save_processed_document(
    *,
    context: ProcessedDocContext,
    processed_doc_repo: ProcessedDocumentRepository,
) -> UUID:
    """Сохраняет ProcessedDocument в PostgreSQL и обновляет
    context.processed_doc_id.

    Args:
        context: Контекст обработки (должен содержать source_id и extracted_metadata)
        processed_doc_repo: Репозиторий для ProcessedDocument

    Returns:
        UUID обработанного документа (processed_doc_id)

    Raises:
        ProcessingError: Если метаданные отсутствуют
        StorageError: При ошибках сохранения в БД
    """
    if not context.extracted_metadata:
        msg = "Extracted metadata is required to save ProcessedDocument"
        raise ProcessingError(
            msg,
            source_id=str(context.source_id),
        )

    metadata: ExtractedMetadata = context.extracted_metadata

    # Создаем DTO для ProcessedDocument
    processed_doc_create = db_schemas.ProcessedDocumentCreate(
        source_id=context.source_id,
        processed_filepath=context.filepath,
        processed_format=context.detected_format,
        detected_language=metadata.language or context.language,
        title=metadata.title if metadata.title is not None else "",
        authors=metadata.authors,
        series_title=metadata.series_title,
        series_number=metadata.series_number,
        raw_metadata=metadata.raw,
    )

    try:
        processed_doc = await processed_doc_repo.create(doc_in=processed_doc_create)
        context.processed_doc_id = processed_doc.processed_doc_id
        logger.info(
            "ProcessedDocument сохранен: processed_doc_id=%s, source_id=%s",
            processed_doc.processed_doc_id,
            context.source_id,
        )
    except Exception as e:
        logger.exception("Ошибка сохранения ProcessedDocument для source_id=%s", context.source_id)
        msg = f"Failed to save ProcessedDocument: {e!s}"
        raise StorageError(
            msg,
            source_id=str(context.source_id),
        ) from e
    return processed_doc.processed_doc_id


async def save_structural_units(
    *,
    context: ProcessedDocContext,
    units: list[StructuredUnitInternal],
    structural_unit_repo: StructuralUnitRepository,
) -> None:
    """Сохраняет StructuralUnits в PostgreSQL и обновляет db_id в объектах
    units.

    Args:
        context: Контекст обработки (должен содержать processed_doc_id)
        units: Список структурных единиц для сохранения
        structural_unit_repo: Репозиторий для StructuralUnit

    Raises:
        ProcessingError: Если processed_doc_id отсутствует
        StorageError: При ошибках сохранения в БД
    """
    if not context.processed_doc_id:
        msg = "processed_doc_id is required to save StructuralUnits"
        raise ProcessingError(
            msg,
            source_id=str(context.source_id),
        )

    if not units:
        logger.info("Нет структурных единиц для сохранения.")
        return

    units_by_internal_id = {u.internal_id: u for u in units}
    units_to_create = _build_structural_unit_create_dtos(units, units_by_internal_id, context)

    try:
        saved_units = await structural_unit_repo.bulk_create(units_in=units_to_create)
        if len(saved_units) != len(units):
            logger.warning(
                "Количество сохраненных единиц (%s) не совпадает с количеством созданных (%s)",
                len(saved_units),
                len(units),
            )
        _assign_saved_unit_ids_to_units(units, saved_units)
        logger.info(
            "Сохранено %s структурных единиц для processed_doc_id=%s",
            len(saved_units),
            context.processed_doc_id,
        )
    except Exception as e:
        logger.exception(
            "Ошибка сохранения StructuralUnits для processed_doc_id=%s",
            context.processed_doc_id,
        )
        msg = f"Failed to save StructuralUnits: {e!s}"
        raise StorageError(
            msg,
            source_id=str(context.source_id),
        ) from e
