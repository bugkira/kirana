# src/kirana/processing/steps/parsing_step.py

import logging

from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
)
from kirana.processing.exceptions import (  # Добавил ProcessingError
    FileAccessError,
    ParsingError,
    ProcessingError,
    UnsupportedFormatError,
)
from kirana.processing.parsers.base import BaseParser
from kirana.processing.parsers.fb2_parser import Fb2Parser
from kirana.processing.parsers.txt_plain import TxtPlainParser

logger = logging.getLogger(__name__)


# --- Заглушки парсеров для тестов (пока нет реальных) ---
class DummyPdfParser(BaseParser):
    @classmethod
    def get_supported_formats(cls) -> list[str]:
        return ["pdf"]

    async def parse(
        self,
        *,
        filepath: str,
        context: ProcessedDocContext,  # noqa: ARG002 (BaseParser signature)
    ) -> list[StructuredUnitInternal]:
        logger.info("DummyPdfParser вызван для %s", filepath)
        return [
            StructuredUnitInternal(
                unit_type="dummy_pdf_section",
                sequence_order=0,
                title="Dummy PDF Content",
                text_content="Dummy PDF text",
                level=0,
                parsing_method="dummy_pdf",
            ),
        ]


# --- Реестр Парсеров ---
# Ключ - это значение context.detected_format (расширение в нижнем регистре)
PARSER_REGISTRY: dict[str, type[BaseParser]] = {
    "fb2": Fb2Parser,
    "pdf": DummyPdfParser,  # Используем заглушку
    "txt": TxtPlainParser,
}


async def parse_document_structure(*, context: ProcessedDocContext) -> list[StructuredUnitInternal]:
    """Выбирает и запускает подходящий парсер для файла из контекста.

    Args:
    -----
        context: Контекст обработки. Должен содержать
                 context.filepath и context.detected_format.

    Returns:
    --------
        Список извлеченных структурированных юнитов.

    Raises:
    -------
        UnsupportedFormatError: Если нет парсера для формата файла.
        ParsingError: При ошибке внутри выбранного парсера.
        ProcessingError: Другие непредвиденные ошибки.
    """
    if not context.filepath:  # Проверка наличия filepath
        msg = "В контексте отсутствует путь к файлу (context.filepath)."
        logger.error(msg)
        # Используем ProcessingError, так как это ошибка данных/контекста
        raise ProcessingError(msg, source_id=str(context.source_id) if context.source_id else None)

    if not context.detected_format:
        msg = f"Формат файла не определен для {context.filepath}. Невозможно выбрать парсер."
        logger.error(msg)
        msg = "unknown_format_not_detected"
        raise UnsupportedFormatError(
            msg,
            source_id=str(context.source_id) if context.source_id else None,
        )

    parser_class = PARSER_REGISTRY.get(context.detected_format.lower())

    if parser_class is None:
        msg = f"Нет поддерживаемого парсера для формата '{context.detected_format}' файла {context.filepath}."
        logger.error(msg)
        raise UnsupportedFormatError(
            context.detected_format,
            source_id=str(context.source_id) if context.source_id else None,
        )

    logger.info(
        "Используется парсер '%s' для файла %s (формат: %s)",
        parser_class.__name__,
        context.filepath,
        context.detected_format,
    )

    parser_instance: BaseParser = parser_class()  # Создаем экземпляр парсера

    try:
        structured_units = await parser_instance.parse(filepath=context.filepath, context=context)
        logger.info(
            "Парсинг завершен, получено %s структурных единиц.",
            len(structured_units),
        )
    except ParsingError:  # Перехватываем и пробрасываем ParsingError от парсера
        # Логгирование ошибки уже должно быть внутри конкретного парсера
        raise
    except FileAccessError:  # Файл мог стать недоступен между шагами
        logger.exception("Ошибка доступа к файлу %s на этапе парсинга.", context.filepath)
        raise
    except Exception as e:  # Ловим другие непредвиденные ошибки от парсера
        logger.exception(
            "Неожиданная ошибка при работе парсера %s для %s",
            parser_class.__name__,
            context.filepath,
        )
        # Оборачиваем в ParsingError для консистентности
        msg = f"Unexpected error during parsing with {parser_class.__name__} for {context.filepath}: {e!s}"
        raise ParsingError(
            msg,
            source_id=str(context.source_id) if context.source_id else None,
        ) from e
    return structured_units
