# src/kirana/processing/parsers/base.py

from abc import ABC, abstractmethod

# Импортируем общие модели данных, которые будут использоваться парсерами
from kirana.processing.common.models import (
    ProcessedDocContext,
    StructuredUnitInternal,
)

# Импортируем общие исключения, которые могут возникать


class BaseParser(ABC):
    """Абстрактный базовый класс для парсеров документов.

    Каждый конкретный парсер должен реализовывать метод 'parse' и
    предоставлять информацию о поддерживаемых форматах.
    """

    @classmethod
    def get_supported_formats(cls) -> list[str]:
        """Возвращает список поддерживаемых форматов файлов (расширений в
        нижнем регистре).

        Этот метод должен быть переопределен в подклассах, если они не
        предоставляют атрибут класса 'SUPPORTED_FORMATS'.
        """
        msg = "Subclasses must implement get_supported_formats() or define SUPPORTED_FORMATS."
        raise NotImplementedError(msg)

    @abstractmethod
    async def parse(
        self,
        *,
        filepath: str,
        context: ProcessedDocContext,
    ) -> list[StructuredUnitInternal]:
        """Асинхронно парсит файл, извлекая текст и структуру.

        Args:
        -----
            filepath: Путь к файлу, который необходимо распарсить.
            context: Объект ProcessedDocContext с информацией о документе (source_id, язык и т.д.). Может быть модифицирован парсером.

        Returns:
        --------
            Список объектов StructuredUnitInternal (главы, секции и текст).

        Raises:
        -------
            ParsingError: В случае общей ошибки парсинга специфичной для формата.
            FileAccessError: Если файл не найден или недоступен для чтения.
            UnsupportedFormatError: Если парсер вызван для неподдерживаемого формата.
            ProcessingError: Другие неожиданные ошибки во время парсинга.
        """
        # Реализация в подклассах
