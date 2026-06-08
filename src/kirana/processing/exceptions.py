# src/kirana/processing/exceptions.py


class ProcessingError(Exception):
    """Базовое исключение для ошибок модуля processing."""

    def __init__(
        self,
        message: str = "An error occurred during document processing.",
        source_id: str | None = None,
    ) -> None:
        self.source_id = source_id
        self.message = message
        super().__init__(f"ProcessingError (Source ID: {source_id}): {message}")


class FileAccessError(ProcessingError):
    """Ошибка доступа к файлу (не найден, нет прав)."""


class UnsupportedFormatError(ProcessingError):
    """Формат файла не поддерживается для обработки."""

    def __init__(self, file_format: str | None, source_id: str | None = None):
        message = f"Unsupported file format: {file_format or 'unknown'}."
        super().__init__(message, source_id)


class ParsingError(ProcessingError):
    """Ошибка во время парсинга файла."""


class MetadataExtractionError(ProcessingError):
    """Ошибка при извлечении метаданных."""


class StructuringError(ProcessingError):
    """Ошибка при выделении структуры документа."""


class ChunkingError(ProcessingError):
    """Ошибка во время разбиения на чанки."""


class VectorizationError(ProcessingError):
    """Ошибка во время векторизации."""


class EnrichmentError(ProcessingError):
    """Ошибка на этапе обогащения данных (NER, summary...)."""


class StorageError(ProcessingError):
    """Ошибка при сохранении результатов в базу данных."""
