# src/kirana/database/exceptions.py


class DatabaseError(Exception):
    """Базовое исключение для ошибок, связанных с базой данных в Kirana."""

    def __init__(
        self,
        message: str = "Database operation failed",
        *,
        original_exception: Exception | None = None,
    ):
        """Инициализирует DatabaseError.

        Args:
        -----
            message: Сообщение об ошибке.
            original_exception: Исходное исключение (например, SQLAlchemyError), если есть.
        """
        self.original_exception = original_exception
        full_message = message
        if original_exception:
            full_message += f". Original exception: {original_exception}"
        super().__init__(full_message)


class DuplicateError(DatabaseError):
    """Исключение, вызываемое при нарушении ограничений уникальности (дубликат
    записи)."""

    def __init__(
        self,
        message: str = "Duplicate record violation",
        *,
        original_exception: Exception | None = None,
    ):
        super().__init__(message=message, original_exception=original_exception)


class NotFoundError(DatabaseError):
    """Исключение, вызываемое, когда запрашиваемая запись не найдена в БД."""

    def __init__(
        self,
        entity_name: str = "Record",
        entity_id: str | int | None = None,
        *,
        original_exception: Exception | None = None,
    ):
        message = f"{entity_name} not found"
        if entity_id:
            message += f" with ID {entity_id}"
        super().__init__(message=message, original_exception=original_exception)


class ConstraintViolationError(DatabaseError):
    """Исключение, вызываемое при нарушении других ограничений (CHECK, FOREIGN
    KEY и т.д.)."""

    def __init__(
        self,
        message: str = "Database constraint violation",
        *,
        original_exception: Exception | None = None,
    ):
        super().__init__(message=message, original_exception=original_exception)


class RepositoryError(DatabaseError):
    """Исключение для общих ошибок на уровне логики репозитория (если
    требуется)."""

    def __init__(
        self,
        message: str = "Repository logic error",
        *,
        original_exception: Exception | None = None,
    ):
        super().__init__(message=message, original_exception=original_exception)
