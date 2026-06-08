# src/kirana/api/exception_handlers.py

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from kirana.api.schemas import ErrorResponse
from kirana.processing.exceptions import ProcessingError


async def processing_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Обработчик ошибок обработки документов."""
    assert isinstance(exc, ProcessingError)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="ProcessingError",
            message=exc.message,
            details={"source_id": str(exc.source_id)} if exc.source_id else None,
        ).model_dump(),
    )


async def value_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Обработчик ошибок валидации."""
    assert isinstance(exc, ValueError)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(
            error="ValidationError",
            message=str(exc),
            details=None,
        ).model_dump(),
    )


def register_exception_handlers(app: object) -> None:
    """Регистрирует глобальные обработчики исключений на приложении FastAPI."""
    if not isinstance(app, FastAPI):
        return
    app.add_exception_handler(ProcessingError, processing_error_handler)
    app.add_exception_handler(ValueError, value_error_handler)
