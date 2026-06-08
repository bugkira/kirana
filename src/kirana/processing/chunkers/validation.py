# src/kirana/processing/chunkers/validation.py
"""Pydantic модели для валидации параметров chunkers."""

from pydantic import BaseModel, Field, field_validator
from pydantic_core.core_schema import ValidationInfo


class ChunkerParams(BaseModel):
    """Базовая модель для валидации параметров chunkers."""

    chunk_size: int = Field(gt=0, description="Размер чанка должен быть положительным")
    chunk_overlap: int = Field(ge=0, description="Перекрытие чанков не может быть отрицательным")

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, v: int, info: ValidationInfo) -> int:
        """Проверяет, что overlap < chunk_size."""
        chunk_size = info.data.get("chunk_size", 0)
        if 0 < chunk_size <= v:
            msg = f"Перекрытие чанков ({v}) не может быть больше или равно размеру чанка ({chunk_size})"
            raise ValueError(msg)
        return v
