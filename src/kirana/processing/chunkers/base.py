# src/kirana/processing/chunkers/base.py
# (Оставляем как есть, если сигнатура chunk(unit: StructuredUnitInternal) подходит)

from abc import ABC, abstractmethod

from kirana.processing.common.models import StructuredUnitInternal

# Импортируем общие исключения


class BaseChunker(ABC):
    """Абстрактный базовый класс для стратегий чанкинга."""

    @abstractmethod
    def chunk(
        self,
        *,
        unit: StructuredUnitInternal,
        language: str | None = None,
    ) -> list[str]:
        """Разбивает текст структурной единицы на чанки.

        Args:
        -----
            unit: Структурная единица, содержащая текст. Передаются только "листовые" юниты.
            language: Язык текста (для токенизаторов).

        Returns:
        --------
            Список текстовых фрагментов (строк).

        Raises:
        -------
            ChunkingError: При ошибке разбиения.
        """
