# src/kirana/processing/vectorizers/base.py

from abc import ABC, abstractmethod
from uuid import UUID  # Для идентификаторов

# Вводим тип для входных данных
VectorizableItem = UUID | int | str  # ID или индекс для сопоставления


class BaseVectorizer(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @property
    @abstractmethod
    def vector_size(self) -> int:
        pass

    @abstractmethod
    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],  # Кортеж (id_or_index, text)
        text_type: str | None = None,  # "query" | "passage" для моделей с разными эмбеддингами
    ) -> dict[VectorizableItem, list[float]]:  # Словарь {id_or_index: vector}
        """Преобразует список элементов (ID/индекс + текст) в словарь векторов.

        Args:
            items_to_vectorize: Список кортежей, где каждый кортеж содержит
                                уникальный идентификатор (UUID, int, str) или
                                индекс исходного элемента и текст для векторизации.

        Returns:
            Словарь, где ключ - это идентификатор/индекс из входного списка,
            а значение - соответствующий вектор (список float).
            Если для какого-то текста не удалось получить вектор, он может отсутствовать
            в словаре или иметь значение None (зависит от реализации).
        """
