# src/kirana/processing/vectorizers/embedding_model.py

import logging
import os
from typing import Any

import torch  # Для работы с тензорами и проверки GPU

# Используем наше исключение
# Убрал numpy импорт - будем работать с torch.Tensor напрямую, а потом .tolist()
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from kirana.processing.exceptions import (
    VectorizationError,
)

from .base import BaseVectorizer, VectorizableItem

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
logger = logging.getLogger(__name__)


def _validate_embedding_lengths(
    ids_or_indices: list[Any],
    all_embeddings_list: list[list[float]],
) -> None:
    """Проверяет совпадение количества векторов и исходных элементов; иначе
    выбрасывает VectorizationError."""
    if len(ids_or_indices) != len(all_embeddings_list):
        logger.error(
            "Критическая ошибка: количество полученных векторов (%s) "
            "не соответствует количеству исходных текстов (%s).",
            len(all_embeddings_list),
            len(ids_or_indices),
        )
        msg = "Несоответствие количества векторов и исходных текстов."
        raise VectorizationError(msg)


class EmbeddingModelVectorizer(BaseVectorizer):
    """Векторизатор, использующий модель эмбеддингов из Hugging Face
    Transformers."""

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,  # "cpu", "cuda", "mps", или None для автоопределения
        batch_size: int = 32,  # Размер батча для обработки моделью
        *,
        normalize_embeddings: bool = True,
        query_prefix: str = "query: ",  # Для e5 моделей
        passage_prefix: str = "passage: ",  # Для e5 моделей
    ):
        self._model_name = model_name_or_path
        self._batch_size = batch_size
        self._normalize_embeddings = normalize_embeddings
        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix  # Для чанков и юнитов используем "passage"

        if device:
            self._device = torch.device(device)
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif torch.backends.mps.is_available():  # Для Apple Silicon
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
        logger.info(
            "Используемое устройство для модели '%s': %s",
            self._model_name,
            self._device,
        )

        try:
            logger.info("Загрузка токенизатора: %s", self._model_name)
            logger.info("Это может занять некоторое время при первом запуске...")
            # Используем local_files_only=False для загрузки, но с таймаутом через переменные окружения
            # Можно установить HF_HUB_DISABLE_PROGRESS_BARS=1 для отключения прогресс-баров
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")  # Показываем прогресс

            self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
                self._model_name,
                local_files_only=False,  # Разрешаем загрузку из интернета
            )
            logger.info("Токенизатор загружен. Загрузка модели: %s", self._model_name)
            logger.info("Модель может быть большой, загрузка может занять время...")
            self.model: PreTrainedModel = AutoModel.from_pretrained(
                self._model_name,
                local_files_only=False,
            ).to(self._device)
            self.model.eval()  # Переводим модель в режим оценки
            logger.info(
                "Модель '%s' успешно загружена на %s.",
                self._model_name,
                self._device,
            )
        except Exception as e:
            logger.exception(
                "Ошибка при загрузке модели/токенизатора '%s'",
                self._model_name,
            )
            msg = f"Не удалось загрузить модель или токенизатор: {self._model_name}"
            raise VectorizationError(msg) from e

        # Получаем размерность вектора из конфигурации модели
        self._vector_dim = self.model.config.hidden_size

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def vector_size(self) -> int:
        return int(self._vector_dim)

    def _mean_pooling(self, model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
        """Выполняет mean pooling над выходами токенов для получения эмбеддинга
        предложения/текста."""
        # model_output[0] содержит эмбеддинги для каждого токена
        token_embeddings = model_output[0]
        # Расширяем attention_mask для умножения (B, S) -> (B, S, H)
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        # Суммируем эмбеддинги только для реальных токенов (умножаем на маску)
        # и делим на количество реальных токенов (сумма маски по оси токенов)
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(
            input_mask_expanded.sum(1),
            min=1e-9,
        )  # min=1e-9 для избежания деления на 0
        return sum_embeddings / sum_mask

    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],
        text_type: str | None = None,  # "passage" или "query"; None трактуем как "passage"
    ) -> dict[VectorizableItem, list[float]]:
        """Преобразует список элементов (ID/индекс + текст) в словарь векторов.

        Ключи словаря - это ID/индексы из входного списка.
        """
        if not items_to_vectorize:
            return {}

        effective_text_type = text_type or "passage"

        logger.info(
            "Начало векторизации %s элементов с помощью '%s' (тип: %s)...",
            len(items_to_vectorize),
            self.model_name,
            effective_text_type,
        )

        # Разделяем ID/индексы и тексты, сохраняя порядок
        ids_or_indices = [item[0] for item in items_to_vectorize]
        texts_for_model = [item[1] for item in items_to_vectorize]

        all_embeddings_list: list[list[float]] = []
        prefix = self._passage_prefix if effective_text_type == "passage" else self._query_prefix
        processed_texts = [prefix + text if prefix else text for text in texts_for_model]

        try:
            with torch.no_grad():
                for i in range(0, len(processed_texts), self._batch_size):
                    batch_texts = processed_texts[i : i + self._batch_size]
                    logger.debug(
                        "Обработка батча %s/%s, размер: %s",
                        i // self._batch_size + 1,
                        (len(processed_texts) - 1) // self._batch_size + 1,
                        len(batch_texts),
                    )

                    encoded_input = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                        max_length=self.tokenizer.model_max_length,
                    ).to(self._device)

                    model_output = self.model(**encoded_input)
                    sentence_embeddings = self._mean_pooling(
                        model_output,
                        encoded_input["attention_mask"],
                    )

                    if self._normalize_embeddings:
                        sentence_embeddings = torch.nn.functional.normalize(
                            sentence_embeddings,
                            p=2,
                            dim=1,
                        )

                    all_embeddings_list.extend(sentence_embeddings.cpu().tolist())

            _validate_embedding_lengths(ids_or_indices, all_embeddings_list)

            result_dict: dict[VectorizableItem, list[float]] = {
                ids_or_indices[j]: all_embeddings_list[j] for j in range(len(ids_or_indices))
            }
            logger.info("Векторизация %s элементов завершена.", len(items_to_vectorize))
        except Exception as e:
            logger.exception(
                "Ошибка во время процесса векторизации с моделью '%s'",
                self.model_name,
            )
            msg = f"Ошибка при векторизации текстов: {self.model_name}"
            raise VectorizationError(msg) from e
        return result_dict
