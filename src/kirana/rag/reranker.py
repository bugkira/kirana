# src/kirana/rag/reranker.py

import asyncio
import logging
import operator
import time
from typing import ClassVar, Protocol

import torch
from FlagEmbedding import FlagReranker

logger = logging.getLogger(__name__)


class AsyncReranker(Protocol):
    """Общий контракт для локального QwenReranker и HTTP reranker."""

    @property
    def model_name(self) -> str:
        ...

    async def rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        ...


def _resolve_device(device: str | None) -> str:
    """Определяет устройство для модели: переданное или cuda/mps/cpu по
    доступности."""
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenReranker:
    """Reranker на основе Qwen3-Reranker моделей для улучшения качества
    ранжирования поисковых результатов.

    Использует cross-encoder подход: модель видит запрос и документ
    вместе, что обеспечивает лучшее понимание контекста и релевантности.
    """

    # Поддерживаемые модели Qwen3-Reranker
    SUPPORTED_MODELS: ClassVar[list[str]] = [
        "Qwen/Qwen3-Reranker-0.6B",
        "Qwen/Qwen3-Reranker-4B",
        "Qwen/Qwen3-Reranker-8B",
    ]

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str | None = None,
        batch_size: int = 8,
    ):
        """Инициализация QwenReranker.

        Args:
            model_name: Имя модели из HuggingFace (Qwen3-Reranker серия)
            device: Устройство для выполнения (cpu/cuda/mps, None = автоопределение)
            batch_size: Размер батча для batch processing

        Raises:
            ImportError: Если FlagEmbedding не установлен
            ValueError: Если модель не поддерживается
        """
        if model_name not in self.SUPPORTED_MODELS:
            logger.warning(
                "Модель %s не в списке поддерживаемых, но попытка загрузки будет произведена",
                model_name,
            )

        self._model_name = model_name
        self._batch_size = batch_size
        self._device = _resolve_device(device)

        logger.info(
            "Инициализация QwenReranker: модель=%s, device=%s, batch_size=%d",
            self._model_name,
            self._device,
            self._batch_size,
        )

        # Загрузка модели
        try:
            logger.info("Загрузка reranker модели: %s", self._model_name)
            logger.info("Это может занять некоторое время при первом запуске...")

            self._reranker = FlagReranker(
                model_name_or_path=self._model_name,
                use_fp16=self._device != "cpu",  # FP16 для GPU, FP32 для CPU
                # FlagEmbedding сам выбирает девайс, если devices=None.
                # В нашем стенде это может привести к попытке уехать на CUDA и OOM.
                devices=self._device,
                batch_size=max(1, self._batch_size),
            )

            logger.info(
                "Модель reranker '%s' успешно загружена на %s",
                self._model_name,
                self._device,
            )

        except Exception as e:
            logger.exception("Ошибка при загрузке reranker модели")
            msg = f"Не удалось загрузить reranker модель '{self._model_name}': {e}"
            raise RuntimeError(msg) from e

        # HuggingFace fast tokenizers внутри FlagEmbedding/transformers не потокобезопасны:
        # параллельные вызовы могут падать с RuntimeError: "Already borrowed".
        # Ранжирование для одного процесса сериализуем.
        self._rank_lock = asyncio.Lock()

    async def rank(
        self,
        query: str,
        documents: list[str],
    ) -> list[tuple[int, float]]:
        """Ранжирует документы по релевантности к запросу.

        Args:
            query: Текст запроса
            documents: Список текстов документов для ранжирования

        Returns:
            Список кортежей (индекс, score) отсортированный по убыванию score
            (первый элемент - наиболее релевантный документ)

        Raises:
            RuntimeError: Если модель не загружена или произошла ошибка при ранжировании
        """
        if not documents:
            return []

        start_time = time.time()

        try:
            # Формируем пары (query, document) для cross-encoder
            pairs: list[list[str]] = [[query, doc] for doc in documents]

            # По одной паре за раз: у части моделей (в т.ч. Qwen3-Reranker) нет pad_token,
            # батч >1 без паддинга даёт "Cannot handle batch sizes > 1...".
            def _compute_scores() -> list[float]:
                scores_list: list[float] = []
                step = max(1, self._batch_size)
                for i in range(0, len(pairs), step):
                    batch = pairs[i : i + step]
                    if len(batch) > 1:
                        for pair in batch:
                            one = self._reranker.compute_score([pair])
                            scores_list.append(one if isinstance(one, float) else float(one[0]))
                    else:
                        batch_scores = self._reranker.compute_score(batch)
                        if isinstance(batch_scores, float):
                            scores_list.append(batch_scores)
                        else:
                            scores_list.extend(batch_scores)
                return scores_list

            # Выполняем синхронную операцию в executor.
            # Важно: защищаемся lock'ом от конкурентного доступа к fast tokenizer.
            async with self._rank_lock:
                scores_list = await asyncio.to_thread(_compute_scores)

            # Формируем список (индекс, score) и сортируем по убыванию score
            indexed_scores = list(enumerate(scores_list))
            ranked_results = sorted(indexed_scores, key=operator.itemgetter(1), reverse=True)

            elapsed_time = time.time() - start_time
            logger.info(
                "Ранжирование выполнено: запрос='%s', документов=%d, время=%.2fs",
                query[:50],
                len(documents),
                elapsed_time,
            )
        except Exception as e:
            logger.exception("Ошибка при ранжировании документов")
            msg = f"Ошибка при ранжировании: {e}"
            raise RuntimeError(msg) from e
        return ranked_results

    @property
    def model_name(self) -> str:
        """Возвращает имя модели."""
        return self._model_name

    @property
    def device(self) -> str:
        """Возвращает устройство, на котором выполняется модель."""
        return self._device
