"""OpenAI-compatible embeddings vectorizer (remote /embeddings endpoint)."""

from __future__ import annotations

import asyncio
import logging
import math

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI

from kirana.processing.exceptions import VectorizationError

from .base import BaseVectorizer, VectorizableItem

logger = logging.getLogger(__name__)

_BATCH_MAX_RETRIES = 8
_BATCH_RETRY_BASE_DELAY = 5.0
_BATCH_RETRY_MAX_DELAY = 120.0


def known_openai_embedding_vector_size(model_name_or_path: str) -> int | None:
    """Known vector dimensions for common remote embedding models."""
    raw = (model_name_or_path or "").strip()
    if not raw:
        return None
    low = raw.lower().replace("\\", "/")
    dim_by_marker = (
        ("user-bge-m3", 1024),
        ("qwen3-embedding-0.6b", 1024),
        ("qwen3-embedding-4b", 2560),
        ("qwen3-embedding-8b", 4096),
    )
    for marker, dim in dim_by_marker:
        if marker in low:
            return dim
    return None


class OpenAIEmbeddingVectorizer(BaseVectorizer):
    """Embeddings via OpenAI-compatible HTTP API (/embeddings)."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        base_url: str,
        api_key: str | None,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        vector_size_hint: int | None = None,
    ) -> None:
        self._model_name = (model_name_or_path or "").strip()
        if not self._model_name:
            msg = "Пустое имя модели для OpenAIEmbeddingVectorizer"
            raise VectorizationError(msg)
        self._base_url = (base_url or "").strip().rstrip("/")
        if not self._base_url:
            msg = "Не задан openai_base_url для remote embeddings"
            raise VectorizationError(msg)
        self._batch_size = max(1, int(batch_size))
        self._normalize_embeddings = normalize_embeddings
        self._vector_dim = vector_size_hint or known_openai_embedding_vector_size(self._model_name)
        self._client = AsyncOpenAI(
            base_url=self._base_url,
            api_key=api_key or "not-needed",
            timeout=120.0,
            max_retries=2,
        )
        logger.info(
            "Инициализирован OpenAI embeddings vectorizer: model=%s base_url=%s",
            self._model_name,
            self._base_url,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def vector_size(self) -> int:
        if self._vector_dim is None:
            msg = (
                f"Неизвестна размерность эмбеддингов для модели '{self._model_name}'. "
                "Укажите EMBEDDING_VECTOR_SIZE_HINT."
            )
            raise VectorizationError(msg)
        return int(self._vector_dim)

    @staticmethod
    def _normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vec))
        if norm <= 0:
            return vec
        return [x / norm for x in vec]

    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],
        text_type: str | None = None,  # noqa: ARG002
    ) -> dict[VectorizableItem, list[float]]:
        if not items_to_vectorize:
            return {}

        ids = [item_id for item_id, _ in items_to_vectorize]
        texts = [text for _, text in items_to_vectorize]
        vectors_by_id: dict[VectorizableItem, list[float]] = {}

        total_batches = (len(texts) + self._batch_size - 1) // self._batch_size
        for batch_idx, offset in enumerate(range(0, len(texts), self._batch_size)):
            batch_ids = ids[offset : offset + self._batch_size]
            batch_texts = texts[offset : offset + self._batch_size]

            last_exc: Exception | None = None
            for attempt in range(_BATCH_MAX_RETRIES):
                try:
                    response = await self._client.embeddings.create(
                        model=self._model_name,
                        input=batch_texts,
                    )
                    last_exc = None
                    break
                except (APITimeoutError, APIConnectionError, APIError, OSError) as e:
                    last_exc = e
                    delay = min(_BATCH_RETRY_BASE_DELAY * (2 ** attempt), _BATCH_RETRY_MAX_DELAY)
                    logger.warning(
                        "Embeddings batch %d/%d attempt %d/%d failed (%s), retry in %.0fs",
                        batch_idx + 1, total_batches, attempt + 1,
                        _BATCH_MAX_RETRIES, type(e).__name__, delay,
                    )
                    await asyncio.sleep(delay)

            if last_exc is not None:
                logger.exception("Ошибка remote embeddings запроса (все попытки)")
                msg = f"Не удалось получить эмбеддинги через OpenAI-compatible API: {last_exc}"
                raise VectorizationError(msg) from last_exc

            if len(response.data) != len(batch_ids):
                msg = "Несоответствие количества векторов и исходных текстов."
                raise VectorizationError(msg)
            for item_id, emb in zip(batch_ids, response.data, strict=True):
                vector = list(emb.embedding)
                if self._normalize_embeddings:
                    vector = self._normalize(vector)
                if self._vector_dim is None:
                    self._vector_dim = len(vector)
                vectors_by_id[item_id] = vector

        return vectors_by_id
