"""Векторизатор для Qwen3-Embedding через sentence-transformers.

Модели семейства ожидают `encode(..., prompt_name=\"query\")` для поисковых
строк и обычный `encode` для пассажей (чанков). См. карточку модели на HF.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from kirana.processing.exceptions import VectorizationError

from .base import BaseVectorizer, VectorizableItem

logger = logging.getLogger(__name__)

# Официальные id на Hugging Face (0.6B / 4B / 8B — одинаковый контракт encode).
_QWEN3_EMB_PREFIX = "Qwen/Qwen3-Embedding"


def qwen3_embedding_requires_cuda_only(model_name_or_path: str) -> bool:
    """4B/8B не грузим на CPU/MPS — только CUDA (VRAM и скорость)."""
    low = (model_name_or_path or "").lower().replace("\\", "/")
    return "qwen3-embedding-4b" in low or "qwen3-embedding-8b" in low


def is_qwen3_embedding_model(model_name_or_path: str) -> bool:
    """True, если строка модели относится к Qwen3-Embedding (ST API)."""
    name = (model_name_or_path or "").strip()
    if not name:
        return False
    if name.startswith(_QWEN3_EMB_PREFIX):
        return True
    # Локальный клон репозитория часто лежит в пути, содержащем маркер.
    return "Qwen3-Embedding" in name.replace("\\", "/")


def known_qwen3_embedding_vector_size(model_name_or_path: str) -> int | None:
    """Размерность вектора без загрузки весов (официальные HF id и типичные пути).

    Нужен CLI/скриптам, чтобы не держать на GPU полную модель до пайплайна:
    иначе при второй инициализации векторизатора в том же процессе легко получить OOM.
    Для нестандартных клонов вернёт None — тогда остаётся probe + освобождение VRAM.
    """
    raw = (model_name_or_path or "").strip()
    if not raw:
        return None
    low = raw.lower().replace("\\", "/")
    if low == "qwen/qwen3-embedding-0.6b" or "qwen3-embedding-0.6b" in low:
        return 1024
    if low == "qwen/qwen3-embedding-4b" or "qwen3-embedding-4b" in low:
        return 2560
    if low == "qwen/qwen3-embedding-8b" or "qwen3-embedding-8b" in low:
        return 4096
    return None


def _pick_device(explicit: str | None) -> str:
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_qwen3_device(model_name: str, explicit: str | None) -> str:
    """Для 4B/8B — только CUDA; для 0.6B и пр. — обычная эвристика."""
    if qwen3_embedding_requires_cuda_only(model_name):
        if not torch.cuda.is_available():
            msg = (
                "Модель Qwen3-Embedding-4B/8B рассчитана на CUDA; GPU не найден. "
                "Установите PyTorch с CUDA и драйвер, задайте EMBEDDING_DEVICE=cuda, "
                "либо смените EMBEDDING_MODEL (например Qwen/Qwen3-Embedding-0.6B "
                "или sentence-transformers/all-MiniLM-L6-v2)."
            )
            raise VectorizationError(msg)
        if explicit is not None:
            chosen = str(explicit).strip()
            if not chosen.lower().startswith("cuda"):
                msg = (
                    f"Модель {model_name} поддерживается только на CUDA; "
                    f"сейчас embedding_device={explicit!r}. Укажите cuda или смените модель."
                )
                raise VectorizationError(msg)
            return chosen
        return "cuda"
    return _pick_device(explicit)


def _default_cuda_torch_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class Qwen3SentenceTransformerVectorizer(BaseVectorizer):
    """Mean-пулинг и префиксы e5 здесь не используются — только SentenceTransformer."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        batch_size: int = 32,
        *,
        normalize_embeddings: bool = True,
        trust_remote_code: bool = True,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._model_name = (model_name_or_path or "").strip()
        if not self._model_name:
            msg = "Пустое имя модели для Qwen3SentenceTransformerVectorizer"
            raise VectorizationError(msg)
        self._batch_size = max(1, int(batch_size))
        self._normalize_embeddings = normalize_embeddings
        self._device = _resolve_qwen3_device(self._model_name, device)

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            msg = "Для Qwen3-Embedding установите пакет sentence-transformers (см. pyproject.toml)."
            raise VectorizationError(msg) from e

        logger.info(
            "Загрузка Qwen3-Embedding через SentenceTransformer: %s, device=%s",
            self._model_name,
            self._device,
        )
        st_kw: dict[str, Any] = {
            "device": self._device,
            "trust_remote_code": trust_remote_code,
        }
        mkw = dict(model_kwargs or {})
        if str(self._device).lower().startswith("cuda") and "dtype" not in mkw and "torch_dtype" not in mkw:
            mkw["dtype"] = _default_cuda_torch_dtype()
        if mkw:
            st_kw["model_kwargs"] = mkw

        try:
            self._model: Any = SentenceTransformer(self._model_name, **st_kw)
        except Exception as e:
            logger.exception("Не удалось загрузить SentenceTransformer(%s)", self._model_name)
            msg = (
                f"Не удалось загрузить модель эмбеддингов {self._model_name!r}: {e}. "
                "Проверьте сеть и кэш Hugging Face, токен HF_TOKEN при ограниченном доступе, "
                "версии transformers/sentence-transformers из pyproject.toml, достаточность VRAM."
            )
            raise VectorizationError(msg) from e

        dim_fn = getattr(self._model, "get_embedding_dimension", None)
        if callable(dim_fn):
            dim = int(dim_fn())
        else:
            dim = int(self._model.get_sentence_embedding_dimension())
        self._vector_dim = dim
        logger.info("Модель '%s' загружена, размерность вектора=%s", self._model_name, dim)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def vector_size(self) -> int:
        return self._vector_dim

    def _encode_texts(self, batch_texts: list[str], *, as_query: bool) -> list[list[float]]:
        encode_kw: dict[str, Any] = {
            "batch_size": len(batch_texts),
            "show_progress_bar": False,
            "normalize_embeddings": self._normalize_embeddings,
        }
        if as_query:
            encode_kw["prompt_name"] = "query"
        vectors = self._model.encode(batch_texts, **encode_kw)
        arr = np.asarray(vectors)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return [[float(x) for x in row.tolist()] for row in arr]

    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],
        text_type: str | None = None,
    ) -> dict[VectorizableItem, list[float]]:
        if not items_to_vectorize:
            return {}

        effective = (text_type or "passage").strip().lower()
        as_query = effective == "query"

        ids_or_indices = [item[0] for item in items_to_vectorize]
        texts = [item[1] for item in items_to_vectorize]

        all_embeddings: list[list[float]] = []

        try:
            for start in range(0, len(texts), self._batch_size):
                batch_texts = texts[start : start + self._batch_size]
                all_embeddings.extend(self._encode_texts(batch_texts, as_query=as_query))
        except Exception as e:
            logger.exception("Ошибка векторизации Qwen3-Embedding")
            msg = f"Ошибка при векторизации текстов: {self._model_name}"
            raise VectorizationError(msg) from e

        if len(ids_or_indices) != len(all_embeddings):
            msg = "Несоответствие числа векторов и входных элементов после encode."
            raise VectorizationError(msg)

        return {ids_or_indices[j]: all_embeddings[j] for j in range(len(ids_or_indices))}
