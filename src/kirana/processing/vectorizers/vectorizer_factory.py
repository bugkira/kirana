"""Выбор реализации эмбеддингов по имени модели (HF id или путь)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kirana.processing.vectorizers.base import BaseVectorizer
from kirana.processing.vectorizers.embedding_model import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingModelVectorizer,
)
from kirana.processing.vectorizers.openai_embedding_vectorizer import OpenAIEmbeddingVectorizer
from kirana.processing.vectorizers.qwen3_embedding_vectorizer import (
    Qwen3SentenceTransformerVectorizer,
    is_qwen3_embedding_model,
)


def build_embedding_vectorizer(
    *,
    model_name_or_path: str | None,
    device: str | None,
    provider: str = "local",
    batch_size: int = 32,
    normalize_embeddings: bool = True,
    trust_remote_code: bool = True,
    qwen_st_model_kwargs: dict[str, Any] | None = None,
    openai_base_url: str | None = None,
    openai_api_key: str | None = None,
    vector_size_hint: int | None = None,
) -> BaseVectorizer:
    """MiniLM/e5 и др. — mean pooling через Transformers; Qwen3-Embedding — SentenceTransformer."""
    name = (model_name_or_path or DEFAULT_EMBEDDING_MODEL).strip()
    if provider == "openai":
        return OpenAIEmbeddingVectorizer(
            model_name_or_path=name,
            base_url=openai_base_url or "",
            api_key=openai_api_key,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            vector_size_hint=vector_size_hint,
        )
    if is_qwen3_embedding_model(name):
        return Qwen3SentenceTransformerVectorizer(
            model_name_or_path=name,
            device=device,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            trust_remote_code=trust_remote_code,
            model_kwargs=qwen_st_model_kwargs,
        )
    return EmbeddingModelVectorizer(
        model_name_or_path=name,
        device=device,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )
