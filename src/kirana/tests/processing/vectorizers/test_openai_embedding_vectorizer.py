from __future__ import annotations

import pytest

from kirana.processing.vectorizers.openai_embedding_vectorizer import (
    OpenAIEmbeddingVectorizer,
    known_openai_embedding_vector_size,
)
from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer


class _FakeEmbData:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding


class _FakeEmbResp:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.data = [_FakeEmbData(v) for v in vectors]


class _FakeEmbeddingsAPI:
    async def create(self, **kwargs: object) -> _FakeEmbResp:
        model = str(kwargs["model"])
        input_data = list(kwargs["input"])  # type: ignore[arg-type]
        _ = model
        vectors = [[float(i + 1), 0.0] for i, _txt in enumerate(input_data)]
        return _FakeEmbResp(vectors)


class _FakeAsyncOpenAI:
    def __init__(self, *, base_url: str, api_key: str) -> None:
        _ = (base_url, api_key)
        self.embeddings = _FakeEmbeddingsAPI()


def test_known_openai_embedding_vector_size() -> None:
    assert known_openai_embedding_vector_size("deepvk/USER-bge-m3") == 1024
    assert known_openai_embedding_vector_size("Qwen/Qwen3-Embedding-4B") == 2560
    assert known_openai_embedding_vector_size("unknown/model") is None


@pytest.mark.asyncio()
async def test_openai_embedding_vectorizer_vectorize(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "kirana.processing.vectorizers.openai_embedding_vectorizer.AsyncOpenAI",
        _FakeAsyncOpenAI,
    )
    v = OpenAIEmbeddingVectorizer(
        model_name_or_path="deepvk/USER-bge-m3",
        base_url="https://example.local/v1",
        api_key="token",
        batch_size=2,
        normalize_embeddings=False,
    )
    out = await v.vectorize(items_to_vectorize=[(1, "a"), (2, "b"), (3, "c")], text_type="query")
    assert set(out.keys()) == {1, 2, 3}
    assert out[1] == [1.0, 0.0]
    assert v.vector_size == 1024


def test_factory_builds_openai_vectorizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "kirana.processing.vectorizers.openai_embedding_vectorizer.AsyncOpenAI",
        _FakeAsyncOpenAI,
    )
    v = build_embedding_vectorizer(
        model_name_or_path="Qwen/Qwen3-Embedding-4B",
        device=None,
        provider="openai",
        openai_base_url="https://example.local/v1",
        openai_api_key="token",
    )
    assert isinstance(v, OpenAIEmbeddingVectorizer)
