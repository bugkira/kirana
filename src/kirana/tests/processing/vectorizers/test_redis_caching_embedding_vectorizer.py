# src/kirana/tests/processing/vectorizers/test_redis_caching_embedding_vectorizer.py

from __future__ import annotations

import json

import pytest

from kirana.processing.vectorizers.base import BaseVectorizer, VectorizableItem
from kirana.processing.vectorizers.redis_caching_embedding_vectorizer import (
    RedisCachingEmbeddingVectorizer,
)


class _FakeInner(BaseVectorizer):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "test-embed-model"

    @property
    def vector_size(self) -> int:
        return 3

    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],
        text_type: str | None = None,
    ) -> dict[VectorizableItem, list[float]]:
        self.calls += 1
        return {item_id: [0.1, 0.2, 0.3] for item_id, _ in items_to_vectorize}


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def mget(self, keys: list[str]) -> list[str | None]:
        return [self.data.get(k) for k in keys]

    async def set(self, key: str, value: str) -> bool:
        self.data[key] = value
        return True

    def pipeline(self, *, transaction: bool = False) -> _FakePipeline:  # noqa: ARG002
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis: _FakeRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[str, int, str]] = []

    def setex(self, key: str, ttl: int, value: str) -> _FakePipeline:
        self._ops.append((key, ttl, value))
        return self

    async def execute(self) -> list[bool]:
        for key, _ttl, value in self._ops:
            self._redis.data[key] = value
        self._ops.clear()
        return [True]


@pytest.mark.asyncio
async def test_embedding_vector_cache_second_call_skips_inner() -> None:
    inner = _FakeInner()
    redis = _FakeRedis()
    v = RedisCachingEmbeddingVectorizer(
        inner=inner,
        redis=redis,
        ttl_sec=3600,
        normalize_embeddings=True,
    )

    r1 = await v.vectorize(items_to_vectorize=[(0, "hello")], text_type="query")
    assert inner.calls == 1
    assert r1[0] == [0.1, 0.2, 0.3]
    assert len(redis.data) == 1

    r2 = await v.vectorize(items_to_vectorize=[(99, "hello")], text_type="query")
    assert inner.calls == 1
    assert r2[99] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embedding_vector_cache_different_text_type_misses() -> None:
    inner = _FakeInner()
    redis = _FakeRedis()
    v = RedisCachingEmbeddingVectorizer(
        inner=inner,
        redis=redis,
        ttl_sec=3600,
        normalize_embeddings=True,
    )

    await v.vectorize(items_to_vectorize=[(0, "hello")], text_type="query")
    await v.vectorize(items_to_vectorize=[(0, "hello")], text_type="passage")
    assert inner.calls == 2


@pytest.mark.asyncio
async def test_embedding_vector_cache_corrupt_value_refetches() -> None:
    inner = _FakeInner()
    redis = _FakeRedis()
    v = RedisCachingEmbeddingVectorizer(
        inner=inner,
        redis=redis,
        ttl_sec=3600,
        normalize_embeddings=True,
    )

    k = v._redis_key(text="hello", text_type="query")
    redis.data[k] = "not-json"

    await v.vectorize(items_to_vectorize=[(0, "hello")], text_type="query")
    assert inner.calls == 1
    vec = json.loads(redis.data[k])
    assert vec == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embedding_vector_cache_ttl_zero_uses_set() -> None:
    inner = _FakeInner()
    redis = _FakeRedis()
    v = RedisCachingEmbeddingVectorizer(
        inner=inner,
        redis=redis,
        ttl_sec=0,
        normalize_embeddings=True,
    )

    await v.vectorize(items_to_vectorize=[(0, "x")], text_type="query")
    assert len(redis.data) == 1
    assert inner.calls == 1
