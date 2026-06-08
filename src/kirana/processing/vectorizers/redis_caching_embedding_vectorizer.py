"""Обёртка над BaseVectorizer: кэш векторов в Redis.

Повторный ``vectorize`` с теми же (модель, text_type, normalize, текст) не вызывает
внутренний векторизатор — удобно при подборе настроек Qdrant без шума от /embeddings.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from kirana.processing.vectorizers.base import BaseVectorizer, VectorizableItem


class RedisCachingEmbeddingVectorizer(BaseVectorizer):
    """Делегирует промахи кэша в ``inner``; попадания читает из Redis (JSON массив float)."""

    def __init__(
        self,
        *,
        inner: BaseVectorizer,
        redis: Any,
        ttl_sec: int,
        normalize_embeddings: bool,
        key_prefix: str = "kirana:emb:v1",
    ) -> None:
        self._inner = inner
        self._redis = redis
        self._ttl_sec = max(0, int(ttl_sec))
        self._normalize_embeddings = bool(normalize_embeddings)
        self._key_prefix = (key_prefix or "kirana:emb:v1").strip()

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def vector_size(self) -> int:
        return self._inner.vector_size

    def _redis_key(self, *, text: str, text_type: str | None) -> str:
        payload = json.dumps(
            {
                "model": self._inner.model_name,
                "text_type": text_type or "",
                "normalize": self._normalize_embeddings,
                "text": text,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"{self._key_prefix}:{digest}"

    @staticmethod
    def _decode_cached_vector(raw: str | None) -> list[float] | None:
        if raw is None:
            return None
        try:
            vec = json.loads(raw)
            if not isinstance(vec, list) or not vec:
                return None
            return [float(x) for x in vec]
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    async def _persist_fresh(
        self,
        misses: list[tuple[VectorizableItem, str]],
        fresh: dict[VectorizableItem, list[float]],
        text_type: str | None,
    ) -> None:
        if self._ttl_sec > 0:
            pipe = self._redis.pipeline(transaction=False)
            for item_id, text in misses:
                vec = fresh.get(item_id)
                if vec is None:
                    continue
                k = self._redis_key(text=text, text_type=text_type)
                pipe.setex(k, self._ttl_sec, json.dumps(vec))
            await pipe.execute()
            return

        for item_id, text in misses:
            vec = fresh.get(item_id)
            if vec is None:
                continue
            k = self._redis_key(text=text, text_type=text_type)
            await self._redis.set(k, json.dumps(vec))

    async def vectorize(
        self,
        *,
        items_to_vectorize: list[tuple[VectorizableItem, str]],
        text_type: str | None = None,
    ) -> dict[VectorizableItem, list[float]]:
        if not items_to_vectorize:
            return {}

        keys = [self._redis_key(text=text, text_type=text_type) for _, text in items_to_vectorize]
        raw_list = await self._redis.mget(keys)

        out: dict[VectorizableItem, list[float]] = {}
        misses: list[tuple[VectorizableItem, str]] = []

        for (item_id, text), raw in zip(items_to_vectorize, raw_list, strict=True):
            vec = self._decode_cached_vector(raw)
            if vec is None:
                misses.append((item_id, text))
            else:
                out[item_id] = vec

        if misses:
            fresh = await self._inner.vectorize(items_to_vectorize=misses, text_type=text_type)
            out.update(fresh)
            await self._persist_fresh(misses, fresh, text_type)

        return out
