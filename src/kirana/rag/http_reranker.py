# src/kirana/rag/http_reranker.py

"""Rerank через OpenAI-совместимый POST /v1/rerank (vLLM, LM Studio и т.п.).

В экосистеме OpenAI-compatible встречаются разные форматы поля `documents`.
По умолчанию отправляем список строк, но при 4xx пробуем запасной формат:
`[{ "text": "..." }, ...]`.
"""

from __future__ import annotations

import logging
import operator
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_QUERY_LOG_MAX_LEN = 50
_BODY_PREVIEW_MAX = 200


def rerank_endpoint_from_base_url(base_url: str) -> str:
    """Строит URL ``.../v1/rerank`` из базового хоста (как для chat/completions)."""
    base = base_url.strip().rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return f"{base}/rerank"


def _normalize_api_key(api_key: str | None) -> str | None:
    if api_key is None:
        return None
    s = api_key.strip()
    return s or None


def _fallback_order(n_docs: int) -> list[tuple[int, float]]:
    return sorted(((i, 0.0) for i in range(n_docs)), key=operator.itemgetter(1), reverse=True)


def _parse_result_item(item: Any) -> tuple[int, float] | None:
    if not isinstance(item, dict):
        return None
    idx = item.get("index")
    score = item.get("relevance_score")
    if score is None:
        score = item.get("score")
    if idx is None or score is None:
        return None
    try:
        return (int(idx), float(score))
    except (TypeError, ValueError):
        return None


def _parse_rerank_response(data: dict[str, Any], n_docs: int) -> list[tuple[int, float]]:
    """Разбирает JSON ответа: ``results`` с ``index`` и ``relevance_score`` / ``score``."""
    raw: Any = data.get("results")
    if raw is None:
        raw = data.get("data")
    if not isinstance(raw, list) or not raw:
        logger.warning(
            "HTTP rerank: пустой или неожиданный ответ (нет results), возвращаем исходный порядок",
        )
        return _fallback_order(n_docs)

    parsed = [p for item in raw if (p := _parse_result_item(item)) is not None]
    if not parsed:
        logger.warning("HTTP rerank: не удалось извлечь пары (index, score)")
        return _fallback_order(n_docs)

    seen = {i for i, _ in parsed}
    parsed.extend((i, float("-inf")) for i in range(n_docs) if i not in seen)
    return sorted(parsed, key=operator.itemgetter(1), reverse=True)


class HttpOpenAiCompatibleReranker:
    """Асинхронный reranker: один POST на запрос, тело ``model`` / ``query`` / ``documents``."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model_name: str,
        timeout_sec: float = 120.0,
        max_documents: int = 10000,
    ) -> None:
        self._endpoint = rerank_endpoint_from_base_url(base_url)
        self._api_key = _normalize_api_key(api_key)
        self._model_name = model_name
        self._timeout = httpx.Timeout(timeout_sec)
        self._max_documents = max(1, int(max_documents))
        # Важно: AsyncClient держит пул соединений; создавать его на каждый rank()
        # дорого и может усиливать хвостовые задержки.
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def aclose(self) -> None:
        try:
            await self._client.aclose()
        except (OSError, RuntimeError):
            logger.exception("HTTP rerank: failed to close httpx client")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return "http"

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def rank(
        self,
        query: str,
        documents: list[str],
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        n = len(documents)
        if n > self._max_documents:
            msg = (
                "HTTP rerank: число документов превышает rag_reranker_http_max_documents="
                + str(self._max_documents)
                + " (получено "
                + str(n)
                + ")"
            )
            raise RuntimeError(msg)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        def _payload(docs: Any) -> dict[str, Any]:
            return {
                "model": self._model_name,
                "query": query,
                "documents": docs,
            }

        start = time.time()
        q_preview = (query[:_QUERY_LOG_MAX_LEN] + "…") if len(query) > _QUERY_LOG_MAX_LEN else query

        t_req1: float | None = None
        t_req2: float | None = None
        status1: int | None = None
        status2: int | None = None
        resp1_bytes: int | None = None
        resp2_bytes: int | None = None

        try:
            # 1) Основной формат: documents=[str, ...]
            t0 = time.time()
            response = await self._client.post(
                self._endpoint,
                json=_payload(documents),
                headers=headers,
            )
            t_req1 = time.time() - t0
            status1 = response.status_code
            resp1_bytes = len(response.content or b"")
            logger.debug(
                "HTTP rerank req1: status=%s time=%.3fs docs=%d endpoint=%s query=%r body_preview=%r resp_bytes=%s",
                status1,
                t_req1,
                n,
                self._endpoint,
                q_preview,
                str({"model": self._model_name, "query": q_preview, "documents": f"<{n} docs>"})[:_BODY_PREVIEW_MAX],
                resp1_bytes,
            )
            if response.is_error:
                # 2) Запасной формат: documents=[{"text": "..."}...]
                # Некоторые шлюзы/серверы ожидают именно его.
                alt_docs = [{"text": d} for d in documents]
                t1 = time.time()
                response2 = await self._client.post(
                    self._endpoint,
                    json=_payload(alt_docs),
                    headers=headers,
                )
                t_req2 = time.time() - t1
                status2 = response2.status_code
                resp2_bytes = len(response2.content or b"")
                logger.debug(
                    "HTTP rerank req2(fallback): status=%s time=%.3fs docs=%d endpoint=%s query=%r resp_bytes=%s",
                    status2,
                    t_req2,
                    n,
                    self._endpoint,
                    q_preview,
                    resp2_bytes,
                )
                response2.raise_for_status()
                data = response2.json()
            else:
                data = response.json()
        except httpx.HTTPError as e:
            logger.exception("HTTP rerank: ошибка запроса к %s", self._endpoint)
            err_msg = f"HTTP rerank failed: {e}"
            raise RuntimeError(err_msg) from e

        ranked = _parse_rerank_response(data if isinstance(data, dict) else {}, n)
        elapsed = time.time() - start
        logger.info(
            "HTTP rerank: запрос=%r документов=%d время=%.2fs endpoint=%s",
            q_preview,
            n,
            elapsed,
            self._endpoint,
        )
        logger.debug(
            "HTTP rerank summary: docs=%d total=%.3fs req1=%.3fs status1=%s req2=%.3fs status2=%s bytes1=%s bytes2=%s",
            n,
            elapsed,
            float(t_req1 or 0.0),
            status1,
            float(t_req2 or 0.0),
            status2,
            resp1_bytes,
            resp2_bytes,
        )
        return ranked
