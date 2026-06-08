# src/kirana/tests/rag/test_http_reranker.py

from __future__ import annotations

from typing import Any, cast

import httpx
import pytest

from kirana.rag.http_reranker import (
    HttpOpenAiCompatibleReranker,
    _parse_rerank_response,
    rerank_endpoint_from_base_url,
)


def test_rerank_endpoint_from_base_url() -> None:
    assert rerank_endpoint_from_base_url("http://host:1234") == "http://host:1234/v1/rerank"
    assert rerank_endpoint_from_base_url("http://host:1234/v1") == "http://host:1234/v1/rerank"
    assert rerank_endpoint_from_base_url("http://host:1234/v1/") == "http://host:1234/v1/rerank"


def test_parse_rerank_response_sorted() -> None:
    body = {
        "results": [
            {"index": 1, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.3},
        ],
    }
    ranked = _parse_rerank_response(body, n_docs=2)
    assert ranked == [(1, 0.9), (0, 0.3)]


def test_parse_rerank_response_score_alias() -> None:
    body = {"data": [{"index": 0, "score": 0.5}]}
    ranked = _parse_rerank_response(body, n_docs=1)
    assert ranked == [(0, 0.5)]


@pytest.mark.asyncio
async def test_http_reranker_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        status_code = 200
        content = b"{}"
        is_error = False

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "results": [
                    {"index": 1, "relevance_score": 0.8},
                    {"index": 0, "relevance_score": 0.2},
                ],
            }

    class FakeAsyncClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            del a, kw

        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            **kwargs: Any,
        ) -> FakeResponse:
            del kwargs
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers or {}
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    r = HttpOpenAiCompatibleReranker(
        base_url="http://stub",
        api_key="tok",
        model_name="m",
        timeout_sec=5.0,
        max_documents=10,
    )
    out = await r.rank("q", ["x", "y"])
    assert out == [(1, 0.8), (0, 0.2)]
    assert str(captured["url"]).endswith("/v1/rerank")
    assert cast(dict[str, Any], captured["json"])["model"] == "m"
    assert cast(dict[str, Any], captured["headers"])["Authorization"] == "Bearer tok"


@pytest.mark.asyncio
async def test_http_reranker_no_api_key_no_auth_header(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        status_code = 200
        content = b"{}"
        is_error = False

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"results": [{"index": 0, "relevance_score": 1.0}]}

    class FakeAsyncClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            del a, kw

        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
            **kwargs: Any,
        ) -> FakeResponse:
            del kwargs, url, json
            captured["headers"] = headers or {}
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    r = HttpOpenAiCompatibleReranker(
        base_url="http://stub",
        api_key=None,
        model_name="m",
        max_documents=10,
    )
    await r.rank("q", ["x"])
    hdrs = cast(dict[str, Any], captured["headers"])
    assert "Authorization" not in hdrs


@pytest.mark.asyncio
async def test_http_reranker_too_many_documents_raises() -> None:
    r = HttpOpenAiCompatibleReranker(
        base_url="http://stub",
        api_key=None,
        model_name="m",
        max_documents=2,
    )
    with pytest.raises(RuntimeError, match="превышает"):
        await r.rank("q", ["a", "b", "c"])
