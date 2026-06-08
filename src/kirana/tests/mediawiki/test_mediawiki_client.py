# src/kirana/tests/mediawiki/test_mediawiki_client.py
"""Тесты MediaWikiApiClient.resolve_titles (mock HTTP)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from kirana.mediawiki.client import MediaWikiApiClient


def _json_response(data: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=data)


@pytest.mark.asyncio
async def test_resolve_titles_redirect_and_missing() -> None:
    body = {
        "query": {
            "normalized": [{"from": "ivan", "to": "Ivan"}],
            "redirects": [{"from": "Ivan", "to": "Ivan Petrov"}],
            "pages": [
                {"pageid": 10, "title": "Ivan Petrov", "ns": 0},
                {"title": "Ghost", "ns": 0, "missing": True},
            ],
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("action") == "query"
        assert request.url.params.get("redirects") == "1"
        return _json_response(body)

    transport = httpx.MockTransport(handler)
    mw = MediaWikiApiClient(api_url="http://wiki.test/api.php", username="u", password="p")
    async with httpx.AsyncClient(transport=transport) as client:
        got = await mw.resolve_titles(client, ["ivan", "Ghost"])

    assert got["ivan"].canonical_title == "Ivan Petrov"
    assert got["ivan"].missing is False
    assert got["Ghost"].canonical_title == "Ghost"
    assert got["Ghost"].missing is True


@pytest.mark.asyncio
async def test_resolve_titles_chain() -> None:
    body = {
        "query": {
            "redirects": [
                {"from": "A", "to": "B"},
                {"from": "B", "to": "C"},
            ],
            "pages": [{"pageid": 3, "title": "C", "ns": 0}],
        }
    }

    transport = httpx.MockTransport(lambda r: _json_response(body))
    mw = MediaWikiApiClient(api_url="http://wiki.test/api.php", username="u", password="p")
    async with httpx.AsyncClient(transport=transport) as client:
        got = await mw.resolve_titles(client, ["A"])

    assert got["A"].canonical_title == "C"
    assert got["A"].missing is False
