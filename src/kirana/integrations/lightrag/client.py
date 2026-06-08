from __future__ import annotations

from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import httpx

from kirana.integrations.lightrag.schemas import LightRAGQueryRequest, LightRAGQueryResponse

if TYPE_CHECKING:
    from collections.abc import Mapping


class LightRAGClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout_sec: float = 20.0,
        api_key: str | None = None,
    ) -> None:
        self._base_url = str(base_url).rstrip("/")
        self._timeout = float(timeout_sec)
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout)

    @property
    def base_url(self) -> str:
        return self._base_url

    def _headers(self) -> dict[str, str]:
        if not self._api_key:
            return {}
        return {"Authorization": f"Bearer {self._api_key}"}

    async def ping(self) -> bool:
        try:
            resp = await self._client.get("/health", headers=self._headers())
        except (httpx.TimeoutException, httpx.RequestError):
            return False
        else:
            return resp.status_code == HTTPStatus.OK

    async def query(
        self,
        *,
        query: str,
        top_k: int | None,
        filters: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LightRAGQueryResponse:
        payload = LightRAGQueryRequest(
            query=query,
            top_k=top_k,
            filters=dict(filters) if filters is not None else None,
            metadata=dict(metadata) if metadata is not None else None,
        ).model_dump(exclude_none=True)
        resp = await self._client.post(
            "/query",
            json=payload,
            headers=self._headers(),
        )
        resp.raise_for_status()
        return LightRAGQueryResponse.model_validate(resp.json())

    async def aclose(self) -> None:
        await self._client.aclose()

