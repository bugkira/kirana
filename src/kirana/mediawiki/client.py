# src/kirana/mediawiki/client.py
"""Асинхронный клиент MediaWiki Action API: логин, csrf, правка страницы."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class MediaWikiApiError(RuntimeError):
    """Ответ API с полем error или неуспешная правка."""

    def __init__(self, message: str, *, body: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.body = body


@dataclass(frozen=True)
class ResolvedWikiTitle:
    """Результат query+titles+redirects: канонический заголовок и флаг отсутствующей страницы."""

    requested: str
    canonical_title: str
    missing: bool


def _follow_redirect_chain(title: str, edges: dict[str, str]) -> str:
    seen: set[str] = set()
    cur = title
    while cur in edges and cur not in seen:
        seen.add(cur)
        cur = edges[cur]
    return cur


class MediaWikiApiClient:
    def __init__(
        self,
        *,
        api_url: str,
        username: str,
        password: str,
        timeout_sec: float = 60.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        if not self.api_url.endswith("api.php"):
            raise ValueError("mediawiki_api_url должен указывать на …/api.php")
        self.username = username
        self.password = password
        self.timeout_sec = timeout_sec

    async def login(self, client: httpx.AsyncClient) -> None:
        r = await client.get(
            self.api_url,
            params={
                "action": "query",
                "meta": "tokens",
                "type": "login",
                "format": "json",
            },
        )
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise MediaWikiApiError(f"login token: {body['error']}", body=body)
        token = body.get("query", {}).get("tokens", {}).get("logintoken")
        if not token:
            raise MediaWikiApiError("Нет logintoken в ответе API", body=body)

        r2 = await client.post(
            self.api_url,
            data={
                "action": "login",
                "lgname": self.username,
                "lgpassword": self.password,
                "lgtoken": token,
                "format": "json",
            },
        )
        r2.raise_for_status()
        body2 = r2.json()
        if body2.get("login", {}).get("result") != "Success":
            raise MediaWikiApiError(f"Вход не удался: {body2!r}", body=body2)

    async def get_csrf_token(self, client: httpx.AsyncClient) -> str:
        r = await client.get(
            self.api_url,
            params={
                "action": "query",
                "meta": "tokens",
                "type": "csrf",
                "format": "json",
            },
        )
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise MediaWikiApiError(f"csrf token: {body['error']}", body=body)
        token = body.get("query", {}).get("tokens", {}).get("csrftoken")
        if not token:
            raise MediaWikiApiError("Нет csrftoken", body=body)
        return str(token)

    async def edit_page(
        self,
        client: httpx.AsyncClient,
        *,
        title: str,
        text: str,
        summary: str = "Kirana fandom_wiki import",
        bot: bool = True,
    ) -> dict[str, Any]:
        token = await self.get_csrf_token(client)
        data: dict[str, str] = {
            "action": "edit",
            "title": title,
            "text": text,
            "token": token,
            "format": "json",
            "formatversion": "2",
            "summary": summary,
        }
        if bot:
            data["bot"] = "true"
        r = await client.post(self.api_url, data=data)
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise MediaWikiApiError(f"edit: {body['error']}", body=body)
        edit = body.get("edit", {})
        if edit.get("result") not in ("Success", "Warning"):
            raise MediaWikiApiError(f"Неожиданный результат edit: {body!r}", body=body)
        return body

    async def delete_page(
        self,
        client: httpx.AsyncClient,
        *,
        title: str,
        reason: str = "Kirana: очистка содержимого",
    ) -> dict[str, Any]:
        """Удаляет страницу (action=delete). Нужны права удаления у учётной записи API."""
        token = await self.get_csrf_token(client)
        data: dict[str, str] = {
            "action": "delete",
            "title": title,
            "token": token,
            "format": "json",
            "formatversion": "2",
            "reason": reason,
        }
        r = await client.post(self.api_url, data=data)
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise MediaWikiApiError(f"delete: {body['error']}", body=body)
        return body

    async def list_allpages(
        self,
        client: httpx.AsyncClient,
        *,
        namespace_id: int = 0,
        limit: int = 500,
    ) -> list[str]:
        """Список заголовков страниц в указанном пространстве имён (постранично)."""
        out: list[str] = []
        apcontinue: str | None = None
        while True:
            params: dict[str, str | int] = {
                "action": "query",
                "format": "json",
                "list": "allpages",
                "apnamespace": str(namespace_id),
                "aplimit": str(min(limit, 500)),
            }
            if apcontinue is not None:
                params["apcontinue"] = apcontinue
            r = await client.get(self.api_url, params=params)
            r.raise_for_status()
            body = r.json()
            if "error" in body:
                raise MediaWikiApiError(f"allpages: {body['error']}", body=body)
            q = body.get("query", {})
            for p in q.get("allpages", []):
                t = p.get("title")
                if isinstance(t, str):
                    out.append(t)
            cont = body.get("continue") or {}
            apcontinue = cont.get("apcontinue")
            if not apcontinue:
                break
        return out

    async def purge_pages(
        self,
        client: httpx.AsyncClient,
        *,
        titles: list[str],
    ) -> dict[str, Any]:
        """Сброс кеша HTML/парсера для страниц (action=purge). Полезно после массового edit."""
        clean = [t.strip() for t in titles if t and str(t).strip()]
        if not clean:
            return {}
        token = await self.get_csrf_token(client)
        r = await client.post(
            self.api_url,
            data={
                "action": "purge",
                "titles": "|".join(clean),
                "token": token,
                "format": "json",
                "formatversion": "2",
            },
        )
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise MediaWikiApiError(f"purge: {body['error']}", body=body)
        return body

    async def resolve_titles(
        self,
        client: httpx.AsyncClient,
        titles: list[str],
        *,
        batch_size: int = 50,
    ) -> dict[str, ResolvedWikiTitle]:
        """Нормализует заголовки и разрешает редиректы (action=query&redirects=1).

        Ключ результата — исходная строка из ``titles``, как передана вызывающим кодом.
        """
        unique = list(dict.fromkeys(t for t in titles if t and t.strip()))
        out: dict[str, ResolvedWikiTitle] = {}

        for i in range(0, len(unique), batch_size):
            batch = unique[i : i + batch_size]
            r = await client.get(
                self.api_url,
                params={
                    "action": "query",
                    "titles": "|".join(batch),
                    "redirects": "1",
                    "format": "json",
                    "formatversion": "2",
                },
            )
            r.raise_for_status()
            body = r.json()
            if "error" in body:
                raise MediaWikiApiError(f"query titles: {body['error']}", body=body)

            q = body.get("query", {})
            norm_map = {n["from"]: n["to"] for n in q.get("normalized", []) if "from" in n and "to" in n}
            redir_edges = {e["from"]: e["to"] for e in q.get("redirects", []) if "from" in e and "to" in e}

            pages_raw = q.get("pages", [])
            pages_by_title: dict[str, dict[str, Any]] = {}
            for p in pages_raw:
                t = p.get("title")
                if isinstance(t, str):
                    pages_by_title[t] = p

            for req in batch:
                step1 = norm_map.get(req, req)
                final = _follow_redirect_chain(step1, redir_edges)
                page = pages_by_title.get(final)
                missing = True if page is None else bool(page.get("missing"))
                out[req] = ResolvedWikiTitle(
                    requested=req,
                    canonical_title=final,
                    missing=missing,
                )

        return out
