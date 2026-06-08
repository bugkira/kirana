"""HTTP clients for OpenAI-compatible LLMs (with optional RPM limiting)."""

from __future__ import annotations

import logging
import time
from http import HTTPStatus

import httpx

from kirana.config import settings
from kirana.llm.rate_limit import get_llm_rate_limiter, llm_rpm_key

logger = logging.getLogger(__name__)

# Длинные structured-вызовы (глобальный каталог coref и т.п.) — щедрый read-timeout.
_LLM_HTTP_TIMEOUT = httpx.Timeout(connect=30.0, read=900.0, write=120.0, pool=30.0)
_SLOW_LLM_HTTP_MS = 15_000


def _is_llm_generation_request(request: httpx.Request) -> bool:
    path = request.url.path
    return path.endswith(("/chat/completions", "/responses"))


def make_openai_compatible_httpx_clients(  # noqa: C901
    *,
    provider: str,
    model: str,
) -> tuple[httpx.Client | None, httpx.AsyncClient | None]:
    """Create httpx clients for langchain_openai.ChatOpenAI.

    Всегда возвращает async-клиент с логами HTTP (начало запроса + итог по времени/коду).
    При ``LLM_RPM`` > 0 добавляется distributed RPM limiter на ``request``.
    """

    rpm = settings.llm_rpm or 0
    key = llm_rpm_key(provider=provider, model=model)

    async def _log_request_begin(request: httpx.Request) -> None:
        if not _is_llm_generation_request(request):
            return
        request.extensions["kirana_start_ts"] = time.monotonic()
        logger.info(
            "LLM HTTP begin method=%s path=%s",
            request.method,
            request.url.path,
        )

    async def _rpm_acquire(request: httpx.Request) -> None:
        if rpm <= 0 or not _is_llm_generation_request(request):
            return
        limiter = await get_llm_rate_limiter()
        if limiter is None:
            return
        await limiter.acquire(key, rpm)

    async def _log_response(response: httpx.Response) -> None:
        """Не должен бросать: иначе httpx/openai могут увидеть сбой до разбора тела и уйти в ретраи без нашего «end»."""
        try:
            request = response.request
            if not _is_llm_generation_request(request):
                return
            start_ts = request.extensions.get("kirana_start_ts")
            ms = int((time.monotonic() - start_ts) * 1000) if isinstance(start_ts, int | float) else -1
            code = response.status_code
            rid = response.headers.get("x-request-id") or response.headers.get("X-Request-Id")
            rid_s = f" request_id={rid}" if rid else ""
            if code >= HTTPStatus.BAD_REQUEST:
                logger.warning(
                    "LLM HTTP end method=%s path=%s status=%s elapsed_ms=%s%s",
                    request.method,
                    request.url.path,
                    code,
                    ms,
                    rid_s,
                )
            elif ms >= _SLOW_LLM_HTTP_MS:
                logger.info(
                    "LLM HTTP end (slow OK) method=%s path=%s status=%s elapsed_ms=%s%s",
                    request.method,
                    request.url.path,
                    code,
                    ms,
                    rid_s,
                )
            else:
                logger.info(
                    "LLM HTTP end method=%s path=%s status=%s elapsed_ms=%s%s",
                    request.method,
                    request.url.path,
                    code,
                    ms,
                    rid_s,
                )
        except Exception:
            logger.exception("LLM HTTP response logging hook failed (non-fatal)")

    request_hooks: list = []
    if rpm > 0:
        request_hooks.append(_rpm_acquire)
    request_hooks.append(_log_request_begin)

    async_client = httpx.AsyncClient(
        timeout=_LLM_HTTP_TIMEOUT,
        event_hooks={
            "request": request_hooks,
            "response": [_log_response],
        },
    )

    sync_client = httpx.Client(timeout=_LLM_HTTP_TIMEOUT)

    return sync_client, async_client

