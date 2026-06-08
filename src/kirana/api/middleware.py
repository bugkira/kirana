# src/kirana/api/middleware.py

import re
import time
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from kirana.core.metrics import api_request_duration_seconds, api_requests_total


async def metrics_middleware(request: Request, call_next: Any) -> Any:
    """Middleware для отслеживания метрик API запросов и graceful shutdown."""
    if getattr(request.app.state, "shutting_down", False):
        return JSONResponse(
            status_code=503,
            content={
                "error": "ServiceUnavailable",
                "message": "Сервис завершает работу, новые запросы не принимаются",
                "details": None,
            },
        )

    start_time = time.time()
    method = request.method
    path = request.url.path

    endpoint = path.split("?")[0]
    endpoint = re.sub(
        r"/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "/{id}",
        endpoint,
    )

    try:
        response = await call_next(request)
    except Exception:
        api_requests_total.labels(method=method, endpoint=endpoint, status_code=500).inc()
        raise
    status_code = response.status_code
    api_requests_total.labels(method=method, endpoint=endpoint, status_code=status_code).inc()
    duration = time.time() - start_time
    api_request_duration_seconds.labels(method=method, endpoint=endpoint).observe(duration)
    return response
