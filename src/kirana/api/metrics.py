# src/kirana/api/metrics.py

from fastapi import APIRouter
from fastapi.responses import Response

from kirana.core.metrics import get_metrics

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/")
async def prometheus_metrics() -> Response:
    """Endpoint для Prometheus метрик.

    Используется Prometheus для сбора метрик производительности.
    """
    metrics_data = get_metrics()
    return Response(content=metrics_data, media_type="text/plain; version=0.0.4")
