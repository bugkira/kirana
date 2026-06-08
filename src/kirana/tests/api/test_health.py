# tests/api/test_health.py

import pytest
from fastapi import status


@pytest.mark.asyncio()
async def test_health_check(async_client) -> None:
    """Тест базового health check."""
    # Health router имеет prefix="/api/v1/health"
    response = await async_client.get("/api/v1/health/", follow_redirects=True)
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio()
async def test_liveness_check(async_client) -> None:
    """Тест liveness check."""
    response = await async_client.get("/api/v1/health/live")
    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["status"] == "alive"


@pytest.mark.asyncio()
async def test_readiness_check(async_client) -> None:
    """Тест readiness check."""
    response = await async_client.get("/api/v1/health/ready")
    # Может быть 200 или 503 в зависимости от доступности сервисов
    assert response.status_code in (status.HTTP_200_OK, status.HTTP_503_SERVICE_UNAVAILABLE)
    data = response.json()
    assert "status" in data
    assert "checks" in data


@pytest.mark.asyncio()
async def test_metrics_endpoint(async_client) -> None:
    """Тест endpoint метрик."""
    response = await async_client.get("/metrics/")
    assert response.status_code == status.HTTP_200_OK
    # Проверяем, что это Prometheus формат
    assert "text/plain" in response.headers.get("content-type", "")
