# tests/api/test_search_extended.py

"""Расширенные тесты для endpoints поиска."""

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import status

pytestmark = pytest.mark.asyncio


@pytest.mark.unit()
async def test_search_with_caching(async_client, sample_search_request, sample_search_results) -> None:
    """Тест кэширования результатов поиска."""

    mock_es = AsyncMock()
    mock_es.search_chunks = AsyncMock(return_value=sample_search_results)

    with (
        patch("kirana.api.main.get_es_client", return_value=mock_es),
        patch(
            "kirana.api.routers.search.get_from_cache",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "kirana.api.routers.search.set_to_cache",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_set_cache,
    ):
        # Первый запрос
        response1 = await async_client.post("/api/v1/search", json=sample_search_request)
        assert response1.status_code == status.HTTP_200_OK

        # Проверяем, что кэш был установлен
        mock_set_cache.assert_called_once()


@pytest.mark.unit()
async def test_search_empty_results(async_client, mock_es_client_async) -> None:
    """Тест поиска с пустыми результатами."""

    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    with patch("kirana.api.main.get_es_client", return_value=mock_es_client_async):
        response = await async_client.post(
            "/api/v1/search",
            json={"query": "nonexistent text", "limit": 10},
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["results"] == []
        assert data["total"] == 0


@pytest.mark.unit()
async def test_search_with_complex_metadata_filter(async_client, mock_es_client_async) -> None:
    """Тест поиска со сложным фильтром метаданных."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client

    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    complex_filter = {
        "language": "ru",
        "processed_doc_id": str(uuid4()),
        "unit_type": "chapter",
    }

    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.post(
            "/api/v1/search",
            json={
                "query": "test",
                "limit": 10,
                "filter_metadata": complex_filter,
            },
        )

        assert response.status_code == status.HTTP_200_OK
        # Проверяем, что фильтр был передан
        call_args = mock_es_client_async.search_chunks.call_args
        assert call_args[1]["filter_metadata"] == complex_filter
    finally:
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_search_error_handling(async_client, mock_es_client_async) -> None:
    """Тест обработки ошибок при поиске."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client

    mock_es_client_async.search_chunks = AsyncMock(side_effect=Exception("Elasticsearch error"))

    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.post(
            "/api/v1/search",
            json={"query": "test", "limit": 10},
        )

        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    finally:
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_search_max_limit(async_client, mock_es_client_async) -> None:
    """Тест поиска с максимальным лимитом."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client

    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.post(
            "/api/v1/search",
            json={"query": "test", "limit": 100},  # Максимальный лимит
        )

        assert response.status_code == status.HTTP_200_OK
        call_args = mock_es_client_async.search_chunks.call_args
        assert call_args[1]["limit"] == 100
    finally:
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_search_min_limit(async_client, mock_es_client_async) -> None:
    """Тест поиска с минимальным лимитом."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client

    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.post(
            "/api/v1/search",
            json={"query": "test", "limit": 1},  # Минимальный лимит
        )

        assert response.status_code == status.HTTP_200_OK
        call_args = mock_es_client_async.search_chunks.call_args
        assert call_args[1]["limit"] == 1
    finally:
        app.dependency_overrides.pop(get_es_client, None)
