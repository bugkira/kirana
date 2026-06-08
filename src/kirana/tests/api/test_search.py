# tests/api/test_search.py

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import status


@pytest.mark.asyncio()
async def test_search_success(async_client, sample_search_request) -> None:
    """Тест успешного поиска."""
    with patch("kirana.api.main.get_es_client") as mock_es:
        # Мокаем Elasticsearch клиент
        mock_client = AsyncMock()
        mock_client.search_chunks.return_value = [
            (
                "123e4567-e89b-12d3-a456-426614174000",
                0.95,
                {
                    "text_content_original": "Тестовый текст",
                    "processed_doc_id": "123e4567-e89b-12d3-a456-426614174001",
                    "source_id": "123e4567-e89b-12d3-a456-426614174002",
                    "unit_id": "123e4567-e89b-12d3-a456-426614174003",
                },
            )
        ]
        mock_es.return_value = mock_client

        response = await async_client.post(
            "/api/v1/search",
            json=sample_search_request,
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "results" in data
        assert "total" in data
        assert isinstance(data["results"], list)


@pytest.mark.asyncio()
async def test_search_invalid_query(async_client) -> None:
    """Тест поиска с невалидным запросом."""
    invalid_request = {
        "query": "",  # Пустой запрос
        "limit": 10,
    }

    response = await async_client.post(
        "/api/v1/search",
        json=invalid_request,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.asyncio()
async def test_search_invalid_limit(async_client) -> None:
    """Тест поиска с невалидным лимитом."""
    invalid_request = {
        "query": "test",
        "limit": 200,  # Превышает максимум (100)
    }

    response = await async_client.post(
        "/api/v1/search",
        json=invalid_request,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.asyncio()
async def test_search_with_metadata_filter(async_client, mock_es_client_async) -> None:
    """Тест поиска с фильтром по метаданным."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client

    request = {
        "query": "test",
        "limit": 10,
        "filter_metadata": {"language": "ru"},
    }

    mock_es_client_async.search_chunks = AsyncMock(return_value=[])

    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.post(
            "/api/v1/search",
            json=request,
        )

        assert response.status_code == status.HTTP_200_OK
        # Проверяем, что фильтр был передан
        mock_es_client_async.search_chunks.assert_called_once()
        call_args = mock_es_client_async.search_chunks.call_args
        assert call_args[1]["filter_metadata"] == {"language": "ru"}
    finally:
        app.dependency_overrides.pop(get_es_client, None)
