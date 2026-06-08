# tests/api/test_rag_extended.py

"""Расширенные тесты для RAG endpoints."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import status

pytestmark = pytest.mark.asyncio


@pytest.mark.unit()
async def test_rag_query_success(async_client, sample_rag_request, sample_rag_response) -> None:
    """Тест успешного RAG запроса."""
    from kirana.api.main import app, get_rag_chain

    mock_rag = AsyncMock()
    mock_rag.ainvoke = AsyncMock(return_value=sample_rag_response)

    app.dependency_overrides[get_rag_chain] = lambda: mock_rag

    try:
        response = await async_client.post("/api/v1/rag/query", json=sample_rag_request)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "query" in data
        assert data["query"] == sample_rag_request["query"]
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.unit()
async def test_rag_query_unavailable(async_client, sample_rag_request) -> None:
    """Тест RAG запроса при недоступности RAG."""
    from fastapi import HTTPException
    from kirana.api.main import app, get_rag_chain

    def raise_error():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG chain not initialized",
        )

    app.dependency_overrides[get_rag_chain] = raise_error

    try:
        response = await async_client.post("/api/v1/rag/query", json=sample_rag_request)

        # Должна быть ошибка 503
        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.unit()
async def test_rag_query_with_sources(async_client, sample_rag_request) -> None:
    """Тест RAG запроса с источниками."""
    from kirana.api.main import app, get_rag_chain
    from langchain_core.documents import Document

    sources = [
        Document(
            page_content="Source 1",
            metadata={"chunk_id": str(uuid4()), "score": 0.95},
        ),
        Document(
            page_content="Source 2",
            metadata={"chunk_id": str(uuid4()), "score": 0.85},
        ),
    ]

    mock_response = {
        "result": "Answer",
        "source_documents": sources,
    }

    mock_rag = AsyncMock()
    mock_rag.ainvoke = AsyncMock(return_value=mock_response)

    app.dependency_overrides[get_rag_chain] = lambda: mock_rag

    try:
        response = await async_client.post("/api/v1/rag/query", json=sample_rag_request)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data["sources"]) == 2
        assert all("chunk_id" in source for source in data["sources"])
        assert all("content" in source for source in data["sources"])
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.unit()
async def test_rag_query_empty_answer(async_client, sample_rag_request) -> None:
    """Тест RAG запроса с пустым ответом."""
    from kirana.api.main import app, get_rag_chain

    mock_response = {
        "result": "",
        "source_documents": [],
    }

    mock_rag = AsyncMock()
    mock_rag.ainvoke = AsyncMock(return_value=mock_response)

    app.dependency_overrides[get_rag_chain] = lambda: mock_rag

    try:
        response = await async_client.post("/api/v1/rag/query", json=sample_rag_request)

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["answer"] == ""
        assert data["sources"] == []
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.unit()
async def test_rag_query_error_handling(async_client, sample_rag_request) -> None:
    """Тест обработки ошибок в RAG запросе."""
    from kirana.api.main import app, get_rag_chain

    mock_rag = AsyncMock()
    mock_rag.ainvoke = AsyncMock(side_effect=Exception("RAG processing error"))

    app.dependency_overrides[get_rag_chain] = lambda: mock_rag

    try:
        response = await async_client.post("/api/v1/rag/query", json=sample_rag_request)

        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    finally:
        app.dependency_overrides.pop(get_rag_chain, None)


@pytest.mark.unit()
async def test_rag_query_invalid_request(async_client) -> None:
    """Тест RAG запроса с невалидными данными."""
    invalid_request = {
        "query": "",  # Пустой запрос
    }

    response = await async_client.post("/api/v1/rag/query", json=invalid_request)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
