# tests/database/test_vector_db_client_collection_exists.py
"""Юнит-тесты VectorDBClient.collection_exists без живого Qdrant."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import Headers
from qdrant_client.http.exceptions import UnexpectedResponse

from kirana.database.qdrant.client import VectorDBClient


@pytest.mark.asyncio()
async def test_collection_exists_prefers_native_client_method() -> None:
    """На промах кэша вызывается AsyncQdrantClient.collection_exists (легче get_collections)."""
    c = VectorDBClient(host="localhost", port=6333, timeout=5)
    mock_inner = MagicMock()
    mock_inner.collection_exists = AsyncMock(return_value=True)
    c._client = mock_inner
    c._collection_exists_cache.clear()

    assert await c.collection_exists(collection_name="rag_coll") is True
    mock_inner.collection_exists.assert_awaited_once_with(collection_name="rag_coll")
    mock_inner.get_collections.assert_not_called()


@pytest.mark.asyncio()
async def test_collection_exists_fallback_on_missing_rest() -> None:
    """404/405 на точечный endpoint — fallback на get_collections."""
    c = VectorDBClient(host="localhost", port=6333, timeout=5)
    mock_inner = MagicMock()
    mock_inner.collection_exists = AsyncMock(
        side_effect=UnexpectedResponse(404, "not found", b"", Headers()),
    )
    coll = MagicMock()
    coll.name = "rag_coll"
    mock_inner.get_collections = AsyncMock(return_value=MagicMock(collections=[coll]))
    c._client = mock_inner
    c._collection_exists_cache.clear()

    assert await c.collection_exists(collection_name="rag_coll") is True
    mock_inner.get_collections.assert_awaited_once()
