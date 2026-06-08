# src/kirana/tests/api/test_fandom_wiki_routes.py

from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from kirana.api.dependencies import get_processed_doc_repo
from kirana.api.main import app


@pytest.fixture()
async def async_client_unknown_processed_doc() -> AsyncGenerator[AsyncClient, None]:
    """Клиент с моком ProcessedDocumentRepository.get -> None (документ не найден)."""
    original = app.dependency_overrides.copy()
    app.dependency_overrides.clear()
    mock_repo = MagicMock()
    mock_repo.get = AsyncMock(return_value=None)
    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_repo
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.clear()
    app.dependency_overrides.update(original)


@pytest.mark.asyncio
async def test_fandom_wiki_drafts_unknown_document_returns_404(
    async_client_unknown_processed_doc: AsyncClient,
) -> None:
    pid = uuid4()
    r = await async_client_unknown_processed_doc.get(f"/api/v1/documents/{pid}/fandom-wiki/drafts")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_fandom_wiki_entity_draft_unknown_returns_404(
    async_client_unknown_processed_doc: AsyncClient,
) -> None:
    pid = uuid4()
    eid = uuid4()
    r = await async_client_unknown_processed_doc.get(
        f"/api/v1/documents/{pid}/fandom-wiki/entities/{eid}/draft",
    )
    assert r.status_code == 404
