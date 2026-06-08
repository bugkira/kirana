# tests/api/test_summaries_extended.py

"""Расширенные тесты для endpoints резюме."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import status

pytestmark = pytest.mark.asyncio


@pytest.mark.unit()
async def test_get_chunk_summary_success(
    async_client, sample_summary, mock_chunk_repo, mock_es_client_async
) -> None:
    """Тест успешного получения резюме чанка."""

    from kirana.api.main import app, get_chunk_repo, get_es_client
    from kirana.database.postgres.models import Chunk

    chunk = Chunk(
        chunk_id=sample_summary.summarized_object_id,
        processed_doc_id=uuid4(),
        unit_id=uuid4(),
        sequence_order_in_unit=1,
        chunking_method="recursive_character",
        token_count=100,
    )

    mock_chunk_repo.get = AsyncMock(return_value=chunk)
    mock_es_client_async.search_summaries = AsyncMock(return_value=[sample_summary])

    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo
    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.get(
            f"/api/v1/chunks/{sample_summary.summarized_object_id}/summary"
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["summary_id"] == str(sample_summary.summary_id)
        assert data["summary_text"] == sample_summary.summary_text
        assert data["summarized_object_type"] == "chunk"
    finally:
        app.dependency_overrides.pop(get_chunk_repo, None)
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_get_chunk_summary_not_found(async_client, mock_chunk_repo) -> None:
    """Тест получения резюме несуществующего чанка."""

    from kirana.api.main import app, get_chunk_repo

    mock_chunk_repo.get = AsyncMock(return_value=None)

    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo

    try:
        non_existent_id = uuid4()
        response = await async_client.get(f"/api/v1/chunks/{non_existent_id}/summary")

        assert response.status_code == status.HTTP_404_NOT_FOUND
    finally:
        app.dependency_overrides.pop(get_chunk_repo, None)


@pytest.mark.unit()
async def test_get_chunk_summary_no_summary(async_client, mock_chunk_repo, mock_es_client_async) -> None:
    """Тест получения резюме чанка без резюме."""

    from kirana.api.main import app, get_chunk_repo, get_es_client
    from kirana.database.postgres.models import Chunk

    chunk_id = uuid4()
    chunk = Chunk(
        chunk_id=chunk_id,
        processed_doc_id=uuid4(),
        unit_id=uuid4(),
        sequence_order_in_unit=1,
        chunking_method="recursive_character",
        token_count=100,
    )

    mock_chunk_repo.get = AsyncMock(return_value=chunk)
    mock_es_client_async.search_summaries = AsyncMock(return_value=[])

    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo
    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.get(f"/api/v1/chunks/{chunk_id}/summary")

        assert response.status_code == status.HTTP_404_NOT_FOUND
    finally:
        app.dependency_overrides.pop(get_chunk_repo, None)
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_get_unit_summary_success(async_client, mock_unit_repo, mock_es_client_async) -> None:
    """Тест успешного получения резюме структурной единицы."""

    from kirana.api.main import app, get_es_client, get_structural_unit_repo
    from kirana.database import schemas as db_schemas
    from kirana.database.elastic_search.models import SummaryDocES

    unit_id = uuid4()
    unit = db_schemas.StructuralUnitRead(
        unit_id=unit_id,
        processed_doc_id=uuid4(),
        unit_type="chapter",
        title="Chapter 1",
        sequence_order=1,
        parent_unit_id=None,
    )

    # Создаем summary для unit
    unit_summary = SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=unit_id,
        summarized_object_type="unit",
        summary_text="Summary of unit",
        summary_model_name="gpt-4",
    )

    mock_unit_repo.get = AsyncMock(return_value=unit)
    mock_es_client_async.search_summaries = AsyncMock(return_value=[unit_summary])

    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_unit_repo
    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.get(f"/api/v1/units/{unit_id}/summary")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["summarized_object_type"] == "unit"
        assert data["summary_text"] == unit_summary.summary_text
    finally:
        app.dependency_overrides.pop(get_structural_unit_repo, None)
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_get_document_summary_success(
    async_client, mock_processed_doc_repo, mock_unit_repo, mock_es_client_async
) -> None:
    """Тест успешного получения резюме документа."""

    from kirana.api.main import app, get_es_client, get_processed_doc_repo, get_structural_unit_repo
    from kirana.database import schemas as db_schemas
    from kirana.database.elastic_search.models import SummaryDocES

    doc_id = uuid4()
    unit_id = uuid4()

    processed_doc = db_schemas.ProcessedDocumentRead(
        processed_doc_id=doc_id,
        source_id=uuid4(),
        title="Test Document",
        authors=[],
        detected_language="ru",
    )

    unit = db_schemas.StructuralUnitRead(
        unit_id=unit_id,
        processed_doc_id=doc_id,
        unit_type="part",
        title="Part 1",
        sequence_order=1,
        parent_unit_id=None,
    )

    summary = SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=unit_id,
        summarized_object_type="unit",
        summary_text="Summary of part 1",
        summary_model_name="gpt-4",
    )

    mock_processed_doc_repo.get = AsyncMock(return_value=processed_doc)
    mock_unit_repo.list_by_document = AsyncMock(return_value=[unit])
    mock_es_client_async.search_summaries = AsyncMock(return_value=[summary])

    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_processed_doc_repo
    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_unit_repo
    app.dependency_overrides[get_es_client] = lambda: mock_es_client_async

    try:
        response = await async_client.get(f"/api/v1/documents/{doc_id}/summary")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["summarized_object_id"] == str(doc_id)
        assert data["summarized_object_type"] == "document"
        assert "summary_text" in data
    finally:
        app.dependency_overrides.pop(get_processed_doc_repo, None)
        app.dependency_overrides.pop(get_structural_unit_repo, None)
        app.dependency_overrides.pop(get_es_client, None)
