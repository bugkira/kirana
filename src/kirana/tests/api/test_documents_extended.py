# tests/api/test_documents_extended.py

"""Расширенные тесты для endpoints обработки документов."""

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import status

pytestmark = pytest.mark.asyncio


@pytest.mark.unit()
async def test_process_document_with_embedding_model(
    async_client, sample_document_with_embedding, mock_source_doc_repo
) -> None:
    """Тест обработки документа с указанием модели эмбеддингов."""
    from datetime import datetime
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from kirana.api.main import app, get_source_doc_repo
    from kirana.database import schemas as db_schemas

    # Настраиваем мок репозитория
    source_doc = db_schemas.SourceDocumentRead(
        source_id=uuid4(),
        filepath=sample_document_with_embedding["filepath"],
        original_filename="test_document.fb2",
        original_format="fb2",
        processing_status="pending",
        added_timestamp=datetime.now(),
        error_message=None,
    )
    mock_source_doc_repo.create = AsyncMock(return_value=source_doc)

    # Переопределяем dependency
    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        with patch("kirana.tasks.document_processing.process_document_task") as mock_task:
            mock_task.delay.return_value.id = "test-task-id"

            response = await async_client.post(
                "/api/v1/documents/process",
                json=sample_document_with_embedding,
            )

            assert response.status_code == status.HTTP_202_ACCEPTED
            data = response.json()
            assert "source_id" in data
            assert data["status"] == "processing"
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_get_document_status_success(
    async_client, sample_source_document, mock_source_doc_repo
) -> None:
    """Тест успешного получения статуса документа."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.get = AsyncMock(return_value=sample_source_document)

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get(
            f"/api/v1/documents/{sample_source_document.source_id}/status"
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["source_id"] == str(sample_source_document.source_id)
        assert data["status"] == "completed"
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_get_document_stats(async_client, mock_source_doc_repo) -> None:
    """Тест агрегированной статистики документов."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.count_by_status = AsyncMock(
        return_value={"completed": 3, "processing": 1, "failed": 1},
    )

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents/stats")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["total"] == 5
        assert data["counts"]["completed"] == 3
        assert data["counts"]["processing"] == 1
        assert data["counts"]["failed"] == 1
        assert data["counts"]["pending"] == 0
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_get_document_stats_empty(async_client, mock_source_doc_repo) -> None:
    """Тест статистики при пустой БД."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.count_by_status = AsyncMock(return_value={})

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents/stats")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["total"] == 0
        assert data["counts"]["completed"] == 0
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_list_documents_empty(async_client, mock_source_doc_repo) -> None:
    """Тест получения пустого списка документов."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.list = AsyncMock(return_value=[])

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["documents"] == []
        assert data["total"] == 0
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_list_documents_with_multiple_statuses(async_client, mock_source_doc_repo) -> None:
    """Тест списка документов с разными статусами."""
    from datetime import datetime
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_source_doc_repo
    from kirana.database import schemas as db_schemas

    docs = [
        db_schemas.SourceDocumentRead(
            source_id=uuid4(),
            filepath="/tmp/test1.fb2",
            original_filename="test1.fb2",
            original_format="fb2",
            processing_status="completed",
            added_timestamp=datetime.now(),
            error_message=None,
        ),
        db_schemas.SourceDocumentRead(
            source_id=uuid4(),
            filepath="/tmp/test2.fb2",
            original_filename="test2.fb2",
            original_format="fb2",
            processing_status="processing",
            added_timestamp=datetime.now(),
            error_message=None,
        ),
    ]

    mock_source_doc_repo.list = AsyncMock(return_value=docs)

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents?status=completed")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        # После фильтрации должен остаться только один документ
        assert len(data["documents"]) == 1
        assert data["documents"][0]["status"] == "completed"
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.unit()
async def test_get_document_structure_success(
    async_client, mock_processed_doc_repo, mock_unit_repo
) -> None:
    """Тест получения структуры документа."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_es_client, get_processed_doc_repo, get_structural_unit_repo
    from kirana.database import schemas as db_schemas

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
        unit_type="chapter",
        title="Chapter 1",
        sequence_order=1,
        parent_unit_id=None,
    )

    mock_processed_doc_repo.get = AsyncMock(return_value=processed_doc)
    mock_unit_repo.list_by_document = AsyncMock(return_value=[unit])

    mock_es = AsyncMock()
    mock_es.search_summaries = AsyncMock(return_value=[])

    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_processed_doc_repo
    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_unit_repo
    app.dependency_overrides[get_es_client] = lambda: mock_es

    try:
        response = await async_client.get(f"/api/v1/documents/{doc_id}/structure")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["processed_doc_id"] == str(doc_id)
        assert "structure" in data
    finally:
        app.dependency_overrides.pop(get_processed_doc_repo, None)
        app.dependency_overrides.pop(get_structural_unit_repo, None)
        app.dependency_overrides.pop(get_es_client, None)


@pytest.mark.unit()
async def test_get_document_structure_not_found(async_client, mock_processed_doc_repo) -> None:
    """Тест получения структуры несуществующего документа."""
    from unittest.mock import AsyncMock

    from kirana.api.main import app, get_processed_doc_repo

    mock_processed_doc_repo.get = AsyncMock(return_value=None)

    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_processed_doc_repo

    try:
        non_existent_id = uuid4()
        response = await async_client.get(f"/api/v1/documents/{non_existent_id}/structure")

        assert response.status_code == status.HTTP_404_NOT_FOUND
    finally:
        app.dependency_overrides.pop(get_processed_doc_repo, None)


@pytest.mark.unit()
async def test_process_document_error_handling(async_client, sample_document_data) -> None:
    """Тест обработки ошибок при создании задачи."""
    with patch("kirana.api.routers.documents.SourceDocumentRepository") as mock_repo_class:
        mock_repo = AsyncMock()
        mock_repo.create.side_effect = Exception("Database error")
        mock_repo_class.return_value = mock_repo

        response = await async_client.post(
            "/api/v1/documents/process",
            json=sample_document_data,
        )

        # Должна быть ошибка сервера
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
