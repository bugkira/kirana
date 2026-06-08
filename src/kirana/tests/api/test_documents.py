# tests/api/test_documents.py

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import status


@pytest.mark.asyncio()
async def test_process_document_success(async_client, sample_document_data, mock_source_doc_repo) -> None:
    """Тест успешной обработки документа."""
    from datetime import datetime
    from uuid import uuid4

    from kirana.api.main import app, get_source_doc_repo
    from kirana.database import schemas as db_schemas

    # Настраиваем мок репозитория
    source_doc = db_schemas.SourceDocumentRead(
        source_id=uuid4(),
        filepath=sample_document_data["filepath"],
        original_filename="test_document.fb2",
        original_format="fb2",
        processing_status="pending",
        added_timestamp=datetime.now(),
        error_message=None,
    )
    mock_source_doc_repo.create = AsyncMock(return_value=source_doc)

    # Переопределяем dependency через app.dependency_overrides
    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        with patch("kirana.tasks.document_processing.process_document_task") as mock_task:
            # Мокаем Celery задачу
            mock_task.delay.return_value.id = "test-task-id"
            mock_task.delay.return_value.status = "PENDING"

            response = await async_client.post(
                "/api/v1/documents/process",
                json=sample_document_data,
            )

            assert response.status_code == status.HTTP_202_ACCEPTED
            data = response.json()
            assert "source_id" in data
            assert data["status"] == "processing"
            assert "Task ID:" in data.get("message", "")
    finally:
        # Очищаем overrides
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.asyncio()
async def test_process_document_invalid_filepath(async_client) -> None:
    """Тест обработки документа с невалидным путем."""
    invalid_data = {
        "filepath": "/nonexistent/file.fb2",
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chunker_strategy": "recursive_character",
    }

    response = await async_client.post(
        "/api/v1/documents/process",
        json=invalid_data,
    )

    # Должна быть ошибка валидации
    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.asyncio()
async def test_process_document_invalid_chunk_size(async_client) -> None:
    """Тест обработки документа с невалидным размером чанка."""
    invalid_data = {
        "filepath": "/tmp/test.fb2",
        "chunk_size": 50,  # Меньше минимума (100)
        "chunk_overlap": 200,
    }

    response = await async_client.post(
        "/api/v1/documents/process",
        json=invalid_data,
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.asyncio()
async def test_get_document_status_not_found(async_client, mock_source_doc_repo) -> None:
    """Тест получения статуса несуществующего документа."""
    from uuid import uuid4

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.get = AsyncMock(return_value=None)

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        non_existent_id = uuid4()
        response = await async_client.get(f"/api/v1/documents/{non_existent_id}/status")

        assert response.status_code == status.HTTP_404_NOT_FOUND
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.asyncio()
async def test_list_documents(async_client, mock_source_doc_repo) -> None:
    """Тест получения списка документов."""

    from kirana.api.main import app, get_source_doc_repo

    # Настраиваем мок
    mock_source_doc_repo.list = AsyncMock(return_value=[])

    # Переопределяем dependency
    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "documents" in data
        assert "total" in data
        assert "skip" in data
        assert "limit" in data
        assert isinstance(data["documents"], list)
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.asyncio()
async def test_list_documents_with_pagination(async_client, mock_source_doc_repo) -> None:
    """Тест пагинации списка документов."""

    from kirana.api.main import app, get_source_doc_repo

    mock_source_doc_repo.list = AsyncMock(return_value=[])

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents?skip=10&limit=5")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["skip"] == 10
        assert data["limit"] == 5
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)


@pytest.mark.asyncio()
async def test_list_documents_with_status_filter(async_client, mock_source_doc_repo) -> None:
    """Тест фильтрации списка документов по статусу."""
    from datetime import datetime
    from uuid import uuid4

    from kirana.api.main import app, get_source_doc_repo
    from kirana.database import schemas as db_schemas

    # Создаем тестовые документы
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
    ]

    mock_source_doc_repo.list = AsyncMock(return_value=docs)

    app.dependency_overrides[get_source_doc_repo] = lambda: mock_source_doc_repo

    try:
        response = await async_client.get("/api/v1/documents?status=completed")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        # Все документы должны иметь статус "completed"
        for doc in data["documents"]:
            assert doc["status"] == "completed"
    finally:
        app.dependency_overrides.pop(get_source_doc_repo, None)
