# tests/api/test_summaries.py

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from httpx import AsyncClient
from kirana.api.main import (
    app,
    get_chunk_repo,
    get_db_session,
    get_es_client,
    get_processed_doc_repo,
    get_structural_unit_repo,
)
from kirana.database.elastic_search.models import SummaryDocES


@pytest.mark.asyncio()
async def test_get_chunk_summary_success(async_client: AsyncClient) -> None:
    """Тест получения резюме чанка."""

    chunk_id = uuid4()
    summary_id = uuid4()

    # Мокаем репозитории и ES клиент
    # Мок ES клиента
    mock_es_client = MagicMock()
    mock_es_client.search_summaries = AsyncMock(
        return_value=[
            SummaryDocES(
                summary_id=summary_id,
                summarized_object_id=chunk_id,
                summarized_object_type="chunk",
                summary_text="Test chunk summary",
                summary_model_name="test-model",
            )
        ]
    )

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория чанков
    mock_chunk_repo = MagicMock()
    mock_chunk = MagicMock()
    mock_chunk.chunk_id = chunk_id
    mock_chunk_repo.get = AsyncMock(return_value=mock_chunk)

    # Используем dependency_overrides для FastAPI
    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/chunks/{chunk_id}/summary")

        assert response.status_code == 200
        data = response.json()
        assert data["summarized_object_id"] == str(chunk_id)
        assert data["summarized_object_type"] == "chunk"
        assert data["summary_text"] == "Test chunk summary"
    finally:
        # Очищаем overrides
        app.dependency_overrides.clear()


@pytest.mark.asyncio()
async def test_get_chunk_summary_not_found(async_client: AsyncClient) -> None:
    """Тест получения резюме несуществующего чанка."""

    chunk_id = uuid4()

    # Мок ES клиента (резюме не найдено)
    mock_es_client = MagicMock()
    mock_es_client.search_summaries = AsyncMock(return_value=[])

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория чанков (чанк существует)
    mock_chunk_repo = MagicMock()
    mock_chunk = MagicMock()
    mock_chunk.chunk_id = chunk_id
    mock_chunk_repo.get = AsyncMock(return_value=mock_chunk)

    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/chunks/{chunk_id}/summary")

        assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio()
async def test_get_chunk_summary_chunk_not_found(async_client: AsyncClient) -> None:
    """Тест получения резюме для несуществующего чанка."""

    chunk_id = uuid4()

    # Мок ES клиента (не используется, но нужен для инициализации)
    mock_es_client = MagicMock()

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория чанков (чанк не существует)
    mock_chunk_repo = MagicMock()
    mock_chunk_repo.get = AsyncMock(return_value=None)

    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_chunk_repo] = lambda: mock_chunk_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/chunks/{chunk_id}/summary")

        assert response.status_code == 404
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio()
async def test_get_unit_summary_success(async_client: AsyncClient) -> None:
    """Тест получения резюме структурной единицы."""

    unit_id = uuid4()
    summary_id = uuid4()

    # Мок ES клиента
    mock_es_client = MagicMock()
    mock_es_client.search_summaries = AsyncMock(
        return_value=[
            SummaryDocES(
                summary_id=summary_id,
                summarized_object_id=unit_id,
                summarized_object_type="unit",
                summary_text="Test unit summary",
                summary_model_name="test-model",
            )
        ]
    )

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория единиц
    mock_unit_repo = MagicMock()
    mock_unit = MagicMock()
    mock_unit.unit_id = unit_id
    mock_unit_repo.get = AsyncMock(return_value=mock_unit)

    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_unit_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/units/{unit_id}/summary")

        assert response.status_code == 200
        data = response.json()
        assert data["summarized_object_id"] == str(unit_id)
        assert data["summarized_object_type"] == "unit"
        assert data["summary_text"] == "Test unit summary"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio()
async def test_get_document_summary_success(async_client: AsyncClient) -> None:
    """Тест получения резюме документа."""

    processed_doc_id = uuid4()
    root_unit1_id = uuid4()
    root_unit2_id = uuid4()

    # Мок ES клиента
    mock_es_client = MagicMock()
    mock_es_client.search_summaries = AsyncMock(
        side_effect=[
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=root_unit1_id,
                    summarized_object_type="unit",
                    summary_text="Root unit 1 summary",
                    summary_model_name="test-model",
                )
            ],
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=root_unit2_id,
                    summarized_object_type="unit",
                    summary_text="Root unit 2 summary",
                    summary_model_name="test-model",
                )
            ],
        ]
    )

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория документов
    mock_doc_repo = MagicMock()
    mock_doc = MagicMock()
    mock_doc.processed_doc_id = processed_doc_id
    mock_doc_repo.get = AsyncMock(return_value=mock_doc)

    # Мок структурных единиц
    mock_unit1 = MagicMock()
    mock_unit1.unit_id = root_unit1_id
    mock_unit1.parent_unit_id = None

    mock_unit2 = MagicMock()
    mock_unit2.unit_id = root_unit2_id
    mock_unit2.parent_unit_id = None

    mock_structural_unit_repo = MagicMock()
    mock_structural_unit_repo.list_by_document = AsyncMock(return_value=[mock_unit1, mock_unit2])

    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_doc_repo
    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_structural_unit_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/documents/{processed_doc_id}/summary")

        assert response.status_code == 200
        data = response.json()
        assert data["summarized_object_id"] == str(processed_doc_id)
        assert data["summarized_object_type"] == "document"
        assert "Root unit 1 summary" in data["summary_text"]
        assert "Root unit 2 summary" in data["summary_text"]
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio()
async def test_get_document_structure_success(async_client: AsyncClient) -> None:
    """Тест получения структуры документа."""

    processed_doc_id = uuid4()
    root_unit_id = uuid4()
    child_unit_id = uuid4()

    # Мок ES клиента
    mock_es_client = MagicMock()
    mock_es_client.search_summaries = AsyncMock(
        side_effect=[
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=root_unit_id,
                    summarized_object_type="unit",
                    summary_text="Root summary",
                    summary_model_name="test-model",
                )
            ],
            [
                SummaryDocES(
                    summary_id=uuid4(),
                    summarized_object_id=child_unit_id,
                    summarized_object_type="unit",
                    summary_text="Child summary",
                    summary_model_name="test-model",
                )
            ],
        ]
    )

    # Мок сессии БД
    mock_session = MagicMock()

    async def mock_db_session():
        yield mock_session

    # Мок репозитория документов
    mock_doc_repo = MagicMock()
    mock_doc = MagicMock()
    mock_doc.processed_doc_id = processed_doc_id
    mock_doc_repo.get = AsyncMock(return_value=mock_doc)

    # Мок структурных единиц
    mock_root_unit = MagicMock()
    mock_root_unit.unit_id = root_unit_id
    mock_root_unit.parent_unit_id = None
    mock_root_unit.unit_type = "part"
    mock_root_unit.title = "Part 1"
    mock_root_unit.sequence_order = 0

    mock_child_unit = MagicMock()
    mock_child_unit.unit_id = child_unit_id
    mock_child_unit.parent_unit_id = root_unit_id
    mock_child_unit.unit_type = "chapter"
    mock_child_unit.title = "Chapter 1"
    mock_child_unit.sequence_order = 0

    mock_structural_unit_repo = MagicMock()
    mock_structural_unit_repo.list_by_document = AsyncMock(
        return_value=[mock_root_unit, mock_child_unit]
    )

    app.dependency_overrides[get_es_client] = lambda: mock_es_client
    app.dependency_overrides[get_processed_doc_repo] = lambda: mock_doc_repo
    app.dependency_overrides[get_structural_unit_repo] = lambda: mock_structural_unit_repo
    app.dependency_overrides[get_db_session] = mock_db_session

    try:
        response = await async_client.get(f"/api/v1/documents/{processed_doc_id}/structure")

        assert response.status_code == 200
        data = response.json()
        assert data["processed_doc_id"] == str(processed_doc_id)
        assert len(data["structure"]) == 1  # Один корневой узел
        assert data["structure"][0]["unit_id"] == str(root_unit_id)
        assert len(data["structure"][0]["children"]) == 1  # Один дочерний узел
        assert data["structure"][0]["children"][0]["unit_id"] == str(child_unit_id)
    finally:
        app.dependency_overrides.clear()
