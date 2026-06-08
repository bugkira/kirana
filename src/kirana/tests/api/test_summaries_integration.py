# tests/api/test_summaries_integration.py

"""
Интеграционные тесты для endpoints summaries.

Используют реальные БД (тестовые), но с моками LLM для экономии запросов.
"""

import pytest

from kirana.config.settings import settings

pytestmark = pytest.mark.skipif(
    not settings.run_integration_tests,
    reason="Integration tests require external services (DB/Elasticsearch). Set RUN_INTEGRATION_TESTS=1 to enable.",
)
from uuid import uuid4

from httpx import AsyncClient
from kirana.api.main import (
    app,
    get_chunk_repo,
    get_db_session,
    get_es_client,
    get_processed_doc_repo,
    get_structural_unit_repo,
)
from kirana.database import schemas as db_schemas
from kirana.database.elastic_search.client import SUMMARY_INDEX
from kirana.database.elastic_search.models import SummaryDocES


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_get_chunk_summary_integration(
    async_client: AsyncClient,
    db_session,
    es_api_client,  # Фикстура из tests/database/elastic_search/conftest.py
) -> None:
    """Интеграционный тест получения резюме чанка с реальными БД."""

    # Создаем тестовые данные в БД
    from kirana.database.postgres.repositories import (
        ChunkRepository,
        ProcessedDocumentRepository,
        SourceDocumentRepository,
        StructuralUnitRepository,
    )

    source_doc_repo = SourceDocumentRepository(session=db_session)
    processed_doc_repo = ProcessedDocumentRepository(session=db_session)
    unit_repo = StructuralUnitRepository(session=db_session)
    chunk_repo = ChunkRepository(session=db_session)

    # Создаем исходный документ
    source_doc = await source_doc_repo.create(
        doc_in=db_schemas.SourceDocumentCreate(
            filepath="/test/integration_test.fb2",
            original_filename="integration_test.fb2",
            original_format="fb2",
        )
    )

    # Создаем обработанный документ
    processed_doc = await processed_doc_repo.create(
        doc_in=db_schemas.ProcessedDocumentCreate(
            source_id=source_doc.source_id,
            title="Integration test document",
        )
    )

    # Создаем структурную единицу
    unit = await unit_repo.create(
        unit_in=db_schemas.StructuralUnitCreate(
            processed_doc_id=processed_doc.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
            title="Test Chapter",
        )
    )

    # Создаем чанк
    chunk = await chunk_repo.create(
        chunk_in=db_schemas.ChunkCreate(
            processed_doc_id=processed_doc.processed_doc_id,
            unit_id=unit.unit_id,
            sequence_order_in_unit=0,
        )
    )

    # Создаем резюме в Elasticsearch
    summary_id = uuid4()
    summary_doc = SummaryDocES(
        summary_id=summary_id,
        summarized_object_id=chunk.chunk_id,
        summarized_object_type="chunk",
        summary_text="Integration test chunk summary",
        summary_model_name="test-model",
    )

    await es_api_client.index_summary(summary_doc=summary_doc)
    await es_api_client.client.indices.refresh(index=SUMMARY_INDEX)

    # Используем реальные зависимости
    async def _override_db():
        yield db_session

    app.dependency_overrides[get_es_client] = lambda: es_api_client
    app.dependency_overrides[get_chunk_repo] = lambda: chunk_repo
    app.dependency_overrides[get_db_session] = _override_db

    try:
        import asyncio

        await asyncio.sleep(0.1)

        response = await async_client.get(f"/api/v1/chunks/{chunk.chunk_id}/summary")

        assert response.status_code == 200
        data = response.json()
        assert data["summarized_object_id"] == str(chunk.chunk_id)
        assert data["summarized_object_type"] == "chunk"
        assert data["summary_text"] == "Integration test chunk summary"
    finally:
        app.dependency_overrides.clear()
        # Очистка тестовых данных
        await es_api_client.delete_summary(summary_id=summary_id)


@pytest.mark.asyncio()
@pytest.mark.integration()
async def test_get_document_structure_integration(
    async_client: AsyncClient,
    db_session,
    es_api_client,
) -> None:
    """Интеграционный тест получения структуры документа с реальными БД."""

    from kirana.database.postgres.repositories import (
        ProcessedDocumentRepository,
        SourceDocumentRepository,
        StructuralUnitRepository,
    )

    source_doc_repo = SourceDocumentRepository(session=db_session)
    processed_doc_repo = ProcessedDocumentRepository(session=db_session)
    unit_repo = StructuralUnitRepository(session=db_session)

    # Создаем исходный документ
    source_doc = await source_doc_repo.create(
        doc_in=db_schemas.SourceDocumentCreate(
            filepath="/test/structure_test.fb2",
            original_filename="structure_test.fb2",
            original_format="fb2",
        )
    )

    # Создаем обработанный документ
    processed_doc = await processed_doc_repo.create(
        doc_in=db_schemas.ProcessedDocumentCreate(
            source_id=source_doc.source_id,
            title="Integration test document",
        )
    )

    # Создаем структурные единицы (родитель и ребенок)
    root_unit = await unit_repo.create(
        unit_in=db_schemas.StructuralUnitCreate(
            processed_doc_id=processed_doc.processed_doc_id,
            unit_type="part",
            sequence_order=0,
            title="Part 1",
        )
    )

    child_unit = await unit_repo.create(
        unit_in=db_schemas.StructuralUnitCreate(
            processed_doc_id=processed_doc.processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
            title="Chapter 1",
            parent_unit_id=root_unit.unit_id,
        )
    )

    # Создаем резюме в Elasticsearch
    root_summary = SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=root_unit.unit_id,
        summarized_object_type="unit",
        summary_text="Root unit summary",
        summary_model_name="test-model",
    )

    child_summary = SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=child_unit.unit_id,
        summarized_object_type="unit",
        summary_text="Child unit summary",
        summary_model_name="test-model",
    )

    # Используем метод index_summary через клиент
    await es_api_client.index_summary(summary_doc=root_summary)
    await es_api_client.index_summary(summary_doc=child_summary)
    await es_api_client.client.indices.refresh(index=SUMMARY_INDEX)

    # Используем реальные зависимости
    async def _override_db():
        yield db_session

    app.dependency_overrides[get_es_client] = lambda: es_api_client
    app.dependency_overrides[get_processed_doc_repo] = lambda: processed_doc_repo
    app.dependency_overrides[get_structural_unit_repo] = lambda: unit_repo
    app.dependency_overrides[get_db_session] = _override_db

    try:
        import asyncio

        await asyncio.sleep(0.1)

        response = await async_client.get(
            f"/api/v1/documents/{processed_doc.processed_doc_id}/structure"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["processed_doc_id"] == str(processed_doc.processed_doc_id)
        assert len(data["structure"]) == 1  # Один корневой узел
        assert data["structure"][0]["unit_id"] == str(root_unit.unit_id)
        assert len(data["structure"][0]["children"]) == 1  # Один дочерний узел
        assert data["structure"][0]["children"][0]["unit_id"] == str(child_unit.unit_id)
        # Проверяем наличие резюме
        assert data["structure"][0]["summary"] is not None
        assert data["structure"][0]["summary"]["summary_text"] == "Root unit summary"
    finally:
        app.dependency_overrides.clear()
        # Очистка тестовых данных
        await es_api_client.delete_summary(summary_id=root_summary.summary_id)
        await es_api_client.delete_summary(summary_id=child_summary.summary_id)
