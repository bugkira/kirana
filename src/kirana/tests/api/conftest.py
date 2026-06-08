# tests/api/conftest.py

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from kirana.api.main import app
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.session import DatabaseSessionManager, db_session_manager
from kirana.database.qdrant.client import VectorDBClient


@asynccontextmanager
async def _unit_test_db_get_session(self: DatabaseSessionManager):
    """Подмена get_session без реального asyncpg-пула (избегаем «different event loop»)."""
    session = MagicMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.close = AsyncMock()
    yield session


@pytest.fixture()
def es_api_client() -> ElasticsearchClient:
    """Синхронный ES-клиент для API integration (как в database/elastic_search/conftest)."""
    from kirana.config.settings import settings

    if not settings.run_integration_tests:
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 for Elasticsearch integration fixtures.")
    return ElasticsearchClient(hosts=settings.elasticsearch_base_url())


@pytest.fixture(autouse=True)
async def setup_api_dependencies():
    """
    Настраивает зависимости API для тестов.
    Инициализирует глобальные клиенты моками, чтобы избежать 503 ошибок.
    """

    # Сохраняем оригинальные значения из app.state
    original_es = getattr(app.state, "es_client", None)
    original_vector = getattr(app.state, "vector_db_client", None)
    original_embedding = getattr(app.state, "embedding_vectorizer", None)
    original_rag = getattr(app.state, "rag_chain", None)
    original_lightrag = getattr(app.state, "lightrag_client", None)
    # Сохраняем оригинальный delay для Celery task
    import kirana.api.main as main_module

    original_delay = main_module.process_document_task.delay
    # Сохраняем оригинальный Redis client для кэша
    import kirana.core.cache as cache_module

    original_cache_client = cache_module.state.client

    # Создаем моки для внешних сервисов
    mock_es = AsyncMock()
    mock_es.ping = AsyncMock(return_value=True)
    mock_es.search_chunks = AsyncMock(return_value=[])
    mock_es.search_summaries = AsyncMock(return_value=[])
    mock_es.indices = MagicMock()
    mock_es.indices.get_settings = AsyncMock(return_value={})

    mock_vector = AsyncMock()
    mock_vector.ping = AsyncMock(return_value=True)
    mock_vector.close = AsyncMock()

    # Устанавливаем моки в app.state (текущее хранилище зависимостей)
    app.state.es_client = mock_es
    app.state.vector_db_client = mock_vector

    # Мокаем RAG chain, если он нужен
    if original_rag is None:
        mock_rag = AsyncMock()
        mock_rag.ainvoke = AsyncMock(return_value={"result": "", "source_documents": []})
        app.state.rag_chain = mock_rag

    # Мокаем Celery delay, чтобы тесты не ходили в RabbitMQ
    mock_task_result = MagicMock()
    mock_task_result.id = str(uuid4())
    main_module.process_document_task.delay = MagicMock(return_value=mock_task_result)

    # Мокаем Redis кэш, чтобы эндпоинты могли обращаться к cache.* без реального Redis
    mock_cache = AsyncMock()
    mock_cache.get = AsyncMock(return_value=None)
    mock_cache.setex = AsyncMock(return_value=True)
    mock_cache.delete = AsyncMock(return_value=1)

    async def _empty_scan_iter(*_args, **_kwargs):
        if False:  # pragma: no cover
            yield ""

    mock_cache.scan_iter = _empty_scan_iter
    cache_module.state.client = mock_cache

    def _celery_ready_no_broker(checks: dict[str, bool]) -> None:
        checks["celery"] = True

    with (
        patch.object(DatabaseSessionManager, "get_session", _unit_test_db_get_session),
        patch("kirana.api.health._check_celery_ready", side_effect=_celery_ready_no_broker),
    ):
        yield

    # Восстанавливаем оригинальные значения
    app.state.es_client = original_es
    app.state.vector_db_client = original_vector
    app.state.embedding_vectorizer = original_embedding
    app.state.rag_chain = original_rag
    app.state.lightrag_client = original_lightrag
    main_module.process_document_task.delay = original_delay
    cache_module.state.client = original_cache_client


# Удаляем кастомный event_loop, используем дефолтный от pytest-asyncio
# @pytest.fixture(scope="session")
# def event_loop():
#     """Создает event loop для тестов."""
#     loop = asyncio.get_event_loop_policy().new_event_loop()
#     yield loop
#     loop.close()


# Упрощаем test_db_session - не инициализируем БД для unit-тестов с моками
@pytest.fixture()
async def test_db_session() -> None:
    """Фикстура для совместимости (не используется в unit-тестах с моками)."""
    return


@pytest.fixture()
async def async_session(db_session):
    """Алиас для db_session: тесты поиска сущностей (test_entities_search) ожидают имя async_session."""
    yield db_session


@pytest.fixture()
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Создает async клиент для тестирования API."""
    # Сохраняем оригинальные overrides
    original_overrides = app.dependency_overrides.copy()

    # Очищаем overrides перед тестом
    app.dependency_overrides.clear()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    # Восстанавливаем оригинальные overrides
    app.dependency_overrides.clear()
    app.dependency_overrides.update(original_overrides)


@pytest.fixture()
def sync_client() -> TestClient:
    """Создает sync клиент для тестирования API."""
    return TestClient(app)


@pytest.fixture()
async def mock_es_client():
    """Мок для Elasticsearch клиента."""
    # В реальных тестах можно использовать моки или тестовый ES
    return ElasticsearchClient(hosts=["http://localhost:9200"])


@pytest.fixture()
async def mock_qdrant_client():
    """Мок для Qdrant клиента."""
    # В реальных тестах можно использовать моки или тестовый Qdrant
    return VectorDBClient(host="localhost", port=6333)


@pytest.fixture()
def mock_es_client_async():
    """Асинхронный мок для Elasticsearch клиента."""
    mock = AsyncMock(spec=ElasticsearchClient)
    mock.ping = AsyncMock(return_value=True)
    mock.search_chunks = AsyncMock(return_value=[])
    mock.search_summaries = AsyncMock(return_value=[])
    return mock


@pytest.fixture()
def mock_qdrant_client_async():
    """Асинхронный мок для Qdrant клиента."""
    mock = AsyncMock(spec=VectorDBClient)
    mock.ping = AsyncMock(return_value=True)
    mock.close = AsyncMock()
    return mock


@pytest.fixture()
def mock_source_doc_repo():
    """Мок для репозитория исходных документов."""
    from kirana.database.postgres.repositories import SourceDocumentRepository

    return AsyncMock(spec=SourceDocumentRepository)


@pytest.fixture()
def mock_processed_doc_repo():
    """Мок для репозитория обработанных документов."""
    from kirana.database.postgres.repositories import ProcessedDocumentRepository

    return AsyncMock(spec=ProcessedDocumentRepository)


@pytest.fixture()
def mock_chunk_repo():
    """Мок для репозитория чанков."""
    from kirana.database.postgres.repositories import ChunkRepository

    return AsyncMock(spec=ChunkRepository)


@pytest.fixture()
def mock_unit_repo():
    """Мок для репозитория структурных единиц."""
    from kirana.database.postgres.repositories import StructuralUnitRepository

    return AsyncMock(spec=StructuralUnitRepository)


@pytest.fixture()
def sample_document_data(tmp_path):
    """Тестовые данные документа."""
    # Создаем временный файл для теста
    test_file = tmp_path / "test_document.fb2"
    test_file.write_text("<?xml version='1.0'?><FictionBook></FictionBook>")

    return {
        "filepath": str(test_file),
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chunker_strategy": "recursive_character",
    }


@pytest.fixture()
def sample_document_with_embedding(tmp_path):
    """Тестовые данные документа с указанием модели эмбеддингов."""
    # Создаем временный файл для теста
    test_file = tmp_path / "test_document.fb2"
    test_file.write_text("<?xml version='1.0'?><FictionBook></FictionBook>")

    return {
        "filepath": str(test_file),
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chunker_strategy": "recursive_character",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    }


@pytest.fixture()
def sample_source_document():
    """Тестовый объект исходного документа."""
    from datetime import datetime

    from kirana.database import schemas as db_schemas

    doc_id = uuid4()
    return db_schemas.SourceDocumentRead(
        source_id=doc_id,
        filepath="/tmp/test.fb2",
        original_filename="test.fb2",
        original_format="fb2",
        processing_status="completed",
        added_timestamp=datetime.now(),
        error_message=None,
    )


@pytest.fixture()
def sample_search_request():
    """Тестовые данные для поиска."""
    return {
        "query": "машинное обучение",
        "limit": 10,
    }


@pytest.fixture()
def sample_search_results():
    """Тестовые результаты поиска."""
    chunk_id = uuid4()
    doc_id = uuid4()
    source_id = uuid4()
    unit_id = uuid4()

    return [
        (
            str(chunk_id),
            0.95,
            {
                "text_content_original": "Тестовый текст о машинном обучении",
                "processed_doc_id": str(doc_id),
                "source_id": str(source_id),
                "unit_id": str(unit_id),
            },
        )
    ]


@pytest.fixture()
def sample_rag_request():
    """Тестовые данные для RAG запроса."""
    return {
        "query": "Что такое машинное обучение?",
    }


@pytest.fixture()
def sample_rag_response():
    """Тестовый ответ RAG."""
    from langchain_core.documents import Document

    return {
        "result": "Машинное обучение - это подраздел искусственного интеллекта...",
        "source_documents": [
            Document(
                page_content="Тестовый текст",
                metadata={
                    "chunk_id": str(uuid4()),
                    "score": 0.95,
                    "processed_doc_id": str(uuid4()),
                },
            )
        ],
    }


@pytest.fixture()
def sample_summary():
    """Тестовое резюме."""
    from kirana.database.elastic_search.models import SummaryDocES

    return SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=uuid4(),
        summarized_object_type="chunk",
        summary_text="Краткое резюме текста",
        summary_model_name="gpt-4",
    )
