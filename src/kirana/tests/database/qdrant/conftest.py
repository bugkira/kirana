# tests/database/qdrant/conftest.py

import asyncio
import random
from collections.abc import AsyncGenerator
from uuid import uuid4

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as rest_models
from qdrant_client.http.exceptions import UnexpectedResponse

# Импортируем наш клиент-обертку
from kirana.database.qdrant.client import VectorDBClient

# Импортируем наши модели Payload и Point
from kirana.config.settings import settings
from kirana.database.qdrant.models import ChunkPayload, VectorPoint

# Эти тесты требуют запущенного Qdrant.
if not settings.run_integration_tests:
    pytest.skip(
        "Database integration tests require external services. Set RUN_INTEGRATION_TESTS=1 to enable.",
        allow_module_level=True,
    )

# --- Параметры тестов ---
TEST_COLLECTION_PREFIX = "test_kirana_"
DEFAULT_VECTOR_SIZE = 10  # Маленький размер для тестов
DEFAULT_DISTANCE = rest_models.Distance.COSINE


# --- Базовые фикстуры (URL, низкоуровневый клиент) ---
# event_loop фикстура определена в корневом conftest.py


@pytest.fixture(scope="session")
def qdrant_test_host() -> str:
    """Хост Qdrant из settings."""
    return settings.qdrant_host


@pytest.fixture(scope="session")
def qdrant_test_port() -> int:
    """Порт Qdrant из settings."""
    return settings.qdrant_port


# Важно: Используем event_loop из tests/conftest.py (scope="session")


@pytest_asyncio.fixture(scope="session")
async def qdrant_raw_client(
    qdrant_test_host: str, qdrant_test_port: int
) -> AsyncGenerator[AsyncQdrantClient, None]:
    """
    Создает и закрывает 'сырой' AsyncQdrantClient для всей тестовой сессии.
    Проверяет соединение при старте.
    """
    client = AsyncQdrantClient(
        host=qdrant_test_host,
        port=qdrant_test_port,
        timeout=10,
    )
    connected = False
    try:
        # Пытаемся выполнить простую операцию для проверки
        await client.get_collections()
        connected = True
    except UnexpectedResponse:
        pass

    if not connected:
        await client.close()
        pytest.fail(
            "Не удалось подключиться к Qdrant. Тесты не могут быть выполнены.",
            pytrace=False,
        )

    yield client

    # Закрытие после всех тестов сессии
    await client.close()


# --- Фикстура для Управления Коллекцией на Время Теста ---


@pytest_asyncio.fixture()
async def qdrant_test_collection(
    qdrant_raw_client: AsyncQdrantClient,
) -> AsyncGenerator[str, None]:
    """
    Function-scoped фикстура: создает уникальную временную коллекцию
    перед каждым тестом и удаляет ее после.
    """
    collection_name = f"{TEST_COLLECTION_PREFIX}{uuid4().hex[:8]}"  # Уникальное имя
    try:
        await qdrant_raw_client.create_collection(
            collection_name=collection_name,
            vectors_config=rest_models.VectorParams(
                size=DEFAULT_VECTOR_SIZE, distance=DEFAULT_DISTANCE
            ),
        )
        yield collection_name  # Передаем имя коллекции в тест

    finally:
        # Гарантированное удаление коллекции после теста
        try:
            # Ждем немного перед удалением, если Qdrant не успевает
            await asyncio.sleep(0.05)
            await qdrant_raw_client.delete_collection(collection_name=collection_name, timeout=5)
        except UnexpectedResponse:
            pass


# --- Фикстура для Нашего Клиента-Обертки ---


@pytest.fixture()
def vector_db_client(qdrant_test_host: str, qdrant_test_port: int) -> VectorDBClient:
    """
    Предоставляет экземпляр нашей обертки VectorDBClient,
    настроенный на тестовый Qdrant.
    """
    # Передаем параметры подключения
    return VectorDBClient(host=qdrant_test_host, port=qdrant_test_port)


# --- Вспомогательные Фикстуры для Данных (если нужно) ---


@pytest.fixture()
def dummy_vector() -> list[float]:
    """Создает случайный вектор нужной размерности."""
    return [random.random() for _ in range(DEFAULT_VECTOR_SIZE)]  # noqa: S311


@pytest.fixture()
def sample_chunk_payload() -> ChunkPayload:
    """Создает пример payload для чанка."""
    return ChunkPayload(
        object_type="chunk",
        chunk_id=uuid4(),
        source_id=uuid4(),
        model_name="test_model_v1",
        text="",
        document_id=None,
        unit_id=None,
        sequence_order_in_unit=None,
        entity_ids=[],
    )


@pytest.fixture()
def sample_vector_point(
    dummy_vector: list[float], sample_chunk_payload: ChunkPayload
) -> VectorPoint:
    """Создает пример VectorPoint для чанка."""
    return VectorPoint(
        id=sample_chunk_payload.chunk_id,
        vector=dummy_vector,
        payload=sample_chunk_payload,
    )
