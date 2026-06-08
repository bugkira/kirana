# tests/database/qdrant/test_01_qdrant_client_initial.py

from uuid import uuid4

import pytest

# Импортируем типы qdrant для ассертов
from qdrant_client import models as rest_models

# Импортируем ошибки, если нужно ловить
# Импортируем клиент и модели
from kirana.database.qdrant.client import VectorDBClient
from kirana.database.qdrant.models import VectorPoint


# Используем декоратор pytest.mark.asyncio для асинхронных тестов
@pytest.mark.asyncio()
async def test_get_point_not_found(
    vector_db_client: VectorDBClient, qdrant_test_collection: str
) -> None:
    """Тест: получение несуществующей точки возвращает None."""
    non_existent_id = uuid4()
    result = await vector_db_client.get_point(
        collection_name=qdrant_test_collection, point_id=non_existent_id
    )
    assert result is None


@pytest.mark.asyncio()
async def test_get_payload_not_found(
    vector_db_client: VectorDBClient, qdrant_test_collection: str
) -> None:
    """Тест: получение payload несуществующей точки возвращает None."""
    non_existent_id = uuid4()
    result = await vector_db_client.get_payload(
        collection_name=qdrant_test_collection, point_id=non_existent_id
    )
    assert result is None


@pytest.mark.asyncio()
async def test_search_empty(
    vector_db_client: VectorDBClient,
    qdrant_test_collection: str,
    dummy_vector: list[float],
) -> None:
    """Тест: поиск в пустой коллекции возвращает пустой QueryResponse."""
    result = await vector_db_client.search(
        collection_name=qdrant_test_collection, query_vector=dummy_vector
    )
    from qdrant_client.http import models as rest_models

    assert isinstance(result, rest_models.QueryResponse)
    assert len(result.points) == 0


@pytest.mark.asyncio()
async def test_search_empty_with_filter(
    vector_db_client: VectorDBClient,
    qdrant_test_collection: str,
    dummy_vector: list[float],
) -> None:
    """Тест: поиск с фильтром в пустой коллекции возвращает пустой QueryResponse."""
    test_filter = rest_models.Filter(
        must=[
            rest_models.FieldCondition(
                key="payload.model_name",
                match=rest_models.MatchValue(value="some_model"),
            )
        ]
    )
    result = await vector_db_client.search(
        collection_name=qdrant_test_collection,
        query_vector=dummy_vector,
        query_filter=test_filter,
    )
    from qdrant_client.http import models as rest_models

    assert isinstance(result, rest_models.QueryResponse)
    assert len(result.points) == 0


@pytest.mark.asyncio()
async def test_delete_points_not_found(
    vector_db_client: VectorDBClient, qdrant_test_collection: str
) -> None:
    """Тест: удаление несуществующих точек возвращает True (операция выполнена успешно)."""
    non_existent_ids = [uuid4(), uuid4()]
    result = await vector_db_client.delete_points(
        collection_name=qdrant_test_collection, point_ids=non_existent_ids
    )
    # Qdrant delete не возвращает ошибку, если точки не найдены
    assert result is True


@pytest.mark.asyncio()
async def test_upsert_points_empty_list(
    vector_db_client: VectorDBClient, qdrant_test_collection: str
) -> None:
    """Тест: upsert пустого списка точек возвращает True."""
    result = await vector_db_client.upsert_points(collection_name=qdrant_test_collection, points=[])
    assert result is True


@pytest.mark.asyncio()
async def test_upsert_single_point_success(
    vector_db_client: VectorDBClient,
    qdrant_test_collection: str,
    sample_vector_point: VectorPoint,
) -> None:
    """Тест: upsert одной точки возвращает True."""
    result = await vector_db_client.upsert_points(
        collection_name=qdrant_test_collection, points=[sample_vector_point]
    )
    assert result is True

    # Дополнительная проверка: точка действительно добавилась
    retrieved = await vector_db_client.get_point(
        collection_name=qdrant_test_collection, point_id=sample_vector_point.id
    )
    assert retrieved is not None
    assert str(retrieved.id) == str(sample_vector_point.id)  # Сравниваем строки ID
    assert retrieved.payload == sample_vector_point.payload.model_dump()


@pytest.mark.asyncio()
async def test_ping_qdrant(vector_db_client: VectorDBClient) -> None:
    """Тест: проверка работоспособности метода ping."""
    # Предполагаем, что Qdrant запущен, т.к. фикстура клиента прошла
    result = await vector_db_client.ping()
    assert result is True
