# tests/api/test_entities_search.py

"""Функциональные тесты для поиска сущностей через API.

Требуют запущенную тестовую БД с таблицами (DDL в test_engine при RUN_INTEGRATION_TESTS=1).
Помечены как integration — по умолчанию пропускаются; запуск: RUN_INTEGRATION_TESTS=1 pytest -m integration.
"""

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from kirana.api.main import app, get_db_session
from kirana.database.postgres import models
from sqlalchemy.ext.asyncio import AsyncSession


async def _seed_source_processed_unit_chunk(
    session: AsyncSession,
    *,
    processed_doc_id,
    unit_id,
    chunk_id,
) -> None:
    source_id = uuid4()
    session.add(
        models.SourceDocument(
            source_id=source_id,
            filepath="/tmp/entities_search.fb2",
            original_filename="entities_search.fb2",
            original_format="fb2",
        )
    )
    session.add(
        models.ProcessedDocument(
            processed_doc_id=processed_doc_id,
            source_id=source_id,
            title="entities search",
        )
    )
    session.add(
        models.StructuralUnit(
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            unit_type="chapter",
            sequence_order=0,
        )
    )
    session.add(
        models.Chunk(
            chunk_id=chunk_id,
            unit_id=unit_id,
            processed_doc_id=processed_doc_id,
            sequence_order_in_unit=0,
        )
    )


@pytest.fixture()
async def entities_async_client() -> AsyncClient:
    """Async HTTP-клиент: TestClient внутри async-теста ломает asyncpg (другой loop)."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture()
def override_db_session(async_session: AsyncSession):
    """Подменяет get_db_session на сессию теста, чтобы API видел данные из теста."""
    async def _gen():
        yield async_session

    app.dependency_overrides[get_db_session] = _gen
    yield
    app.dependency_overrides.pop(get_db_session, None)


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_search_entities_by_text(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест поиска сущностей по имени."""
    # Создаем тестовые данные
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    mention = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Воланд",
        entity_type="персонаж",
        confidence_score=0.95,
    )
    async_session.add(mention)
    await async_session.commit()

    # Выполняем поиск
    response = await entities_async_client.post(
        "/api/v1/entities/search",
        json={"entity_text": "Воланд", "limit": 10},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
    assert len(data["results"]) >= 1
    assert any(r["entity_text"] == "Воланд" for r in data["results"])


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_search_entities_by_type(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест фильтрации сущностей по типу."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    # Создаем сущности разных типов
    mention1 = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Воланд",
        entity_type="персонаж",
    )
    mention2 = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Москва",
        entity_type="локация",
    )
    async_session.add(mention1)
    async_session.add(mention2)
    await async_session.commit()

    # Ищем только персонажей
    response = await entities_async_client.post(
        "/api/v1/entities/search",
        json={"entity_type": "персонаж", "limit": 10},
    )

    assert response.status_code == 200
    data = response.json()
    assert all(r["entity_type"] == "персонаж" for r in data["results"])


@pytest.mark.asyncio()
@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_search_entities_combined_filters(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест комбинированных фильтров."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    mention = models.NamedEntityMention(
        chunk_id=chunk_id,
        entity_text="Воланд",
        entity_type="персонаж",
    )
    async_session.add(mention)
    await async_session.commit()

    # Комбинированный поиск
    response = await entities_async_client.post(
        "/api/v1/entities/search",
        json={
            "entity_text": "Воланд",
            "entity_type": "персонаж",
            "processed_doc_id": str(processed_doc_id),
            "limit": 10,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_search_entities_pagination(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест пагинации результатов."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    # Создаем несколько сущностей
    for i in range(5):
        mention = models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text=f"Entity_{i}",
            entity_type="персонаж",
        )
        async_session.add(mention)

    await async_session.commit()

    # Первая страница
    response1 = await entities_async_client.post(
        "/api/v1/entities/search",
        json={"limit": 2, "skip": 0},
    )

    assert response1.status_code == 200
    data1 = response1.json()
    assert len(data1["results"]) == 2

    # Вторая страница
    response2 = await entities_async_client.post(
        "/api/v1/entities/search",
        json={"limit": 2, "skip": 2},
    )

    assert response2.status_code == 200
    data2 = response2.json()
    assert len(data2["results"]) == 2

    # Результаты должны быть разными
    ids1 = {r["mention_id"] for r in data1["results"]}
    ids2 = {r["mention_id"] for r in data2["results"]}
    assert ids1.isdisjoint(ids2)


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_get_entity_types(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест получения списка типов сущностей."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    # Создаем сущности разных типов
    entity_types = ["персонаж", "локация", "организация"]
    for entity_type in entity_types:
        mention = models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text=f"Entity_{entity_type}",
            entity_type=entity_type,
        )
        async_session.add(mention)

    await async_session.commit()

    response = await entities_async_client.get("/api/v1/entities/types")

    assert response.status_code == 200
    types = response.json()
    assert isinstance(types, list)
    assert len(types) >= 3
    for entity_type in entity_types:
        assert entity_type in types


@pytest.mark.integration()
@pytest.mark.asyncio()
async def test_get_unit_entities(
    async_session: AsyncSession,
    entities_async_client: AsyncClient,
    override_db_session: None,
) -> None:
    """Тест получения агрегированных сущностей единицы."""
    processed_doc_id = uuid4()
    unit_id = uuid4()
    chunk_id = uuid4()

    await _seed_source_processed_unit_chunk(
        async_session,
        processed_doc_id=processed_doc_id,
        unit_id=unit_id,
        chunk_id=chunk_id,
    )

    # Создаем несколько упоминаний одной сущности
    for _ in range(3):
        mention = models.NamedEntityMention(
            chunk_id=chunk_id,
            entity_text="Воланд",
            entity_type="персонаж",
            confidence_score=0.95,
        )
        async_session.add(mention)

    await async_session.commit()

    response = await entities_async_client.get(f"/api/v1/units/{unit_id}/entities")

    assert response.status_code == 200
    entities = response.json()
    assert isinstance(entities, list)
    assert len(entities) == 1
    assert entities[0]["entity_text"] == "Воланд"
    assert entities[0]["mention_count"] == 3
