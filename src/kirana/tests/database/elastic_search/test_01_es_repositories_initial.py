# tests/database/elasticsearch/test_01_es_repositories_initial.py

from uuid import uuid4

import pytest

# Импортируем наш клиент ES из фикстуры conftest.py
# (фикстура `es_api_client` предоставит экземпляр)
from kirana.database.elastic_search.client import ElasticsearchClient

# Нам также нужны Pydantic модели для создания тестовых данных
from kirana.database.elastic_search.models import ChunkDocES, SummaryDocES


@pytest.mark.asyncio()
async def test_get_chunk_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: получение несуществующего чанка возвращает None."""
    non_existent_id = uuid4()
    result = await es_api_client.get_chunk(chunk_id=non_existent_id)
    assert result is None


@pytest.mark.asyncio()
async def test_get_chunk_text_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: получение текста несуществующего чанка возвращает None."""
    non_existent_id = uuid4()
    result = await es_api_client.get_chunk_text(chunk_id=non_existent_id)
    assert result is None


@pytest.mark.asyncio()
async def test_get_chunk_texts_bulk_empty(es_api_client: ElasticsearchClient) -> None:
    """Тест: bulk-получение текстов для пустого списка возвращает пустой словарь."""
    result = await es_api_client.get_chunk_texts_bulk(chunk_ids=[])
    assert result == {}


@pytest.mark.asyncio()
async def test_get_chunk_texts_bulk_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: bulk-получение текстов для несуществующих id возвращает пустой словарь."""
    result = await es_api_client.get_chunk_texts_bulk(
        chunk_ids=[uuid4(), uuid4()],
    )
    assert result == {}


@pytest.mark.asyncio()
async def test_search_chunks_empty(es_api_client: ElasticsearchClient) -> None:
    """Тест: поиск чанков в пустом индексе возвращает пустой список."""
    result = await es_api_client.search_chunks(query="any query")
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_search_chunks_empty_with_filter(
    es_api_client: ElasticsearchClient,
) -> None:
    """Тест: поиск чанков с фильтром в пустом индексе возвращает пустой список."""
    filter_data = {"processed_doc_id": str(uuid4())}  # Фильтр по несуществующему документу
    result = await es_api_client.search_chunks(query="any query", filter_metadata=filter_data)
    assert isinstance(result, list)
    assert len(result) == 0


@pytest.mark.asyncio()
async def test_delete_chunk_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: удаление несуществующего чанка возвращает True."""
    non_existent_id = uuid4()
    result = await es_api_client.delete_chunk(chunk_id=non_existent_id)
    assert result is True


@pytest.mark.asyncio()
async def test_index_chunk_success(es_api_client: ElasticsearchClient) -> None:
    """Тест: индексация одного чанка возвращает True."""
    chunk_data = ChunkDocES(
        chunk_id=uuid4(),
        unit_id=uuid4(),
        processed_doc_id=uuid4(),
        source_id=uuid4(),
        text_content_original="This is a test chunk.",
        sequence_order_in_unit=1,
    )
    result = await es_api_client.index_chunk(chunk_doc=chunk_data)
    assert result is True
    # Дополнительно можно проверить, что get_chunk теперь его находит


@pytest.mark.asyncio()
async def test_bulk_index_chunks_empty_list(es_api_client: ElasticsearchClient) -> None:
    """Тест: bulk-индексация пустого списка возвращает True."""
    result = await es_api_client.bulk_index_chunks(chunk_docs=[])
    assert result is True


# --- Аналогичные тесты для summaries ---


@pytest.mark.asyncio()
async def test_get_summary_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: получение несуществующего резюме возвращает None."""
    non_existent_id = uuid4()
    result = await es_api_client.get_summary(summary_id=non_existent_id)
    assert result is None


@pytest.mark.asyncio()
async def test_delete_summary_not_found(es_api_client: ElasticsearchClient) -> None:
    """Тест: удаление несуществующего резюме возвращает False."""
    non_existent_id = uuid4()
    result = await es_api_client.delete_summary(summary_id=non_existent_id)
    assert result is False


@pytest.mark.asyncio()
async def test_index_summary_success(es_api_client: ElasticsearchClient) -> None:
    """Тест: индексация одного резюме возвращает True."""
    summary_data = SummaryDocES(
        summary_id=uuid4(),
        summarized_object_id=uuid4(),
        summarized_object_type="chunk",
        summary_text="This is a test summary.",
    )
    result = await es_api_client.index_summary(summary_doc=summary_data)
    assert result is True
