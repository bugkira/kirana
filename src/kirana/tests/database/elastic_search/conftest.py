# tests/database/elasticsearch/conftest.py

import asyncio
import logging
import warnings
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from elasticsearch import ApiError, AsyncElasticsearch, TransportError

from kirana.config.settings import settings

# Эти тесты требуют запущенного Elasticsearch.
if not settings.run_integration_tests:
    pytest.skip(
        "Database integration tests require external services. Set RUN_INTEGRATION_TESTS=1 to enable.",
        allow_module_level=True,
    )

# --- Импортируем наши клиентские обертки и кастомные исключения ---
# Прямой импорт клиента и моделей ES для управления индексами и данными
from kirana.database.elastic_search.client import (
    CHUNK_INDEX,
    CHUNKS_INDEX_PROPERTIES,
    SUMMARY_INDEX,
    ElasticsearchClient,
)

logger = logging.getLogger(__name__)

warnings.warn(
    "Интеграционные тесты Elasticsearch очищают индексы перед каждым тестом "
    f"(delete_by_query по «{CHUNK_INDEX}» и «{SUMMARY_INDEX}»). "
    "Не используйте тот же экземпляр ES, что и живой docker-compose стенд: "
    "в PG и Qdrant данные останутся, а чанки в ES будут стёрты.",
    UserWarning,
    stacklevel=1,
)

# Маппинг чанков совпадает с production (kirana.database.elastic_search.client).
CHUNK_INDEX_MAPPING = {"properties": dict(CHUNKS_INDEX_PROPERTIES)}

SUMMARY_INDEX_MAPPING = {
    "properties": {
        "summary_id": {"type": "keyword"},
        "summarized_object_id": {"type": "keyword"},
        "summarized_object_type": {"type": "keyword"},
        "summary_text": {"type": "text", "analyzer": "standard"},
        "summary_model_name": {"type": "keyword", "index": False},
    }
}


# --- Фикстуры Pytest ---
# event_loop фикстура определена в корневом conftest.py


@pytest.fixture(scope="session")
def es_test_url() -> str:
    """URL Elasticsearch из settings (ELASTICSEARCH_URL или elasticsearch_hosts)."""
    return settings.elasticsearch_base_url()


@pytest_asyncio.fixture(scope="session")
async def es_client_session_scoped(
    es_test_url: str,
) -> AsyncGenerator[AsyncElasticsearch, None]:
    """Создает и закрывает AsyncElasticsearch клиент для сессии."""
    client = AsyncElasticsearch(
        hosts=[es_test_url],
        retry_on_timeout=True,
        max_retries=1,  # Меньше ретраев для тестов
    )
    # --- Проверка соединения перед началом тестов ---
    connected = False
    for _attempt in range(3):  # Попробуем несколько раз
        try:
            if await client.ping():
                connected = True
                break
            else:
                await asyncio.sleep(0.1)  # Небольшая пауза
        except TransportError:
            await asyncio.sleep(0.1)

    if not connected:
        # Если не смогли подключиться, нет смысла продолжать тесты
        await client.close()  # Закрываем клиент перед ошибкой
        pytest.fail(
            "Не удалось подключиться к Elasticsearch. Тесты не могут быть выполнены.",
            pytrace=False,
        )

    yield client

    # --- Очистка после всех тестов сессии ---
    await client.close()


@pytest_asyncio.fixture(scope="session", autouse=True)
async def manage_es_indices(
    es_client_session_scoped: AsyncElasticsearch,
) -> AsyncGenerator[None, None]:
    """
    Session-scoped фикстура: создает индексы с маппингом перед тестами сессии
    и удаляет их после.
    """
    client = es_client_session_scoped
    indices_to_manage = {
        CHUNK_INDEX: CHUNK_INDEX_MAPPING,
        SUMMARY_INDEX: SUMMARY_INDEX_MAPPING,
        # Добавьте другие индексы при необходимости
    }
    indices_created = []

    for index_name, mapping in indices_to_manage.items():
        try:
            exists = await client.indices.exists(index=index_name)
            if not exists:
                await client.indices.create(index=index_name, mappings=mapping)
                if await client.indices.exists(index=index_name):
                    pass
                else:
                    pytest.fail(
                        f"Не удалось создать/найти индекс '{index_name}' после попытки создания.",
                        pytrace=False,
                    )
            else:
                logger.info("Индекс '%s' уже существует.", index_name)
            indices_created.append(index_name)
        except ApiError as e:
            # Иногда create может вернуть ошибку даже с ignore=[400] (e.g., server error)
            pytest.fail(
                f"Ошибка API ES при создании/проверке индекса '{index_name}': {e}",
                pytrace=False,
            )
        except TransportError as e:
            pytest.fail(
                f"Ошибка транспорта ES при создании/проверке индекса '{index_name}': {e}",
                pytrace=False,
            )

    yield  # Запуск тестов сессии

    # --- Удаление индексов после тестов сессии ---
    deleted_indices = []
    failed_to_delete = []
    # Удаляем только те, что успешно создали (или существовали)
    for index_name in indices_created:
        try:
            # ignore=[400, 404] - не падать, если индекс уже удален или др. ошибка
            await client.indices.delete(index=index_name, ignore_unavailable=True)
            deleted_indices.append(index_name)
            logger.debug("Индекс '%s' удален.", index_name)
        except TransportError as e:
            failed_to_delete.append(index_name)
            logger.info("Не удалось удалить индекс '%s': %s", index_name, e)

    if failed_to_delete:
        warnings.warn(
            f"Не удалось удалить тестовые ES индексы: {', '.join(failed_to_delete)}",
            RuntimeWarning,
            stacklevel=2,
        )


@pytest_asyncio.fixture(scope="function", autouse=True)
async def clean_es_indices(es_client_session_scoped: AsyncElasticsearch) -> None:
    """
    Function-scoped фикстура: удаляет ВСЕ документы из управляемых индексов
    ПЕРЕД каждым тестом.
    """
    client = es_client_session_scoped
    indices_to_clean = [CHUNK_INDEX, SUMMARY_INDEX]  # Добавьте другие при необходимости

    try:
        # Удаляем все документы
        await client.delete_by_query(
            index=indices_to_clean,
            body={"query": {"match_all": {}}},
            refresh=True,  # Сразу применяем изменения
            ignore_unavailable=True,  # Не падать, если индекса нет
            conflicts="proceed",  # Продолжать при конфликтах версий (маловероятно при match_all)
        )
        logger.debug("Документы в индексах %s очищены.", indices_to_clean)

    except TransportError as e:
        # Ошибка транспорта при очистке - серьезная проблема
        pytest.fail(
            f"Ошибка транспорта ES при очистке индексов {indices_to_clean}: {e}",
            pytrace=False,
        )
    except ApiError as e:
        pytest.fail(f"Ошибка API ES при очистке индексов {indices_to_clean}: {e}", pytrace=False)


@pytest.fixture()
def es_api_client(es_test_url: str) -> ElasticsearchClient:
    """
    Предоставляет экземпляр нашей обертки ElasticsearchClient
    для использования в тестах.
    """
    # Создаем новый клиент для каждого теста (можно сделать session-scoped, если уверены в stateless)
    return ElasticsearchClient(hosts=es_test_url)
