# src/kirana/database/elasticsearch/client.py

import asyncio
import logging
from itertools import starmap
from typing import Any
from uuid import UUID

from elasticsearch import (
    ApiError,  # Ошибки API Elasticsearch (HTTP >= 400)
    AsyncElasticsearch,
    NotFoundError,  # Наследник ApiError (404)
    RequestError,
    TransportError,  # Общие транспортные ошибки
)
from elasticsearch.helpers import async_bulk
from pydantic import ValidationError

# Импортируем retry логику
from kirana.config.settings import settings
from kirana.core.retry import retry_elasticsearch

# Импортируем кастомные исключения
from kirana.database.exceptions import DatabaseError

# Импортируем внутренние модели для type hinting и работы
from .models import ChunkDocES, EntityDocES, StructuralUnitDocES, SummaryDocES

logger = logging.getLogger(__name__)


def _elasticsearch_hosts_are_plain_http(hosts: list[str] | None) -> bool:
    """У elasticsearch-py 8+ нельзя передавать verify_certs/ca_certs вместе со схемой http://."""
    if not hosts:
        return False
    return all(str(h).strip().lower().startswith("http://") for h in hosts)

# Имена наших индексов
CHUNK_INDEX = "chunks"
SUMMARY_INDEX = "summaries"
STRUCTURAL_UNIT_INDEX = "structural_units_text"  # Если используется
ENTITY_INDEX = "entities"

# Полный маппинг для нового индекса chunks (UUID — keyword; см. ensure_chunks_index_mapping).
CHUNKS_INDEX_PROPERTIES: dict[str, Any] = {
    "chunk_id": {"type": "keyword"},
    "unit_id": {"type": "keyword"},
    "processed_doc_id": {"type": "keyword"},
    "source_id": {"type": "keyword"},
    "text_content_original": {"type": "text", "analyzer": "standard"},
    "text_content_resolved": {"type": "text", "analyzer": "standard"},
    "sequence_order_in_unit": {"type": "integer"},
    "chunking_method": {"type": "keyword"},
    "token_count": {"type": "integer", "index": False},
    "detected_language": {"type": "keyword"},
    "entity_ids": {"type": "keyword"},
}


def es_chunk_source_id_filter_clause(source_id: str) -> dict[str, Any]:
    """Фильтр по одному source_id: совместимость с dynamic mapping (text + .keyword)."""
    sid = str(source_id)
    return {
        "bool": {
            "should": [
                {"term": {"source_id": sid}},
                {"term": {"source_id.keyword": sid}},
            ],
            "minimum_should_match": 1,
        },
    }


def es_chunk_source_ids_filter_clause(source_ids: list[str]) -> dict[str, Any]:
    """Фильтр по нескольким source_id (цикл/серия): term на keyword и на .keyword."""
    ids = [str(x) for x in source_ids]
    return {
        "bool": {
            "should": [
                {"terms": {"source_id": ids}},
                {"terms": {"source_id.keyword": ids}},
            ],
            "minimum_should_match": 1,
        },
    }


def _chunk_bulk_size() -> int:
    return max(1, settings.kirana_es_chunk_bulk_size)


def _chunk_bulk_batch_retries() -> int:
    return max(1, settings.kirana_es_chunk_bulk_retries)


def _chunk_bulk_min_wait_sec() -> float:
    return settings.kirana_es_chunk_bulk_min_wait_sec


def _chunk_bulk_max_wait_sec() -> float:
    return settings.kirana_es_chunk_bulk_max_wait_sec


def _chunk_bulk_inter_batch_sleep_sec() -> float:
    return settings.kirana_es_chunk_bulk_inter_batch_sleep_sec


def _format_first_bulk_chunk_error(errors_result: list[Any]) -> str:  # noqa: PLR0911
    """Краткое описание первой ошибки item-level из ответа bulk."""
    if not errors_result:
        return "bulk reported errors but list was empty"
    err0 = errors_result[0]
    if not isinstance(err0, dict):
        return str(err0)
    for payload in err0.values():
        if not isinstance(payload, dict):
            return str(payload)
        status = payload.get("status")
        err = payload.get("error")
        if isinstance(err, dict):
            return f"HTTP {status} {err.get('type', '?')}: {err.get('reason', err)!s}"
        return f"HTTP {status}: {err!s}"
    return str(err0)


def _bulk_chunk_errors_all_retryable_http(errors_result: list[Any]) -> bool:  # noqa: PLR0911
    """True, если у всех item-ошибок статус 429 или 503 (можно повторить весь батч)."""
    if not errors_result:
        return False
    for item in errors_result:
        if not isinstance(item, dict):
            return False
        for payload in item.values():
            if not isinstance(payload, dict):
                return False
            st = payload.get("status")
            if st not in (429, 503):
                return False
    return True


def _es_transport_retryable(e: TransportError) -> bool:
    st = getattr(e, "status_code", None)
    if st in (429, 503):
        return True
    meta = getattr(e, "meta", None)
    if meta is not None and getattr(meta, "status", None) in (429, 503):
        return True
    # Таймауты/разрывы соединения (особенно на старте ES) тоже обычно transient.
    name = e.__class__.__name__
    if name in ("ConnectionTimeout", "ConnectTimeout", "ConnectionError", "ConnectError"):
        return True
    cause = getattr(e, "__cause__", None)
    if cause is not None and cause.__class__.__name__ in (
        "TimeoutError",
        "ConnectionTimeout",
        "ConnectTimeout",
        "ConnectionError",
        "ConnectError",
    ):
        return True
    return False


def _es_api_retryable(e: ApiError) -> bool:
    meta = getattr(e, "meta", None)
    status = getattr(meta, "status", None) if meta is not None else None
    return status in (429, 503)


class ElasticsearchClient:  # pylint: disable=too-many-public-methods
    """Асинхронный клиент для взаимодействия с Elasticsearch,
    специализированный для индексов системы Kirana."""

    _client: AsyncElasticsearch | None = None
    _hosts: list[str] | None = None
    _api_key: str | None = None
    _username: str | None = None
    _password: str | None = None
    _verify_certs: bool = True
    _ca_certs: str | None = None
    _timeout: int = 30
    _max_retries: int = 3

    # --- Управление Клиентом ---

    def __init__(  # noqa: PLR0913
        self,
        hosts: list[str] | str | None = None,
        *,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        verify_certs: bool = True,
        ca_certs: str | None = None,
        timeout: int = 30,
        max_retries: int = 3,
    ):
        """Инициализация клиента Elasticsearch.

        Клиент создается лениво.
        """
        if isinstance(hosts, str):
            self._hosts = [hosts]
        elif isinstance(hosts, list):
            self._hosts = hosts
        else:
            self._hosts = None  # Будет пытаться подключиться к localhost:9200 по умолчанию
        self._api_key = api_key
        self._username = username
        self._password = password
        self._verify_certs = verify_certs
        self._ca_certs = ca_certs
        self._timeout = timeout
        self._max_retries = max_retries

        if not self._hosts:
            logger.warning(
                "Хосты Elasticsearch не заданы явно, используется значение по умолчанию клиента.",
            )

        # Экземпляр клиента _client создается при первом обращении к self.client

    @property
    def client(self) -> AsyncElasticsearch:
        """Ленивая инициализация и возврат клиента AsyncElasticsearch."""
        if self._client is None:
            try:
                logger.info(
                    "Инициализация клиента AsyncElasticsearch для хостов: %s",
                    self._hosts,
                )
                client_kwargs: dict[str, Any] = {
                    "hosts": self._hosts,
                    "retry_on_timeout": True,  # Повторять при таймаутах
                    "max_retries": self._max_retries,
                    "request_timeout": self._timeout,
                    "api_key": self._api_key,
                    "basic_auth": (
                        (self._username, self._password)
                        if (self._username and self._password)
                        else None
                    ),
                }
                if _elasticsearch_hosts_are_plain_http(self._hosts):
                    # Иначе: ValueError: TLS options require scheme to be 'https'
                    pass
                else:
                    client_kwargs["verify_certs"] = self._verify_certs
                    if self._ca_certs is not None:
                        client_kwargs["ca_certs"] = self._ca_certs

                self._client = AsyncElasticsearch(**client_kwargs)
                logger.info("Клиент AsyncElasticsearch инициализирован.")
            except Exception as e:
                logger.exception("Критическая ошибка при создании клиента AsyncElasticsearch.")
                msg = f"Failed to initialize Elasticsearch client: {e}"
                raise DatabaseError(msg) from e
        return self._client

    async def close(self) -> None:
        """Закрывает соединение клиента Elasticsearch."""
        if self._client:
            logger.info("Закрытие клиента Elasticsearch...")
            await self._client.close()
            self._client = None
            logger.info("Клиент Elasticsearch закрыт.")

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=5.0)
    async def ping(self) -> bool:
        """Проверяет доступность кластера Elasticsearch."""
        ping_status = True
        is_connected = False
        try:
            is_connected = await self.client.ping()
        except TransportError as e:
            logger.warning(
                "Ошибка транспортного уровня при проверке связи с Elasticsearch: %s",
                e,
            )
            ping_status = False
        if not is_connected:
            logger.warning("Проверка связи с Elasticsearch НЕ удалась (ответ False).")
            ping_status = False
        logger.debug("Проверка связи с Elasticsearch успешна.")
        return ping_status

    # --- Операции с Индексом Чанков (chunks) ---

    async def ensure_chunks_index_mapping(self) -> None:
        """Гарантирует индекс chunks: при создании — полный маппинг; для существующего
        — только безопасное добавление entity_ids (смена типа поля через put_mapping невозможна)."""
        try:
            exists = await self.client.indices.exists(index=CHUNK_INDEX)
            entity_ids_only = {"entity_ids": {"type": "keyword"}}
            if not exists:
                try:
                    await self.client.indices.create(
                        index=CHUNK_INDEX,
                        body={"mappings": {"properties": CHUNKS_INDEX_PROPERTIES}},
                    )
                except ApiError as e:
                    # При сетевых таймаутах transport может повторить запрос:
                    # индекс мог быть создан на первой попытке, а на второй ES вернёт 400 already exists.
                    info = getattr(e, "info", None) or {}
                    err = info.get("error") if isinstance(info, dict) else None
                    err_type = err.get("type") if isinstance(err, dict) else None
                    if err_type == "resource_already_exists_exception":
                        logger.info(
                            "Индекс '%s' уже существует (resource_already_exists_exception), продолжаем.",
                            CHUNK_INDEX,
                        )
                    else:
                        raise
                logger.info(
                    "Создан индекс '%s' с полным маппингом полей чанков (keyword UUID и text).",
                    CHUNK_INDEX,
                )
            else:
                await self.client.indices.put_mapping(
                    index=CHUNK_INDEX,
                    body={"properties": entity_ids_only},
                )
                logger.debug(
                    "Обновлен маппинг индекса '%s': поле entity_ids (keyword).",
                    CHUNK_INDEX,
                )
        except ApiError as e:
            logger.exception("Ошибка API ES при ensure_chunks_index_mapping")
            msg = "ES API error ensuring chunks index mapping"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception("Ошибка транспорта ES при ensure_chunks_index_mapping")
            msg = "ES transport error ensuring chunks index mapping"
            raise DatabaseError(msg) from e

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def index_chunk(self, *, chunk_doc: ChunkDocES) -> bool:
        """Индексирует один документ чанка."""
        try:
            response = await self.client.index(
                index=CHUNK_INDEX,
                id=str(chunk_doc.chunk_id),
                document=chunk_doc.model_dump(),
            )
        except ApiError as e:
            logger.exception("Ошибка API ES при индексации чанка %s", chunk_doc.chunk_id)
            msg = f"ES API error indexing chunk {chunk_doc.chunk_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при индексации чанка %s",
                chunk_doc.chunk_id,
            )
            msg = f"ES transport error indexing chunk {chunk_doc.chunk_id}"
            raise DatabaseError(msg) from e
        result_status = response.get("result")
        if result_status in ("created", "updated"):
            # Логирование вне try-блока (безопасная операция)
            logger.debug(
                "Чанк %s успешно проиндексирован/обновлен (%s).",
                chunk_doc.chunk_id,
                result_status,
            )
            return True
        logger.warning(
            "Неожиданный результат индексации чанка %s: %s. Response: %s",
            chunk_doc.chunk_id,
            result_status,
            response,
        )
        return False

    async def _async_bulk_chunk_actions_with_retry(
        self,
        actions: list[dict[str, Any]],
    ) -> None:
        """Один батч bulk index с повторами при 429/503 и при полностью retryable item-ошибках."""
        batch_retries = _chunk_bulk_batch_retries()
        max_wait = _chunk_bulk_max_wait_sec()
        min_wait = _chunk_bulk_min_wait_sec()
        attempt = 0
        while attempt < batch_retries:
            try:
                success_count, errors_result = await async_bulk(
                    client=self.client,
                    actions=actions,
                    raise_on_error=False,
                    raise_on_exception=False,
                )
            except TransportError as e:
                logger.warning(
                    "TransportError при bulk чанков (попытка %s/%s): %s",
                    attempt + 1,
                    batch_retries,
                    e,
                )
                if _es_transport_retryable(e) and attempt + 1 < batch_retries:
                    wait = min(
                        max_wait,
                        min_wait * (2**attempt),
                    )
                    await asyncio.sleep(wait)
                    attempt += 1
                    continue
                logger.exception("Ошибка транспортного уровня ES при bulk-индексации чанков")
                msg = f"ES transport error during bulk chunk indexing: {e!s}"
                raise DatabaseError(msg) from e
            except ApiError as e:
                logger.warning(
                    "ApiError при bulk чанков (попытка %s/%s): %s",
                    attempt + 1,
                    batch_retries,
                    e,
                )
                if _es_api_retryable(e) and attempt + 1 < batch_retries:
                    wait = min(
                        max_wait,
                        min_wait * (2**attempt),
                    )
                    await asyncio.sleep(wait)
                    attempt += 1
                    continue
                logger.exception("Ошибка API ES при bulk-индексации чанков")
                msg = f"ES API error during bulk chunk indexing: {e!s}"
                raise DatabaseError(msg) from e

            if not errors_result:
                logger.debug(
                    "Bulk чанков: успешно %s документов в батче.",
                    success_count,
                )
                return

            if isinstance(errors_result, list):
                num_errors = len(errors_result)
                first_summary = _format_first_bulk_chunk_error(errors_result)
                if _bulk_chunk_errors_all_retryable_http(errors_result) and attempt + 1 < batch_retries:
                    logger.warning(
                        "Bulk чанков: %s item-ошибок (все 429/503), повтор батча: %s",
                        num_errors,
                        first_summary,
                    )
                    wait = min(
                        max_wait,
                        min_wait * (2**attempt),
                    )
                    await asyncio.sleep(wait)
                    attempt += 1
                    continue
                logger.error(
                    "Bulk чанков: %s успешно, %s ошибок. Первая: %s",
                    success_count,
                    num_errors,
                    first_summary,
                )
                err_msg = (
                    f"Bulk chunk indexing failed ({num_errors} items). First error: {first_summary}"
                )
                raise DatabaseError(err_msg)

            unexpected = (
                f"Unexpected bulk errors payload type {type(errors_result)!s}: {errors_result!r}"
            )
            raise DatabaseError(unexpected)

        exhausted = "Bulk chunk indexing: retries exhausted"
        raise DatabaseError(exhausted)

    async def bulk_index_chunks(self, *, chunk_docs: list[ChunkDocES]) -> bool:
        """Эффективно индексирует чанки батчами; при ошибке — ``DatabaseError`` с деталями."""
        if not chunk_docs:
            return True
        await self.ensure_chunks_index_mapping()
        bulk_size = _chunk_bulk_size()
        inter_sleep = _chunk_bulk_inter_batch_sleep_sec()
        for offset in range(0, len(chunk_docs), bulk_size):
            batch = chunk_docs[offset : offset + bulk_size]
            actions = [
                {
                    "_op_type": "index",
                    "_index": CHUNK_INDEX,
                    "_id": str(doc.chunk_id),
                    "_source": doc.model_dump(mode="json"),
                }
                for doc in batch
            ]
            await self._async_bulk_chunk_actions_with_retry(actions)
            if offset + bulk_size < len(chunk_docs):
                await asyncio.sleep(inter_sleep)
        return True

    async def get_chunk(self, *, chunk_id: UUID) -> ChunkDocES | None:
        """Получает документ чанка из Elasticsearch по его ID."""
        try:
            response = await self.client.get(index=CHUNK_INDEX, id=str(chunk_id))

        except NotFoundError:
            logger.debug("Чанк %s не найден в ES (404).", chunk_id)
        except ApiError as e:
            logger.exception("Ошибка API ES при получении чанка %s", chunk_id)
            msg = f"ES API error getting chunk {chunk_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при получении чанка %s",
                chunk_id,
            )
            msg = f"ES transport error getting chunk {chunk_id}"
            raise DatabaseError(msg) from e
        else:
            doc_source = response.get("_source", {})
            doc_source["chunk_id"] = UUID(response["_id"])
            return ChunkDocES.model_validate(doc_source)
        return None

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def get_chunk_text(self, *, chunk_id: UUID) -> str | None:
        """Получает только оригинальный текст чанка."""
        try:
            response = await self.client.get_source(
                index=CHUNK_INDEX,
                id=str(chunk_id),
                source=["text_content_original"],
            )

        except NotFoundError:
            logger.debug("Чанк %s не найден в ES (404) при получении текста.", chunk_id)
        except ApiError as e:
            logger.exception("Ошибка API ES при получении текста чанка %s", chunk_id)
            msg = f"ES API error getting chunk text for {chunk_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при получении текста чанка %s",
                chunk_id,
            )
            msg = f"ES transport error getting chunk text for {chunk_id}"
            raise DatabaseError(msg) from e
        else:
            return str(response.get("text_content_original"))
        return None

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def get_chunk_texts_bulk(self, *, chunk_ids: list[UUID]) -> dict[UUID, str]:
        """Получает текст чанков одним bulk-запросом (mget).

        Возвращает словарь chunk_id -> text; отсутствующие или без
        текста не включаются.
        """
        if not chunk_ids:
            return {}
        try:
            response = await self.client.mget(
                index=CHUNK_INDEX,
                ids=[str(cid) for cid in chunk_ids],
                source_includes=["text_content_original"],
            )
        except ApiError as e:
            logger.exception("Ошибка API ES при bulk-получении текстов чанков")
            msg = "ES API error bulk getting chunk texts"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception("Ошибка транспорта ES при bulk-получении текстов чанков")
            msg = "ES transport error bulk getting chunk texts"
            raise DatabaseError(msg) from e
        result: dict[UUID, str] = {}
        for doc in response.get("docs", []):
            if not doc.get("found"):
                continue
            try:
                cid = UUID(doc["_id"])
            except (TypeError, ValueError):
                continue
            raw = doc.get("_source") or {}
            text = raw.get("text_content_original")
            if text is not None and str(text).strip():
                result[cid] = str(text)
        return result

    def _build_es_query(
        self,
        query: str,
        filter_metadata: dict[str, Any] | None,
        limit: int,
    ) -> dict[str, Any]:
        """Строит тело запроса для Elasticsearch."""
        must_conditions = [
            {
                "multi_match": {
                    "query": query,
                    "fields": [
                        "text_content_original",
                        "text_content_resolved^0.5",
                    ],
                    "type": "best_fields",
                },
            },
        ]
        es_bool_query: dict[str, Any] = {"must": must_conditions}

        if filter_metadata:
            filter_conditions = []
            for field, value in filter_metadata.items():
                if value is None:
                    continue
                if field == "entity_ids_any":
                    ids_any = [str(v) for v in value if v is not None and str(v).strip()]
                    if ids_any:
                        filter_conditions.append({"terms": {"entity_ids": ids_any}})
                    continue
                if field == "entity_ids_all":
                    ids_all = [str(v) for v in value if v is not None and str(v).strip()]
                    for eid in ids_all:
                        filter_conditions.append({"term": {"entity_ids": eid}})
                    continue
                if field == "source_ids":
                    filter_conditions.append(
                        es_chunk_source_ids_filter_clause([str(v) for v in value]),
                    )
                elif field == "source_id":
                    filter_conditions.append(es_chunk_source_id_filter_clause(str(value)))
                elif isinstance(value, list):
                    filter_conditions.append({"terms": {field: value}})
                else:
                    filter_conditions.append({"term": {field: value}})
            if filter_conditions:
                es_bool_query["filter"] = filter_conditions

        return {
            "query": {"bool": es_bool_query},
            "_source": True,
            "size": limit,
        }

    def _parse_es_response(
        self,
        response: dict[str, Any],
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """Парсит ответ от Elasticsearch."""
        results = []
        hits = response.get("hits", {}).get("hits", [])
        for hit in hits:
            chunk_id_str = hit.get("_id")
            score = hit.get("_score")
            source = hit.get("_source", {})

            if not chunk_id_str or score is None:
                logger.warning("Пропущен хит без ID или score в поиске чанков: %s", hit)
                continue
            try:
                chunk_uuid = UUID(chunk_id_str)
                results.append((chunk_uuid, float(score), source))
            except ValueError:
                logger.warning("Некорректный UUID '%s' получен из ES.", chunk_id_str)

        return results

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def search_chunks(
        self,
        *,
        query: str,
        filter_metadata: dict[str, Any] | None = None,
        limit: int = 10,
    ) -> list[tuple[UUID, float, dict[str, Any]]]:
        """Выполняет полнотекстовый поиск по индексу чанков."""
        if limit <= 0:
            logger.debug("В search_chunks передан limit<=0.")
            return []

        es_query_body = self._build_es_query(query, filter_metadata, limit)

        try:
            response = await self.client.search(index=CHUNK_INDEX, body=es_query_body)
        except RequestError as e:
            error_info = getattr(e, "info", str(e))
            logger.exception("Ошибка формирования запроса ES при поиске чанков: %s", error_info)
            msg = "Bad ES query for chunk search"
            raise DatabaseError(msg) from e
        except (ApiError, TransportError) as e:  # Объединяем ошибки ES
            logger.exception("Ошибка ES (%s) при поиске чанков.", type(e).__name__)
            msg = "ES error searching chunks"
            raise DatabaseError(msg) from e

        results = self._parse_es_response(dict(response))

        logger.debug(
            "Поиск чанков по запросу '%s' вернул %s результатов.",
            query,
            len(results),
        )
        return results

    def _build_pattern_query(
        self,
        *,
        pattern: str,
        filter_metadata: dict[str, Any] | None,
        limit: int,
    ) -> dict[str, Any]:
        should_conditions = [
            {"match_phrase": {"text_content_original": {"query": pattern, "boost": 3.0}}},
            {"match_phrase": {"text_content_resolved": {"query": pattern, "boost": 1.5}}},
            {
                "simple_query_string": {
                    "query": f'"{pattern}"',
                    "fields": ["text_content_original^2", "text_content_resolved"],
                    "default_operator": "and",
                },
            },
        ]
        es_bool_query: dict[str, Any] = {
            "should": should_conditions,
            "minimum_should_match": 1,
        }
        if filter_metadata:
            filter_conditions = []
            for field, value in filter_metadata.items():
                if value is None or field in ("entity_ids_any", "entity_ids_all"):
                    continue
                if field == "source_ids":
                    filter_conditions.append(
                        es_chunk_source_ids_filter_clause([str(v) for v in value]),
                    )
                elif field == "source_id":
                    filter_conditions.append(es_chunk_source_id_filter_clause(str(value)))
                elif isinstance(value, list):
                    filter_conditions.append({"terms": {field: value}})
                else:
                    filter_conditions.append({"term": {field: value}})
            if filter_conditions:
                es_bool_query["filter"] = filter_conditions
        return {
            "query": {"bool": es_bool_query},
            "_source": [
                "chunk_id",
                "unit_id",
                "processed_doc_id",
                "source_id",
                "sequence_order_in_unit",
                "text_content_original",
                "text_content_resolved",
            ],
            "highlight": {
                "fields": {
                    "text_content_original": {"fragment_size": 220, "number_of_fragments": 1},
                    "text_content_resolved": {"fragment_size": 220, "number_of_fragments": 1},
                },
            },
            "size": limit,
        }

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def search_chunk_patterns(
        self,
        *,
        pattern: str,
        filter_metadata: dict[str, Any] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Лексический поиск упоминаний паттерна по текстам чанков."""
        pattern = pattern.strip()
        if not pattern or limit <= 0:
            return []
        body = self._build_pattern_query(pattern=pattern, filter_metadata=filter_metadata, limit=limit)
        try:
            response = await self.client.search(index=CHUNK_INDEX, body=body)
        except RequestError as e:
            error_info = getattr(e, "info", str(e))
            logger.exception("Ошибка формирования ES pattern query: %s", error_info)
            msg = "Bad ES query for chunk pattern search"
            raise DatabaseError(msg) from e
        except (ApiError, TransportError) as e:
            logger.exception("Ошибка ES (%s) при pattern search.", type(e).__name__)
            msg = "ES error searching chunk patterns"
            raise DatabaseError(msg) from e

        out: list[dict[str, Any]] = []
        for hit in dict(response).get("hits", {}).get("hits", []):
            source = hit.get("_source") or {}
            chunk_id = source.get("chunk_id") or hit.get("_id")
            if not chunk_id:
                continue
            highlight = hit.get("highlight") or {}
            matched_field = next(iter(highlight.keys()), None)
            fragments = highlight.get(matched_field or "", [])
            preview = fragments[0] if fragments else str(source.get("text_content_original") or "")[:220]
            out.append(
                {
                    "pattern": pattern,
                    "chunk_id": chunk_id,
                    "score": hit.get("_score"),
                    "matched_field": matched_field,
                    "preview": preview,
                    "metadata": source,
                },
            )
        logger.debug("Pattern search '%s' вернул %s результатов.", pattern, len(out))
        return out

    async def delete_chunk(self, *, chunk_id: UUID) -> bool:
        """Удаляет документ чанка из Elasticsearch."""
        try:
            response = await self.client.delete(index=CHUNK_INDEX, id=str(chunk_id))
            result_status = response.get("result")
        except NotFoundError:
            logger.warning(
                "Чанк %s не найден в ES при попытке удаления. Это считается успешным удалением.",
                chunk_id,
            )
            return True
        except ApiError as e:
            logger.exception("Ошибка API ES при удалении чанка %s", chunk_id)
            msg = f"ES API error deleting chunk {chunk_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при удалении чанка %s",
                chunk_id,
            )
            msg = f"ES transport error deleting chunk {chunk_id}"
            raise DatabaseError(msg) from e
        if result_status == "deleted":
            logger.info("Чанк %s успешно удален из ES.", chunk_id)
            return True
        logger.warning(
            "Неожиданный результат удаления чанка %s: %s. Response: %s",
            chunk_id,
            result_status,
            response,
        )
        return False

    # --- Операции с Индексом Резюме (summaries) ---

    async def index_summary(self, *, summary_doc: SummaryDocES) -> bool:
        """Индексирует один документ резюме."""
        try:
            response = await self.client.index(
                index=SUMMARY_INDEX,
                id=str(summary_doc.summary_id),
                document=summary_doc.model_dump(),
            )
            result_status = response.get("result")
        except ApiError as e:
            logger.exception(
                "Ошибка API ES при индексации резюме %s",
                summary_doc.summary_id,
            )
            msg = f"ES API error indexing summary {summary_doc.summary_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при индексации резюме %s",
                summary_doc.summary_id,
            )
            msg = f"ES transport error indexing summary {summary_doc.summary_id}"
            raise DatabaseError(msg) from e
        if result_status in ("created", "updated"):
            logger.debug(
                "Резюме %s успешно проиндексировано/обновлено.",
                summary_doc.summary_id,
            )
            return True
        logger.warning(
            "Неожиданный результат индексации резюме %s: %s.",
            summary_doc.summary_id,
            result_status,
        )
        return False

    async def get_summary(self, *, summary_id: UUID) -> SummaryDocES | None:
        """Получает документ резюме по ID."""
        try:
            response = await self.client.get(index=SUMMARY_INDEX, id=str(summary_id))
        except NotFoundError:
            logger.debug("Резюме %s не найдено в ES (404).", summary_id)
        except ApiError as e:
            logger.exception("Ошибка API ES при получении резюме %s", summary_id)
            msg = f"ES API error getting summary {summary_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при получении резюме %s",
                summary_id,
            )
            msg = f"ES transport error getting summary {summary_id}"
            raise DatabaseError(msg) from e
        else:
            return SummaryDocES.model_validate(response.get("_source", {}))
        return None

    async def delete_summary(self, *, summary_id: UUID) -> bool:
        """Удаляет документ резюме."""
        try:
            response = await self.client.delete(index=SUMMARY_INDEX, id=str(summary_id))
            result_status = response.get("result")
        except NotFoundError:
            logger.warning(
                "Резюме %s не найдено в ES (404) при попытке удаления.",
                summary_id,
            )
            return False
        except ApiError as e:
            logger.exception("Ошибка API ES при удалении резюме %s", summary_id)
            msg = f"ES API error deleting summary {summary_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при удалении резюме %s",
                summary_id,
            )
            msg = f"ES transport error deleting summary {summary_id}"
            raise DatabaseError(msg) from e

        if result_status == "deleted":
            logger.info("Резюме %s успешно удалено из ES.", summary_id)
            return True

        logger.warning(
            "Удаление резюме %s не выполнено (результат: %s).",
            summary_id,
            result_status,
        )
        return False

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def search_summaries(
        self,
        *,
        summarized_object_id: UUID,
        summarized_object_type: str,
    ) -> list[SummaryDocES]:
        """Ищет резюме по ID объекта и типу.

        Args:
        -----
            summarized_object_id: ID объекта (chunk_id или unit_id)
            summarized_object_type: Тип объекта ('chunk' или 'unit')

        Returns:
        --------
            Список найденных резюме (обычно одно, но может быть несколько)
        """
        try:
            # Используем .keyword sub-field для точного поиска по UUID и типу
            # Elasticsearch автоматически создает .keyword для text полей
            query = {
                "bool": {
                    "must": [
                        {"term": {"summarized_object_id.keyword": str(summarized_object_id)}},
                        {"term": {"summarized_object_type.keyword": summarized_object_type}},
                    ],
                },
            }

            response = await self.client.search(
                index=SUMMARY_INDEX,
                body={"query": query, "size": 100},  # Достаточно для всех резюме
            )
        except (ApiError, TransportError) as e:
            logger.exception(
                "Ошибка ES при поиске резюме для %s %s",
                summarized_object_type,
                summarized_object_id,
            )
            msg = (
                f"ES error searching summaries for {summarized_object_type} {summarized_object_id}"
            )
            raise DatabaseError(msg) from e
        summaries: list[SummaryDocES] = []
        hits = response.get("hits", {}).get("hits", [])
        for hit in hits:
            source = hit.get("_source", {})
            try:
                summaries.append(SummaryDocES.model_validate(source))
            except ValidationError as e:
                logger.warning("Ошибка парсинга резюме из ES: %s. Hit: %s", e, hit)
        logger.debug(
            "Найдено %s резюме для %s %s",
            len(summaries),
            summarized_object_type,
            summarized_object_id,
        )
        return summaries

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def search_unit_summaries_by_document(
        self,
        *,
        document_id: UUID,
        hierarchy_level: int | None = None,
    ) -> list[SummaryDocES]:
        """Ищет резюме юнитов по document_id и опционально по уровню иерархии.

        Для сценария предвыборки по оглавлению (RAG): поиск только глав/разделов по уровню.

        Args:
            document_id: ID обработанного документа (processed_doc_id)
            hierarchy_level: Если задан — только юниты этого уровня (0 = корень, 1 = подраздел, ...)

        Returns:
            Список SummaryDocES с summarized_object_type="unit"
        """
        try:
            must = [
                {"term": {"summarized_object_type.keyword": "unit"}},
                {"term": {"document_id.keyword": str(document_id)}},
            ]
            if hierarchy_level is not None:
                must.append({"term": {"hierarchy_level": str(hierarchy_level)}})
            query = {"bool": {"must": must}}
            response = await self.client.search(
                index=SUMMARY_INDEX,
                body={"query": query, "size": 500},
            )
        except (ApiError, TransportError) as e:
            logger.exception(
                "Ошибка ES при поиске резюме юнитов по document_id %s",
                document_id,
            )
            msg = f"ES error searching unit summaries for document {document_id}"
            raise DatabaseError(msg) from e
        result: list[SummaryDocES] = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            try:
                result.append(SummaryDocES.model_validate(source))
            except ValidationError as e:
                logger.warning("Ошибка парсинга резюме из ES: %s. Hit: %s", e, hit)
        logger.debug(
            "Найдено %s резюме юнитов для документа %s (level=%s)",
            len(result),
            document_id,
            hierarchy_level,
        )
        return result

    async def search_summaries_batch(
        self,
        *,
        pairs: list[tuple[UUID, str]],
    ) -> dict[tuple[UUID, str], list[SummaryDocES]]:
        """Пакетный поиск резюме по списку (object_id, object_type).

        Args:
            pairs: Список пар (summarized_object_id, summarized_object_type), например
                [(unit_id, "unit"), ...].

        Returns:
            Словарь: ключ — (id, type), значение — список SummaryDocES для этого объекта.
        """
        if not pairs:
            return {}
        # Дедупликация по (id, type), сохраняем порядок по первому вхождению
        seen: set[tuple[UUID, str]] = set()
        unique_pairs: list[tuple[UUID, str]] = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                unique_pairs.append(p)

        async def one(id_: UUID, type_: str) -> tuple[tuple[UUID, str], list[SummaryDocES]]:
            summaries = await self.search_summaries(
                summarized_object_id=id_,
                summarized_object_type=type_,
            )
            return ((id_, type_), summaries)

        results = await asyncio.gather(
            *list(starmap(one, unique_pairs)),
            return_exceptions=False,
        )
        return dict(results)

    # --- Операции с Индексом Структурных Юнитов (structural_units_text) ---

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def index_structural_unit(self, *, unit_doc: StructuralUnitDocES) -> bool:
        """Индексирует документ структурной единицы."""
        try:
            response = await self.client.index(
                index=STRUCTURAL_UNIT_INDEX,
                id=str(unit_doc.unit_id),
                document=unit_doc.model_dump(),
            )
        except (ApiError, TransportError) as e:
            logger.exception("Ошибка ES при индексации structural_unit %s", unit_doc.unit_id)
            msg = f"ES error indexing structural unit {unit_doc.unit_id}"
            raise DatabaseError(msg) from e

        result_status = response.get("result")
        if result_status in ("created", "updated"):
            return True
        logger.warning(
            "Неожиданный результат индексации structural_unit %s: %s. Response: %s",
            unit_doc.unit_id,
            result_status,
            response,
        )
        return False

    async def get_structural_unit(self, *, unit_id: UUID) -> StructuralUnitDocES | None:
        """Получает документ структурной единицы по ID."""
        try:
            response = await self.client.get(index=STRUCTURAL_UNIT_INDEX, id=str(unit_id))
        except NotFoundError:
            logger.debug("Structural unit %s не найден в ES (404).", unit_id)
            return None
        except (ApiError, TransportError) as e:
            logger.exception("Ошибка ES при получении structural_unit %s", unit_id)
            msg = f"ES error getting structural unit {unit_id}"
            raise DatabaseError(msg) from e
        return StructuralUnitDocES.model_validate(response.get("_source", {}))

    async def delete_structural_unit(self, *, unit_id: UUID) -> bool:
        """Удаляет документ структурной единицы."""
        try:
            response = await self.client.delete(index=STRUCTURAL_UNIT_INDEX, id=str(unit_id))
            result_status: str | None = response.get("result")
        except NotFoundError:
            logger.debug("Structural unit %s не найден в ES при удалении.", unit_id)
            return True
        except (ApiError, TransportError) as e:
            logger.exception("Ошибка ES при удалении structural_unit %s", unit_id)
            msg = f"ES error deleting structural unit {unit_id}"
            raise DatabaseError(msg) from e
        return result_status == "deleted"

    async def search_structural_units(
        self,
        *,
        query: str,
        processed_doc_id: UUID | None = None,
        limit: int = 10,
    ) -> list[StructuralUnitDocES]:
        """Полнотекстовый поиск по structural_units_text."""
        if limit <= 0:
            return []
        bool_query: dict[str, Any] = {
            "must": [
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["unit_text_content", "title^2"],
                        "type": "best_fields",
                    },
                },
            ],
        }
        if processed_doc_id is not None:
            bool_query["filter"] = [{"term": {"processed_doc_id": str(processed_doc_id)}}]

        try:
            response = await self.client.search(
                index=STRUCTURAL_UNIT_INDEX,
                body={"query": {"bool": bool_query}, "size": limit},
            )
        except (ApiError, TransportError, RequestError) as e:
            logger.exception("Ошибка ES при поиске structural_units")
            msg = "ES error searching structural units"
            raise DatabaseError(msg) from e

        results: list[StructuralUnitDocES] = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            try:
                results.append(StructuralUnitDocES.model_validate(source))
            except ValidationError as e:
                logger.warning("Ошибка парсинга structural_unit из ES: %s. Hit: %s", e, hit)
        return results

    # --- Операции с Индексом Сущностей (entities) ---

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=5.0)
    async def index_entity(self, *, entity_doc: EntityDocES) -> bool:
        """Индексирует одну сущность."""
        try:
            response = await self.client.index(
                index=ENTITY_INDEX,
                id=str(entity_doc.mention_id),
                document=entity_doc.model_dump(),
            )
        except ApiError as e:
            logger.exception("Ошибка API ES при индексации сущности %s", entity_doc.mention_id)
            msg = f"ES API error indexing entity {entity_doc.mention_id}"
            raise DatabaseError(msg) from e
        except TransportError as e:
            logger.exception(
                "Ошибка транспортного уровня ES при индексации сущности %s",
                entity_doc.mention_id,
            )
            msg = f"ES transport error indexing entity {entity_doc.mention_id}"
            raise DatabaseError(msg) from e
        result_status = response.get("result")
        if result_status in ("created", "updated"):
            logger.debug(
                "Сущность %s успешно проиндексирована/обновлена (%s).",
                entity_doc.mention_id,
                result_status,
            )
            return True
        logger.warning(
            "Неожиданный результат индексации сущности %s: %s. Response: %s",
            entity_doc.mention_id,
            result_status,
            response,
        )
        return False

    async def bulk_index_entities(self, *, entity_docs: list[EntityDocES]) -> bool:
        """Эффективно индексирует пачку сущностей."""
        actions = [
            {
                "_op_type": "index",
                "_index": ENTITY_INDEX,
                "_id": str(doc.mention_id),
                "_source": doc.model_dump(),
            }
            for doc in entity_docs
        ]

        if not actions:
            logger.debug("Нет сущностей для bulk-индексации.")
            return True

        try:
            success_count, failed_items = await async_bulk(
                self.client,
                actions,
                raise_on_error=False,
            )
            failed_list = failed_items if isinstance(failed_items, list) else []
            if failed_list:
                logger.warning(
                    "Ошибки при bulk-индексации %s из %s сущностей.",
                    len(failed_list),
                    len(actions),
                )
                for item in failed_list[:5]:  # Логируем первые 5 ошибок
                    logger.warning("Ошибка индексации сущности: %s", item)
            else:
                logger.info("Успешно проиндексировано %s сущностей.", success_count)
            return len(failed_list) == 0
        except (ApiError, TransportError, RequestError) as e:
            logger.exception("Ошибка ES при bulk-индексации сущностей")
            msg = "ES error bulk indexing entities"
            raise DatabaseError(msg) from e

    @staticmethod
    def _build_entity_search_query(
        *,
        entity_text: str | None = None,
        entity_type: str | None = None,
        processed_doc_id: UUID | None = None,
        unit_id: UUID | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Собирает bool_query и filter_conditions для поиска сущностей."""
        bool_query: dict[str, Any] = {"must": []}
        if entity_text:
            bool_query["must"].append(
                {
                    "multi_match": {
                        "query": entity_text,
                        "fields": ["entity_text^2"],
                        "type": "best_fields",
                        "fuzziness": "AUTO",
                    },
                },
            )
        filter_conditions: list[dict[str, Any]] = []
        if entity_type:
            filter_conditions.append({"term": {"entity_type": entity_type}})
        if processed_doc_id:
            filter_conditions.append({"term": {"processed_doc_id": str(processed_doc_id)}})
        if unit_id:
            filter_conditions.append({"term": {"unit_id": str(unit_id)}})
        if filter_conditions:
            bool_query["filter"] = filter_conditions
        return bool_query, filter_conditions

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=5.0)
    async def search_entities(
        self,
        *,
        entity_text: str | None = None,
        entity_type: str | None = None,
        processed_doc_id: UUID | None = None,
        unit_id: UUID | None = None,
        limit: int = 50,
    ) -> list[EntityDocES]:
        """Выполняет поиск сущностей в Elasticsearch.

        Args:
            entity_text: Поиск по тексту сущности (полнотекстовый поиск)
            entity_type: Фильтр по типу сущности
            processed_doc_id: Фильтр по документу
            unit_id: Фильтр по структурной единице
            limit: Максимальное количество результатов

        Returns:
            Список найденных сущностей
        """
        bool_query, filter_conditions = self._build_entity_search_query(
            entity_text=entity_text,
            entity_type=entity_type,
            processed_doc_id=processed_doc_id,
            unit_id=unit_id,
        )
        if not bool_query["must"] and not filter_conditions:
            logger.warning("Поиск сущностей без условий - возвращаем пустой список")
            return []

        try:
            response = await self.client.search(
                index=ENTITY_INDEX,
                body={"query": {"bool": bool_query}, "size": limit},
            )
        except (ApiError, TransportError, RequestError) as e:
            logger.exception("Ошибка ES при поиске сущностей")
            msg = "ES error searching entities"
            raise DatabaseError(msg) from e

        results: list[EntityDocES] = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source", {})
            try:
                results.append(EntityDocES.model_validate(source))
            except ValidationError as e:
                logger.warning("Ошибка парсинга сущности из ES: %s. Hit: %s", e, hit)
        return results

    @retry_elasticsearch(max_attempts=3, min_wait=1.0, max_wait=5.0)
    async def delete_entity(self, *, mention_id: UUID) -> bool:
        """Удаляет сущность из индекса."""
        try:
            response = await self.client.delete(index=ENTITY_INDEX, id=str(mention_id))
            result_status = response.get("result")
        except NotFoundError:
            logger.debug("Сущность %s не найдена в ES для удаления.", mention_id)
            return True
        except (ApiError, TransportError, RequestError) as e:
            logger.exception("Ошибка ES при удалении сущности %s", mention_id)
            msg = f"ES error deleting entity {mention_id}"
            raise DatabaseError(msg) from e
        else:
            if result_status in ("deleted", "not_found"):
                logger.debug("Сущность %s удалена из ES (%s).", mention_id, result_status)
                return True
            logger.warning(
                "Неожиданный результат удаления сущности %s: %s. Response: %s",
                mention_id,
                result_status,
                response,
            )
            return False
