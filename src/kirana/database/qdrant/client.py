import asyncio
import logging
import time
from typing import Any, cast
from uuid import UUID

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qdrant_models
from qdrant_client.http import models as rest_models

# Импортируем специфичные исключения Qdrant и базовые HTTP ошибки, если нужно
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

# Импортируем retry логику
from kirana.core.retry import retry_qdrant

# Импортируем кастомные исключения
from kirana.database.exceptions import DatabaseError

# Импортируем наши Pydantic модели для Payload
from .models import VectorPoint

logger = logging.getLogger(__name__)

PAYLOAD_UUID_FIELDS = {"chunk_id", "source_id", "summary_id", "summarized_object_id"}

# Large upserts (many high-dimensional vectors) can exceed HTTP write timeouts.
_UPSERT_POINTS_BATCH_SIZE = 64

# Каждый search() вызывал get_collections(); при fan-out десятки параллельных вызовов
# перегружали Qdrant 1.8 → ReadTimeout ~qdrant_timeout. Кэш снимает лавину.
_COLLECTION_EXISTS_CACHE_TTL_SEC = 300.0


def _build_vectors_config_for_create(
    *,
    named_vectors: dict[str, rest_models.VectorParams] | None,
    vector_size: int | None,
    distance_metric: rest_models.Distance,
) -> rest_models.VectorsConfig:
    """Строит конфиг векторов для создания коллекции; при невалидных аргументах
    выбрасывает ValueError."""
    if named_vectors:
        logger.info(
            "Создание коллекции с named vectors: %s",
            list(named_vectors.keys()),
        )
        return cast("rest_models.VectorsConfig", named_vectors)
    if vector_size is None:
        msg = "vector_size обязателен, если named_vectors не указан"
        raise ValueError(msg)
    return rest_models.VectorParams(size=vector_size, distance=distance_metric)


class VectorDBClient:
    """Асинхронный клиент для взаимодействия с векторной базой данных (Qdrant).

    Управляет соединением и предоставляет методы для CRUD и поиска
    векторов.
    """

    _client: AsyncQdrantClient | None = None
    _host: str | None = None
    _port: int | None = None
    _api_key: str | None = None
    _timeout: int | None = None

    def __init__(
        self,
        host: str | None = None,
        port: int | None = 6333,
        api_key: str | None = None,
        timeout: int = 30,  # Тип исправлен на int, значение по умолчанию
    ):
        """Инициализация параметров подключения (клиент создается лениво)."""
        self._host = host
        self._port = port
        self._api_key = api_key
        self._timeout = timeout
        self._collection_exists_cache: dict[str, tuple[bool, float]] = {}
        self._collection_exists_lock = asyncio.Lock()

    @property
    def client(self) -> AsyncQdrantClient:
        """Ленивая инициализация и возврат клиента AsyncQdrantClient."""
        if self._client is None:
            # Логирование вне try-блока (безопасная операция)
            logger.info(
                "Инициализация клиента AsyncQdrantClient к %s:%s...",
                self._host,
                self._port,
            )

            try:
                self._client = AsyncQdrantClient(
                    host=self._host,
                    port=self._port,
                    api_key=self._api_key,
                    timeout=self._timeout,
                    https=False,  # Явно указываем HTTP
                    check_compatibility=False,  # Отключаем проверку совместимости версий
                )
            except Exception as e:  # Оставляем общий Exception при инициализации
                logger.exception("Критическая ошибка при создании клиента AsyncQdrantClient.")
                msg = f"Failed to initialize Qdrant client: {e}"
                raise DatabaseError(msg) from e

            # Логирование вне try-блока (безопасная операция)
            logger.info("Клиент AsyncQdrantClient инициализирован.")
        return self._client

    async def close(self) -> None:
        """Закрывает соединение клиента Qdrant."""
        if self._client:
            logger.info("Закрытие клиента Qdrant...")
            try:
                await self._client.close(grace_period_seconds=1)
                self._client = None
                logger.info("Клиент Qdrant закрыт.")
            except Exception:  # pylint: disable=broad-exception-caught
                # При закрытии ловим любое исключение, чтобы не прерывать основной поток.
                logger.exception("Незначительная ошибка при закрытии клиента Qdrant.")

    @retry_qdrant(max_attempts=3, min_wait=1.0, max_wait=5.0)
    async def ping(self) -> bool:
        """Проверяет доступность Qdrant."""
        try:
            # Пытаемся получить список коллекций - простой и надежный способ
            await self.client.get_collections()
        except (
            ResponseHandlingException,
            ConnectionError,
            TimeoutError,
            UnexpectedResponse,
        ):  # Ловим специфичные ошибки Qdrant/HTTPX
            logger.exception("Ошибка связи с Qdrant")
            return False
        except Exception:  # pylint: disable=broad-exception-caught
            # Любая другая ошибка (grpc, и т.д.) — считаем Qdrant недоступным.
            logger.exception("Неожиданная ошибка при проверке связи с Qdrant")
            return False
        else:
            logger.debug("Проверка связи с Qdrant (get_collections) успешна.")
            return True

    # --- Операции с Коллекциями ---

    async def collection_exists(self, *, collection_name: str) -> bool:
        """Проверяет существование коллекции (in-memory кэш на несколько минут).

        Раньше каждый ``search()`` вызывал ``get_collections()``; при RAG fan-out
        десятки параллельных запросов перегружали Qdrant 1.8 → ``ReadTimeout`` около
        ``qdrant_timeout``. Кэш убирает лавину одинаковых запросов.
        """
        now = time.monotonic()
        cached = self._collection_exists_cache.get(collection_name)
        if cached is not None:
            exists_cached, ts = cached
            if now - ts < _COLLECTION_EXISTS_CACHE_TTL_SEC:
                return exists_cached

        async with self._collection_exists_lock:
            now = time.monotonic()
            cached = self._collection_exists_cache.get(collection_name)
            if cached is not None:
                exists_cached, ts = cached
                if now - ts < _COLLECTION_EXISTS_CACHE_TTL_SEC:
                    return exists_cached

            try:
                # Предпочтительно точечный REST (легче, чем get_collections на весь кластер).
                exists = await self.client.collection_exists(collection_name=collection_name)
            except UnexpectedResponse as e:
                err = str(e).lower()
                if "404" in err or "not found" in err or "405" in err:
                    logger.debug(
                        "Точечный collection_exists недоступен для Qdrant, fallback get_collections: %s",
                        collection_name,
                    )
                    try:
                        collections_response = await self.client.get_collections()
                        exists = any(
                            col.name == collection_name for col in collections_response.collections
                        )
                    except (
                        ResponseHandlingException,
                        UnexpectedResponse,
                        ConnectionError,
                        TimeoutError,
                    ):
                        logger.exception(
                            "Ошибка при проверке существования коллекции %s (fallback)",
                            collection_name,
                        )
                        return False
                    self._collection_exists_cache[collection_name] = (exists, time.monotonic())
                    return exists
                logger.exception("Ошибка при проверке существования коллекции %s", collection_name)
                return False
            except (
                ResponseHandlingException,
                ConnectionError,
                TimeoutError,
            ):
                logger.exception("Ошибка при проверке существования коллекции %s", collection_name)
                return False
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception(
                    "Неожиданная ошибка при проверке существования коллекции %s",
                    collection_name,
                )
                return False
            else:
                self._collection_exists_cache[collection_name] = (exists, time.monotonic())
                return exists

    @retry_qdrant(max_attempts=3, min_wait=1.0, max_wait=10.0)
    async def create_collection(
        self,
        *,
        collection_name: str,
        vector_size: int | None = None,  # Для обратной совместимости
        distance_metric: rest_models.Distance = rest_models.Distance.COSINE,
        hnsw_config: rest_models.HnswConfigDiff | None = None,
        recreate: bool = False,
        named_vectors: dict[str, rest_models.VectorParams] | None = None,
        # Принимаем 'PLR0913: Too many arguments' для ясности API
    ) -> bool:
        """Создает коллекцию в Qdrant, если она не существует, или пересоздает.

        Поддерживает как одиночный вектор, так и named vectors.

        Args:
        -----
            collection_name: Имя коллекции
            vector_size: Размерность одиночного вектора (если named_vectors не задан)
            distance_metric: Метрика расстояния
            hnsw_config: Конфигурация HNSW индекса
            recreate: Пересоздать коллекцию, если она существует
            named_vectors: Словарь именованных векторов, например {\"embedding\": VectorParams(size=384)}
        """
        try:
            exists = await self.collection_exists(collection_name=collection_name)

            if exists and not recreate:
                logger.info("Коллекция '%s' уже существует.", collection_name)
                return True

            method = (
                self.client.recreate_collection
                if (exists and recreate)
                else self.client.create_collection
            )
            operation = "Пересоздание" if (exists and recreate) else "Создание"

            logger.info("%s коллекции '%s'...", operation, collection_name)

            vectors_config = _build_vectors_config_for_create(
                named_vectors=named_vectors,
                vector_size=vector_size,
                distance_metric=distance_metric,
            )

            await method(
                collection_name=collection_name,
                vectors_config=vectors_config,
                hnsw_config=hnsw_config,
            )
        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception(
                "Ошибка Qdrant при %sсоздании коллекции '%s'",
                "пере" if recreate else "",
                collection_name,
            )
            msg = f"Failed to {'re' if recreate else ''}create collection '{collection_name}'"
            raise DatabaseError(msg) from e
        except Exception as e:  # На случай других ошибок
            logger.exception(
                "Неожиданная ошибка при %sсоздании коллекции '%s'",
                "пере" if recreate else "",
                collection_name,
            )
            msg = f"Unexpected error on {'re' if recreate else ''}create collection '{collection_name}'"
            raise DatabaseError(msg) from e
        logger.info(
            "Коллекция '%s' успешно %sсоздана.",
            collection_name,
            "пере" if recreate else "",
        )
        self._collection_exists_cache[collection_name] = (True, time.monotonic())
        return True  # Возврат True если не было исключений

    async def create_payload_indexes(
        self,
        *,
        collection_name: str,
        payload_schema: dict[str, rest_models.PayloadSchemaType | qdrant_models.TextIndexParams],
    ) -> bool:
        """Создает индексы для указанных полей в payload коллекции."""
        success = True
        created_count = 0
        failed_fields = []
        for field_name, schema_type in payload_schema.items():
            try:  # PERF203: Оставляем try-except в цикле для логирования полей
                logger.debug(
                    "Создание payload индекса для '%s' в '%s'...",
                    field_name,
                    collection_name,
                )
                await self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                    wait=True,
                )
                created_count += 1
            except (
                ResponseHandlingException,
                UnexpectedResponse,
                ConnectionError,
                TimeoutError,
            ) as e:  # Ловим ошибки Qdrant
                err_msg = str(getattr(e, "message", e)).lower()
                if "409" in err_msg or "already exists" in err_msg:
                    logger.debug(
                        "Payload индекс для '%s' в '%s' уже существует, пропускаем.",
                        field_name,
                        collection_name,
                    )
                    created_count += 1
                else:
                    logger.exception(
                        "Не удалось создать payload индекс для '%s' в '%s'",
                        field_name,
                        collection_name,
                    )
                    failed_fields.append(field_name)
                    success = False

        if success:
            logger.info(
                "Создано %s payload индексов для '%s'.",
                created_count,
                collection_name,
            )
        else:
            logger.warning(
                "При создании payload индексов для '%s' были ошибки (поля: %s).",
                collection_name,
                failed_fields,
            )

        return success

    # --- Операции с Точками (Векторами) ---

    @retry_qdrant(max_attempts=3, min_wait=1.0, max_wait=15.0)
    async def upsert_points(self, *, collection_name: str, points: list[VectorPoint]) -> bool:
        """Добавляет или обновляет точки (векторы и их payload) в коллекции."""
        if not points:
            return True

        qdrant_points = [
            rest_models.PointStruct(
                id=str(p.id),
                vector=p.vector,  # type: ignore[arg-type]  # list[float]|dict[str,list[float]] входит в ожидаемый union
                payload=p.payload.model_dump(mode="json", exclude_unset=True)
                if p.payload
                else None,
            )
            for p in points
        ]

        try:
            last_operation_id: int | None = None
            for start in range(0, len(qdrant_points), _UPSERT_POINTS_BATCH_SIZE):
                batch = qdrant_points[start : start + _UPSERT_POINTS_BATCH_SIZE]
                logger.debug(
                    "Отправка %s точек в коллекцию '%s' (батч %s–%s из %s)...",
                    len(batch),
                    collection_name,
                    start + 1,
                    start + len(batch),
                    len(qdrant_points),
                )
                operation_info = await self.client.upsert(
                    collection_name=collection_name,
                    points=batch,
                    wait=True,
                )
                last_operation_id = operation_info.operation_id
                if operation_info.status != rest_models.UpdateStatus.COMPLETED:
                    logger.warning(
                        "Операция upsert для '%s' завершилась со статусом %s.",
                        collection_name,
                        operation_info.status,
                    )
                    return False

        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception("Ошибка Qdrant при upsert точек в '%s'", collection_name)
            msg = f"Error during upsert points to '{collection_name}'"
            raise DatabaseError(msg) from e
        except Exception as e:
            logger.exception(
                "Неожиданная ошибка при upsert точек в '%s'",
                collection_name,
            )
            msg = f"Unexpected error during upsert points to '{collection_name}'"
            raise DatabaseError(msg) from e

        logger.info(
            "Успешно добавлено/обновлено %s точек в '%s' (последний operation ID: %s).",
            len(qdrant_points),
            collection_name,
            last_operation_id,
        )
        return True  # Если не было исключений и статус Completed

    def _parse_and_convert_payload(
        self,
        payload: dict[str, Any] | None,
        point_id_str: str,  # Добавили ID для логирования
    ) -> dict[str, Any] | None:
        """Вспомогательный метод для парсинга и конвертации типов в payload.

        Преобразует строковые UUID в полях из PAYLOAD_UUID_FIELDS в
        объекты UUID.
        """
        if payload is None:
            return None

        converted_payload = {}
        for key, value in payload.items():
            if key not in PAYLOAD_UUID_FIELDS:
                converted_payload[key] = value
                continue
            if isinstance(value, str):
                try:
                    converted_payload[key] = UUID(value)
                except ValueError:
                    logger.warning(
                        "Не удалось преобразовать значение payload '%s' "
                        "для ключа '%s' (ожидался UUID) в точке %s. Оставляем как строку.",
                        value,
                        key,
                        point_id_str,
                    )
                    converted_payload[key] = value  # Оставляем как есть, чтобы не потерять данные
            else:
                # Если значение не строка, но ключ в UUID_FIELDS - это странно
                logger.warning(
                    "Неожиданный тип '%s' для ключа '%s' "
                    "(ожидался str UUID) в payload точки %s. Оставляем как есть.",
                    type(value),
                    key,
                    point_id_str,
                )
                converted_payload[key] = value

        return converted_payload

    async def get_point(self, *, collection_name: str, point_id: UUID) -> rest_models.Record | None:
        """Получает полную информацию о точке (вектор и payload) по ее ID.

        Payload будет иметь корректные типы для UUID полей.
        """
        point_id_str = str(point_id)
        try:
            results: list[rest_models.Record] = await self.client.retrieve(
                collection_name=collection_name,
                ids=[point_id_str],
                with_payload=True,
                with_vectors=True,
            )
            if not results:
                logger.debug("Точка %s не найдена в '%s'.", point_id_str, collection_name)
                return None
        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception(
                "Ошибка Qdrant при получении точки %s из '%s'",
                point_id_str,
                collection_name,
            )
            msg = f"Error retrieving point {point_id_str} from '{collection_name}'"
            raise DatabaseError(msg) from e
        # Извлекаем запись и парсим payload
        record = results[0]
        record.payload = self._parse_and_convert_payload(record.payload, point_id_str)
        logger.debug(
            "Точка %s найдена в '%s' с обработанным payload.",
            point_id_str,
            collection_name,
        )
        return record

    async def get_payload(self, *, collection_name: str, point_id: UUID) -> dict[str, Any] | None:
        """Получает payload точки по ее ID с корректными типами для UUID
        полей."""
        point_id_str = str(point_id)
        try:
            results: list[rest_models.Record] = await self.client.retrieve(
                collection_name=collection_name,
                ids=[point_id_str],
                with_payload=True,
                with_vectors=False,
            )
            if not results or results[0].payload is None:
                logger.debug(
                    "Payload для точки %s не найден или пуст в '%s'.",
                    point_id_str,
                    collection_name,
                )
                return None

        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception(
                "Ошибка Qdrant при получении payload точки %s из '%s'",
                point_id_str,
                collection_name,
            )
            msg = f"Error retrieving payload for point {point_id_str} from '{collection_name}'"
            raise DatabaseError(msg) from e
        # Парсим payload извлеченной записи
        parsed_payload = self._parse_and_convert_payload(results[0].payload, point_id_str)
        logger.debug(
            "Payload для точки %s найден и обработан в '%s'.",
            point_id_str,
            collection_name,
        )
        return parsed_payload

    async def delete_points(self, *, collection_name: str, point_ids: list[UUID]) -> bool:
        """Удаляет точки из коллекции по их ID."""
        if not point_ids:
            return True

        # Типизация points = list[int | str]
        # Создаем список point_id_strs типа List[str]
        point_id_strs: list[str] = [str(pid) for pid in point_ids]

        try:
            operation_info = await self.client.delete(
                collection_name=collection_name,
                # Используем явное типирование здесь или ignore, если mypy продолжает ругаться
                points_selector=rest_models.PointIdsList(points=point_id_strs),  # type: ignore[arg-type]
                wait=True,
            )
            if operation_info.status != rest_models.UpdateStatus.COMPLETED:
                logger.warning(
                    "Операция delete для '%s' завершилась со статусом %s.",
                    collection_name,
                    operation_info.status,
                )
                return False  # Неудача, если статус не Completed

        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception("Ошибка Qdrant при удалении точек из '%s'", collection_name)
            msg = f"Error deleting points from '{collection_name}'"
            raise DatabaseError(msg) from e
        except Exception as e:
            logger.exception(
                "Неожиданная ошибка при удалении точек из '%s'",
                collection_name,
            )
            msg = f"Unexpected error deleting points from '{collection_name}'"
            raise DatabaseError(msg) from e

        logger.info(
            "Запрос на удаление %s точек из '%s' успешно выполнен.",
            len(point_id_strs),
            collection_name,
        )
        return True  # Если не было исключений и статус Completed

    async def search(
        self,
        *,
        collection_name: str,
        query_vector: list[float],
        query_filter: rest_models.Filter | None = None,
        limit: int = 10,
        with_payload: bool = True,
        with_vectors: bool = False,
        # Принимаем 'PLR0913/CFQ002: Too many arguments' для ясности API
    ) -> rest_models.QueryResponse:
        """Выполняет поиск ближайших соседей.

        Поддерживаем оба варианта API клиента:
        - старые версии `qdrant-client`: есть `query_points`, но может не быть `search`
        - новые версии `qdrant-client`: есть `search` (points/search) и/или `query_points`

        Серверная версия Qdrant может отличаться от версии python-клиента, поэтому
        выбираем доступный метод рантаймом.
        """
        if limit <= 0:
            # Возвращаем пустой QueryResponse
            return rest_models.QueryResponse(points=[])

        # Проверяем существование коллекции перед поиском
        collection_exists = await self.collection_exists(collection_name=collection_name)
        if not collection_exists:
            logger.warning(
                "Коллекция '%s' не существует. Возвращаем пустой результат.",
                collection_name,
            )
            return rest_models.QueryResponse(points=[])

        try:
            search_params = rest_models.SearchParams(hnsw_ef=128)
            if hasattr(self.client, "search"):
                points = await self.client.search(  # type: ignore[attr-defined]
                    collection_name=collection_name,
                    query_vector=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=with_payload,
                    with_vectors=with_vectors,
                    search_params=search_params,
                )
                query_response = rest_models.QueryResponse(points=points)
            else:
                query_response = await self.client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=with_payload,
                    with_vectors=with_vectors,
                    search_params=search_params,
                )
        except UnexpectedResponse as e:
            # Обрабатываем 404 как отсутствие коллекции
            # UnexpectedResponse содержит информацию о статусе в строковом представлении
            error_str = str(e).lower()
            if "404" in error_str or "not found" in error_str:
                logger.warning(
                    "Коллекция '%s' не найдена (404). Возвращаем пустой результат.",
                    collection_name,
                )
                return rest_models.QueryResponse(points=[])
            logger.exception("Ошибка Qdrant при поиске в коллекции '%s'", collection_name)
            msg = f"Error searching in collection '{collection_name}': {e}"
            raise DatabaseError(msg) from e
        except (
            ResponseHandlingException,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception(
                "Ошибка Qdrant при поиске в коллекции '%s'",
                collection_name,
            )
            msg = f"Error searching in collection '{collection_name}'"
            raise DatabaseError(msg) from e
        except Exception as e:
            logger.exception(
                "Неожиданная ошибка при поиске в коллекции '%s'",
                collection_name,
            )
            msg = f"Unexpected error searching in collection '{collection_name}'"
            raise DatabaseError(msg) from e

        logger.debug("Поиск в '%s' вернул %s точек.", collection_name, len(query_response.points))
        return query_response

    async def search_batch(
        self,
        *,
        collection_name: str,
        requests: list[rest_models.SearchRequest],
    ) -> list[rest_models.QueryResponse]:
        """Выполняет несколько поисковых запросов за один вызов используя
        актуальный API."""
        if not requests:
            return []

        try:
            # Преобразуем SearchRequest в QueryRequest для query_batch_points
            # query_batch_points принимает список QueryRequest
            # QueryRequest в типах ожидает with_vector (ед. ч.); в рантайме может быть with_vectors
            query_requests = [
                rest_models.QueryRequest(
                    query=req.vector,  # type: ignore[arg-type]  # NamedVector/вектор входит в union
                    filter=req.filter,
                    limit=req.limit,
                    with_payload=req.with_payload,
                    with_vector=getattr(req, "with_vector", getattr(req, "with_vectors", False)),
                    params=req.params,
                )
                for req in requests
            ]
            batch_result: list[rest_models.QueryResponse] = await self.client.query_batch_points(
                collection_name=collection_name,
                requests=query_requests,
            )
        except (
            ResponseHandlingException,
            UnexpectedResponse,
            ConnectionError,
            TimeoutError,
        ) as e:
            logger.exception(
                "Ошибка Qdrant при batch-поиске в коллекции '%s'",
                collection_name,
            )
            msg = f"Error during batch search in collection '{collection_name}'"
            raise DatabaseError(msg) from e
        except Exception as e:
            logger.exception(
                "Неожиданная ошибка при batch-поиске в коллекции '%s'",
                collection_name,
            )
            msg = "Unexpected error during batch search"
            raise DatabaseError(msg) from e

        logger.debug(
            "Поиск batch (%s запросов) в '%s' завершен.",
            len(requests),
            collection_name,
        )
        return batch_result
