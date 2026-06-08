# src/kirana/tasks/document_processing.py
# pylint: disable=import-outside-toplevel  # ChatOpenAI внутри задач — ленивая загрузка тяжёлой зависимости

import asyncio
from typing import Any
from uuid import UUID

import structlog
import tiktoken
from celery import Task
from langchain_core.language_models import BaseLanguageModel
from pydantic import SecretStr

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    NamedEntityMentionRepository,
    NerEntityCategoryRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.database.qdrant.client import VectorDBClient
from kirana.processing.common.models import ProcessingStatus
from kirana.processing.container import PipelineDependencies
from kirana.processing.exceptions import ProcessingError
from kirana.processing.pipeline import (
    ProcessingPipelineConfig,
    run_processing_pipeline,
)
from kirana.tasks.app import celery_app

logger = structlog.get_logger(__name__)

# Один event loop на процесс воркера Celery. Закрывать его после каждой задачи
# нельзя: AsyncEngine SQLAlchemy/asyncpg оставляет Future'ы, привязанные к старому
# loop → «attached to a different loop» на следующей задаче.
_celery_worker_loop: asyncio.AbstractEventLoop | None = None


# ---------------------------------------------------------------------------
# Event loop helpers
# ---------------------------------------------------------------------------


def _get_event_loop() -> asyncio.AbstractEventLoop:
    """Возвращает долгоживущий event loop для этого процесса воркера."""
    global _celery_worker_loop
    if _celery_worker_loop is None or _celery_worker_loop.is_closed():
        _celery_worker_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_celery_worker_loop)
    return _celery_worker_loop


def _drain_pending_tasks(loop: asyncio.AbstractEventLoop) -> None:
    """Отменяет висящие задачи на loop без закрытия самого loop."""
    try:
        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    except OSError as e:
        logger.warning("Ошибка при очистке pending задач: %s", e)


def _close_loop_gracefully(loop: asyncio.AbstractEventLoop) -> None:
    """Отменяет pending-задачи и закрывает loop (только если loop больше не нужен)."""
    _drain_pending_tasks(loop)
    try:
        loop.close()
    except OSError as e:
        logger.warning("Ошибка при закрытии event loop: %s", e)


def _run_async(loop: asyncio.AbstractEventLoop, coro: Any) -> Any:
    """Выполняет корутину в заданном loop (синхронная обёртка для Celery)."""
    return loop.run_until_complete(coro)


# ---------------------------------------------------------------------------
# DB status updates (async, run via _run_async)
# ---------------------------------------------------------------------------


async def _update_document_status_failed(
    session_manager: Any,
    source_id: UUID,
    error_message: str,
) -> None:
    """Обновляет статус документа на «failed» с сообщением об ошибке."""
    from kirana.processing.steps import initialization_step

    async with session_manager.get_session() as session:
        repo = SourceDocumentRepository(session=session)
        await initialization_step.mark_as_failed(
            source_id=source_id,
            error_message=error_message,
            source_doc_repo=repo,
        )


# ---------------------------------------------------------------------------
# Failure handler: update status, close loop, optionally retry
# ---------------------------------------------------------------------------


def _handle_task_failure(
    loop: asyncio.AbstractEventLoop | None,
    source_id: UUID | None,
    session_manager: Any,
    error_message: str,
    *,
    task_self: Task | None = None,
    exc: BaseException | None = None,
    should_retry: bool = False,
) -> dict[str, Any]:
    """При ошибке: обновляет статус в БД, закрывает loop, при необходимости
    retry.

    Возвращает result-словарь.
    """
    if source_id and session_manager and loop is not None and not loop.is_closed():
        try:
            _run_async(
                loop,
                _update_document_status_failed(session_manager, source_id, error_message),
            )
        except (DatabaseError, OSError, RuntimeError):
            logger.exception(
                "Критическая ошибка: не удалось обновить статус документа %s на FAILED",
                source_id,
            )
    if loop is not None and not loop.is_closed():
        _drain_pending_tasks(loop)
    if should_retry and task_self is not None and exc is not None and isinstance(exc, Exception):
        task_self.retry(exc=exc, countdown=60)
    return {
        "source_id": str(source_id) if source_id else None,
        "status": "failed",
        "error": error_message,
    }


# ---------------------------------------------------------------------------
# Pipeline config, LLM, tokenizer
# ---------------------------------------------------------------------------


def _build_pipeline_config(
    qdrant_collection_name: str | None = None,
    chunker_strategy: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedding_model: str | None = None,
    *,
    process_only_chunks: bool | None = None,
) -> ProcessingPipelineConfig:
    """Собирает конфиг пайплайна из аргументов задачи и настроек."""
    return ProcessingPipelineConfig(
        qdrant_chunk_collection_name=qdrant_collection_name or settings.qdrant_collection_name,
        chunker_strategy=chunker_strategy or settings.chunker_strategy,
        chunk_size=settings.chunk_size if chunk_size is None else chunk_size,
        chunk_overlap=settings.chunk_overlap if chunk_overlap is None else chunk_overlap,
        keep_separator=settings.chunker_keep_separator,
        vectorizer_model=embedding_model or settings.embedding_model,
        process_only_chunks=(
            process_only_chunks if process_only_chunks is not None else settings.process_only_chunks
        ),
    )


def _get_tokenizer(chunker_strategy: str | None) -> tiktoken.Encoding | None:
    """Возвращает токенизатор для стратегии token_overlap или None."""
    if chunker_strategy != "token_overlap":
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except (ImportError, ValueError, KeyError) as e:
        logger.warning("Не удалось загрузить токенизатор: %s", e)
        return None


def _create_openai_llm() -> BaseLanguageModel[Any] | None:
    if not settings.openai_api_key:
        logger.warning(
            "OpenAI API key не установлен, генерация резюме будет недоступна",
        )
        return None

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        logger.warning(
            "Не удалось импортировать LLM библиотеку: %s. Генерация резюме будет недоступна.",
            e,
        )
        return None

    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    llm_kwargs: dict[str, Any] = {
        "model": settings.llm_model_name,
        "temperature": settings.llm_temperature,
        "api_key": SecretStr(settings.openai_api_key),
    }
    if settings.openai_base_url:
        llm_kwargs["base_url"] = settings.openai_base_url
    if settings.llm_max_tokens:
        llm_kwargs["model_kwargs"] = {"max_tokens": settings.llm_max_tokens}

    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai",
        model=settings.llm_model_name,
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client

    try:
        llm = ChatOpenAI(**llm_kwargs)
    except (ValueError, TypeError, AttributeError):
        logger.exception(
            "Ошибка при инициализации OpenAI LLM. Генерация резюме будет недоступна.",
        )
        return None

    logger.info("LLM инициализирован для задач: OpenAI %s", settings.llm_model_name)
    return llm


def _create_ollama_llm() -> BaseLanguageModel[Any] | None:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        logger.warning(
            "Не удалось импортировать LLM библиотеку: %s. Генерация резюме будет недоступна.",
            e,
        )
        return None

    try:
        llm = ChatOpenAI(
            model=settings.ollama_model,
            base_url=f"{settings.ollama_base_url}/v1",
            api_key=SecretStr("not-needed"),
            temperature=settings.llm_temperature,
            timeout=60,
        )
    except (ValueError, TypeError, AttributeError):
        logger.exception(
            "Ошибка при инициализации Ollama-совместимого LLM. "
            "Генерация резюме будет недоступна.",
        )
        return None

    logger.info(
        "LLM инициализирован для задач: OpenAI-совместимый %s на %s",
        settings.ollama_model,
        settings.ollama_base_url,
    )
    return llm


def _create_local_llm() -> BaseLanguageModel[Any] | None:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        logger.warning(
            "Не удалось импортировать LLM библиотеку: %s. Генерация резюме будет недоступна.",
            e,
        )
        return None

    local_base = (settings.openai_base_url or "http://localhost:1234").rstrip("/")
    if not local_base.endswith("/v1"):
        local_base = f"{local_base}/v1"
    local_model = settings.llm_model_name or settings.ollama_model

    try:
        llm = ChatOpenAI(
            model=local_model,
            base_url=local_base,
            api_key=SecretStr("not-needed"),
            temperature=settings.llm_temperature,
            timeout=60,
        )
    except (ValueError, TypeError, AttributeError):
        logger.exception(
            "Ошибка при инициализации локального LLM. Генерация резюме будет недоступна.",
        )
        return None

    logger.info(
        "LLM инициализирован для задач: локальный сервер %s (модель: %s)",
        local_base,
        local_model,
    )
    return llm


def _create_llm() -> BaseLanguageModel[Any] | None:
    """Создаёт LLM из настроек для генерации резюме.

    При ошибке возвращает None.
    """
    provider = settings.llm_provider
    llm: BaseLanguageModel[Any] | None

    try:
        if provider == "openai":
            llm = _create_openai_llm()
        elif provider == "ollama":
            llm = _create_ollama_llm()
        elif provider == "local":
            llm = _create_local_llm()
        else:
            logger.info(
                "LLM провайдер %s не поддерживается, LLM не будет инициализирован",
                provider,
            )
            llm = None
    except (ImportError, ValueError, OSError, RuntimeError):
        logger.exception(
            "Ошибка при инициализации LLM. Генерация резюме будет недоступна.",
        )
        llm = None

    return llm


# ---------------------------------------------------------------------------
# Pipeline execution (async, run via _run_async)
# ---------------------------------------------------------------------------


async def _run_pipeline(
    session_manager: Any,
    filepath: str,
    pipeline_config: ProcessingPipelineConfig,
    source_id_override: UUID | None,
    es_client: ElasticsearchClient,
    vector_db_client: VectorDBClient,
    tokenizer: tiktoken.Encoding | None,
    llm: BaseLanguageModel[Any] | None,
) -> tuple[UUID, ProcessingStatus]:
    """Запускает пайплайн обработки в одной сессии БД.

    Закрывает клиенты в finally.
    """
    async with session_manager.get_session() as session:
        source_doc_repo = SourceDocumentRepository(session=session)
        processed_doc_repo = ProcessedDocumentRepository(session=session)
        structural_unit_repo = StructuralUnitRepository(session=session)
        chunk_repo = ChunkRepository(session=session)
        ner_repo = NamedEntityMentionRepository(session=session)
        entity_repo = EntityRepository(session=session)
        ner_category_repo = NerEntityCategoryRepository(session=session)

        dependencies = PipelineDependencies(
            source_doc_repo=source_doc_repo,
            processed_doc_repo=processed_doc_repo,
            structural_unit_repo=structural_unit_repo,
            chunk_pg_repo=chunk_repo,
            es_client=es_client,
            vector_db_client=vector_db_client,
            ner_repo=ner_repo,
            ner_category_repo=ner_category_repo,
            entity_repo=entity_repo,
        )

        if source_id_override:
            await source_doc_repo.update_status(
                source_id=source_id_override,
                status="processing",
                error_message=None,
            )
            logger.info("Статус документа %s обновлен на 'processing'", source_id_override)

        try:
            source_id_result, status = await run_processing_pipeline(
                filepath=filepath,
                pipeline_config=pipeline_config,
                dependencies=dependencies,
                tokenizer_instance=tokenizer,
                llm=llm,
                source_id_override=source_id_override,
            )
            return source_id_result, status
        finally:
            try:
                await es_client.close()
            except OSError as e:
                logger.warning("Ошибка при закрытии Elasticsearch клиента: %s", e)
            try:
                await vector_db_client.close()
            except OSError as e:
                logger.warning("Ошибка при закрытии Qdrant клиента: %s", e)


# ---------------------------------------------------------------------------
# Celery task and base class
# ---------------------------------------------------------------------------


class DatabaseTask(Task):  # type: ignore[type-arg]  # pylint: disable=abstract-method
    """Базовый класс для задач, требующих доступ к БД.

    run() не переопределён намеренно: тело задачи задаётся декоратором
    @celery_app.task.
    """

    _db_session_manager: Any = None

    @property
    def db_session_manager(self) -> Any:
        """Ленивая инициализация менеджера сессий (повторно после dispose/close)."""
        mgr = db_session_manager
        if mgr._session_factory is None:  # noqa: SLF001 — согласовано с DatabaseSessionManager.close
            mgr.init(
                db_url=settings.postgres_url,
                pool_size=settings.postgres_pool_size,
                max_overflow=settings.postgres_max_overflow,
                echo_sql=settings.postgres_echo_sql,
            )
        self._db_session_manager = mgr
        return mgr


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="kirana.process_document",
    max_retries=3,
    default_retry_delay=60,
)
def process_document_task(
    self: DatabaseTask,
    filepath: str,
    source_id: UUID | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunker_strategy: str | None = None,
    embedding_model: str | None = None,
    qdrant_collection_name: str | None = None,
    *,
    process_only_chunks: bool | None = None,
    **_extra: Any,
) -> dict[str, Any]:
    """Celery задача для асинхронной обработки документа.

    Args:
    -----
        filepath: Путь к файлу для обработки
        source_id: Опциональный ID исходного документа (если уже создан)
        chunk_size: Размер чанка
        chunk_overlap: Перекрытие чанков
        chunker_strategy: Стратегия чанкинга
        embedding_model: Модель для векторизации
        qdrant_collection_name: Имя коллекции Qdrant
        **_extra: устаревшие/лишние аргументы из очереди (игнорируются)

    Returns:
    --------
        Словарь с результатами: {"source_id", "status", "error"}
    """
    loop: asyncio.AbstractEventLoop | None = None
    try:
        loop = _get_event_loop()

        pipeline_config = _build_pipeline_config(
            qdrant_collection_name=qdrant_collection_name,
            chunker_strategy=chunker_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
            process_only_chunks=process_only_chunks,
        )

        es_client = ElasticsearchClient(
            hosts=settings.elasticsearch_hosts,
            api_key=settings.elasticsearch_api_key,
            username=settings.elasticsearch_username,
            password=settings.elasticsearch_password,
            verify_certs=settings.elasticsearch_verify_certs,
            ca_certs=settings.elasticsearch_ca_certs,
            timeout=settings.elasticsearch_timeout,
            max_retries=settings.elasticsearch_max_retries,
        )
        vector_db_client = VectorDBClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
            timeout=settings.qdrant_timeout,
        )

        tokenizer = _get_tokenizer(chunker_strategy)
        llm = _create_llm()

        try:
            source_id_result, processing_status = _run_async(
                loop,
                _run_pipeline(
                    self.db_session_manager,
                    filepath,
                    pipeline_config,
                    source_id,
                    es_client,
                    vector_db_client,
                    tokenizer,
                    llm,
                ),
            )
        except RuntimeError as e:
            if "attached to a different loop" in str(e):
                logger.warning(
                    "Разные event loop и пул БД: dispose и новый loop: %s",
                    e,
                )
                try:
                    _run_async(loop, db_session_manager.close())
                except (DatabaseError, OSError, RuntimeError):
                    logger.exception("Не удалось dispose движка БД после ошибки loop")
                global _celery_worker_loop
                _celery_worker_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(_celery_worker_loop)
                loop = _celery_worker_loop
                source_id_result, processing_status = _run_async(
                    loop,
                    _run_pipeline(
                        self.db_session_manager,
                        filepath,
                        pipeline_config,
                        source_id,
                        es_client,
                        vector_db_client,
                        tokenizer,
                        llm,
                    ),
                )
            else:
                raise
        finally:
            _drain_pending_tasks(loop)

        logger.info(
            "Документ %s успешно обработан. Статус: %s",
            source_id_result,
            processing_status.value,
        )
        if settings.fandom_wiki_enabled and processing_status in (
            ProcessingStatus.COMPLETED,
            ProcessingStatus.COMPLETED_WITH_WARNINGS,
        ):
            try:
                from kirana.tasks.fandom_wiki_tasks import (
                    build_fandom_wiki_for_processed_doc_task,
                    fetch_processed_doc_id_for_source,
                )

                processed_doc_uuid = _run_async(
                    loop,
                    fetch_processed_doc_id_for_source(
                        self.db_session_manager,
                        source_id=source_id_result,
                    ),
                )
                if processed_doc_uuid:
                    build_fandom_wiki_for_processed_doc_task.delay(str(processed_doc_uuid))
                    logger.info(
                        "Поставлена задача fandom_wiki для processed_doc_id=%s",
                        processed_doc_uuid,
                    )
            except Exception:
                logger.exception(
                    "Не удалось поставить задачу fandom_wiki для source_id=%s",
                    source_id_result,
                )

        return {
            "source_id": str(source_id_result),
            "status": processing_status.value,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        # Намеренно: ловим любую ошибку задачи и передаём в _process_document_task_error.
        return _process_document_task_error(self, filepath, source_id, loop, e)


def _process_document_task_error(
    self: DatabaseTask,
    filepath: str,
    source_id: UUID | None,
    loop: asyncio.AbstractEventLoop | None,
    e: BaseException,
) -> dict[str, Any]:
    """Обрабатывает исключение в process_document_task: логирует и вызывает
    _handle_task_failure."""
    if isinstance(e, ProcessingError):
        logger.exception("Ошибка обработки документа %s", filepath)
        return _handle_task_failure(
            loop,
            source_id,
            self.db_session_manager,
            e.message,
            should_retry=False,
        )
    if isinstance(e, ValueError | TypeError | AttributeError | ConnectionError | TimeoutError):
        logger.exception("Ошибка при обработке документа %s", filepath)
        return _handle_task_failure(
            loop,
            source_id,
            self.db_session_manager,
            f"Unexpected error: {e!s}",
            should_retry=False,
        )
    logger.exception("Неожиданная ошибка при обработке документа %s", filepath)
    return _handle_task_failure(
        loop,
        source_id,
        self.db_session_manager,
        f"Unexpected error: {e!s}",
        task_self=self,
        exc=e,
        should_retry=True,
    )
