# src/kirana/api/routers/documents.py

from pathlib import Path
from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from kirana.api.dependencies import get_source_doc_repo
from kirana.api.schemas import (
    DocumentListItem,
    DocumentListRequest,
    DocumentListResponse,
    DocumentStatsResponse,
    DocumentStatusResponse,
    ProcessDocumentRequest,
    ProcessDocumentResponse,
    ReprocessDocumentRequest,
    validate_ingest_filepath_for_api,
)
from kirana.config.ingest_path import normalize_ingest_filepath
from kirana.config.settings import settings
from kirana.core.metrics import (
    active_documents,
    api_request_duration_seconds,
    processing_requests_total,
    track_duration,
)
from kirana.database import schemas as db_schemas
from kirana.database.postgres.repositories import SourceDocumentRepository
from kirana.tasks.document_processing import process_document_task

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

_STATUS_COUNT_KEYS = ("pending", "processing", "completed", "failed", "incomplete")


@router.post(
    "/process",
    response_model=ProcessDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Обработать документ",
    description="""
    Запускает асинхронную обработку документа через Celery.

    **MVP / продакшен-путь:** только **FB2** (FictionBook 2.0) — полноценный парсер и метаданные.
    Расширение **pdf** в реестре — **заглушка** (тестовый текст). **txt**: чтение файла (utf-8/cp1251), сцены по строке «* * *», лёгкие метаданные из шапки (оглавление «Глава N» → автор → название).
    DOCX/HTML в реестр парсеров не подключены. Подробности: `docs/architecture.md`, `docs/FB2_INPUT_CONTRACT.md`.

    **Требуется LLM** на стороне Celery worker (кореференция и суммаризация чанков после векторизации).

    **Процесс обработки:**
    1. Документ парсится и извлекается структура
    2. Текст разбивается на чанки согласно параметрам
    3. Чанки векторизуются и сохраняются в Qdrant
    4. Метаданные индексируются в Elasticsearch
    5. Структура сохраняется в PostgreSQL
    6. Опционально: извлечение именованных сущностей (NER) с использованием GLiNER

    **Rate Limit:** 10 запросов в минуту

    **Примеры использования:**
    - Обработка книги FB2 с дефолтными параметрами (рекомендуемый путь)
    - Эталон для смоук-теста: `src/kirana/library/raw/mvp_golden.fb2` (путь на диске должен совпадать у API и worker)

    **Возможные ошибки:**
    - `400 ValidationError`: Неверные параметры запроса
    - `404 NotFoundError`: Файл не найден
    - `429 RateLimitExceeded`: Превышен лимит запросов
    - `500 ProcessingError`: Ошибка при создании задачи обработки
    """,
    responses={
        202: {"description": "Документ принят в обработку"},
        400: {"description": "Ошибка валидации"},
        404: {"description": "Файл не найден"},
        429: {"description": "Превышен лимит запросов"},
        500: {"description": "Внутренняя ошибка сервера"},
    },
)
@track_duration(
    api_request_duration_seconds,
    labels={"method": "POST", "endpoint": "/api/v1/documents/process"},
)
async def process_document(  # — responses заданы в @router.post выше
    _http_request: Request,
    request: ProcessDocumentRequest,
    source_doc_repo: Annotated[SourceDocumentRepository, Depends(get_source_doc_repo)],
) -> ProcessDocumentResponse:
    """Обрабатывает документ асинхронно через Celery.

    Документ добавляется в очередь обработки и обрабатывается в фоновом
    режиме. Статус обработки можно отслеживать через endpoint
    `/documents/{source_id}/status`.
    """
    try:
        resolved_filepath = normalize_ingest_filepath(
            request.filepath,
            host_prefix=settings.ingest_filepath_host_prefix,
            container_prefix=settings.ingest_filepath_container_prefix,
        )
        source_doc = await source_doc_repo.create(
            doc_in=db_schemas.SourceDocumentCreate(
                filepath=resolved_filepath,
                original_filename=Path(resolved_filepath).name,
                original_format=Path(resolved_filepath).suffix[1:]
                if Path(resolved_filepath).suffix
                else None,
            ),
        )

        active_documents.inc()
        processing_requests_total.labels(status="pending").inc()

        task = process_document_task.delay(
            filepath=resolved_filepath,
            source_id=source_doc.source_id,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            chunker_strategy=request.chunker_strategy,
            embedding_model=request.embedding_model,
            qdrant_collection_name=request.qdrant_collection_name,
            process_only_chunks=request.process_only_chunks,
        )

        logger.info(
            "Задача обработки документа %s отправлена в Celery. Task ID: %s",
            source_doc.source_id,
            task.id,
        )

        # До этого момента в БД был default «pending»: воркер меняет статус только при
        # старте задачи. Если Celery не подключён к тому же брокеру, запись оставалась
        # бы «pending» при уже принятом 202 — путаница с ответом API («processing»).
        await source_doc_repo.update_status(
            source_id=source_doc.source_id,
            status="processing",
            error_message=None,
        )

        return ProcessDocumentResponse(
            source_id=source_doc.source_id,
            status="processing",
            message=f"Документ принят в обработку. Task ID: {task.id}",
        )

    except Exception as e:
        logger.exception("Неожиданная ошибка при создании задачи обработки документа")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка создания задачи обработки: {e!s}",
        ) from e


@router.post(
    "/{source_id}/reprocess",
    response_model=ProcessDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Повторно обработать документ",
    description="""
    Запускает тот же Celery-пайплайн, что и ``POST /documents/process``, но для **уже существующего**
    ``source_id`` — без создания новой записи источника. Нужен для смены ``chunk_size`` / ``chunk_overlap``
    и повторного полного прогона.

    Путь к файлу берётся из тела запроса (если задан ``filepath``) или из БД.
    """,
    responses={
        202: {"description": "Перезапуск принят"},
        404: {"description": "Документ не найден"},
        500: {"description": "Ошибка постановки задачи"},
    },
)
@track_duration(
    api_request_duration_seconds,
    labels={"method": "POST", "endpoint": "/api/v1/documents/{source_id}/reprocess"},
)
async def reprocess_document(
    source_id: UUID,
    request: ReprocessDocumentRequest,
    source_doc_repo: Annotated[SourceDocumentRepository, Depends(get_source_doc_repo)],
) -> ProcessDocumentResponse:
    """Повторная обработка: ``process_document_task`` с тем же ``source_id``."""
    try:
        document = await source_doc_repo.get(source_id=source_id)
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Документ с ID {source_id} не найден",
            )

        resolved_filepath = (
            request.filepath
            if request.filepath is not None
            else validate_ingest_filepath_for_api(document.filepath)
        )

        active_documents.inc()
        processing_requests_total.labels(status="pending").inc()

        task = process_document_task.delay(
            filepath=resolved_filepath,
            source_id=source_id,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            chunker_strategy=request.chunker_strategy,
            embedding_model=request.embedding_model,
            qdrant_collection_name=request.qdrant_collection_name,
            process_only_chunks=request.process_only_chunks,
        )

        logger.info(
            "Повторная обработка source_id=%s поставлена в Celery. Task ID: %s",
            source_id,
            task.id,
        )

        await source_doc_repo.update_status(
            source_id=source_id,
            status="processing",
            error_message=None,
        )

        return ProcessDocumentResponse(
            source_id=source_id,
            status="processing",
            message=f"Повторная обработка принята. Task ID: {task.id}",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Ошибка при постановке повторной обработки документа")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка создания задачи обработки: {e!s}",
        ) from e


@router.get(
    "/stats",
    response_model=DocumentStatsResponse,
    summary="Статистика документов",
    description="Агрегированные счётчики по статусам обработки (COUNT в БД, без загрузки списка).",
)
async def get_document_stats(
    source_doc_repo: Annotated[SourceDocumentRepository, Depends(get_source_doc_repo)],
) -> DocumentStatsResponse:
    """Возвращает общее число документов и разбивку по ``processing_status``."""
    raw_counts = await source_doc_repo.count_by_status()
    counts = {key: raw_counts.get(key, 0) for key in _STATUS_COUNT_KEYS}
    for status, count in raw_counts.items():
        if status not in counts:
            counts[status] = count
    return DocumentStatsResponse(total=sum(raw_counts.values()), counts=counts)


@router.get(
    "/{source_id}/status",
    response_model=DocumentStatusResponse,
    summary="Получить статус документа",
    description="""
    Возвращает текущий статус обработки документа.

    **Возможные статусы:**
    - `pending` - Запись создана, задача в брокер ещё не отправлена (кратковременно)
    - `processing` - Задача принята брокером (после 202) и/или воркер её выполняет
    - `incomplete` - Парсинг/чанки готовы, идёт векторизация и LLM-шаги
    - `completed` - Обработка завершена успешно
    - `failed` - Обработка завершилась с ошибкой

    Дополнительно: `pipeline_stage` (этап пайплайна), `indexing_status`,
    `indexing_error`, `indexing_updated_at` — для отладки и UI.
    """,
    responses={
        200: {"description": "Статус документа получен"},
        404: {"description": "Документ не найден"},
    },
)
async def get_document_status(  # — responses заданы в @router.get выше
    source_id: UUID,
    source_doc_repo: Annotated[SourceDocumentRepository, Depends(get_source_doc_repo)],
) -> DocumentStatusResponse:
    """Получает статус обработки документа."""
    document = await source_doc_repo.get(source_id=source_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Документ с ID {source_id} не найден",
        )

    idx_at = document.indexing_updated_at
    return DocumentStatusResponse(
        source_id=document.source_id,
        status=document.processing_status,
        error_message=document.error_message,
        added_timestamp=document.added_timestamp.isoformat(),
        pipeline_stage=document.pipeline_stage,
        indexing_status=document.indexing_status,
        indexing_error=document.indexing_error,
        indexing_updated_at=idx_at.isoformat() if idx_at else None,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="Список документов",
    description="Возвращает список документов с пагинацией",
)
async def list_documents(
    request: Annotated[DocumentListRequest, Depends()],
    source_doc_repo: Annotated[SourceDocumentRepository, Depends(get_source_doc_repo)],
) -> DocumentListResponse:
    """Получает список документов."""
    documents = await source_doc_repo.list(
        skip=request.skip,
        limit=request.limit,
    )

    if request.status:
        documents = [d for d in documents if d.processing_status == request.status]

    return DocumentListResponse(
        documents=[
            DocumentListItem(
                source_id=doc.source_id,
                original_filename=doc.original_filename,
                status=doc.processing_status,
                added_timestamp=doc.added_timestamp.isoformat(),
            )
            for doc in documents
        ],
        total=len(documents),
        skip=request.skip,
        limit=request.limit,
    )
