# src/kirana/api/routers/summaries.py

from typing import Annotated, NoReturn
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from kirana.api.dependencies import (
    get_chunk_repo,
    get_es_client,
    get_processed_doc_repo,
    get_structural_unit_repo,
)
from kirana.api.schemas import SummaryResponse
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    ProcessedDocumentRepository,
    StructuralUnitRepository,
)

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["summaries"])


def _raise_summary_http(detail: str, exc: Exception) -> NoReturn:
    """Проброс HTTP 500 для summaries (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=detail,
    ) from exc


def _summary_not_found(detail: str) -> NoReturn:
    """Поднимает 404 для summaries (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=detail,
    )


def _reraise_http(exc: HTTPException) -> NoReturn:
    """Проброс HTTPException (TRY301)."""
    raise exc


@router.get(
    "/chunks/{chunk_id}/summary",
    response_model=SummaryResponse,
    summary="Получить резюме чанка",
    description="Возвращает резюме для указанного чанка",
)
async def get_chunk_summary(
    chunk_id: UUID,
    es: Annotated[ElasticsearchClient, Depends(get_es_client)],
    chunk_repo: Annotated[ChunkRepository, Depends(get_chunk_repo)],
) -> SummaryResponse:
    """Получает резюме чанка."""
    try:
        chunk = await chunk_repo.get(chunk_id=chunk_id)
        if not chunk:
            _summary_not_found(f"Чанк с ID {chunk_id} не найден")

        summaries = await es.search_summaries(
            summarized_object_id=chunk_id,
            summarized_object_type="chunk",
        )

        if not summaries:
            _summary_not_found(f"Резюме для чанка {chunk_id} не найдено")

        summary = summaries[0]
        return SummaryResponse(
            summary_id=summary.summary_id,
            summarized_object_id=summary.summarized_object_id,
            summarized_object_type=summary.summarized_object_type,
            summary_text=summary.summary_text,
            summary_model_name=summary.summary_model_name,
        )

    except HTTPException as e:
        _reraise_http(e)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка → 500 с сообщением.
        logger.exception("Ошибка при получении резюме чанка %s", chunk_id)
        _raise_summary_http(f"Ошибка получения резюме чанка: {e!s}", e)


@router.get(
    "/units/{unit_id}/summary",
    response_model=SummaryResponse,
    summary="Получить резюме структурной единицы",
    description="Возвращает резюме для указанной структурной единицы",
)
async def get_unit_summary(
    unit_id: UUID,
    es: Annotated[ElasticsearchClient, Depends(get_es_client)],
    unit_repo: Annotated[StructuralUnitRepository, Depends(get_structural_unit_repo)],
) -> SummaryResponse:
    """Получает резюме структурной единицы."""
    try:
        unit = await unit_repo.get(unit_id=unit_id)
        if not unit:
            _summary_not_found(f"Структурная единица с ID {unit_id} не найдена")

        summaries = await es.search_summaries(
            summarized_object_id=unit_id,
            summarized_object_type="unit",
        )

        if not summaries:
            _summary_not_found(f"Резюме для структурной единицы {unit_id} не найдено")

        summary = summaries[0]
        return SummaryResponse(
            summary_id=summary.summary_id,
            summarized_object_id=summary.summarized_object_id,
            summarized_object_type=summary.summarized_object_type,
            summary_text=summary.summary_text,
            summary_model_name=summary.summary_model_name,
        )

    except HTTPException as e:
        _reraise_http(e)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка → 500.
        logger.exception("Ошибка при получении резюме единицы %s", unit_id)
        _raise_summary_http(f"Ошибка получения резюме единицы: {e!s}", e)


@router.get(
    "/documents/{processed_doc_id}/summary",
    response_model=SummaryResponse,
    summary="Получить резюме документа",
    description="Возвращает резюме документа (агрегация резюме корневых единиц)",
)
async def get_document_summary(
    processed_doc_id: UUID,
    es: Annotated[ElasticsearchClient, Depends(get_es_client)],
    processed_doc_repo: Annotated[ProcessedDocumentRepository, Depends(get_processed_doc_repo)],
    unit_repo: Annotated[StructuralUnitRepository, Depends(get_structural_unit_repo)],
) -> SummaryResponse:
    """Получает резюме документа."""
    try:
        doc = await processed_doc_repo.get(processed_doc_id=processed_doc_id)
        if not doc:
            _summary_not_found(f"Документ с ID {processed_doc_id} не найден")

        units = await unit_repo.list_by_document(processed_doc_id=processed_doc_id)
        root_units = [u for u in units if u.parent_unit_id is None]

        if not root_units:
            _summary_not_found(f"Корневые единицы для документа {processed_doc_id} не найдены")

        root_summaries = []
        for unit in root_units:
            summaries = await es.search_summaries(
                summarized_object_id=unit.unit_id,
                summarized_object_type="unit",
            )
            if summaries:
                root_summaries.append(summaries[0].summary_text)

        if not root_summaries:
            _summary_not_found(f"Резюме для документа {processed_doc_id} не найдено")

        combined_summary = "\n\n".join(root_summaries)
        first_summary_id = root_units[0].unit_id

        return SummaryResponse(
            summary_id=first_summary_id,
            summarized_object_id=processed_doc_id,
            summarized_object_type="document",
            summary_text=combined_summary,
            summary_model_name=None,
        )

    except HTTPException as e:
        _reraise_http(e)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка → 500.
        logger.exception("Ошибка при получении резюме документа %s", processed_doc_id)
        _raise_summary_http(f"Ошибка получения резюме документа: {e!s}", e)
