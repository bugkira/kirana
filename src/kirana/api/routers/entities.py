# src/kirana/api/routers/entities.py

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, NoReturn
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy import and_, func, select

from kirana.api.dependencies import (
    get_chunk_repo,  # noqa: TCH001 — используется в Depends() в runtime
    get_ner_category_repo,  # noqa: TCH001
    get_ner_repo,  # noqa: TCH001
)
from kirana.api.schemas import EntitySearchRequest, EntitySearchResponse, EntitySearchResult
from kirana.database import schemas as db_schemas
from kirana.database.exceptions import DatabaseError, DuplicateError
from kirana.database.postgres import models
from kirana.database.postgres.repositories import (
    ChunkRepository,
    NamedEntityMentionRepository,
    NerEntityCategoryRepository,
)

if TYPE_CHECKING:
    from sqlalchemy.sql.expression import ColumnElement

logger = structlog.get_logger(__name__)


def _raise_ner_http(detail: str, exc: Exception) -> NoReturn:
    """Проброс HTTP 500 для NER endpoints (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=detail,
    ) from exc


def _ner_category_not_found(category_id: UUID) -> NoReturn:
    """Поднимает 404 для отсутствующей категории NER (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Категория NER с ID {category_id} не найдена",
    )


router = APIRouter(tags=["entities", "ner-categories"])


@router.post(
    "/entities/search",
    response_model=EntitySearchResponse,
    summary="Поиск сущностей",
    description="Выполняет поиск именованных сущностей по различным критериям. Rate Limit: 60 запросов в минуту",
    responses={
        200: {"description": "Поиск выполнен успешно"},
        500: {"description": "Ошибка при поиске сущностей"},
    },
)
async def search_entities(
    ner_repo: Annotated[NamedEntityMentionRepository, Depends(get_ner_repo)],
    chunk_repo: Annotated[ChunkRepository, Depends(get_chunk_repo)],
    search_request: EntitySearchRequest,
) -> EntitySearchResponse:
    """Выполняет поиск сущностей по различным критериям."""
    try:
        stmt = select(ner_repo.model).join(models.Chunk)
        conditions: list[ColumnElement[bool]] = []

        if search_request.entity_text:
            conditions.append(
                ner_repo.model.entity_text.ilike(f"%{search_request.entity_text}%"),
            )
        if search_request.entity_type:
            conditions.append(ner_repo.model.entity_type == search_request.entity_type)
        if search_request.processed_doc_id:
            conditions.append(models.Chunk.processed_doc_id == search_request.processed_doc_id)
        if search_request.unit_id:
            conditions.append(models.Chunk.unit_id == search_request.unit_id)

        if conditions:
            stmt = stmt.where(and_(*conditions))

        count_stmt = select(func.count()).select_from(stmt.subquery())
        count_result = await ner_repo.session.execute(count_stmt)
        total = count_result.scalar() or 0

        stmt = stmt.order_by(ner_repo.model.entity_text, ner_repo.model.entity_type)
        stmt = stmt.offset(search_request.skip).limit(search_request.limit)

        result = await ner_repo.session.execute(stmt)
        mentions = list(result.scalars().all())

        results = []
        for mention in mentions:
            chunk_stmt = select(models.Chunk).where(models.Chunk.chunk_id == mention.chunk_id)
            chunk_result = await chunk_repo.session.execute(chunk_stmt)
            chunk = chunk_result.scalar_one_or_none()

            if chunk:
                results.append(
                    EntitySearchResult(
                        mention_id=mention.mention_id,
                        entity_text=mention.entity_text,
                        entity_type=mention.entity_type,
                        chunk_id=mention.chunk_id,
                        unit_id=chunk.unit_id,
                        processed_doc_id=chunk.processed_doc_id,
                        start_offset_in_chunk=mention.start_offset_in_chunk,
                        end_offset_in_chunk=mention.end_offset_in_chunk,
                        confidence_score=mention.confidence_score,
                        ner_model_used=mention.ner_model_used,
                    ),
                )

        return EntitySearchResponse(
            results=results,
            total=total,
            limit=search_request.limit,
            skip=search_request.skip,
        )

    except Exception as e:
        logger.exception("Ошибка при поиске сущностей")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка поиска сущностей: {e!s}",
        ) from e


@router.get(
    "/units/{unit_id}/entities",
    response_model=list[db_schemas.AggregatedEntityMention],
    summary="Получить агрегированные сущности единицы",
    description="Возвращает агрегированные сущности для структурной единицы и всех её дочерних единиц.",
)
async def get_unit_entities(
    unit_id: UUID,
    ner_repo: Annotated[NamedEntityMentionRepository, Depends(get_ner_repo)],
) -> list[db_schemas.AggregatedEntityMention]:
    """Получает агрегированные сущности для структурной единицы."""
    try:
        return await ner_repo.get_aggregated_entities_for_unit(unit_id=unit_id)
    except Exception as e:
        logger.exception("Ошибка при получении сущностей единицы %s", unit_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка получения сущностей единицы: {e!s}",
        ) from e


@router.get(
    "/entities/types",
    response_model=list[str],
    summary="Получить список типов сущностей",
    description="Возвращает список всех уникальных типов сущностей, найденных в базе данных.",
)
async def get_entity_types(
    ner_repo: Annotated[NamedEntityMentionRepository, Depends(get_ner_repo)],
) -> list[str]:
    """Получает список уникальных типов сущностей."""
    try:
        return await ner_repo.get_distinct_entity_types()
    except Exception as e:
        logger.exception("Ошибка при получении типов сущностей")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка получения типов сущностей: {e!s}",
        ) from e


@router.post(
    "/ner/categories",
    response_model=db_schemas.NerEntityCategoryRead,
    status_code=status.HTTP_201_CREATED,
    summary="Создать категорию NER",
    description="Создает новую категорию для извлечения именованных сущностей.",
)
async def create_ner_category(
    category_in: db_schemas.NerEntityCategoryCreate,
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> db_schemas.NerEntityCategoryRead:
    """Создает новую категорию NER."""
    try:
        return await category_repo.create(category_in=category_in)
    except DuplicateError as e:
        logger.warning("Попытка создать дублирующуюся категорию NER: %s", e)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Категория с именем '{category_in.category_name}' уже существует",
        ) from e
    except DatabaseError as e:
        logger.exception("Ошибка БД при создании категории NER")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка создания категории NER: {e!s}",
        ) from e
    except Exception as e:
        logger.exception("Неожиданная ошибка при создании категории NER")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка создания категории NER: {e!s}",
        ) from e


@router.get(
    "/ner/categories",
    response_model=list[db_schemas.NerEntityCategoryRead],
    summary="Получить список категорий NER",
    description="Возвращает список всех категорий NER (включая неактивные).",
)
async def list_ner_categories(
    *,
    active_only: bool = False,
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> list[db_schemas.NerEntityCategoryRead]:
    """Получает список категорий NER."""
    try:
        if active_only:
            categories = await category_repo.get_active_categories()
        else:
            categories = await category_repo.list()
    except DatabaseError as e:
        logger.exception("Ошибка БД при получении списка категорий NER")
        _raise_ner_http(f"Ошибка получения списка категорий NER: {e!s}", e)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка → 500.
        logger.exception("Неожиданная ошибка при получении списка категорий NER")
        _raise_ner_http(f"Ошибка получения списка категорий NER: {e!s}", e)
    else:
        return categories


@router.get(
    "/ner/categories/active",
    response_model=list[str],
    summary="Получить список активных категорий NER",
    description="Возвращает список названий активных категорий для использования в NER.",
)
async def get_active_ner_category_names(
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> list[str]:
    """Получает список названий активных категорий NER."""
    try:
        names = await category_repo.get_category_names(active_only=True)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Ошибка при получении названий активных категорий NER")
        _raise_ner_http(f"Ошибка получения названий категорий NER: {e!s}", e)
    else:
        return names


@router.get(
    "/ner/categories/{category_id}",
    response_model=db_schemas.NerEntityCategoryRead,
    summary="Получить категорию NER по ID",
    description="Возвращает информацию о категории NER по её ID.",
)
async def get_ner_category(
    category_id: UUID,
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> db_schemas.NerEntityCategoryRead:
    """Получает категорию NER по ID."""
    try:
        category = await category_repo.get(category_id=category_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Ошибка при получении категории NER %s", category_id)
        _raise_ner_http(f"Ошибка получения категории NER: {e!s}", e)
    if category is None:
        _ner_category_not_found(category_id)
    return category


@router.put(
    "/ner/categories/{category_id}",
    response_model=db_schemas.NerEntityCategoryRead,
    summary="Обновить категорию NER",
    description="Обновляет информацию о категории NER.",
)
async def update_ner_category(
    category_id: UUID,
    category_update: db_schemas.NerEntityCategoryUpdate,
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> db_schemas.NerEntityCategoryRead:
    """Обновляет категорию NER."""
    try:
        category = await category_repo.update(category_id=category_id, data_in=category_update)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Ошибка при обновлении категории NER %s", category_id)
        _raise_ner_http(f"Ошибка обновления категории NER: {e!s}", e)
    if category is None:
        _ner_category_not_found(category_id)
    return category


@router.delete(
    "/ner/categories/{category_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Удалить категорию NER",
    description="Удаляет категорию NER по её ID.",
)
async def delete_ner_category(
    category_id: UUID,
    category_repo: Annotated[NerEntityCategoryRepository, Depends(get_ner_category_repo)],
) -> Response:
    """Удаляет категорию NER."""
    try:
        deleted = await category_repo.delete(category_id=category_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.exception("Ошибка при удалении категории NER %s", category_id)
        _raise_ner_http(f"Ошибка удаления категории NER: {e!s}", e)
    if deleted is None:
        _ner_category_not_found(category_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
