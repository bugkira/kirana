# src/kirana/api/routers/research.py

"""Read-only эндпоинты для исследования корпуса: co-occurrence сущностей и тексты чанков."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from kirana.api.dependencies import (
    get_chunk_repo,  # noqa: TCH001
    get_entity_repo,  # noqa: TCH001
    get_es_client,  # noqa: TCH001
    get_ner_repo,  # noqa: TCH001
)
from kirana.api.schemas import (
    ResearchChunksByEntitiesRequest,
    ResearchChunksByEntitiesResponse,
    ResearchChunkTextItem,
    ResearchChunkTextsRequest,
    ResearchChunkTextsResponse,
)
from kirana.database.elastic_search.client import ElasticsearchClient  # noqa: TCH001
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    ChunkRepository,  # noqa: TCH001
    EntityRepository,  # noqa: TCH001
    NamedEntityMentionRepository,  # noqa: TCH001
)

if TYPE_CHECKING:
    from uuid import UUID

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["research"])


@router.post(
    "/research/chunks-by-entities",
    response_model=ResearchChunksByEntitiesResponse,
    summary="Чанки с co-occurrence сущностей",
    description=(
        "Возвращает chunk_id документа, где есть упоминания **всех** указанных "
        "канонических сущностей. Учитываются только строки named_entity_mentions "
        "с непустым entity_id (после coref/storage); без связи пересечение может "
        "быть пустым."
    ),
    responses={
        200: {"description": "Успех"},
        400: {"description": "Некорректный запрос"},
        404: {"description": "Не найдены сущности по canonical_names"},
        500: {"description": "Ошибка БД"},
    },
)
async def research_chunks_by_entities(
    body: ResearchChunksByEntitiesRequest,
    ner_repo: Annotated[NamedEntityMentionRepository, Depends(get_ner_repo)],
    entity_repo: Annotated[EntityRepository, Depends(get_entity_repo)],
) -> ResearchChunksByEntitiesResponse:
    resolved_ids: list[UUID] = []
    if body.entity_ids:
        resolved_ids = list(dict.fromkeys(body.entity_ids))
    elif body.canonical_names:
        missing: list[str] = []
        for name in body.canonical_names:
            row = await entity_repo.get_by_canonical_name(
                processed_doc_id=body.processed_doc_id,
                canonical_name=name,
            )
            if row is None:
                missing.append(name)
            else:
                resolved_ids.append(row.entity_id)
        if missing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"message": "Сущности не найдены по имени", "missing_canonical_names": missing},
            )

    try:
        chunk_ids, truncated = await ner_repo.list_chunk_ids_for_entity_filter(
            processed_doc_id=body.processed_doc_id,
            entity_ids=resolved_ids,
            match=body.entity_match,
            max_chunks=body.max_chunks,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except DatabaseError as e:
        logger.exception("research_chunks_by_entities: database error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ошибка базы данных при фильтрации чанков по сущностям",
        ) from e

    return ResearchChunksByEntitiesResponse(
        chunk_ids=chunk_ids,
        resolved_entity_ids=resolved_ids,
        truncated=truncated,
    )


@router.post(
    "/research/chunk-texts",
    response_model=ResearchChunkTextsResponse,
    summary="Тексты чанков из Elasticsearch",
    description=(
        "Проверяет, что все chunk_id принадлежат processed_doc_id, затем загружает "
        "text_content_original из ES (до 32 чанков за запрос)."
    ),
    responses={
        200: {"description": "Успех"},
        400: {"description": "Чанки не из документа или пустой список"},
        503: {"description": "ES недоступен"},
        500: {"description": "Ошибка ES/БД"},
    },
)
async def research_chunk_texts(
    body: ResearchChunkTextsRequest,
    chunk_repo: Annotated[ChunkRepository, Depends(get_chunk_repo)],
    es_client: Annotated[ElasticsearchClient, Depends(get_es_client)],
) -> ResearchChunkTextsResponse:
    ordered = list(dict.fromkeys(body.chunk_ids))
    try:
        allowed = await chunk_repo.filter_chunk_ids_for_document(
            processed_doc_id=body.processed_doc_id,
            chunk_ids=ordered,
        )
    except DatabaseError as e:
        logger.exception("research_chunk_texts: database error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ошибка базы данных при проверке чанков",
        ) from e

    if len(allowed) != len(ordered):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Один или несколько chunk_id не принадлежат указанному processed_doc_id",
        )

    try:
        texts_map = await es_client.get_chunk_texts_bulk(chunk_ids=ordered)
    except DatabaseError as e:
        logger.exception("research_chunk_texts: elasticsearch error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ошибка Elasticsearch при загрузке текстов",
        ) from e

    max_chars = body.max_chars_per_chunk
    chunks: list[ResearchChunkTextItem] = []
    for cid in ordered:
        raw = texts_map.get(cid, "")
        if max_chars is not None and len(raw) > max_chars:
            raw = raw[:max_chars]
        chunks.append(ResearchChunkTextItem(chunk_id=cid, text=raw))

    return ResearchChunkTextsResponse(chunks=chunks)
