# src/kirana/api/routers/search.py

from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from kirana.api.dependencies import get_es_client
from kirana.api.schemas import SearchRequest, SearchResponse, SearchResult
from kirana.core.cache import generate_cache_key, get_from_cache, set_to_cache
from kirana.database.elastic_search.client import ElasticsearchClient

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/search", tags=["search"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Поиск по документам",
    description="""
    Выполняет полнотекстовый поиск по обработанным документам.

    **Тип поиска:** Гибридный (векторный + текстовый через Elasticsearch)
    **Особенности:** Результаты кэшируются, поддерживается фильтрация по метаданным.
    **Rate Limit:** 60 запросов в минуту
    """,
    responses={
        200: {"description": "Поиск выполнен успешно"},
        400: {"description": "Ошибка валидации запроса"},
        500: {"description": "Ошибка поиска"},
    },
)
async def search_documents(  # — responses заданы в @router.post выше
    request: SearchRequest,
    _http_request: Request,
    es: Annotated[ElasticsearchClient, Depends(get_es_client)],
) -> SearchResponse:
    """Выполняет поиск по документам с кэшированием.

    Использует гибридный поиск (векторный + текстовый).
    """
    cache_key = generate_cache_key(
        "search",
        query=request.query,
        limit=request.limit,
        filter_metadata=request.filter_metadata,
    )

    cached_result = await get_from_cache(cache_key)
    if cached_result:
        logger.debug("Результат поиска получен из кэша для запроса: %s", request.query[:50])
        return SearchResponse(**cached_result)

    try:
        results = await es.search_chunks(
            query=request.query,
            filter_metadata=request.filter_metadata,
            limit=request.limit,
        )
    except Exception as e:
        logger.exception("Ошибка при поиске")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка поиска: {e!s}",
        ) from e

    search_results = [
        SearchResult(
            chunk_id=chunk_id,
            processed_doc_id=UUID(str(metadata.get("processed_doc_id")))
            if metadata.get("processed_doc_id")
            else chunk_id,
            source_id=UUID(str(metadata.get("source_id")))
            if metadata.get("source_id")
            else chunk_id,
            unit_id=UUID(str(metadata.get("unit_id"))) if metadata.get("unit_id") else chunk_id,
            content=metadata.get("text_content_original", ""),
            score=float(score),
            metadata=metadata,
        )
        for chunk_id, score, metadata in results
    ]
    response = SearchResponse(
        results=search_results,
        total=len(search_results),
    )
    await set_to_cache(cache_key, response.model_dump())
    return response
