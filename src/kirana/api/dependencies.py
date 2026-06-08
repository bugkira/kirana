# src/kirana/api/dependencies.py

from collections.abc import AsyncIterator
from typing import Annotated, Any, cast

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    EntityRepository,
    FandomWikiRepository,
    NamedEntityMentionRepository,
    NerEntityCategoryRepository,
    ProcessedDocumentRepository,
    SourceDocumentRepository,
    StructuralUnitRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.database.qdrant.client import VectorDBClient
from kirana.integrations.lightrag.client import LightRAGClient


async def get_db_session() -> AsyncIterator[AsyncSession]:
    """Dependency для получения сессии БД."""
    async with db_session_manager.get_session() as session:
        yield session


def get_source_doc_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> SourceDocumentRepository:
    """Dependency для получения репозитория исходных документов."""
    return SourceDocumentRepository(session=session)


def get_processed_doc_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ProcessedDocumentRepository:
    """Dependency для получения репозитория обработанных документов."""
    return ProcessedDocumentRepository(session=session)


def get_structural_unit_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> StructuralUnitRepository:
    """Dependency для получения репозитория структурных единиц."""
    return StructuralUnitRepository(session=session)


def get_chunk_repo(session: Annotated[AsyncSession, Depends(get_db_session)]) -> ChunkRepository:
    """Dependency для получения репозитория чанков."""
    return ChunkRepository(session=session)


def get_ner_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> NamedEntityMentionRepository:
    """Dependency для получения репозитория именованных сущностей."""
    return NamedEntityMentionRepository(session=session)


def get_entity_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> EntityRepository:
    """Dependency для канонических сущностей (entities)."""
    return EntityRepository(session=session)


def get_ner_category_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> NerEntityCategoryRepository:
    """Dependency для получения репозитория категорий NER."""
    return NerEntityCategoryRepository(session=session)


def get_fandom_wiki_repo(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> FandomWikiRepository:
    """Dependency для артефактов слоя фандом-вики."""
    return FandomWikiRepository(session=session)


async def get_es_client(request: Request) -> ElasticsearchClient:
    """Dependency для получения клиента Elasticsearch."""
    es_client = getattr(request.app.state, "es_client", None)
    if es_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Elasticsearch client not initialized",
        )
    return cast("ElasticsearchClient", es_client)


async def get_vector_db_client(request: Request) -> VectorDBClient:
    """Dependency для получения клиента Qdrant."""
    vector_db_client = getattr(request.app.state, "vector_db_client", None)
    if vector_db_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qdrant client not initialized",
        )
    return cast("VectorDBClient", vector_db_client)


async def get_rag_chain(request: Request) -> Any:
    """Dependency для получения RAG цепочки."""
    rag_chain = getattr(request.app.state, "rag_chain", None)
    if rag_chain is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG chain not initialized",
        )
    return rag_chain


async def get_lightrag_client(request: Request) -> LightRAGClient:
    """Dependency для получения клиента LightRAG (sidecar)."""
    client = getattr(request.app.state, "lightrag_client", None)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LightRAG is not enabled or not initialized",
        )
    return cast("LightRAGClient", client)
