# src/kirana/api/routers/fandom_wiki.py

from __future__ import annotations

from typing import Annotated
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from kirana.api.dependencies import get_entity_repo, get_fandom_wiki_repo, get_processed_doc_repo
from kirana.api.schemas import (
    FandomWikiDraftDetailResponse,
    FandomWikiDraftsListResponse,
    FandomWikiDraftSummary,
)
from kirana.database.exceptions import DatabaseError
from kirana.database.postgres.repositories import (
    EntityRepository,
    FandomWikiRepository,
    ProcessedDocumentRepository,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["fandom-wiki"])


@router.get(
    "/{processed_doc_id}/fandom-wiki/drafts",
    response_model=FandomWikiDraftsListResponse,
    summary="Список черновиков фандом-вики по документу",
)
async def list_fandom_wiki_drafts(
    processed_doc_id: UUID,
    wiki_repo: Annotated[FandomWikiRepository, Depends(get_fandom_wiki_repo)],
    processed_repo: Annotated[ProcessedDocumentRepository, Depends(get_processed_doc_repo)],
    entity_repo: Annotated[EntityRepository, Depends(get_entity_repo)],
) -> FandomWikiDraftsListResponse:
    try:
        doc = await processed_repo.get(processed_doc_id=processed_doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Обработанный документ не найден",
            )
        rows = await wiki_repo.list_entity_drafts_for_document(processed_doc_id=processed_doc_id)
        entities = await entity_repo.list_by_document(processed_doc_id=processed_doc_id)
        name_by_id = {e.entity_id: e.canonical_name for e in entities}
        drafts: list[FandomWikiDraftSummary] = []
        for row in rows:
            payload = row.payload or {}
            inner = payload.get("draft") if isinstance(payload, dict) else {}
            char_title = inner.get("character_title") if isinstance(inner, dict) else None
            drafts.append(
                FandomWikiDraftSummary(
                    entity_id=row.entity_id,
                    canonical_name=name_by_id.get(row.entity_id),
                    character_title=char_title,
                    updated_at=row.updated_at,
                ),
            )
        return FandomWikiDraftsListResponse(processed_doc_id=processed_doc_id, drafts=drafts)
    except HTTPException:
        raise
    except DatabaseError as e:
        logger.exception("fandom_wiki list drafts")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ошибка БД",
        ) from e


@router.get(
    "/{processed_doc_id}/fandom-wiki/entities/{entity_id}/draft",
    response_model=FandomWikiDraftDetailResponse,
    summary="Черновик фандом-вики для сущности в документе",
)
async def get_fandom_wiki_entity_draft(
    processed_doc_id: UUID,
    entity_id: UUID,
    wiki_repo: Annotated[FandomWikiRepository, Depends(get_fandom_wiki_repo)],
    processed_repo: Annotated[ProcessedDocumentRepository, Depends(get_processed_doc_repo)],
) -> FandomWikiDraftDetailResponse:
    try:
        doc = await processed_repo.get(processed_doc_id=processed_doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Обработанный документ не найден",
            )
        row = await wiki_repo.get_entity_draft(
            processed_doc_id=processed_doc_id,
            entity_id=entity_id,
        )
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Черновик не найден (запустите сборку fandom_wiki)",
            )
        return FandomWikiDraftDetailResponse(
            processed_doc_id=processed_doc_id,
            entity_id=entity_id,
            payload=row.payload,
            schema_version=row.schema_version,
            model_id=row.model_id,
            updated_at=row.updated_at,
        )
    except HTTPException:
        raise
    except DatabaseError as e:
        logger.exception("fandom_wiki get draft")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ошибка БД",
        ) from e
