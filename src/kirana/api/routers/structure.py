# src/kirana/api/routers/structure.py

from typing import Annotated, NoReturn
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from kirana.api.dependencies import get_es_client, get_processed_doc_repo, get_structural_unit_repo
from kirana.api.schemas import DocumentStructureResponse, StructuralUnitNode, SummaryResponse
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ProcessedDocumentRepository,
    StructuralUnitRepository,
)

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["structure"])


def _raise_structure_http(detail: str, exc: Exception) -> NoReturn:
    """Проброс HTTP 500 для structure (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=detail,
    ) from exc


def _structure_not_found(detail: str) -> NoReturn:
    """Поднимает 404 для structure (TRY301)."""
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=detail,
    )


def _reraise_http(exc: HTTPException) -> NoReturn:
    """Проброс HTTPException (TRY301)."""
    raise exc


@router.get(
    "/documents/{processed_doc_id}/structure",
    response_model=DocumentStructureResponse,
    summary="Получить структуру документа",
    description="Возвращает дерево структуры документа с резюме для каждой единицы",
)
async def get_document_structure(
    processed_doc_id: UUID,
    es: Annotated[ElasticsearchClient, Depends(get_es_client)],
    processed_doc_repo: Annotated[ProcessedDocumentRepository, Depends(get_processed_doc_repo)],
    unit_repo: Annotated[StructuralUnitRepository, Depends(get_structural_unit_repo)],
) -> DocumentStructureResponse:
    """Получает структуру документа с резюме."""
    try:
        doc = await processed_doc_repo.get(processed_doc_id=processed_doc_id)
        if not doc:
            _structure_not_found(f"Документ с ID {processed_doc_id} не найден")

        units = await unit_repo.list_by_document(processed_doc_id=processed_doc_id)

        if not units:
            _structure_not_found(f"Структурные единицы для документа {processed_doc_id} не найдены")

        units_dict = {unit.unit_id: unit for unit in units}

        units_with_summaries = {}
        for unit in units:
            summaries = await es.search_summaries(
                summarized_object_id=unit.unit_id,
                summarized_object_type="unit",
            )
            summary = None
            if summaries:
                summary_doc = summaries[0]
                summary = SummaryResponse(
                    summary_id=summary_doc.summary_id,
                    summarized_object_id=summary_doc.summarized_object_id,
                    summarized_object_type=summary_doc.summarized_object_type,
                    summary_text=summary_doc.summary_text,
                    summary_model_name=summary_doc.summary_model_name,
                )
            units_with_summaries[unit.unit_id] = (unit, summary)

        def build_tree_node(unit_id: UUID) -> StructuralUnitNode:
            unit, summary = units_with_summaries[unit_id]
            children = [
                build_tree_node(child_id)
                for child_id, child_unit in units_dict.items()
                if child_unit.parent_unit_id == unit_id
            ]
            children.sort(key=lambda x: x.sequence_order)
            return StructuralUnitNode(
                unit_id=unit.unit_id,
                unit_type=unit.unit_type,
                title=unit.title,
                sequence_order=unit.sequence_order,
                parent_unit_id=unit.parent_unit_id,
                summary=summary,
                children=children,
            )

        root_nodes = [
            build_tree_node(unit.unit_id) for unit in units if unit.parent_unit_id is None
        ]
        root_nodes.sort(key=lambda x: x.sequence_order)

        return DocumentStructureResponse(
            processed_doc_id=processed_doc_id,
            structure=root_nodes,
        )

    except HTTPException as e:
        _reraise_http(e)
    except Exception as e:  # pylint: disable=broad-exception-caught
        # Граница API: любая необработанная ошибка → 500.
        logger.exception("Ошибка при получении структуры документа %s", processed_doc_id)
        _raise_structure_http(f"Ошибка получения структуры документа: {e!s}", e)
