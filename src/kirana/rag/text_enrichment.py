# src/kirana/rag/text_enrichment.py
"""Фасад чтения текстов для RAG из Elasticsearch (канон по expert_opinion_2).

Чанки и резюме юнитов — SSOT в ES; retriever и hierarchical_context используют
эти функции вместо разрозненных вызовов клиента."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from kirana.database.exceptions import DatabaseError

if TYPE_CHECKING:
    from kirana.database.elastic_search.client import ElasticsearchClient

logger = logging.getLogger(__name__)


async def fetch_chunk_texts_bulk(
    es_client: ElasticsearchClient,
    *,
    chunk_ids: list[UUID],
) -> dict[UUID, str]:
    """Тексты чанков из индекса ``chunks`` (mget)."""
    if not chunk_ids:
        return {}
    try:
        return cast(
            dict[UUID, str],
            await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids),
        )
    except DatabaseError as e:
        logger.warning("get_chunk_texts_bulk failed: %s", e)
        return {}


async def fetch_unit_summaries_batch(
    es_client: ElasticsearchClient | None,
    *,
    unit_ids: list[UUID],
) -> dict[tuple[UUID, str], list[Any]]:
    """Резюме юнитов из индекса ``summaries`` (batch по парам unit/type)."""
    if not unit_ids or es_client is None:
        return {}
    try:
        pairs = [(uid, "unit") for uid in unit_ids]
        return await es_client.search_summaries_batch(pairs=pairs)
    except DatabaseError as e:
        logger.warning("search_summaries_batch failed: %s", e)
        return {}


async def fetch_unit_summary_text(
    es_client: ElasticsearchClient,
    *,
    unit_id: UUID,
    summarized_object_type: str = "unit",
) -> str:
    """Первое резюме для одного объекта (корневые юниты документа и т.д.)."""
    try:
        rows = await es_client.search_summaries(
            summarized_object_id=unit_id,
            summarized_object_type=summarized_object_type,
        )
    except DatabaseError as e:
        logger.debug("search_summaries(%s): %s", unit_id, e)
        return ""
    return rows[0].summary_text if rows else ""
