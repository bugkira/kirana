# src/kirana/tasks/fandom_wiki_tasks.py

from __future__ import annotations

import logging
from typing import Any, cast
from uuid import UUID

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import ProcessedDocumentRepository
from kirana.fandom_wiki.pipeline import run_fandom_wiki_for_document_with_clients
from kirana.fandom_wiki.prompt_profile import WikiPromptProfile
from kirana.tasks.app import celery_app
from kirana.tasks.document_processing import DatabaseTask, _get_event_loop, _run_async

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="kirana.build_fandom_wiki",
    max_retries=2,
    default_retry_delay=120,
)
def build_fandom_wiki_for_processed_doc_task(
    self: DatabaseTask,
    processed_doc_id_str: str,
    prompt_profile: str | None = None,
) -> dict[str, Any]:
    """Асинхронная сборка фандом-вики для уже обработанного документа."""
    if not settings.fandom_wiki_enabled:
        return {"status": "skipped", "reason": "fandom_wiki_disabled"}

    loop = _get_event_loop()
    processed_doc_id = UUID(processed_doc_id_str)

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

    async def _run() -> dict[str, Any]:
        async with self.db_session_manager.get_session() as session:
            profile: WikiPromptProfile | None = None
            processed_fmt: str | None = None
            if prompt_profile == "narrative":
                profile = cast(WikiPromptProfile, "narrative")
            elif prompt_profile == "encyclopedia":
                profile = cast(WikiPromptProfile, "encyclopedia")
            else:
                repo = ProcessedDocumentRepository(session=session)
                doc = await repo.get(processed_doc_id=processed_doc_id)
                processed_fmt = doc.processed_format if doc else None
            out = await run_fandom_wiki_for_document_with_clients(
                processed_doc_id=processed_doc_id,
                session=session,
                es_client=es_client,
                prompt_profile=profile,
                processed_format=processed_fmt,
            )
            await session.commit()
            return out

    try:
        result = _run_async(loop, _run())
        logger.info("fandom_wiki task done for %s: %s", processed_doc_id, result)
        return result
    finally:
        try:
            _run_async(loop, es_client.close())
        except OSError as e:
            logger.warning("ES close: %s", e)


async def fetch_processed_doc_id_for_source(
    session_manager: Any,
    *,
    source_id: UUID,
) -> UUID | None:
    """Возвращает processed_doc_id по source_id (после успешного пайплайна)."""
    async with session_manager.get_session() as session:
        repo = ProcessedDocumentRepository(session=session)
        doc = await repo.get_by_source_id(source_id=source_id)
        return doc.processed_doc_id if doc else None
