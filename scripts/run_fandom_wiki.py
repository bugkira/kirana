#!/usr/bin/env python3
"""Ручной запуск слоя фандом-вики для уже обработанного документа.

Пример::

    poetry run python scripts/run_fandom_wiki.py --processed-doc-id <UUID>

Требуется: настроенный LLM (как для coref), ES с текстами чанков, NER+coref в БД.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import cast
from uuid import UUID

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import ProcessedDocumentRepository
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.pipeline import run_fandom_wiki_for_document_with_clients
from kirana.fandom_wiki.prompt_profile import WikiPromptProfile


async def main() -> int:
    p = argparse.ArgumentParser(description="Сборка фандом-вики по processed_doc_id")
    p.add_argument(
        "--processed-doc-id",
        required=True,
        help="UUID processed_documents.processed_doc_id",
    )
    p.add_argument(
        "--profile",
        choices=("auto", "encyclopedia", "narrative"),
        default="auto",
        help="Промпты Phase A/B/C: auto — из env и processed_format в БД; для худпрозы — narrative",
    )
    args = p.parse_args()
    processed_doc_id = UUID(args.processed_doc_id)

    db_session_manager.init(
        db_url=settings.postgres_url,
        pool_size=settings.postgres_pool_size,
        max_overflow=settings.postgres_max_overflow,
        echo_sql=settings.postgres_echo_sql,
    )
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
    try:
        async with db_session_manager.get_session() as session:
            prompt_profile: WikiPromptProfile | None
            processed_format: str | None = None
            if args.profile == "auto":
                prompt_profile = None
                pd_repo = ProcessedDocumentRepository(session=session)
                doc_row = await pd_repo.get(processed_doc_id=processed_doc_id)
                processed_format = doc_row.processed_format if doc_row else None
            else:
                prompt_profile = cast(WikiPromptProfile, args.profile)
            out = await run_fandom_wiki_for_document_with_clients(
                processed_doc_id=processed_doc_id,
                session=session,
                es_client=es_client,
                prompt_profile=prompt_profile,
                processed_format=processed_format,
            )
            await session.commit()
        print(out)
        return 0
    finally:
        await es_client.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
