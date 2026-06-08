#!/usr/bin/env python3
"""Пакетный запуск fandom_wiki для всех записей processed_documents."""

from __future__ import annotations

import argparse
import asyncio
import sys
import traceback

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import ProcessedDocumentRepository
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.pipeline import run_fandom_wiki_for_document_with_clients


async def main() -> int:
    p = argparse.ArgumentParser(description="Fandom wiki для всех processed_documents")
    p.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Максимум документов (по умолчанию 500)",
    )
    args = p.parse_args()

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
    ok = 0
    failed = 0
    try:
        async with db_session_manager.get_session() as session:
            repo = ProcessedDocumentRepository(session=session)
            docs = await repo.list(skip=0, limit=args.limit)
            print(f"Документов в очереди: {len(docs)}", flush=True)
            for d in docs:
                pid = d.processed_doc_id
                fmt = d.processed_format
                try:
                    out = await run_fandom_wiki_for_document_with_clients(
                        processed_doc_id=pid,
                        session=session,
                        es_client=es_client,
                        prompt_profile=None,
                        processed_format=fmt,
                    )
                    await session.commit()
                    ok += 1
                    print(f"OK {pid} -> {out}", flush=True)
                except Exception as e:
                    await session.rollback()
                    failed += 1
                    print(f"FAIL {pid}: {e}", flush=True)
                    traceback.print_exc()
        print(f"Готово: ok={ok}, fail={failed}", flush=True)
        return 0 if failed == 0 else 1
    finally:
        await es_client.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
