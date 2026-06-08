#!/usr/bin/env python3
"""Компиляция онтологии документа O_d (O0 + слияние + опционально O1).

Примеры::

    # smoke (быстрая модель):
    poetry run python scripts/run_document_ontology.py \\
        --processed-doc-id <UUID> \\
        --model-o0 Qwen/Qwen35-122B-A10B-FP8 \\
        --max-entities 3

    # качество O1:
    poetry run python scripts/run_document_ontology.py \\
        --processed-doc-id <UUID> \\
        --model-o0 Qwen/Qwen35-122B-A10B-FP8 \\
        --model-o1 Qwen/Qwen35-397B-A17B-FP8

Требуется: LLM (OpenAI-совместимый шлюз), PG с NER+coref, ES с текстами чанков.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from uuid import UUID

from kirana.config import settings
from kirana.database.elastic_search.client import ElasticsearchClient
from kirana.database.postgres.repositories import (
    ChunkRepository,
    DocumentOntologyRepository,
    EntityRepository,
    FandomWikiRepository,
    NamedEntityMentionRepository,
    ProcessedDocumentRepository,
    StructuralUnitRepository,
)
from kirana.database.postgres.session import db_session_manager
from kirana.fandom_wiki.document_snapshot import SnapshotLoaderDeps
from kirana.fandom_wiki.ontology_compile import OntologyCompileDeps, run_document_ontology_compile

DEFAULT_MODEL_O0 = "Qwen/Qwen35-122B-A10B-FP8"
DEFAULT_MODEL_O1 = "Qwen/Qwen35-397B-A17B-FP8"


async def main() -> int:
    p = argparse.ArgumentParser(description="Компиляция O_d по processed_doc_id")
    p.add_argument("--processed-doc-id", required=True)
    p.add_argument(
        "--model-o0",
        default=DEFAULT_MODEL_O0,
        help=f"Модель O0 (default: {DEFAULT_MODEL_O0})",
    )
    p.add_argument(
        "--model-o1",
        default=None,
        help=f"Модель O1; default при --with-o1: {DEFAULT_MODEL_O1}",
    )
    p.add_argument("--max-entities", type=int, default=None, help="Лимит персонажей O0")
    p.add_argument(
        "--with-o1",
        action="store_true",
        help="Включить LLM-слияние O1 (иначе только частотное)",
    )
    p.add_argument(
        "--skip-o1",
        action="store_true",
        help="Только частотное слияние, без LLM O1",
    )
    p.add_argument(
        "--merge-mode",
        choices=("frequency", "semantic", "hybrid"),
        default=None,
        help="O1: semantic — по смыслу (инвентарь O0); hybrid — semantic+частоты; frequency — только пороги",
    )
    p.add_argument(
        "--save-llm-traces",
        action="store_true",
        help="Сохранить system/human/response каждого LLM-вызова в logs/ontology_traces/<doc_id>/",
    )
    p.add_argument("--dry-run", action="store_true", help="Не писать в БД")
    args = p.parse_args()
    processed_doc_id = UUID(args.processed_doc_id)

    if args.save_llm_traces:
        from kirana.fandom_wiki.ontology_llm_trace import default_trace_dir, set_ontology_llm_trace_dir

        set_ontology_llm_trace_dir(default_trace_dir(processed_doc_id))

    if args.max_entities is not None:
        settings.document_ontology_max_entities_o0 = args.max_entities

    model_o1 = args.model_o1
    skip_o1 = args.skip_o1
    if args.with_o1 and not skip_o1:
        model_o1 = model_o1 or DEFAULT_MODEL_O1
    elif not args.with_o1 and model_o1 is None:
        skip_o1 = True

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
            doc_repo = ProcessedDocumentRepository(session=session)
            doc = await doc_repo.get(processed_doc_id=processed_doc_id)
            if doc is None:
                print(f"processed_doc_id не найден: {processed_doc_id}", file=sys.stderr)
                return 1

            snapshot_deps = SnapshotLoaderDeps(
                structural_unit_repo=StructuralUnitRepository(session),
                chunk_repo=ChunkRepository(session),
                ner_repo=NamedEntityMentionRepository(session),
                entity_repo=EntityRepository(session),
                es_client=es_client,
            )
            compile_deps = OntologyCompileDeps(
                snapshot_deps=snapshot_deps,
                ontology_repo=DocumentOntologyRepository(session),
                wiki_repo=FandomWikiRepository(session),
            )

            if args.dry_run:
                from kirana.fandom_wiki.document_snapshot import load_document_wiki_snapshot
                from kirana.fandom_wiki.ontology_compile import _rank_entities

                snap = await load_document_wiki_snapshot(
                    processed_doc_id=processed_doc_id,
                    deps=snapshot_deps,
                )
                allow = set(settings.document_ontology_entity_types)
                targets = _rank_entities(snap, allow)
                print(
                    json.dumps(
                        {
                            "dry_run": True,
                            "entities": [e.canonical_name for e in targets],
                            "model_o0": args.model_o0,
                            "model_o1": model_o1,
                            "skip_o1": skip_o1,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
                return 0

            result = await run_document_ontology_compile(
                processed_doc_id=processed_doc_id,
                deps=compile_deps,
                model_o0_override=args.model_o0,
                model_o1_override=model_o1,
                skip_llm_o1=skip_o1,
                merge_mode_override=args.merge_mode,
            )
            await session.commit()
            summary = {
                "processed_doc_id": str(result.processed_doc_id),
                "model_o0": result.model_o0,
                "model_o1": result.model_o1,
                "entities_in_o0": result.document_ontology.entities_in_o0,
                "s_core": result.document_ontology.s_core[:20],
                "s_book_count": len(result.document_ontology.s_book),
                "slot_catalog_count": len(result.document_ontology.slot_catalog),
                "merge_notes": result.document_ontology.merge_notes,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
    finally:
        await es_client.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
