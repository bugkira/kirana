#!/usr/bin/env python3
"""Import LightRAG GraphML into entity_relations via ETL.

Precondition: NER + coreference for the given processed_doc_id must be
complete (entities table populated).  The script loads entities for the
document and calls ``import_graphml_file`` which matches LightRAG nodes
to the entity registry and writes ``entity_relations`` rows.

Usage:
  python scripts/import_lightrag_graphml.py \\
      /path/to/graph_chunk_entity_relation.graphml \\
      --processed-doc-id <UUID>

Docker example (copy GraphML out of the sidecar volume first):
  docker run --rm \\
      -v docker_lightrag_rag_storage:/data -v "$PWD":/out alpine \\
      cp /data/graph_chunk_entity_relation.graphml /out/lightrag.graphml
  python scripts/import_lightrag_graphml.py lightrag.graphml \\
      --processed-doc-id 01234567-...
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("import_lightrag_graphml")


def _resolve_db_url() -> str:
    from kirana.config.settings import Settings

    settings = Settings()
    return settings.database_url or settings.postgres_url


async def _run(
    *,
    db_url: str,
    graphml_path: Path,
    processed_doc_id: uuid.UUID,
    knowledge_run_id: uuid.UUID | None,
    person_location_only: bool,
    clean_graph: bool,
    fuzzy_label_match: bool,
) -> int:
    from kirana.database.postgres.models import Entity
    from kirana.integrations.lightrag.etl import import_graphml_file

    engine = create_async_engine(db_url, echo=False)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as session:
        result = await session.execute(
            select(Entity).where(Entity.processed_doc_id == processed_doc_id),
        )
        entities = list(result.scalars().all())

        if not entities:
            await engine.dispose()
            msg = f"No entities found for processed_doc_id={processed_doc_id} — run NER + coreference first"
            raise SystemExit(msg)

        logger.info("Loaded %d entities for document %s", len(entities), processed_doc_id)

        def _do_import(sync_session: Session) -> int:
            return import_graphml_file(
                sync_session,
                processed_doc_id=processed_doc_id,
                graphml_path=graphml_path,
                entities=entities,
                knowledge_run_id=knowledge_run_id,
                person_location_only=person_location_only,
                clean_graph=clean_graph,
                fuzzy_label_match=fuzzy_label_match,
            )

        count = await session.run_sync(_do_import)
        await session.commit()

    await engine.dispose()
    return count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import LightRAG GraphML into entity_relations (G3 ETL)",
    )
    parser.add_argument(
        "graphml",
        type=Path,
        help="Path to graph_chunk_entity_relation.graphml",
    )
    parser.add_argument(
        "--processed-doc-id",
        required=True,
        type=uuid.UUID,
        help="UUID of the processed_documents row (NER/coref must be done)",
    )
    parser.add_argument(
        "--knowledge-run-id",
        type=uuid.UUID,
        default=None,
        help="Optional knowledge_run_id to tag imported relations",
    )
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Import all entity types (default: person/location only)",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="Override database URL (default: from POSTGRES_URL env / Settings)",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Disable GraphML cleaning (legacy import)",
    )
    parser.add_argument(
        "--no-fuzzy-match",
        action="store_true",
        help="Disable fuzzy LightRAG label → entity match",
    )
    args = parser.parse_args()

    if not args.graphml.is_file():
        logger.error("GraphML file not found: %s", args.graphml)
        return 1

    db_url = args.db_url or _resolve_db_url()
    logger.info("Connecting to database …")

    count = asyncio.run(
        _run(
            db_url=db_url,
            graphml_path=args.graphml,
            processed_doc_id=args.processed_doc_id,
            knowledge_run_id=args.knowledge_run_id,
            person_location_only=not args.all_types,
            clean_graph=not args.no_clean,
            fuzzy_label_match=not args.no_fuzzy_match,
        ),
    )

    logger.info("Imported %d relation rows into entity_relations", count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
