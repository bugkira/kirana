# src/kirana/processing/container.py
"""Dependency injection container for the processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kirana.database.abstract import SearchBackendProtocol, VectorStoreProtocol
    from kirana.database.postgres.repositories import (
        ChunkRepository,
        EntityRepository,
        NamedEntityMentionRepository,
        NerEntityCategoryRepository,
        ProcessedDocumentRepository,
        SourceDocumentRepository,
        StructuralUnitRepository,
    )


@dataclass
class PipelineDependencies:
    """Container for all repositories and clients used by the processing
    pipeline.

    es_client and vector_db_client are typed as protocols so that any
    implementation (Elasticsearch, OpenSearch, Qdrant, Pinecone, etc.)
    can be injected.
    """

    source_doc_repo: SourceDocumentRepository
    processed_doc_repo: ProcessedDocumentRepository
    structural_unit_repo: StructuralUnitRepository
    chunk_pg_repo: ChunkRepository
    es_client: SearchBackendProtocol
    vector_db_client: VectorStoreProtocol
    ner_repo: NamedEntityMentionRepository | None = None
    ner_category_repo: NerEntityCategoryRepository | None = None
    entity_repo: EntityRepository | None = None
