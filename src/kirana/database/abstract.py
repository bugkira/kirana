# src/kirana/database/abstract.py
"""Abstract interfaces (Protocols) for storage backends used by the processing
pipeline.

Implementations: ElasticsearchClient, VectorDBClient. These protocols allow
the pipeline to depend on abstractions rather than concrete DB clients.
"""

from __future__ import annotations

from typing import Any, Protocol


class SearchBackendProtocol(Protocol):
    """Protocol for full-text/search backend (e.g. Elasticsearch,
    OpenSearch)."""

    async def bulk_index_chunks(self, *, chunk_docs: list[Any]) -> bool:
        """Index a batch of chunk documents."""
        ...

    async def index_summary(self, *, summary_doc: Any) -> bool:
        """Index a single summary document."""
        ...

    async def search_summaries(
        self,
        *,
        summarized_object_id: Any,
        summarized_object_type: str,
        **kwargs: Any,
    ) -> list[Any]:
        """Search summaries by object id and type."""
        ...

    async def bulk_index_entities(self, *, entity_docs: list[Any]) -> bool:
        """Index a batch of entity documents."""
        ...

    async def close(self) -> None:
        """Close the client connection."""
        ...


class VectorStoreProtocol(Protocol):
    """Protocol for vector store (e.g. Qdrant, Pinecone)."""

    async def collection_exists(self, *, collection_name: str) -> bool:
        """Check if a collection exists."""
        ...

    async def create_collection(
        self,
        *,
        collection_name: str,
        vector_size: int | None = None,
        **kwargs: Any,
    ) -> bool:
        """Create a collection."""
        ...

    async def create_payload_indexes(
        self,
        *,
        collection_name: str,
        payload_schema: dict[str, Any],
    ) -> bool:
        """Create payload indexes for the collection."""
        ...

    async def upsert_points(
        self,
        collection_name: str,
        points: list[Any],
        **kwargs: Any,
    ) -> bool:
        """Upsert points into the collection."""
        ...

    async def close(self) -> None:
        """Close the client connection."""
        ...
