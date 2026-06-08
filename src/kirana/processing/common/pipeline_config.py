# src/kirana/processing/common/pipeline_config.py
"""Configuration for the processing pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProcessingPipelineConfig:
    """Immutable configuration for document processing pipeline."""

    qdrant_chunk_collection_name: str = "kirana_chunks_default"
    chunker_strategy: str = "recursive_character"
    chunk_size: int = 500
    chunk_overlap: int = 50
    keep_separator: bool = False
    vectorizer_model: str | None = None
    process_only_chunks: bool = True
    max_concurrent_llm_tasks: int = 5
