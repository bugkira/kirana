"""Глоссарий документа: cold OOV, опционально LLM, запись в PG."""

from kirana.glossary.cold import (
    Candidate,
    GlossaryColdConfig,
    candidates_to_raw_list,
    extract_candidates,
    extract_candidates_with_config,
    write_cold_artifacts,
)
from kirana.glossary.schemas import GLOSSARY_COLD_SCHEMA_VERSION, GlossaryBuildResult

__all__ = [
    "Candidate",
    "GLOSSARY_COLD_SCHEMA_VERSION",
    "GlossaryBuildResult",
    "GlossaryColdConfig",
    "candidates_to_raw_list",
    "extract_candidates",
    "extract_candidates_with_config",
    "write_cold_artifacts",
]
