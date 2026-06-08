# src/kirana/world_model/__init__.py
"""Извлечение картины мира: скан чанков по доменам онтологии (structured output)."""

from kirana.world_model.extractor import WorldModelExtractor, invoke_structured_world_model
from kirana.world_model.geography_fundamentals import (
    GEOGRAPHY_SYNTHESIS_SYSTEM,
    GeographyFundamentalsV0,
    synthesize_geography_fundamentals,
)
from kirana.world_model.mechanics_fundamentals import (
    MECHANICS_SYNTHESIS_SYSTEM,
    MechanicsFundamentalsV0,
    pile_entry_from_mapping,
    synthesize_mechanics_fundamentals,
)
from kirana.world_model.piles import OntologyPileAccumulator, PileEntry, append_scan_to_piles
from kirana.world_model.schemas import (
    WORLD_ONTOLOGY_DOMAIN_IDS,
    ChunkOntologyScanResponse,
    DomainPresenceSlice,
    EpistemicSourceKind,
    EpistemicStatementForm,
    WorldOntologyDomainId,
)

__all__ = [
    "GEOGRAPHY_SYNTHESIS_SYSTEM",
    "MECHANICS_SYNTHESIS_SYSTEM",
    "WORLD_ONTOLOGY_DOMAIN_IDS",
    "ChunkOntologyScanResponse",
    "DomainPresenceSlice",
    "EpistemicSourceKind",
    "EpistemicStatementForm",
    "GeographyFundamentalsV0",
    "MechanicsFundamentalsV0",
    "OntologyPileAccumulator",
    "PileEntry",
    "WorldModelExtractor",
    "WorldOntologyDomainId",
    "append_scan_to_piles",
    "invoke_structured_world_model",
    "pile_entry_from_mapping",
    "synthesize_geography_fundamentals",
    "synthesize_mechanics_fundamentals",
]
