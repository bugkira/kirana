# src/kirana/processing/common/phase_results.py
"""Named results of pipeline phases (replacing raw tuples)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kirana.processing.common.models import (
        StructuredUnitInternal,
        TextFragment,
        UnitSummaryRecord,
    )


@dataclass
class InitialPhaseResult:
    """Result of initial phase: preprocessing, parse, save doc/units, chunking.
    Context is mutated in place; not returned.
    """

    all_units: list[StructuredUnitInternal]
    text_fragments: list[TextFragment]


@dataclass
class VectorizationPhaseResult:
    """Result of vectorization phase: vectors, NER, coreference, enrichment, RAPTOR."""

    text_fragments: list[TextFragment]
    unit_summary_records: list[UnitSummaryRecord]
    entity_registry: Any  # DocumentEntityRegistry | None from coreference_step
    glossary: Any | None = None  # GlossaryBuildResult | None
    global_catalog_snapshot: Any | None = None  # GlobalEntityCatalogSnapshot | None
    warnings: list[str] = field(
        default_factory=list,
    )  # Шаги, которые упали (для COMPLETED_WITH_WARNINGS)
