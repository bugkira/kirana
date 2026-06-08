"""Golden snapshot structures and comparison for pipeline regression testing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kirana.processing.common.models import (
    StructuredUnitInternal,
    TextFragment,
)


@dataclass
class GoldenSnapshot:
    """Serializable snapshot of pipeline phase output for regression comparison."""

    source_id: str
    units_count: int
    fragments_count: int
    unit_type_counts: dict[str, int] = field(default_factory=dict)
    fragment_text_checksums: list[str] = field(default_factory=list)
    vector_norms: list[float] = field(default_factory=list)
    entity_counts_per_fragment: list[int] = field(default_factory=list)
    has_summaries: bool = False
    metadata_title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """For JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenSnapshot:
        return cls(**data)

    def to_json_file(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: Path) -> GoldenSnapshot:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(vec: list[float] | None) -> float:
    if not vec:
        return 0.0
    return float(sum(x * x for x in vec) ** 0.5)


def build_snapshot_from_fragments_and_units(
    source_id: str,
    units: list[StructuredUnitInternal],
    fragments: list[TextFragment],
    *,
    metadata_title: str | None = None,
) -> GoldenSnapshot:
    """Build a GoldenSnapshot from in-memory phase results (after initial + vectorization)."""
    unit_type_counts: dict[str, int] = {}
    for u in units:
        unit_type_counts[u.unit_type] = unit_type_counts.get(u.unit_type, 0) + 1

    fragment_text_checksums = [_checksum(f.text) for f in fragments]
    vector_norms = [_norm(f.vector) for f in fragments]
    entity_counts_per_fragment = [len(f.entities) for f in fragments]
    has_summaries = any(f.summary for f in fragments)

    return GoldenSnapshot(
        source_id=source_id,
        units_count=len(units),
        fragments_count=len(fragments),
        unit_type_counts=unit_type_counts,
        fragment_text_checksums=fragment_text_checksums,
        vector_norms=vector_norms,
        entity_counts_per_fragment=entity_counts_per_fragment,
        has_summaries=has_summaries,
        metadata_title=metadata_title,
    )


def compare_snapshots(
    got: GoldenSnapshot,
    expected: GoldenSnapshot,
    *,
    vector_tolerance: float = 1e-5,
) -> list[str]:
    """
    Compare two snapshots. Returns list of difference descriptions (empty if equal).
    """
    diffs: list[str] = []
    if got.source_id != expected.source_id:
        diffs.append(f"source_id: got {got.source_id!r} expected {expected.source_id!r}")
    if got.units_count != expected.units_count:
        diffs.append(f"units_count: got {got.units_count} expected {expected.units_count}")
    if got.fragments_count != expected.fragments_count:
        diffs.append(
            f"fragments_count: got {got.fragments_count} expected {expected.fragments_count}"
        )
    if got.unit_type_counts != expected.unit_type_counts:
        diffs.append(
            f"unit_type_counts: got {got.unit_type_counts} expected {expected.unit_type_counts}"
        )
    if got.fragment_text_checksums != expected.fragment_text_checksums:
        diffs.append("fragment_text_checksums differ")
    if len(got.vector_norms) != len(expected.vector_norms):
        diffs.append(
            f"vector_norms length: got {len(got.vector_norms)} expected {len(expected.vector_norms)}"
        )
    else:
        for i, (a, b) in enumerate(zip(got.vector_norms, expected.vector_norms)):
            if abs(a - b) > vector_tolerance:
                diffs.append(f"vector_norms[{i}]: got {a} expected {b} (tol={vector_tolerance})")
    if got.entity_counts_per_fragment != expected.entity_counts_per_fragment:
        diffs.append("entity_counts_per_fragment differ")
    if got.has_summaries != expected.has_summaries:
        diffs.append(f"has_summaries: got {got.has_summaries} expected {expected.has_summaries}")
    if got.metadata_title != expected.metadata_title:
        diffs.append(
            f"metadata_title: got {got.metadata_title!r} expected {expected.metadata_title!r}"
        )
    return diffs
