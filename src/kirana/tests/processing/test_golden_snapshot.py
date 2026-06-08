"""Tests for golden pipeline snapshot (regression testing infrastructure)."""

from pathlib import Path
from uuid import uuid4

import pytest

from kirana.processing.common.models import (
    StructuredUnitInternal,
    TextFragment,
)
from kirana.tests.processing.golden.snapshot import (
    GoldenSnapshot,
    build_snapshot_from_fragments_and_units,
    compare_snapshots,
)


def test_build_snapshot_from_fragments_and_units() -> None:
    """Build snapshot from units and fragments returns correct counts and checksums."""
    source_id = str(uuid4())
    units = [
        StructuredUnitInternal(
            unit_type="section",
            sequence_order=0,
            title="A",
            parsing_method="fb2",
            text_content="Hello world",
        ),
        StructuredUnitInternal(
            unit_type="section",
            sequence_order=1,
            title="B",
            parsing_method="fb2",
            text_content="Another section",
        ),
    ]
    fragments = [
        TextFragment(
            parent_unit_db_id=None,
            processed_doc_id=uuid4(),
            text="Hello world",
            sequence_order_in_unit=0,
            vector=[0.1, 0.2],
        ),
        TextFragment(
            parent_unit_db_id=None,
            processed_doc_id=uuid4(),
            text="Another section",
            sequence_order_in_unit=0,
            vector=[0.3, 0.4],
        ),
    ]
    snap = build_snapshot_from_fragments_and_units(source_id, units, fragments)
    assert snap.source_id == source_id
    assert snap.units_count == 2
    assert snap.fragments_count == 2
    assert snap.unit_type_counts == {"section": 2}
    assert len(snap.fragment_text_checksums) == 2
    assert len(snap.vector_norms) == 2
    assert snap.vector_norms[0] == pytest.approx((0.1**2 + 0.2**2) ** 0.5)
    assert snap.entity_counts_per_fragment == [0, 0]


def test_compare_snapshots_identical() -> None:
    """Comparing identical snapshots returns no diffs."""
    snap = GoldenSnapshot(
        source_id="sid",
        units_count=1,
        fragments_count=1,
        vector_norms=[1.0],
    )
    assert compare_snapshots(snap, snap) == []


def test_compare_snapshots_vector_tolerance() -> None:
    """Vectors within tolerance are considered equal."""
    a = GoldenSnapshot(
        source_id="sid",
        units_count=1,
        fragments_count=1,
        vector_norms=[1.0],
    )
    b = GoldenSnapshot(
        source_id="sid",
        units_count=1,
        fragments_count=1,
        vector_norms=[1.0 + 1e-6],
    )
    assert compare_snapshots(a, b, vector_tolerance=1e-5) == []
    assert len(compare_snapshots(a, b, vector_tolerance=1e-8)) > 0


def test_golden_snapshot_json_roundtrip(tmp_path: Path) -> None:
    """Snapshot can be saved to and loaded from JSON."""
    snap = GoldenSnapshot(
        source_id="sid-123",
        units_count=2,
        fragments_count=3,
        unit_type_counts={"section": 2},
        fragment_text_checksums=["a", "b", "c"],
        vector_norms=[0.5, 0.6, 0.7],
    )
    path = tmp_path / "golden.json"
    snap.to_json_file(path)
    loaded = GoldenSnapshot.from_json_file(path)
    assert compare_snapshots(snap, loaded) == []
