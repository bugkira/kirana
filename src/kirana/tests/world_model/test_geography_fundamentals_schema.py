# src/kirana/tests/world_model/test_geography_fundamentals_schema.py
from __future__ import annotations

from kirana.world_model.geography_fundamentals import (
    GeographyEvidenceItem,
    GeographyFundamentalsAxes,
    GeographyFundamentalsV0,
    GeographyMacroPhysicalSketch,
    GeographyStringAxis,
)


def test_geography_fundamentals_v0_minimal_parse() -> None:
    macro = GeographyMacroPhysicalSketch(
        narrative="Основной материк на востоке, запад омывает Внутреннее море.",
        major_landforms=GeographyStringAxis(value="один крупный материк", evidence=[]),
    )
    g = GeographyFundamentalsV0(
        summary="Мир с одним материком и внутренним морем на западе.",
        macro_physical_sketch=macro,
        axes=GeographyFundamentalsAxes(
            spatial_model=GeographyStringAxis(value="шарообразная планета", evidence=[]),
        ),
        unresolved=["не ясны полюса"],
    )
    d = g.model_dump(mode="json")
    assert d["schema_version"] == "geography_fundamentals_v0"
    assert d["macro_physical_sketch"]["narrative"].startswith("Основной")
    assert d["axes"]["spatial_model"]["value"] == "шарообразная планета"


def test_geography_evidence_item() -> None:
    GeographyEvidenceItem(quote="текст", chunk_id="x", epistemic_note=None)
