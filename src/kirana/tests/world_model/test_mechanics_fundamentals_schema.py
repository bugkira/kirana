# src/kirana/tests/world_model/test_mechanics_fundamentals_schema.py
from __future__ import annotations

from kirana.world_model.mechanics_fundamentals import (
    MechanicsEvidenceItem,
    MechanicsFundamentalsAxes,
    MechanicsFundamentalsV0,
    MechanicsStringAxis,
    pile_entry_from_mapping,
)
from kirana.world_model.schemas import EpistemicSourceKind, EpistemicStatementForm


def test_mechanics_fundamentals_v0_minimal_parse() -> None:
    axes = MechanicsFundamentalsAxes(
        impulse_source=MechanicsStringAxis(value="внешняя мана", evidence=[]),
        access=MechanicsStringAxis(),
        modality=MechanicsStringAxis(),
        costs_and_limits=MechanicsStringAxis(),
        biosphere_interface=MechanicsStringAxis(),
    )
    m = MechanicsFundamentalsV0(
        summary="Кратко: мир использует ману.",
        axes=axes,
        unresolved=["не ясен источник маны в начале"],
    )
    d = m.model_dump(mode="json")
    assert d["schema_version"] == "mechanics_fundamentals_v0"
    assert d["axes"]["impulse_source"]["value"] == "внешняя мана"


def test_pile_entry_from_mapping() -> None:
    e = pile_entry_from_mapping(
        {
            "chunk_id": "c1",
            "evidence_quote": "q",
            "epistemic_source": "narrator",
            "epistemic_form": "as_world_fact",
        },
    )
    assert e.chunk_id == "c1"
    assert e.epistemic_source == EpistemicSourceKind.NARRATOR
    assert e.epistemic_form == EpistemicStatementForm.AS_WORLD_FACT


def test_mechanics_evidence_item() -> None:
    MechanicsEvidenceItem(quote="текст", chunk_id="x", epistemic_note=None)
