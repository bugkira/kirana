# src/kirana/tests/fandom_wiki/test_phase_c_staged_plan_dedupe.py
"""Дедуп индексов в плане staged Phase C."""

from __future__ import annotations

from kirana.fandom_wiki.llm.phase_c_staged import (
    collect_assigned_claim_indices,
    dedupe_plan_claim_indices_first_wins,
    merge_unassigned_claim_indices,
)
from kirana.fandom_wiki.llm_schemas import PlannedSectionNode


def test_dedupe_first_wins_then_merge_covers_all_indices() -> None:
    roots = [
        PlannedSectionNode(
            intent="biography",
            claim_indices=[0, 1],
            children=[
                PlannedSectionNode(
                    intent="biography",
                    heading_display="Глава 1",
                    claim_indices=[1, 2],
                    children=[],
                ),
            ],
        ),
    ]
    deduped = dedupe_plan_claim_indices_first_wins(roots)
    assert deduped[0].claim_indices == [0, 1]
    assert deduped[0].children[0].claim_indices == [2]

    merged = merge_unassigned_claim_indices(deduped, n_claims=3)
    assigned = collect_assigned_claim_indices(merged)
    assert assigned == {0, 1, 2}


def test_duplicate_index_in_same_node() -> None:
    roots = [PlannedSectionNode(intent="biography", claim_indices=[0, 0, 1], children=[])]
    deduped = dedupe_plan_claim_indices_first_wins(roots)
    assert deduped[0].claim_indices == [0, 1]
    merged = merge_unassigned_claim_indices(deduped, n_claims=2)
    assert collect_assigned_claim_indices(merged) == {0, 1}
