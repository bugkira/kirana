# src/kirana/tests/fandom_wiki/test_pipeline_targets.py
"""Цели Phase A: сопоставление mention → entity при пустом entity_id."""

from __future__ import annotations

from uuid import UUID

from kirana.fandom_wiki.document_snapshot_models import SnapshotChunkWithMentions, SnapshotEntityBrief, SnapshotMentionView
from kirana.fandom_wiki.pipeline import _resolve_wiki_entity_from_mention_surface, _targets_for_chunk
from kirana.processing.entity_text_linking import surface_matches_canonical


def test_surface_matches_canonical_exact_and_prefix() -> None:
    assert surface_matches_canonical("Германн", "Германн")
    assert surface_matches_canonical("Германна", "Германн")
    assert surface_matches_canonical("Герман", "Германн")


def test_resolve_from_surface_prefers_longer_canonical() -> None:
    id_a = UUID("00000000-0000-4000-8000-000000000001")
    id_b = UUID("00000000-0000-4000-8000-000000000002")
    entity_map = {
        id_a: SnapshotEntityBrief(entity_id=id_a, canonical_name="графиня", entity_type="PERSON", aliases=None),
        id_b: SnapshotEntityBrief(
            entity_id=id_b,
            canonical_name="старая графиня",
            entity_type="PERSON",
            aliases=None,
        ),
    }
    allow = {"персонаж"}
    hit = _resolve_wiki_entity_from_mention_surface("старая графиня", entity_map, allow)
    assert hit is not None
    assert hit[0] == id_b


def test_targets_for_chunk_without_entity_id() -> None:
    eid = UUID("00000000-0000-4000-8000-000000000099")
    entity_map = {
        eid: SnapshotEntityBrief(entity_id=eid, canonical_name="Германн", entity_type="PERSON", aliases=["Германна"]),
    }
    chunk = SnapshotChunkWithMentions(
        chunk_id=UUID("00000000-0000-4000-8000-0000000000aa"),
        unit_id=UUID("00000000-0000-4000-8000-0000000000bb"),
        sequence_order_in_unit=0,
        unit_reading_index=0,
        text="Германна молчала.",
        mentions=[
            SnapshotMentionView(
                mention_id=UUID("00000000-0000-4000-8000-0000000000cc"),
                entity_text="Германна",
                entity_type="персонаж",
                entity_id=None,
            ),
        ],
    )
    targets = _targets_for_chunk(chunk, entity_map, {"персонаж"})
    assert len(targets) == 1
    assert targets[0]["entity_id"] == str(eid)
    assert targets[0]["canonical_name"] == "Германн"
