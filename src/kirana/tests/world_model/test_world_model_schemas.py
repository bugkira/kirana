# src/kirana/tests/world_model/test_world_model_schemas.py
from __future__ import annotations

from kirana.world_model.piles import OntologyPileAccumulator, append_scan_to_piles
from kirana.world_model.schemas import (
    ChunkOntologyScanResponse,
    DomainPresenceSlice,
    EpistemicSourceKind,
    EpistemicStatementForm,
    WorldOntologyDomainId,
)


def _minimal_scan(**kwargs: bool) -> ChunkOntologyScanResponse:
    base = {d.value: DomainPresenceSlice(has_information=False) for d in WorldOntologyDomainId}
    for k, v in kwargs.items():
        base[k] = DomainPresenceSlice(has_information=v, routing_hint="x" if v else None)
    return ChunkOntologyScanResponse(
        chunk_summary="test",
        subjects=base["subjects"],
        space=base["space"],
        mechanics_reality=base["mechanics_reality"],
        objects=base["objects"],
        meanings_laws=base["meanings_laws"],
        events=base["events"],
        system_variables=base["system_variables"],
    )


def test_slice_for_domain() -> None:
    scan = _minimal_scan(subjects=True, space=False)
    assert scan.slice_for_domain(WorldOntologyDomainId.SUBJECTS).has_information is True
    assert scan.slice_for_domain(WorldOntologyDomainId.SPACE).has_information is False


def test_append_scan_to_piles_only_true_domains() -> None:
    scan = ChunkOntologyScanResponse(
        chunk_summary="x",
        subjects=DomainPresenceSlice(
            has_information=True,
            routing_hint="фракция X",
            evidence_quote="орден",
        ),
        space=DomainPresenceSlice(has_information=False),
        mechanics_reality=DomainPresenceSlice(has_information=False),
        objects=DomainPresenceSlice(has_information=False),
        meanings_laws=DomainPresenceSlice(has_information=False),
        events=DomainPresenceSlice(has_information=False),
        system_variables=DomainPresenceSlice(has_information=False),
    )
    piles: dict[WorldOntologyDomainId, list] = {}
    append_scan_to_piles(
        piles,
        scan=scan,
        chunk_id="c1",
        chunk_text="full",
        store_full_chunk_text=True,
    )
    assert len(piles[WorldOntologyDomainId.SUBJECTS]) == 1
    e = piles[WorldOntologyDomainId.SUBJECTS][0]
    assert e.chunk_id == "c1"
    assert e.routing_hint == "фракция X"
    assert e.evidence_quote == "орден"
    assert e.chunk_excerpt == "full"
    assert WorldOntologyDomainId.SPACE not in piles or len(piles.get(WorldOntologyDomainId.SPACE, [])) == 0


def test_ontology_pile_accumulator() -> None:
    acc = OntologyPileAccumulator()
    scan = _minimal_scan(events=True)
    acc.add_scan(scan, chunk_id="c2", chunk_text=None, store_full_chunk_text=False)
    assert len(acc.piles[WorldOntologyDomainId.EVENTS]) == 1
    assert acc.piles[WorldOntologyDomainId.EVENTS][0].chunk_excerpt is None


def test_piles_carry_epistemic_fields() -> None:
    scan = ChunkOntologyScanResponse(
        chunk_summary="x",
        subjects=DomainPresenceSlice(has_information=False),
        space=DomainPresenceSlice(has_information=False),
        mechanics_reality=DomainPresenceSlice(
            has_information=True,
            evidence_quote="магия",
            epistemic_source=EpistemicSourceKind.CHARACTER,
            source_character_name="Старец",
            epistemic_form=EpistemicStatementForm.AS_BELIEF,
        ),
        objects=DomainPresenceSlice(has_information=False),
        meanings_laws=DomainPresenceSlice(has_information=False),
        events=DomainPresenceSlice(has_information=False),
        system_variables=DomainPresenceSlice(has_information=False),
    )
    piles: dict[WorldOntologyDomainId, list] = {}
    append_scan_to_piles(piles, scan=scan, chunk_id="c3", chunk_text=None)
    e = piles[WorldOntologyDomainId.MECHANICS_REALITY][0]
    assert e.epistemic_source == EpistemicSourceKind.CHARACTER
    assert e.source_character_name == "Старец"
    assert e.epistemic_form == EpistemicStatementForm.AS_BELIEF
