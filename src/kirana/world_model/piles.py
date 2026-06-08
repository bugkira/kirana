# src/kirana/world_model/piles.py
"""Накопление фрагментов по доменам онтологии (подготовка к deep research / вложенным шагам)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from kirana.world_model.schemas import (
    WORLD_ONTOLOGY_DOMAIN_IDS,
    ChunkOntologyScanResponse,
    EpistemicSourceKind,
    EpistemicStatementForm,
    WorldOntologyDomainId,
)


@dataclass
class PileEntry:
    """Один вклад чанка в «кучу» домена."""

    chunk_id: str
    routing_hint: str | None = None
    evidence_quote: str | None = None
    chunk_excerpt: str | None = None
    epistemic_source: EpistemicSourceKind | None = None
    source_character_name: str | None = None
    epistemic_form: EpistemicStatementForm | None = None


@dataclass
class OntologyPileAccumulator:
    """Словарь домен → список вкладов чанков."""

    piles: defaultdict[WorldOntologyDomainId, list[PileEntry]] = field(
        default_factory=lambda: defaultdict(list),
    )

    def add_scan(
        self,
        scan: ChunkOntologyScanResponse,
        *,
        chunk_id: str,
        chunk_text: str | None = None,
        store_full_chunk_text: bool = False,
    ) -> None:
        append_scan_to_piles(
            self.piles,
            scan=scan,
            chunk_id=chunk_id,
            chunk_text=chunk_text,
            store_full_chunk_text=store_full_chunk_text,
        )


def append_scan_to_piles(
    piles: dict[WorldOntologyDomainId, list[PileEntry]],
    *,
    scan: ChunkOntologyScanResponse,
    chunk_id: str,
    chunk_text: str | None = None,
    store_full_chunk_text: bool = False,
) -> None:
    """Добавляет в `piles` записи только для доменов с has_information=true."""
    excerpt = chunk_text if store_full_chunk_text else None
    for domain in WORLD_ONTOLOGY_DOMAIN_IDS:
        sl = scan.slice_for_domain(domain)
        if not sl.has_information:
            continue
        piles.setdefault(domain, []).append(
            PileEntry(
                chunk_id=chunk_id,
                routing_hint=sl.routing_hint,
                evidence_quote=sl.evidence_quote,
                chunk_excerpt=excerpt,
                epistemic_source=sl.epistemic_source,
                source_character_name=sl.source_character_name,
                epistemic_form=sl.epistemic_form,
            ),
        )
