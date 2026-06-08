from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING, Protocol, cast
from uuid import UUID

from kirana.assistant.deep_research.schemas import CorpusCluster, PatternHit, ResearchNotebookEntry

if TYPE_CHECKING:
    from kirana.database import schemas

_CYRILLIC_WORD_RE = re.compile(r"[А-Яа-яЁё][А-Яа-яЁёA-Za-z-]{2,}")
_CAPITALIZED_RE = re.compile(r"\b[А-ЯЁ][а-яёA-Za-z-]{2,}\b")
_STOPWORDS = {
    "кто",
    "что",
    "как",
    "какие",
    "какой",
    "какая",
    "такие",
    "такой",
    "такая",
    "расскажи",
    "отношения",
    "менялись",
    "между",
    "про",
    "это",
}
_MAX_PATTERNS = 8
_DEFAULT_PATTERN_LIMIT = 40
_DEFAULT_CLUSTER_GAP = 2
_DEFAULT_WINDOW = 1
_MAX_EXCERPT_CHARS = 4500
_MIN_PATTERN_CHARS = 3


class PatternESClient(Protocol):
    async def search_chunk_patterns(
        self,
        *,
        pattern: str,
        filter_metadata: dict[str, object] | None = None,
        limit: int = 50,
    ) -> list[dict[str, object]]: ...

    async def get_chunk_texts_bulk(self, *, chunk_ids: list[UUID]) -> dict[UUID, str]: ...


class ChunkRepo(Protocol):
    async def get_chunks_by_unit_sequence_pairs(
        self,
        pairs: list[tuple[UUID, int]],
    ) -> list[schemas.ChunkRead]: ...


def _normalize_token(token: str) -> str:
    return token.strip(" \t\n\r.,!?;:()[]{}«»\"'").replace("ё", "е")


def _singularish_forms(token: str) -> list[str]:
    token = _normalize_token(token)
    lower = token.casefold()
    forms = [token]
    endings = ("ами", "ями", "ого", "ему", "ыми", "ими", "ов", "ев", "ам", "ям", "ах", "ях", "ой", "ей", "ом", "ем", "ы", "и", "а", "я", "у", "ю", "е")
    for ending in endings:
        if lower.endswith(ending) and len(token) > len(ending) + _MIN_PATTERN_CHARS:
            forms.append(token[: -len(ending)])
            break
    if token and token[0].isupper():
        forms.append(token.casefold())
    return list(dict.fromkeys(x for x in forms if len(x) >= _MIN_PATTERN_CHARS))


def extract_search_patterns(query: str, *, extra_hints: list[str] | None = None) -> list[str]:
    """Дешёвый pattern extractor: имена, термины и простые русские формы."""
    candidates: list[str] = []
    candidates.extend(_CAPITALIZED_RE.findall(query))
    candidates.extend(
        token
        for token in _CYRILLIC_WORD_RE.findall(query)
        if token.casefold().replace("ё", "е") not in _STOPWORDS
    )
    if extra_hints:
        candidates.extend(extra_hints)

    patterns: list[str] = []
    for candidate in candidates:
        for form in _singularish_forms(candidate):
            key = form.casefold().replace("ё", "е")
            if key in _STOPWORDS:
                continue
            if all(existing.casefold().replace("ё", "е") != key for existing in patterns):
                patterns.append(form)
            if len(patterns) >= _MAX_PATTERNS:
                return patterns
    return patterns


def _uuid_or_none(value: object) -> UUID | None:
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


async def search_patterns(
    *,
    es_client: PatternESClient,
    patterns: list[str],
    filter_metadata: dict[str, object] | None,
    limit_per_pattern: int = _DEFAULT_PATTERN_LIMIT,
) -> list[PatternHit]:
    hits: list[PatternHit] = []
    seen: set[tuple[str, UUID]] = set()
    for pattern in patterns:
        raw_hits = await es_client.search_chunk_patterns(
            pattern=pattern,
            filter_metadata=filter_metadata,
            limit=limit_per_pattern,
        )
        for raw in raw_hits:
            meta_raw = raw.get("metadata")
            metadata = cast("dict[str, object]", meta_raw) if isinstance(meta_raw, dict) else {}
            cid = _uuid_or_none(raw.get("chunk_id"))
            if cid is None or (pattern, cid) in seen:
                continue
            raw_score = raw.get("score")
            seen.add((pattern, cid))
            hits.append(
                PatternHit(
                    pattern=pattern,
                    chunk_id=cid,
                    score=float(cast("str | int | float", raw_score)) if raw_score is not None else None,
                    matched_field=str(raw.get("matched_field")) if raw.get("matched_field") else None,
                    preview=str(raw.get("preview")) if raw.get("preview") else None,
                    unit_id=_uuid_or_none(metadata.get("unit_id")),
                    sequence_order_in_unit=(
                        int(metadata["sequence_order_in_unit"])
                        if metadata.get("sequence_order_in_unit") is not None
                        else None
                    ),
                    source_id=_uuid_or_none(metadata.get("source_id")),
                    metadata=metadata,
                ),
            )
    return hits


def cluster_hits(hits: list[PatternHit], *, max_gap: int = _DEFAULT_CLUSTER_GAP) -> list[CorpusCluster]:
    grouped: dict[str, list[PatternHit]] = defaultdict(list)
    for hit in hits:
        key = str(hit.unit_id or hit.chunk_id)
        grouped[key].append(hit)

    clusters: list[CorpusCluster] = []
    counter = 0
    for group_hits in grouped.values():
        group_hits.sort(key=lambda h: h.sequence_order_in_unit if h.sequence_order_in_unit is not None else 0)
        current: list[PatternHit] = []
        last_seq: int | None = None
        for hit in group_hits:
            seq = hit.sequence_order_in_unit
            if current and seq is not None and last_seq is not None and seq > last_seq + max_gap:
                counter += 1
                clusters.append(_build_cluster(counter, current))
                current = []
            current.append(hit)
            if seq is not None:
                last_seq = seq
        if current:
            counter += 1
            clusters.append(_build_cluster(counter, current))
    clusters.sort(key=lambda c: (str(c.unit_id or ""), c.sequence_start if c.sequence_start is not None else 0))
    return clusters


def _build_cluster(counter: int, hits: list[PatternHit]) -> CorpusCluster:
    sequences = [h.sequence_order_in_unit for h in hits if h.sequence_order_in_unit is not None]
    patterns = list(dict.fromkeys(h.pattern for h in hits))
    chunk_ids = list(dict.fromkeys(h.chunk_id for h in hits))
    return CorpusCluster(
        cluster_id=f"cluster_{counter}",
        patterns=patterns,
        hit_chunk_ids=chunk_ids,
        window_chunk_ids=list(chunk_ids),
        unit_id=hits[0].unit_id,
        sequence_start=min(sequences) if sequences else None,
        sequence_end=max(sequences) if sequences else None,
        hits_count=len(hits),
    )


async def read_cluster_windows(
    *,
    clusters: list[CorpusCluster],
    chunk_repo: ChunkRepo | None,
    es_client: PatternESClient,
    window: int = _DEFAULT_WINDOW,
) -> list[ResearchNotebookEntry]:
    entries: list[ResearchNotebookEntry] = []
    for cluster in clusters:
        chunk_ids = list(cluster.hit_chunk_ids)
        if chunk_repo is not None and cluster.unit_id is not None and cluster.sequence_start is not None and cluster.sequence_end is not None:
            pairs = [
                (cluster.unit_id, seq)
                for seq in range(cluster.sequence_start - window, cluster.sequence_end + window + 1)
            ]
            chunks = await chunk_repo.get_chunks_by_unit_sequence_pairs(pairs)
            chunks.sort(key=lambda c: c.sequence_order_in_unit)
            chunk_ids = [c.chunk_id for c in chunks]
        texts = await es_client.get_chunk_texts_bulk(chunk_ids=chunk_ids)
        ordered_texts = [texts[cid] for cid in chunk_ids if cid in texts]
        excerpt = "\n\n".join(ordered_texts)
        if len(excerpt) > _MAX_EXCERPT_CHARS:
            excerpt = f"{excerpt[:_MAX_EXCERPT_CHARS]}..."
        cluster.window_chunk_ids = chunk_ids
        cluster.read = bool(ordered_texts)
        entries.append(
            ResearchNotebookEntry(
                entry_id=cluster.cluster_id,
                source_role="pattern_cluster",
                title=f"Pattern cluster: {', '.join(cluster.patterns)}",
                patterns=list(cluster.patterns),
                chunk_ids=chunk_ids,
                text_excerpt=excerpt or None,
                notes=[f"hits={cluster.hits_count}", f"window_chunks={len(chunk_ids)}"],
            ),
        )
    return entries


async def build_pattern_research_notebook(
    *,
    query: str,
    es_client: PatternESClient,
    chunk_repo: ChunkRepo | None,
    filter_metadata: dict[str, object] | None,
    extra_hints: list[str] | None = None,
) -> tuple[list[PatternHit], list[CorpusCluster], list[ResearchNotebookEntry]]:
    patterns = extract_search_patterns(query, extra_hints=extra_hints)
    hits = await search_patterns(es_client=es_client, patterns=patterns, filter_metadata=filter_metadata)
    clusters = cluster_hits(hits)
    entries = await read_cluster_windows(clusters=clusters[:8], chunk_repo=chunk_repo, es_client=es_client)
    return hits, clusters, entries
