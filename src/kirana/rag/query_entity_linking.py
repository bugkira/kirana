# src/kirana/rag/query_entity_linking.py
"""Подбор канонических сущностей документа по тексту пользовательского запроса.

Совпадение по подстроке canonical_name / aliases / titles (см. MIN_SUBSTRING).
Используется для автозаполнения entity_ids_any в RAG без отдельного LLM.
"""

from __future__ import annotations

import uuid  # noqa: TCH003
from typing import Protocol

# Минимальная длина имени для поиска как подстроки в запросе (снижает шум от «ан», «ли»).
_MIN_SUBSTRING_LEN = 4


class _EntityForQueryMatch(Protocol):
    entity_id: uuid.UUID
    canonical_name: str
    aliases: list[str]
    titles: list[str]


def _iter_entity_surface_strings(ent: _EntityForQueryMatch) -> list[str]:
    names: list[str] = [ent.canonical_name]
    names.extend(str(a) for a in (ent.aliases or []) if a)
    names.extend(str(t) for t in (ent.titles or []) if t)
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        s = raw.strip()
        if not s:
            continue
        key = s.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _name_match_score(query_cf: str, name: str) -> int:
    ncf = name.casefold()
    if not ncf:
        return 0
    if len(ncf) < _MIN_SUBSTRING_LEN:
        return len(ncf) if ncf == query_cf else 0
    return len(ncf) if ncf in query_cf else 0


def _entity_best_match_len(query_cf: str, ent: _EntityForQueryMatch) -> int:
    return max((_name_match_score(query_cf, n) for n in _iter_entity_surface_strings(ent)), default=0)


def score_entities_mentioned_in_query(
    query_text: str,
    entities: list[_EntityForQueryMatch],
) -> list[tuple[int, uuid.UUID]]:
    """Возвращает (длина_лучшего_совпадения, entity_id) по убыванию длины совпадения."""
    q = (query_text or "").casefold().strip()
    if not q:
        return []
    scored: list[tuple[int, uuid.UUID]] = []
    for ent in entities:
        best = _entity_best_match_len(q, ent)
        if best > 0:
            scored.append((best, ent.entity_id))
    scored.sort(key=lambda t: (-t[0], str(t[1])))
    dedup: list[tuple[int, uuid.UUID]] = []
    seen_ids: set[uuid.UUID] = set()
    for ln, eid in scored:
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        dedup.append((ln, eid))
    return dedup


def pick_entity_ids_from_query(
    query_text: str,
    entities: list[_EntityForQueryMatch],
    *,
    max_entities: int = 8,
) -> list[uuid.UUID]:
    """Все сущности, чьи имена встречаются в запросе (до max_entities), по убыванию score."""
    if max_entities < 1:
        return []
    ranked = score_entities_mentioned_in_query(query_text, entities)
    return [eid for _ln, eid in ranked[:max_entities]]
