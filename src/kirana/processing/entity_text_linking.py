# src/kirana/processing/entity_text_linking.py
"""Сопоставление текста NER-упоминания с канонической сущностью (coref) без LLM.

Используется при сохранении mentions в PG, если `canonical_name` от coref отсутствует
или не совпал с ключом реестра дословно (частые падежи/варианты написания).
"""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from rapidfuzz.distance import Levenshtein

# Порог нормализованного расстояния Левенштейна (доля от max длины строк).
# Допускает падежные варианты («Германн» / «Германна»), но отсекает одноимённые основы
# («Владимир» / «Владислав»).
_MAX_NORMALIZED_LEVENSHTEIN = 0.15

_CHARACTER_NER = frozenset({"персонаж"})
_CHARACTER_REG = frozenset({"PERSON", "PER", "персонаж"})
_LOCATION_NER = frozenset({"локация"})
_LOCATION_REG = frozenset({"LOC", "GPE", "LOCATION", "FAC", "локация"})
_ORG_NER = frozenset({"организация"})
_ORG_REG = frozenset({"ORG", "организация"})


class EntityRegistryLike(Protocol):
    """Контракт реестра coref без импорта coreference_step (цикл: steps/__init__ → storage_step)."""

    def get_entity_metadata(self, canonical_name: str) -> Any | None: ...


def normalized_levenshtein_distance(surface: str, canonical: str) -> float:
    """Нормализованное расстояние Левенштейна в диапазоне [0, 1]."""
    s = surface.casefold().strip()
    c = canonical.casefold().strip()
    if not s or not c:
        return 1.0
    if s == c:
        return 0.0
    return float(Levenshtein.normalized_distance(s, c))


def surface_matches_canonical(
    surface: str,
    canonical: str,
    *,
    max_distance: float = _MAX_NORMALIZED_LEVENSHTEIN,
) -> bool:
    """Текст упоминания близок к канону/алиасу по нормализованному расстоянию Левенштейна."""
    return normalized_levenshtein_distance(surface, canonical) <= max_distance


def ner_type_matches_registry_type(ner_entity_type: str, registry_entity_type: str) -> bool:
    """Грубое согласование ярлыка GLiNER (рус.) и типа в реестре coref (часто англ.)."""
    n = ner_entity_type.strip()
    r = registry_entity_type.strip()
    if n == r:
        return True
    if n in _CHARACTER_NER and r in _CHARACTER_REG:
        return True
    if n in _LOCATION_NER and r in _LOCATION_REG:
        return True
    if n in _ORG_NER and r in _ORG_REG:
        return True
    return False


def resolve_entity_id_for_ner_mention(
    *,
    entity_text: str,
    entity_type: str,
    canonical_from_coref: str | None,
    canonical_to_entity_id: dict[str, UUID],
    entity_registry: EntityRegistryLike | None,
    strict_canonical_only: bool = False,
) -> UUID | None:
    """Возвращает entity_id для строки NER.

    В режиме `strict_canonical_only` сопоставление делается **только** по `canonical_from_coref`,
    без эвристики surface->canonical.
    """
    if canonical_from_coref and canonical_from_coref in canonical_to_entity_id:
        return canonical_to_entity_id[canonical_from_coref]
    if strict_canonical_only:
        return None
    if not entity_registry or not canonical_to_entity_id:
        return None
    et = entity_text.strip()
    if not et:
        return None

    best: tuple[float, UUID] | None = None
    for cn, eid in canonical_to_entity_id.items():
        meta = entity_registry.get_entity_metadata(cn)
        if meta is None:
            continue
        reg_type = getattr(meta, "entity_type", "") or ""
        if not ner_type_matches_registry_type(entity_type, reg_type):
            continue
        cn_meta = getattr(meta, "canonical_name", "") or ""
        aliases = getattr(meta, "aliases", None) or []
        for name in (cn_meta, *aliases):
            if not name or not str(name).strip():
                continue
            sn = str(name).strip()
            dist = normalized_levenshtein_distance(et, sn)
            if dist > _MAX_NORMALIZED_LEVENSHTEIN:
                continue
            if best is None or dist < best[0]:
                best = (dist, eid)
            elif dist == best[0] and eid != best[1]:
                return None
    return best[1] if best else None
