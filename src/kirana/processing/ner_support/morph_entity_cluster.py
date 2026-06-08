"""Кластеризация поверхностей NER по морфологической лемме (pymorphy3).

Считаем, что строка NER — это в первую очередь **имя/существительное**, а не глагол:
не берём разборы ``INFN``/``VERB``, если есть другие; среди существительных
предпочитаем ``Name``/``Geox`` и при наличии — варианты **без** ``Fixd`` (иначе
«далайне» застревает на отдельной «несклоняемой» записи и не стыкуется с «далайна»).

Для **одного слова** (без пробелов; дефис — сначала целое слово, иначе части)
кластеры внутри ``entity_type`` строятся по **пересечению** множеств лексемных
голов ``lexeme[0]`` из отобранных разборов: так сходятся падежи и частично
разные морфологические гипотезы pymorphy (как у «далайн»/«далайна»/«далайне»).

Фразы с пробелом не склеиваются с одиночными токенами по pymorphy: только
составной строковый ключ по словам (без графа пересечений между фразами).

Не заменяет coref по смыслу: разные персонажи с пересекающимися кусками редки,
но возможны; типы NER не смешиваем.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pymorphy3  # type: ignore[import-untyped]

_CY_WORD = re.compile(r"[А-ЯЁа-яё]")
_VERB_POS = frozenset({"VERB", "INFN", "GRND", "PRTS", "PRTF"})


def _has_cyrillic(s: str) -> bool:
    return bool(_CY_WORD.search(s))


def _is_verbal_pos(pos: object) -> bool:
    return pos in _VERB_POS


def _select_parses_for_ner_surface(parses: list) -> list:
    """Разборы как для имени/сущности: без «только глагол», приоритет сущ. ``Name``/``Geox``."""
    if not parses:
        return []
    with_pos = [p for p in parses if p.tag.POS]
    if not with_pos:
        return list(parses)
    if all(_is_verbal_pos(p.tag.POS) for p in with_pos):
        return []
    nonverb = [p for p in parses if not _is_verbal_pos(p.tag.POS)]
    base = nonverb if nonverb else list(parses)
    adjfs = [p for p in base if p.tag.POS in ("ADJF", "ADJS")]
    if adjfs:
        return adjfs
    nouns = [p for p in base if p.tag.POS == "NOUN"]
    if nouns:
        named = [p for p in nouns if "Name" in str(p.tag) or "Geox" in str(p.tag)]
        if named:
            nonfixd = [p for p in named if "Fixd" not in str(p.tag)]
            return nonfixd if nonfixd else named
        return nouns
    return [p for p in base if p.tag.POS] or list(parses)


def _heads_from_parses(parses: list) -> frozenset[str]:
    """Нормальные формы из отобранных разборов (для падежей прилагательных — одна лемма)."""
    out: set[str] = set()
    for p in parses:
        nf = str(p.normal_form).casefold()
        if nf:
            out.add(nf)
    return frozenset(out)


def _single_token_link_heads(token: str, morph: pymorphy3.MorphAnalyzer) -> frozenset[str]:
    ps = morph.parse(token)
    sel = _select_parses_for_ner_surface(ps)
    heads = _heads_from_parses(sel)
    if heads:
        return heads
    return frozenset({token.casefold()})


def ner_surface_link_heads(surface: str, morph: pymorphy3.MorphAnalyzer) -> frozenset[str]:
    """Множество «якорей» для стыковки однотипных поверхностей (пересечение непусто → один кластер)."""
    t = surface.strip().replace("\u00a0", " ")
    if not t:
        return frozenset()
    if not _has_cyrillic(t):
        return frozenset({t.casefold()})
    if " " in t:
        parts = [p for p in t.split() if p.strip()]
        if not parts:
            return frozenset({t.casefold()})
        keys = [_canonical_head_from_frozenset(_single_token_link_heads(p, morph)) for p in parts]
        return frozenset({" ".join(keys).strip() or t.casefold()})
    if "-" in t:
        ps = morph.parse(t)
        sel = _select_parses_for_ner_surface(ps)
        heads = _heads_from_parses(sel)
        if heads:
            return heads
        chunks = [c for c in t.split("-") if c.strip()]
        if len(chunks) >= 2:
            merged: set[str] = set()
            for c in chunks:
                merged.update(_single_token_link_heads(c, morph))
            return frozenset(merged) if merged else frozenset({t.casefold()})
        return frozenset({t.casefold()})
    return _single_token_link_heads(t, morph)


def _canonical_head_from_frozenset(heads: frozenset[str]) -> str:
    return min(heads) if heads else ""


class _DisjointSet:
    __slots__ = ("_p",)

    def __init__(self, items: list[str]) -> None:
        self._p = {x: x for x in items}

    def find(self, x: str) -> str:
        p = self._p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._p[rb] = ra


@dataclass
class MorphSurfaceCluster:
    """Одна группа поверхностей с общей леммой в рамках типа NER."""

    entity_type: str
    lemma_key: str
    surfaces: list[str] = field(default_factory=list)
    surface_counts: dict[str, int] = field(default_factory=dict)

    def representative_surface(self) -> str:
        """Поверхность с максимальным числом вхождений; при равенстве — короче, затем лексикографически."""
        if not self.surfaces:
            return ""
        return max(
            self.surfaces,
            key=lambda s: (self.surface_counts.get(s, 0), -len(s), s),
        )


def lemma_cluster_key(surface: str, morph: pymorphy3.MorphAnalyzer) -> str:
    """Стабильная строка-ярлык для одной поверхности (как в ``build_clusters`` по ``min(heads)``).

    Для полной склейки падежей в документе используется пересечение множеств голов
    внутри ``build_clusters_from_ner_gliner_cache``; здесь — канон по одной строке.
    """
    heads = ner_surface_link_heads(surface, morph)
    if not heads:
        return surface.strip().casefold()
    return min(heads)


def collect_ner_surface_type_counts(payload: dict[str, Any]) -> dict[tuple[str, str], int]:
    """Считает вхождения по уникальным парам ``(entity_text, entity_type)`` в ``ner_gliner_cache_v1``."""
    if str(payload.get("schema", "")) != "ner_gliner_cache_v1":
        msg = f"ожидался schema=ner_gliner_cache_v1, получено {payload.get('schema')!r}"
        raise ValueError(msg)

    counts: dict[tuple[str, str], int] = defaultdict(int)
    for ch in payload.get("chunks") or []:
        et_default = ""
        for ent in ch.get("entities") or []:
            text = str(ent.get("entity_text", "")).strip()
            if not text:
                continue
            et = str(ent.get("entity_type", et_default)).strip() or et_default
            counts[(text, et)] += 1
    return dict(counts)


def build_clusters_from_ner_gliner_cache(
    payload: dict[str, Any],
    *,
    morph: pymorphy3.MorphAnalyzer | None = None,
    surface_type_counts: dict[tuple[str, str], int] | None = None,
) -> list[MorphSurfaceCluster]:
    """Читает ``ner_gliner_cache_v1`` (поле ``chunks`` + ``entities``) и строит кластеры.

    Если ``surface_type_counts`` уже посчитан (например, для сводки в CLI), передают сюда,
    чтобы не обходить чанки второй раз.
    """
    if str(payload.get("schema", "")) != "ner_gliner_cache_v1":
        msg = f"ожидался schema=ner_gliner_cache_v1, получено {payload.get('schema')!r}"
        raise ValueError(msg)
    counts = surface_type_counts if surface_type_counts is not None else collect_ner_surface_type_counts(payload)
    morph_an = morph or pymorphy3.MorphAnalyzer()

    by_et: dict[str, list[str]] = defaultdict(list)
    for surface, et in counts:
        by_et[et].append(surface)

    out: list[MorphSurfaceCluster] = []
    for et in sorted(by_et.keys()):
        surfaces_all = by_et[et]
        uniq = sorted(set(surfaces_all), key=lambda s: (-counts.get((s, et), 0), len(s), s))
        head_cache = {s: ner_surface_link_heads(s, morph_an) for s in uniq}
        uf = _DisjointSet(uniq)
        for i, si in enumerate(uniq):
            hi = head_cache[si]
            for sj in uniq[i + 1 :]:
                if hi & head_cache[sj]:
                    uf.union(si, sj)
        comp_members: dict[str, set[str]] = defaultdict(set)
        for s in uniq:
            comp_members[uf.find(s)].add(s)
        for surf_set in comp_members.values():
            union_heads: set[str] = set()
            for s in surf_set:
                union_heads.update(head_cache[s])
            lk = min(union_heads) if union_heads else min(surf_set).casefold()
            surfaces_sorted = sorted(surf_set, key=lambda s: (-counts.get((s, et), 0), len(s), s))
            sc = {s: counts[(s, et)] for s in surfaces_sorted}
            out.append(
                MorphSurfaceCluster(
                    entity_type=et,
                    lemma_key=lk,
                    surfaces=surfaces_sorted,
                    surface_counts=sc,
                ),
            )
    out.sort(key=lambda c: (-len(c.surfaces), c.entity_type, c.lemma_key))
    return out


def clusters_to_jsonable(
    clusters: list[MorphSurfaceCluster],
    *,
    source_processed_doc_id: str | None,
    source_schema: str | None,
) -> dict[str, Any]:
    """Словарь для JSON: группы + вложенная карта ``entity_type → surface → кластер``."""
    by_type: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    groups: list[dict[str, Any]] = []
    for i, c in enumerate(clusters):
        rep = c.representative_surface()
        groups.append(
            {
                "group_index": i,
                "entity_type": c.entity_type,
                "lemma_key": c.lemma_key,
                "representative_surface": rep,
                "surfaces": c.surfaces,
                "surface_counts": c.surface_counts,
                "distinct_surfaces": len(c.surfaces),
                "mentions_total": sum(c.surface_counts.values()),
            },
        )
        for s in c.surfaces:
            by_type[c.entity_type][s] = {
                "lemma_key": c.lemma_key,
                "representative_surface": rep,
            }
    pairs = sum(len(c.surfaces) for c in clusters)
    return {
        "schema": "ner_morph_cluster_v1",
        "source_schema": source_schema,
        "source_processed_doc_id": source_processed_doc_id,
        "counts": {
            "clusters": len(clusters),
            "surface_type_pairs": pairs,
        },
        "groups": groups,
        "surface_by_entity_type": {k: dict(v) for k, v in by_type.items()},
    }
