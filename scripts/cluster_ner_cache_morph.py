#!/usr/bin/env python3
# ruff: noqa: E402
"""Кластеризация поверхностей из ``ner_gliner_cache_v1`` по лемме (pymorphy3).

Читает JSON, сгенерированный ``scripts/cache_ner_gliner_to_json.py``, пишет
``ner_morph_cluster_v1`` (по умолчанию рядом: ``<stem>_morph_cluster.json``).

Пример::

    poetry run python scripts/cluster_ner_cache_morph.py \\
        --cache-json local_cache/ner_gliner/<uuid>.json

По умолчанию в консоль — краткая сводка, примеры стыков и полный перечень лемм кластеров
(сортировка по алфавиту без учёта регистра). Только путь к файлу: ``-q`` / ``--quiet``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from kirana.processing.ner_support.morph_entity_cluster import (
    MorphSurfaceCluster,
    build_clusters_from_ner_gliner_cache,
    clusters_to_jsonable,
    collect_ner_surface_type_counts,
)


def _default_out_path(cache_json: Path) -> Path:
    return cache_json.with_name(f"{cache_json.stem}_morph_cluster{cache_json.suffix}")


def _load_json(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        msg = f"ожидался объект JSON в корне, получено {type(data).__name__}"
        raise TypeError(msg)
    return data


def _print_run_summary(
    *,
    counts: dict[tuple[str, str], int],
    clusters: list[MorphSurfaceCluster],
    example_limit: int = 3,
) -> None:
    before = len(counts)
    after = len(clusters)
    mentions = sum(counts.values())
    folded = before - after
    print(f"NER (кэш): уникальных пар «текст + тип»: {before}; всего вхождений: {mentions}.")
    print(f"После группировки по лемме (pymorphy3): {after} кластеров; «лишних» поверхностей снято: {folded}.")
    merged = [c for c in clusters if len(c.surfaces) > 1]
    merged.sort(
        key=lambda c: (
            -len(c.surfaces),
            -sum(c.surface_counts.values()),
            c.entity_type,
            c.lemma_key,
        ),
    )
    if not merged:
        print("Примеры: нет кластеров из более чем одной поверхности (морфология не дала дополнительных стыков).")
        return
    print(f"Примеры слияний по общей лемме (до {example_limit}):")
    for i, c in enumerate(merged[:example_limit], start=1):
        rep = c.representative_surface()
        surf_q = ", ".join(f"«{s}»" for s in c.surfaces)
        print(f"  {i}. [{c.entity_type}] {surf_q} → канон: «{rep}» (лемма: {c.lemma_key})")


def _print_surviving_cluster_lemmas(clusters: list[MorphSurfaceCluster]) -> None:
    """Все кластеры: лемма + тип NER, порядок по лемме (casefold), затем по типу."""
    n = len(clusters)
    print(f"Леммы всех {n} кластеров (A–Я, регистр не влияет; в строке — тип NER):")
    if not clusters:
        print("  (нет)")
        return
    ordered = sorted(
        clusters,
        key=lambda c: (c.lemma_key.casefold(), c.entity_type.casefold()),
    )
    for c in ordered:
        print(f"  {c.lemma_key}\t[{c.entity_type}]")


def main() -> int:
    p = argparse.ArgumentParser(description="NER cache → morphological surface clusters")
    p.add_argument(
        "--cache-json",
        type=Path,
        required=True,
        help="Вход: JSON со schema ner_gliner_cache_v1",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Выход (по умолчанию <stem>_morph_cluster.json рядом с входом)",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Только путь к выходному файлу (для скриптов)",
    )
    args = p.parse_args()
    inp = args.cache_json.resolve()
    if not inp.is_file():
        print(f"нет файла: {inp}", file=sys.stderr)
        return 1

    payload = _load_json(inp)
    counts = collect_ner_surface_type_counts(payload)
    clusters = build_clusters_from_ner_gliner_cache(payload, surface_type_counts=counts)
    if not args.quiet:
        _print_run_summary(counts=counts, clusters=clusters, example_limit=10)
        _print_surviving_cluster_lemmas(clusters)
    out_obj = clusters_to_jsonable(
        clusters,
        source_processed_doc_id=str(payload.get("processed_doc_id") or "") or None,
        source_schema=str(payload.get("schema") or "") or None,
    )
    out_path = (args.out or _default_out_path(inp)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"Записано: {out_path}")
    else:
        print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
