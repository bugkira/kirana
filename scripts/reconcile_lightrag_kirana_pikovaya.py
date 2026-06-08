#!/usr/bin/env python3
"""Ручное сопоставление LR GraphML ↔ Kirana + скорректированные доли покрытия.

Учитывает: в Kirana узкий реестр (в основном PERSON), в LR — локации и второстепенные лица.

Usage:
  cd linter_polygon && PYTHONPATH=src python3 scripts/reconcile_lightrag_kirana_pikovaya.py
"""

from __future__ import annotations

import asyncio
import csv
import json
import uuid
from collections import Counter
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from kirana.config.settings import Settings
from kirana.integrations.lightrag.graphml_io import parse_graphml

DOC_ID = uuid.UUID("dd29aeb7-5769-4453-9212-7b7fa4a8fc67")
GRAPHML = Path("lightrag_pikovaya_clean.graphml")
OUT_DIR = Path("autonomous_eval/lightrag_relation_precision/pikovaya_dama")
MAP_FILE = OUT_DIR / "manual_lr_kirana_map.json"
GOLD_PP = OUT_DIR / "manual_gold_pp_kirana.json"

# Полный словарь (дублирует map в JSON; при расширении править MAP_FILE)
FULL_MAP: dict[str, str | None] = {
    "Графиня": "Анна Федотовна",
    "Германн": "Германн",
    "Лизавета Ивановна": "Лизавета Ивановна",
    "Нарумов": "Нарумов",
    "Наумов": "Нарумов",
    "Сурин": "Сурин",
    "Томский": "Томский",
    "Павел Александрович": "Томский",
    "Молодой Архиерей": "Молодой архиерей",
    "Молодой архиерей": "Молодой архиерей",
    "Наполеон": "Наполеон",
    "Мефистофель": "Мефистофель",
    "Бедная Родственница": "Лизавета Ивановна",
    "Воспитанница": "Лизавета Ивановна",
    "Молодой Офицер": "Томский",
    "Молодой офицер": "Томский",
    "Париж": "Париж",
    "Чекалинский": None,
    "Сен-Жермен": None,
    "Ришелье": None,
    "Чаплицкий": None,
    "Казанова": None,
    "Герцог Орлеанский": None,
    "Княжна Полина": None,
    "Княжна": None,
    "Дарья Петровна": None,
    "Молодой Человек": None,
    "Управитель": None,
    "Лакей": None,
    "Слуга": None,
    "Камердинер": None,
    "Дворецкий": None,
    "Швейцар": None,
    "Худощавый камергер": None,
    "Англичанин": None,
    "Старый чудак": None,
    "Инженер": None,
    "Будочник": None,
    "Незнакомый мужчина": None,
    "Граф Иван Ильич": None,
    "Дедушка": None,
    "Мамзель": None,
    "Барыня": None,
    "Баронесса фон В***": None,
    "Обрусевший Немец": None,
    "Три дамы": None,
    "Петербург": None,
    "Дом графини": None,
    "Дом": None,
    "Кабинет": None,
    "Коридор": None,
    "Церковь": None,
    "Трактир": None,
    "Кондитерская лавка": None,
    "Модная лавка": None,
    "Монастырь ***": None,
    "Версаль": None,
    "Комната": None,
    "Комната воспитанницы": None,
    "Спальня": None,
    "Спальня графини": None,
    "Потайная лестница": None,
    "Витая лестница": None,
    "Тёмная Лестница": None,
    "Сени": None,
    "Улица": None,
    "Главная Улица Петербурга": None,
    "Молодой Инженер": None,
}

LOCATION_LABELS = frozenset(
    k
    for k, v in FULL_MAP.items()
    if v is None
    and k
    in {
        "Петербург",
        "Дом графини",
        "Дом",
        "Кабинет",
        "Коридор",
        "Церковь",
        "Трактир",
        "Кондитерская лавка",
        "Модная лавка",
        "Монастырь ***",
        "Версаль",
        "Комната",
        "Комната воспитанницы",
        "Спальня",
        "Спальня графини",
        "Потайная лестница",
        "Витая лестница",
        "Тёмная Лестница",
        "Сени",
        "Улица",
        "Главная Улица Петербурга",
        "Молодой Инженер",
    }
)


def _endpoint_kind(label: str, kirana: str | None) -> str:
    if kirana and kirana != "Париж":
        return "person_kirana"
    if kirana == "Париж":
        return "location_kirana"
    if label in LOCATION_LABELS:
        return "location"
    return "person_lr_only"


def _edge_scope(sk: str, ok: str, ks: str | None, ko: str | None) -> str:
    if sk == "person_kirana" and ok == "person_kirana" and ks and ko:
        return "PP_kirana"
    if sk.startswith("location") or ok.startswith("location"):
        return "location_scene"
    if sk == "person_lr_only" or ok == "person_lr_only":
        return "person_not_in_ner"
    return "mixed_other"


async def _pg_pairs() -> set[tuple[str, str]]:
    url = (Settings().database_url or Settings().postgres_url).replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
    eng = create_async_engine(url)
    async with eng.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    """
                    SELECT s.canonical_name, o.canonical_name
                    FROM entity_relations er
                    JOIN entities s ON s.entity_id = er.subject_entity_id
                    JOIN entities o ON o.entity_id = er.object_entity_id
                    WHERE er.processed_doc_id = :d
                    """
                ),
                {"d": str(DOC_ID)},
            )
        ).fetchall()
    await eng.dispose()
    return {(a, b) for a, b in rows}


def main() -> int:
    if not GRAPHML.is_file():
        raise SystemExit(f"Missing {GRAPHML}")

    _, edges = parse_graphml(GRAPHML)
    pg_pairs = asyncio.run(_pg_pairs())

    records: list[dict] = []
    for i, e in enumerate(edges):
        ks = FULL_MAP.get(e.source_label)
        ko = FULL_MAP.get(e.target_label)
        if e.source_label not in FULL_MAP or e.target_label not in FULL_MAP:
            raise SystemExit(f"Unmapped label: {e.source_label!r} or {e.target_label!r}")
        sk = _endpoint_kind(e.source_label, ks)
        ok = _endpoint_kind(e.target_label, ko)
        scope = _edge_scope(sk, ok, ks, ko)
        in_pg = bool(ks and ko and (ks, ko) in pg_pairs)
        records.append(
            {
                "edge_idx": i,
                "source_lr": e.source_label,
                "target_lr": e.target_label,
                "kirana_subj": ks,
                "kirana_obj": ko,
                "scope": scope,
                "in_pg": in_pg,
                "predicate": (e.description or "")[:300],
            }
        )

    scope_counts = Counter(r["scope"] for r in records)
    pp = [r for r in records if r["scope"] == "PP_kirana"]
    pp_pairs = {(r["kirana_subj"], r["kirana_obj"]) for r in pp}
    n_pg = len(pg_pairs)

    gold = {}
    if GOLD_PP.is_file():
        gold = json.loads(GOLD_PP.read_text(encoding="utf-8")).get("by_edge_idx", {})
    pp_scores = [int(gold[str(r["edge_idx"])]) for r in pp if str(r["edge_idx"]) in gold]
    pp_prec = round(sum(pp_scores) / len(pp_scores), 3) if pp_scores else None

    summary = {
        "processed_doc_id": str(DOC_ID),
        "edges_pl": len(edges),
        "lr_raw_edges_note": "216 in lightrag_pikovaya.graphml before PL/artifact drop",
        "scope_counts": dict(scope_counts),
        "pp_kirana_edges": len(pp),
        "pp_unique_pairs": len(pp_pairs),
        "pg_rows": n_pg,
        "coverage": {
            "pg_over_all_pl_edges": round(n_pg / len(edges), 3),
            "pg_over_pp_edges": round(n_pg / len(pp), 3) if pp else None,
            "pg_over_pp_unique_pairs": round(len(pg_pairs & pp_pairs) / len(pp_pairs), 3) if pp_pairs else None,
            "pp_share_of_pl_graph": round(len(pp) / len(edges), 3),
        },
        "pp_manual_precision": {
            "n": len(pp_scores),
            "correct": sum(pp_scores),
            "precision": pp_prec,
        },
        "note": "See RECONCILIATION.md; 12/92=13% is ETL on full PL graph, not character-only quality.",
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MAP_FILE.write_text(
        json.dumps({"map": FULL_MAP}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "manual_reconciliation_edges.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (OUT_DIR / "manual_reconciliation_edges.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    report_path = OUT_DIR / "report.json"
    merged = {}
    if report_path.is_file():
        merged = json.loads(report_path.read_text(encoding="utf-8"))
    merged["kirana_reconciliation"] = summary
    report_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
