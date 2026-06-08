#!/usr/bin/env python3
"""Быстрая оценка precision извлечения предикатов LightRAG (Пиковая дама).

Стратегия (защита): случайная выборка триплетов S–P–O, экспертная/эвристическая
проверка «связь логична и следует из текста» → precision.

Источники:
  - GraphML (lightrag_pikovaya_clean.graphml): 92 рёбра person/location
  - PostgreSQL entity_relations: импортированные строки после ETL
  - Elasticsearch chunks: полный текст Kirana для Пиковой дамы

Выход:
  autonomous_eval/lightrag_relation_precision/pikovaya_dama/
    sample_graphml_40.csv, sample_imported_all.csv, report.json, REPORT.md

Usage:
  cd linter_polygon_jmlc && PYTHONPATH=src python3 scripts/eval/eval_lightrag_relation_precision_pikovaya.py
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

DOC_ID = uuid.UUID("dd29aeb7-5769-4453-9212-7b7fa4a8fc67")
GRAPHML = Path("lightrag_pikovaya_clean.graphml")
OUT_DIR = Path("autonomous_eval/lightrag_relation_precision/pikovaya_dama")
MANUAL_GOLD_IMPORTED = OUT_DIR / "manual_gold_imported.json"
MANUAL_GOLD_GRAPHML = OUT_DIR / "manual_gold_graphml_40.json"
SYNTHETIC_DEMO = OUT_DIR / "synthetic_triples_demo.json"
SAMPLE_N = 40
SEED = 42


def _load_manual_gold(path: Path) -> dict[str, int]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: int(v) for k, v in data.items() if not k.startswith("_")}
    return {}


def _eval_synthetic(corpus: str) -> dict:
    if not SYNTHETIC_DEMO.is_file():
        return {"n": 0, "correct": 0, "precision": None}
    cases = json.loads(SYNTHETIC_DEMO.read_text(encoding="utf-8"))
    correct = 0
    rows: list[dict] = []
    for i, c in enumerate(cases):
        t = Triple(
            triple_id=f"syn-{i}",
            source="synthetic",
            subject_lr=c["subject"],
            object_lr=c["object"],
            predicate=c["predicate"],
        )
        h, reason = _heuristic_score(t, corpus)
        exp = int(c["expected"])
        ok = h == exp
        if ok:
            correct += 1
        rows.append({**c, "heuristic": h, "heuristic_ok": ok, "reason": reason})
    (OUT_DIR / "synthetic_eval.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    n = len(cases)
    return {"n": n, "correct": correct, "precision": round(correct / n, 3) if n else None}


@dataclass
class Triple:
    triple_id: str
    source: str
    subject_lr: str
    predicate: str
    object_lr: str
    subject_canon: str | None = None
    object_canon: str | None = None
    imported: bool = False
    heuristic_score: int | None = None
    final_score: int | None = None
    heuristic_reason: str = ""


def _norm(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"\s+", " ", s)
    return re.sub(r"[^\w\s]", "", s).strip()


def _name_variants(name: str) -> list[str]:
    n = _norm(name)
    parts = [n]
    if " " in n:
        parts.append(n.split()[0])
        parts.append(n.split()[-1])
    aliases = {
        "анна федотовна": ["графиня", "графиня", "старая графиня"],
        "лизавета ивановна": ["лиза", "лизанька", "бедная девушка", "воспитанница"],
        "германн": ["герман"],
        "томский": ["павел александрович", "paul"],
        "нарумов": ["нарумова"],
    }
    parts.extend(aliases.get(n, []))
    return list(dict.fromkeys(p for p in parts if len(p) >= 3))


def _fetch_corpus_es(doc_id: uuid.UUID) -> str:
    q = {
        "size": 50,
        "query": {"term": {"processed_doc_id": str(doc_id)}},
        "_source": ["text_content_original", "sequence_order_in_unit"],
        "sort": [{"sequence_order_in_unit": "asc"}],
    }
    with httpx.Client(timeout=30.0) as client:
        r = client.post("http://localhost:9200/chunks/_search", json=q)
        r.raise_for_status()
    hits = r.json()["hits"]["hits"]
    parts = [h["_source"].get("text_content_original") or "" for h in hits]
    return "\n".join(parts)


def _split_predicates(pred: str) -> list[str]:
    return [p.strip() for p in re.split(r"<SEP>|\|", pred) if p.strip()]


def _heuristic_score(triple: Triple, corpus: str) -> tuple[int, str]:
    corpus_n = _norm(corpus)
    subj_vars = _name_variants(triple.subject_lr)
    obj_vars = _name_variants(triple.object_lr)
    if triple.subject_canon:
        subj_vars = list(dict.fromkeys(subj_vars + _name_variants(triple.subject_canon)))
    if triple.object_canon:
        obj_vars = list(dict.fromkeys(obj_vars + _name_variants(triple.object_canon)))

    subj_hit = any(v in corpus_n for v in subj_vars)
    obj_hit = any(v in corpus_n for v in obj_vars)
    if not subj_hit or not obj_hit:
        missing = []
        if not subj_hit:
            missing.append(triple.subject_lr)
        if not obj_hit:
            missing.append(triple.object_lr)
        return 0, f"имя не в корпусе Kirana: {', '.join(missing)}"

    preds = _split_predicates(triple.predicate)
    if not preds:
        return 0, "пустой предикат"

    noise_markers = (
        "related to",
        "association",
        "connected",
        "same scene",
        "совместная сцена без",
    )
    good = 0
    reasons: list[str] = []
    for p in preds:
        pn = _norm(p)
        if len(pn) < 12:
            reasons.append(f"слишком короткий фрагмент: {p[:40]}")
            continue
        if any(m in pn for m in noise_markers):
            reasons.append(f"шаблонный/пустой: {p[:50]}")
            continue
        # оба имени в том же фрагменте предиката или предикат явно про пару
        local_subj = any(v in pn for v in subj_vars)
        local_obj = any(v in pn for v in obj_vars)
        if local_subj and local_obj:
            good += 1
            continue
        # co-occurrence в окне корпуса (~400 символов вокруг первого упоминания)
        idx = -1
        for v in subj_vars:
            pos = corpus_n.find(v)
            if pos >= 0:
                idx = pos
                break
        if idx >= 0:
            window = corpus_n[max(0, idx - 200) : idx + 400]
            if any(v in window for v in obj_vars):
                good += 1
                continue
        reasons.append(f"слабая опора в тексте: {p[:60]}")

    if good >= max(1, len(preds) // 2):
        return 1, "подтверждено по корпусу (эвристика)"
    return 0, "; ".join(reasons[:2]) or "нет подтверждения"


async def _load_entities(conn) -> list[dict]:
    q = text(
        """
        SELECT entity_id, canonical_name, aliases, first_mention_text
        FROM entities WHERE processed_doc_id = :d
        """
    )
    rows = (await conn.execute(q, {"d": str(DOC_ID)})).mappings().all()
    return [dict(r) for r in rows]


async def _load_imported_triples(conn) -> list[Triple]:
    q = text(
        """
        SELECT er.relation_id, er.predicate_text, er.source_ref,
               s.canonical_name AS subj, o.canonical_name AS obj
        FROM entity_relations er
        JOIN entities s ON s.entity_id = er.subject_entity_id
        JOIN entities o ON o.entity_id = er.object_entity_id
        WHERE er.processed_doc_id = :d
        """
    )
    rows = (await conn.execute(q, {"d": str(DOC_ID)})).fetchall()
    out: list[Triple] = []
    for r in rows:
        ref = r[2] or {}
        if isinstance(ref, str):
            ref = json.loads(ref)
        out.append(
            Triple(
                triple_id=f"pg-{r[0]}",
                source="entity_relations",
                subject_lr=ref.get("source_label") or r[3],
                object_lr=ref.get("target_label") or r[4],
                predicate=r[1] or "",
                subject_canon=r[3],
                object_canon=r[4],
                imported=True,
            )
        )
    return out


def _load_graphml_triples(entities: list[dict]) -> list[Triple]:
    from kirana.integrations.lightrag.etl import build_label_index, match_label_fuzzy
    from kirana.integrations.lightrag.graphml_clean import GraphCleanConfig, clean_lightrag_graph
    from kirana.integrations.lightrag.graphml_io import parse_graphml

    class _Ent:
        def __init__(self, d: dict) -> None:
            self.entity_id = d["entity_id"]
            self.canonical_name = d["canonical_name"]
            self.aliases = d.get("aliases")
            self.first_mention_text = d.get("first_mention_text")

    ent_objs = [_Ent(e) for e in entities]
    index = build_label_index(ent_objs)  # type: ignore[arg-type]
    nodes, edges = parse_graphml(GRAPHML)
    cfg = GraphCleanConfig(allowed_entity_types=frozenset({"person", "location"}))
    _, edges, _ = clean_lightrag_graph(nodes, edges, cfg)

    triples: list[Triple] = []
    for i, e in enumerate(edges):
        subj = match_label_fuzzy(e.source_label, index, ent_objs)
        obj = match_label_fuzzy(e.target_label, index, ent_objs)
        triples.append(
            Triple(
                triple_id=f"gml-{i}",
                source="graphml",
                subject_lr=e.source_label,
                object_lr=e.target_label,
                predicate=e.description or "",
                subject_canon=subj.canonical_name if subj else None,
                object_canon=obj.canonical_name if obj else None,
                imported=bool(subj and obj),
            )
        )
    return triples


def _score_all(items: list[Triple], corpus: str, manual: dict[str, int] | None = None) -> None:
    manual = manual or {}
    for t in items:
        if t.triple_id in manual:
            t.final_score = manual[t.triple_id]
            t.heuristic_reason = "manual_expert"
            continue
        t.heuristic_score, t.heuristic_reason = _heuristic_score(t, corpus)
        t.final_score = t.heuristic_score


def _precision(items: list[Triple]) -> dict:
    scored = [t for t in items if t.final_score is not None]
    if not scored:
        return {"n": 0, "correct": 0, "precision": None}
    correct = sum(1 for t in scored if t.final_score == 1)
    return {
        "n": len(scored),
        "correct": correct,
        "precision": round(correct / len(scored), 3),
    }


def _write_csv(path: Path, items: list[Triple]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "triple_id",
                "source",
                "subject_lr",
                "subject_canon",
                "predicate",
                "object_lr",
                "object_canon",
                "imported",
                "score",
                "reason",
            ]
        )
        for t in items:
            w.writerow(
                [
                    t.triple_id,
                    t.source,
                    t.subject_lr,
                    t.subject_canon or "",
                    (t.predicate or "")[:500],
                    t.object_lr,
                    t.object_canon or "",
                    int(t.imported),
                    t.final_score if t.final_score is not None else "",
                    t.heuristic_reason,
                ]
            )


def _write_report(
    path: Path,
    *,
    corpus_len: int,
    graphml_stats: dict,
    imported_stats: dict,
    manual_stats: dict,
    sample_stats: dict,
    sample_manual_stats: dict,
    synthetic_stats: dict,
) -> None:
    md = f"""# Precision предикатов LightRAG — Пиковая дама

Автогенерация: `scripts/eval/eval_lightrag_relation_precision_pikovaya.py` (эвристика по корпусу Kirana из ES, **не** полная ручная экспертиза).

## Объём данных

| Источник | Значение |
|----------|----------|
| GraphML (person/location, clean) | {graphml_stats['edges_pl']} рёбер |
| Сопоставлено с $R_{{ent}}$ (fuzzy ETL) | {graphml_stats['matched']} |
| Записей в `entity_relations` (PG) | {graphml_stats['imported_pg']} |
| Длина корпуса Kirana (10 чанков ES) | {corpus_len} символов |

## Precision (эвристика «подтверждено текстом»)

| Выборка | n | верных | precision |
|---------|---|--------|-----------|
| Импортированные триплеты (PG), эвристика | {imported_stats['n']} | {imported_stats['correct']} | **{imported_stats['precision']}** |
| Импортированные триплеты (PG), ручная разметка | {manual_stats['n']} | {manual_stats['correct']} | **{manual_stats['precision']}** |
| Случайная выборка GraphML ($n={SAMPLE_N}$), эвристика | {sample_stats['n']} | {sample_stats['correct']} | **{sample_stats['precision']}** |
| Та же выборка, ручная разметка | {sample_manual_stats['n']} | {sample_manual_stats['correct']} | **{sample_manual_stats['precision']}** |
| Только сопоставленные с Kirana в выборке (эвристика) | {sample_stats.get('matched_n', 0)} | {sample_stats.get('matched_correct', 0)} | {sample_stats.get('matched_precision', '—')} |
| Синтетика (калибровка эвристики vs gold) | {synthetic_stats['n']} | {synthetic_stats['correct']} | {synthetic_stats['precision']} |

## Интерпретация для слайда

- Импорт в PG отсекает **{graphml_stats['import_rate_pct']}%** рёбер GraphML (несовпадение меток LR vs канон NER).
- Импорт в PG (ручная): **{int((manual_stats['precision'] or 0) * 100)}%** ({manual_stats['correct']}/{manual_stats['n']}).
- Выборка GraphML (ручная): **{int((sample_manual_stats['precision'] or 0) * 100)}%** ({sample_manual_stats['correct']}/{sample_manual_stats['n']}).
- Формулировка для слайда (стратегия 2): «экспертная оценка качества извлечения семантических предикатов ($G_3$) на выборке $n={sample_manual_stats['n']}$; precision **{int((sample_manual_stats['precision'] or 0) * 100)}%**» (или по импортированным $n={manual_stats['n']}$ → **{int((manual_stats['precision'] or 0) * 100)}%**).

Файлы: `sample_imported_all.csv`, `sample_graphml_40.csv`, `report.json`.
"""
    path.write_text(md, encoding="utf-8")


async def main() -> int:
    from kirana.config.settings import Settings

    if not GRAPHML.is_file():
        raise SystemExit(f"GraphML not found: {GRAPHML}")

    random.seed(SEED)
    corpus = _fetch_corpus_es(DOC_ID)
    print(f"Corpus: {len(corpus)} chars from ES")

    url = (Settings().database_url or Settings().postgres_url).replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
    eng = create_async_engine(url)
    async with eng.connect() as conn:
        entities = await _load_entities(conn)
        imported = await _load_imported_triples(conn)
    await eng.dispose()

    print(f"Entities in PG: {len(entities)}")
    graphml_all = _load_graphml_triples(entities)
    matched = [t for t in graphml_all if t.imported]
    print(f"GraphML edges PL: {len(graphml_all)}, matched Kirana: {len(matched)}")

    manual_imported = _load_manual_gold(MANUAL_GOLD_IMPORTED)
    _score_all(imported, corpus)
    imp_stats = _precision(imported)
    imported_manual = [Triple(**{**asdict(t), "final_score": None}) for t in imported]
    for t in imported_manual:
        if t.triple_id in manual_imported:
            t.final_score = manual_imported[t.triple_id]
    manual_stats = _precision(imported_manual)

    pool = graphml_all.copy()
    random.shuffle(pool)
    sample = pool[: min(SAMPLE_N, len(pool))]
    _score_all(sample, corpus)
    samp_stats = _precision(sample)

    manual_graphml = _load_manual_gold(MANUAL_GOLD_GRAPHML)
    sample_manual = [Triple(**{**asdict(t), "final_score": None}) for t in sample]
    for t in sample_manual:
        if t.triple_id in manual_graphml:
            t.final_score = manual_graphml[t.triple_id]
    sample_manual_stats = _precision(sample_manual)

    synthetic_stats = _eval_synthetic(corpus)

    matched_in_sample = [t for t in sample if t.imported]
    _score_all(matched_in_sample, corpus)
    m_stats = _precision(matched_in_sample)
    samp_stats["matched_n"] = m_stats["n"]
    samp_stats["matched_correct"] = m_stats["correct"]
    samp_stats["matched_precision"] = m_stats["precision"]

    graphml_stats = {
        "edges_pl": len(graphml_all),
        "matched": len(matched),
        "imported_pg": len(imported),
        "import_rate_pct": round(100 * len(matched) / max(1, len(graphml_all)), 1),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT_DIR / "sample_imported_all.csv", imported)
    _write_csv(OUT_DIR / "sample_graphml_40.csv", sample)
    report = {
        "processed_doc_id": str(DOC_ID),
        "corpus_chars": len(corpus),
        "graphml_stats": graphml_stats,
        "imported_precision_heuristic": imp_stats,
        "imported_precision_manual": manual_stats,
        "sample_precision_heuristic": samp_stats,
        "sample_precision_manual": sample_manual_stats,
        "synthetic_heuristic_calibration": synthetic_stats,
        "note": "manual gold in manual_gold_*.json; graphml sample for defense slide",
    }
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_report(
        OUT_DIR / "REPORT.md",
        corpus_len=len(corpus),
        graphml_stats=graphml_stats,
        imported_stats=imp_stats,
        manual_stats=manual_stats,
        sample_stats=samp_stats,
        sample_manual_stats=sample_manual_stats,
        synthetic_stats=synthetic_stats,
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
