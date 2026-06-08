"""Два графика: HR (gold / доля rel≥2 / доля rel=3), NDCG (linear / exp), плюс MRR@k по gold; k=1..20."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent
GOLDEN = ROOT / "golden_cases.json"
K_MAX = 20
RANDOM_SHUFFLE_TRIALS = 500
RNG_SEED = 42
OVERLAP_MIN_TOKENS = 2
MIN_TOKEN_LEN = 2
REL_GE2 = 2
REL_FULL = 3


@dataclass
class CaseEval:
    label_entry: dict[str, Any]
    hr_gold: list[int]
    hr_ge2: list[float]
    hr_eq3: list[float]
    mrr_gold: list[float]
    ndcg_lin: list[float]
    ndcg_exp: list[float]
    rels: list[int]


@dataclass(frozen=True)
class DashboardHtmlCtx:
    n: int
    n_cases_total: int
    n_manual: int
    missing_para: str
    ks: list[int]
    mean_hr_gold: list[float]
    mean_hr_ge2: list[float]
    mean_hr_eq3: list[float]
    mean_ndcg_lin: list[float]
    mean_ndcg_exp: list[float]
    mean_ndcg_lin_shuffle: list[float]
    mean_ndcg_exp_shuffle: list[float]


def _norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


_STOP_RU = frozenset(
    """и в на с к как что кого кому ли не а но к у о об для по из это то же над под при эту все всё лишь так там тут какой какая какие кто чем где когда почему зачем или да нет бы ли только уже ещё также там здесь""".split(),
)


@dataclass(frozen=True)
class CaseRow:
    case_id: str
    question: str
    must_have_quotes: list[str]
    must_have_keywords: list[str]
    gold_chunk_id: str | None


def _load_cases(path: Path) -> list[CaseRow]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        CaseRow(
            case_id=str(c["case_id"]),
            question=str(c.get("question") or ""),
            must_have_quotes=[str(x) for x in (c.get("must_have_quotes") or [])],
            must_have_keywords=[str(x) for x in (c.get("must_have_keywords") or [])],
            gold_chunk_id=(str(x).strip() if (x := c.get("gold_chunk_id")) else None) or None,
        )
        for c in raw
    ]


def grade_chunk_relevance(case: CaseRow, content: str) -> int:
    """Рубрика 0–3 (см. retrieval_ndcg_methodology.md)."""
    c = _norm(content)
    quotes = [_norm(q) for q in case.must_have_quotes if (q or "").strip()]
    kws = [_norm(k) for k in case.must_have_keywords if (k or "").strip()]

    if any(q and q in c for q in quotes):
        return 3

    score = 0
    if kws:
        hits = sum(1 for kw in kws if kw in c)
        n_kw = len(kws)
        half = max(1, (n_kw + 1) // 2)
        if hits == n_kw:
            score = 3
        elif hits >= half:
            score = 2
        elif hits >= 1:
            score = 1

    if score == 0:
        qtok = {t for t in re.split(r"\W+", _norm(case.question)) if len(t) > MIN_TOKEN_LEN} - _STOP_RU
        if qtok and len(qtok & set(re.split(r"\W+", c))) >= OVERLAP_MIN_TOKENS:
            score = 1
    return score


def _coverage_quote_hits(case: CaseRow, content: str) -> int:
    c = _norm(content)
    quotes = [_norm(q) for q in case.must_have_quotes if (q or "").strip()]
    return sum(1 for q in quotes if q and q in c)


def _coverage_kw_hits(case: CaseRow, content: str) -> int:
    c = _norm(content)
    kws = [_norm(k) for k in case.must_have_keywords if (k or "").strip()]
    return sum(1 for kw in kws if kw in c)


def pick_ideal_gold_chunk_id(case: CaseRow, results: list[Any]) -> str | None:
    """Идеальный чанк: среди макс. рубрики rel — больше совпадений must_have, затем keywords, затем меньший ранг."""
    chunk_ids: list[str] = []
    rels: list[int] = []
    contents: list[str] = []
    for res in results[:K_MAX]:
        if not isinstance(res, dict):
            continue
        content = str(res.get("content") or "")
        chunk_ids.append(_chunk_id_from_result(res))
        rels.append(grade_chunk_relevance(case, content))
        contents.append(content)
    if not chunk_ids:
        return None
    n = len(chunk_ids)
    mx = max(rels)
    cand = [i for i in range(n) if rels[i] == mx]
    best_i = cand[0]
    best_key = (-1, -1, 9999)
    for i in cand:
        key = (_coverage_quote_hits(case, contents[i]), _coverage_kw_hits(case, contents[i]), -i)
        if key > best_key:
            best_key = key
            best_i = i
    cid = chunk_ids[best_i]
    return cid if cid else None


def write_ideal_gold_chunks_to_golden_cases(*, retrieval_dir: Path | None = None) -> None:
    raw = json.loads(GOLDEN.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        msg = "golden_cases.json: ожидается JSON-массив"
        raise SystemExit(msg)
    n_ok = 0
    for row in raw:
        if not isinstance(row, dict):
            continue
        case = CaseRow(
            case_id=str(row["case_id"]),
            question=str(row.get("question") or ""),
            must_have_quotes=[str(x) for x in (row.get("must_have_quotes") or [])],
            must_have_keywords=[str(x) for x in (row.get("must_have_keywords") or [])],
            gold_chunk_id=None,
        )
        base = retrieval_dir if retrieval_dir is not None else ROOT / "retrieval_outputs"
        path = base / f"{case.case_id}.k20.json"
        if not path.is_file():
            print(f"SKIP (нет k20): {case.case_id}")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results") or []
        if not isinstance(results, list):
            results = []
        gid = pick_ideal_gold_chunk_id(case, results)
        if gid:
            row["gold_chunk_id"] = gid
            n_ok += 1
        else:
            print(f"WARN: не удалось выбрать gold для {case.case_id}")
    GOLDEN.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: записано gold_chunk_id для {n_ok} кейсов в {GOLDEN}")


def _chunk_id_from_result(res: dict[str, Any]) -> str:
    return str(res.get("chunk_id") or (res.get("metadata") or {}).get("chunk_id") or "")


def resolve_gold_chunk_id(
    case: CaseRow,
    chunk_ids: list[str],
    rels: list[int],
) -> tuple[str | None, str]:
    """Золотой чанк для HR@k: ручной иначе первый ранг с максимальной rel в top-K."""
    if case.gold_chunk_id:
        return case.gold_chunk_id, "manual_golden_cases"
    if not chunk_ids or not rels:
        return None, "missing"
    mx = max(rels[: len(chunk_ids)])
    for i, r in enumerate(rels[: len(chunk_ids)]):
        if r == mx:
            return chunk_ids[i], "bootstrap_first_max_rel"
    return None, "missing"


def hit_gold_in_topk(chunk_ids: list[str], gold_id: str | None, k: int) -> int:
    if not gold_id:
        return 0
    top = chunk_ids[: min(k, len(chunk_ids))]
    return 1 if gold_id in top else 0


def mrr_gold_at_k(chunk_ids: list[str], gold_id: str | None, k: int) -> float:
    """MRR@k по эталонному чанку: 1/r, если gold впервые на позиции r≤k; иначе 0."""
    if not gold_id:
        return 0.0
    n = min(k, len(chunk_ids))
    for i in range(n):
        if chunk_ids[i] == gold_id:
            return 1.0 / float(i + 1)
    return 0.0


def hit_rel_in_topk(rels: list[int], k: int, *, mode: Literal["ge2", "eq3"]) -> int:
    """Бинарный хит по запросу: есть ли среди позиций 1..k чанк с rel≥2 или rel=3 (как HR@k по gold)."""
    n = min(k, len(rels))
    for i in range(n):
        if mode == "ge2":
            if rels[i] >= REL_GE2:
                return 1
        elif rels[i] == REL_FULL:
            return 1
    return 0


def dcg_natural_discount(rels: list[int], k: int, *, exp_gain: bool) -> float:
    """DCG: сумма gain/ln(pos+1), pos=1..k (так избегаем ln(1)=0)."""
    s = 0.0
    for i in range(min(k, len(rels))):
        pos = i + 1
        g = float((2 ** rels[i]) - 1) if exp_gain else float(rels[i])
        s += g / math.log(pos + 1)
    return s


def ndcg_natural_at_k(rels: list[int], k: int, *, exp_gain: bool) -> float:
    if not rels:
        return 0.0
    dcg = dcg_natural_discount(rels, k, exp_gain=exp_gain)
    ideal = sorted(rels, reverse=True)
    idcg = dcg_natural_discount(ideal, k, exp_gain=exp_gain)
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg_random_shuffle_pair(
    per_case_rels: list[list[int]],
    rng: random.Random,
) -> tuple[list[float], list[float]]:
    """Один и тот же shuffle списка rel для linear и exp NDCG (Monte Carlo по кейсам)."""
    if not per_case_rels:
        z = [0.0] * K_MAX
        return z, z
    acc_lin = [0.0] * K_MAX
    acc_exp = [0.0] * K_MAX
    denom = 0
    for rels in per_case_rels:
        for _ in range(RANDOM_SHUFFLE_TRIALS):
            shuf = list(rels)
            rng.shuffle(shuf)
            denom += 1
            for ki in range(K_MAX):
                kk = ki + 1
                acc_lin[ki] += ndcg_natural_at_k(shuf, kk, exp_gain=False)
                acc_exp[ki] += ndcg_natural_at_k(shuf, kk, exp_gain=True)
    return (
        [acc_lin[ki] / denom for ki in range(K_MAX)],
        [acc_exp[ki] / denom for ki in range(K_MAX)],
    )


def _evaluate_case(case: CaseRow, retrieval_dir: Path) -> CaseEval | None:
    path = retrieval_dir / f"{case.case_id}.k20.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results") or []
    if not isinstance(results, list):
        results = []

    chunk_ids: list[str] = []
    rels: list[int] = []
    rank_details: list[dict[str, Any]] = []
    for rank, res in enumerate(results[:K_MAX], start=1):
        content = str(res.get("content") or "")
        cid = _chunk_id_from_result(res)
        chunk_ids.append(cid)
        g = grade_chunk_relevance(case, content)
        rels.append(g)
        rank_details.append({"rank": rank, "chunk_id": cid, "relevance": g})

    while len(rels) < K_MAX:
        rels.append(0)
        chunk_ids.append("")

    gold_id, gold_src = resolve_gold_chunk_id(case, chunk_ids, rels)
    label_entry: dict[str, Any] = {
        "case_id": case.case_id,
        "gold_chunk_id": gold_id,
        "gold_source": gold_src,
        "ranks": rank_details,
    }
    hr_gold = [hit_gold_in_topk(chunk_ids, gold_id, k) for k in range(1, K_MAX + 1)]
    hr_ge2 = [hit_rel_in_topk(rels, k, mode="ge2") for k in range(1, K_MAX + 1)]
    hr_eq3 = [hit_rel_in_topk(rels, k, mode="eq3") for k in range(1, K_MAX + 1)]
    mrr_g = [mrr_gold_at_k(chunk_ids, gold_id, k) for k in range(1, K_MAX + 1)]
    nd_lin = [ndcg_natural_at_k(rels, k, exp_gain=False) for k in range(1, K_MAX + 1)]
    nd_exp = [ndcg_natural_at_k(rels, k, exp_gain=True) for k in range(1, K_MAX + 1)]
    return CaseEval(
        label_entry=label_entry,
        hr_gold=hr_gold,
        hr_ge2=hr_ge2,
        hr_eq3=hr_eq3,
        mrr_gold=mrr_g,
        ndcg_lin=nd_lin,
        ndcg_exp=nd_exp,
        rels=list(rels),
    )


def _build_dashboard_html(ctx: DashboardHtmlCtx) -> str:
    n = ctx.n
    n_cases_total = ctx.n_cases_total
    n_manual = ctx.n_manual
    missing_para = ctx.missing_para
    ks = ctx.ks
    mean_hr_gold = ctx.mean_hr_gold
    mean_hr_ge2 = ctx.mean_hr_ge2
    mean_hr_eq3 = ctx.mean_hr_eq3
    mean_ndcg_lin = ctx.mean_ndcg_lin
    mean_ndcg_exp = ctx.mean_ndcg_exp
    mean_ndcg_lin_shuffle = ctx.mean_ndcg_lin_shuffle
    mean_ndcg_exp_shuffle = ctx.mean_ndcg_exp_shuffle
    gold_note = (
        f"<code>gold_chunk_id</code> задан для <strong>{n_manual}</strong> из {n_cases_total} кейсов "
        f"(правило отбора — в методике; если поля нет — HR@k по bootstrap)."
    )
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Retrieval: HR@k + NDCG@k (два графика)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
    h1 {{ font-size: 1.25rem; }}
    .meta {{ color: #555; margin-bottom: 12px; font-size: 0.95rem; }}
    .row {{ display: flex; flex-wrap: wrap; gap: 24px; align-items: flex-start; max-width: 1200px; }}
    .panel {{ flex: 1 1 480px; min-width: 320px; background: #fff; padding: 16px; border-radius: 8px;
      box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
    .panel h2 {{ font-size: 1.05rem; margin: 0 0 12px 0; }}
    canvas {{ max-width: 100%; }}
    a {{ color: #06c; }}
  </style>
</head>
<body>
  <h1>Retrieval: два дашборда (k = 1 … 20)</h1>
  <p class="meta">
    Кейсов с <code>*.k20.json</code>: <strong>{n}</strong> из {n_cases_total}.
    {gold_note}
    Baseline NDCG: случайная перестановка gain по позициям ({RANDOM_SHUFFLE_TRIALS} MC на кейс, seed {RNG_SEED}), пунктир.
    Методика: <a href="retrieval_ndcg_methodology.md">retrieval_ndcg_methodology.md</a>.
    Ряды: <code>retrieval_ndcg_series.json</code>, <code>retrieval_ndcg_labels.json</code>.
  </p>
  {missing_para}
  <div class="row">
    <div class="panel">
      <h2>Hit rate</h2>
      <canvas id="chartHr" height="220"></canvas>
    </div>
    <div class="panel">
      <h2>NDCG (натуральный лог в дисконте)</h2>
      <canvas id="chartNdcg" height="220"></canvas>
    </div>
  </div>
  <script>
    const ks = {json.dumps(ks)};
    const meanHrGold = {json.dumps(mean_hr_gold)};
    const meanHrGe2 = {json.dumps(mean_hr_ge2)};
    const meanHrEq3 = {json.dumps(mean_hr_eq3)};
    const meanNdcgLin = {json.dumps(mean_ndcg_lin)};
    const meanNdcgExp = {json.dumps(mean_ndcg_exp)};
    const meanNdcgLinShuf = {json.dumps(mean_ndcg_lin_shuffle)};
    const meanNdcgExpShuf = {json.dumps(mean_ndcg_exp_shuffle)};
    const opt = {{
      responsive: true,
      interaction: {{ mode: 'index', intersect: false }},
      stacked: false,
      scales: {{
        x: {{ title: {{ display: true, text: 'k' }} }},
        y: {{
          type: 'linear',
          display: true,
          min: 0,
          max: 1,
          title: {{ display: true, text: 'значение' }},
        }},
      }},
    }};
    new Chart(document.getElementById('chartHr').getContext('2d'), {{
      type: 'line',
      data: {{
        labels: ks,
        datasets: [
          {{
            label: 'HR@k (золотой чанк в top-k)',
            data: meanHrGold,
            borderColor: 'rgb(30, 30, 30)',
            tension: 0.12,
            fill: false,
          }},
          {{
            label: 'HR_rel≥2@k (доля запросов, есть rel≥2 в top-k)',
            data: meanHrGe2,
            borderColor: 'rgb(220, 80, 70)',
            tension: 0.12,
            fill: false,
          }},
          {{
            label: 'HR_rel=3@k (доля запросов, есть rel=3 в top-k)',
            data: meanHrEq3,
            borderColor: 'rgb(200, 140, 40)',
            tension: 0.12,
            fill: false,
          }},
        ],
      }},
      options: opt,
    }});
    new Chart(document.getElementById('chartNdcg').getContext('2d'), {{
      type: 'line',
      data: {{
        labels: ks,
        datasets: [
          {{
            label: 'NDCG@k linear (rel / ln(pos+1))',
            data: meanNdcgLin,
            borderColor: 'rgb(50, 120, 200)',
            tension: 0.12,
            fill: false,
          }},
          {{
            label: 'NDCG@k exp ((2^rel-1) / ln(pos+1))',
            data: meanNdcgExp,
            borderColor: 'rgb(100, 60, 160)',
            tension: 0.12,
            fill: false,
          }},
          {{
            label: 'NDCG@k linear — random shuffle baseline',
            data: meanNdcgLinShuf,
            borderColor: 'rgb(120, 160, 200)',
            borderDash: [7, 5],
            tension: 0.12,
            fill: false,
          }},
          {{
            label: 'NDCG@k exp — random shuffle baseline',
            data: meanNdcgExpShuf,
            borderColor: 'rgb(160, 120, 200)',
            borderDash: [7, 5],
            tension: 0.12,
            fill: false,
          }},
        ],
      }},
      options: opt,
    }});
  </script>
</body>
</html>
"""


def run_ndcg_dashboard(
    *,
    retrieval_dir: Path,
    series_out: Path,
    labels_out: Path,
    html_out: Path | None,
) -> None:
    cases = _load_cases(GOLDEN)
    labels_root: dict[str, Any] = {"schema": "ndcg_labels_v2", "cases": []}
    missing_files: list[str] = []

    per_hr_gold: list[list[int]] = []
    per_hr_ge2_frac: list[list[float]] = []
    per_hr_eq3_frac: list[list[float]] = []
    per_mrr_gold: list[list[float]] = []
    per_ndcg_lin: list[list[float]] = []
    per_ndcg_exp: list[list[float]] = []
    per_case_rels: list[list[int]] = []

    for case in cases:
        ev = _evaluate_case(case, retrieval_dir)
        if ev is None:
            missing_files.append(case.case_id)
            continue
        labels_root["cases"].append(ev.label_entry)
        per_hr_gold.append(ev.hr_gold)
        per_hr_ge2_frac.append(ev.hr_ge2)
        per_hr_eq3_frac.append(ev.hr_eq3)
        per_mrr_gold.append(ev.mrr_gold)
        per_ndcg_lin.append(ev.ndcg_lin)
        per_ndcg_exp.append(ev.ndcg_exp)
        per_case_rels.append(ev.rels)

    n = len(per_hr_gold)
    if n == 0:
        msg = f"Нет ни одного *.k20.json в {retrieval_dir} — прогоните retrieval или reranker_ab_eval с --json-dir"
        raise SystemExit(msg)

    def mean_series(rows: list[list[float | int]]) -> list[float]:
        return [sum(rows[i][k - 1] for i in range(n)) / n for k in range(1, K_MAX + 1)]

    mean_hr_gold = mean_series(per_hr_gold)  # type: ignore[arg-type]
    mean_hr_ge2 = mean_series(per_hr_ge2_frac)
    mean_hr_eq3 = mean_series(per_hr_eq3_frac)
    mean_mrr_gold = mean_series(per_mrr_gold)
    mean_ndcg_lin = mean_series(per_ndcg_lin)
    mean_ndcg_exp = mean_series(per_ndcg_exp)

    rng = random.Random(RNG_SEED)  # noqa: S311 — воспроизводимый MC baseline
    mean_ndcg_lin_shuffle, mean_ndcg_exp_shuffle = mean_ndcg_random_shuffle_pair(per_case_rels, rng)

    n_manual = sum(1 for c in cases if c.gold_chunk_id)
    series = {
        "k": list(range(1, K_MAX + 1)),
        "mean_hr_gold": mean_hr_gold,
        "mean_hr_rel_ge_2": mean_hr_ge2,
        "mean_hr_rel_eq_3": mean_hr_eq3,
        "mean_mrr_gold": mean_mrr_gold,
        "mean_ndcg_linear_ln": mean_ndcg_lin,
        "mean_ndcg_exp_ln": mean_ndcg_exp,
        "mean_ndcg_linear_ln_random_shuffle": mean_ndcg_lin_shuffle,
        "mean_ndcg_exp_ln_random_shuffle": mean_ndcg_exp_shuffle,
        "random_shuffle_trials_per_case": RANDOM_SHUFFLE_TRIALS,
        "random_shuffle_seed": RNG_SEED,
        "n_cases": n,
        "n_gold_chunk_id_in_golden": n_manual,
        "missing_k20_case_ids": missing_files,
        "hr_gold_note": "HR@k: chunk_id из golden_cases.json (идеальный чанк), иначе bootstrap.",
        "hr_rel_note": "HR_rel@k: доля запросов, где в top-k есть чанк с rel≥2 / rel=3 (бинарный хит, как HR@k по gold).",
        "mrr_note": "MRR@k по gold: среднее 1/r, если эталонный chunk_id впервые на позиции r≤k; иначе 0 (тот же gold, что HR@k).",
        "ndcg_note": "NDCG: DCG/IDCG, дисконт 1/ln(pos+1); linear gain=rel, exp gain=2^rel-1.",
        "ndcg_shuffle_note": "Пунктир: средний NDCG после случайной перестановки gain по позициям (тот же multiset rel).",
        "retrieval_dir": str(retrieval_dir),
    }
    series_out.parent.mkdir(parents=True, exist_ok=True)
    series_out.write_text(json.dumps(series, ensure_ascii=False, indent=2), encoding="utf-8")
    labels_out.write_text(json.dumps(labels_root, ensure_ascii=False, indent=2), encoding="utf-8")

    missing_para = (
        f'<p class="meta"><strong>Нет файлов k=20:</strong> {", ".join(missing_files)}</p>'
        if missing_files
        else ""
    )
    ks = list(range(1, K_MAX + 1))
    if html_out is not None:
        html = _build_dashboard_html(
            DashboardHtmlCtx(
                n=n,
                n_cases_total=len(cases),
                n_manual=n_manual,
                missing_para=missing_para,
                ks=ks,
                mean_hr_gold=mean_hr_gold,
                mean_hr_ge2=mean_hr_ge2,
                mean_hr_eq3=mean_hr_eq3,
                mean_ndcg_lin=mean_ndcg_lin,
                mean_ndcg_exp=mean_ndcg_exp,
                mean_ndcg_lin_shuffle=mean_ndcg_lin_shuffle,
                mean_ndcg_exp_shuffle=mean_ndcg_exp_shuffle,
            ),
        )
        html_out.write_text(html, encoding="utf-8")

    extra = f", {html_out.name}" if html_out else ""
    print(f"OK: n_cases={n}, wrote {series_out.name}, {labels_out.name}{extra}")
    if missing_files:
        print(f"WARN: missing k20 for {len(missing_files)} cases")


def main() -> None:
    ap = argparse.ArgumentParser(description="HR/NDCG по сохранённым выдачам *.k20.json")
    ap.add_argument(
        "--retrieval-dir",
        type=Path,
        default=ROOT / "retrieval_outputs",
        help="Каталог с файлами <case_id>.k20.json (по умолчанию autonomous_eval/retrieval_outputs)",
    )
    ap.add_argument(
        "--series-out",
        type=Path,
        default=ROOT / "retrieval_ndcg_series.json",
        help="Выход: ряды средних метрик (JSON)",
    )
    ap.add_argument(
        "--labels-out",
        type=Path,
        default=ROOT / "retrieval_ndcg_labels.json",
        help="Выход: разметка рангов по кейсам",
    )
    ap.add_argument(
        "--html-out",
        type=Path,
        default=None,
        help="HTML-дашборд (по умолчанию autonomous_eval/retrieval_ndcg_dashboard.html, если не --no-html)",
    )
    ap.add_argument("--no-html", action="store_true", help="Не писать HTML")
    args = ap.parse_args()

    retrieval_dir = args.retrieval_dir if args.retrieval_dir.is_absolute() else ROOT / args.retrieval_dir
    series_out = args.series_out if args.series_out.is_absolute() else ROOT / args.series_out
    labels_out = args.labels_out if args.labels_out.is_absolute() else ROOT / args.labels_out
    html_out: Path | None = None
    if not args.no_html:
        ho = args.html_out or (ROOT / "retrieval_ndcg_dashboard.html")
        html_out = ho if ho.is_absolute() else ROOT / ho

    run_ndcg_dashboard(
        retrieval_dir=retrieval_dir,
        series_out=series_out,
        labels_out=labels_out,
        html_out=html_out,
    )


if __name__ == "__main__":
    if "--write-gold-chunks" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--retrieval-dir", type=Path, default=None)
        a, _ = ap.parse_known_args()
        rd = a.retrieval_dir
        retrieval_dir = (ROOT / rd) if rd is not None and not rd.is_absolute() else rd
        write_ideal_gold_chunks_to_golden_cases(retrieval_dir=retrieval_dir)
    else:
        main()

