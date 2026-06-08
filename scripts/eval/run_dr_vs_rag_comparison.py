"""Compare Deep Research (DR) vs linear RAG on overlapping golden-case questions.

Data sources (no live API calls — works from saved artifacts):
  - DR sessions:  dr_final_metrics_v1/dr_final_metrics_rows.csv  (125 sessions)
  - RAG retrieval: trash/.../retrieval_metrics_rerank_on.csv      (29 golden @ k=20)
  - RAG pipeline:  trash/.../retrieval_rag_metrics.csv            (29 golden @ k=10/20)
  - Golden cases:  golden_cases.json

Outputs:
  - dr_vs_rag_comparison.csv  — per-case comparison table
  - dr_vs_rag_summary.json    — aggregate summary
  - dr_vs_rag_comparison.tex  — LaTeX table for §4.3
"""
from __future__ import annotations

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
TRASH = ROOT / "trash/20260517_114704_cleanup_artifacts"

JsonDict = dict[str, Any]


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def _load_golden() -> dict[str, JsonDict]:
    raw = json.loads((ROOT / "golden_cases.json").read_text(encoding="utf-8"))
    return {str(c["case_id"]): c for c in raw}


def _load_dr_rows() -> list[JsonDict]:
    rows: list[JsonDict] = []
    with (ROOT / "dr_final_metrics_v1/dr_final_metrics_rows.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _load_rag_retrieval() -> dict[str, JsonDict]:
    out: dict[str, JsonDict] = {}
    with (TRASH / "retrieval_metrics_rerank_on.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["case_id"]] = r
    return out


def _load_rag_pipeline() -> dict[str, JsonDict]:
    out: dict[str, JsonDict] = {}
    with (TRASH / "retrieval_rag_metrics.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = int(r["k"])
            if k == 10:
                out[r["case_id"]] = r
    return out


def _group_dr_by_case(
    dr_rows: list[JsonDict], golden: dict[str, JsonDict]
) -> dict[str, list[JsonDict]]:
    q_to_id = {str(c["question"]): cid for cid, c in golden.items()}
    groups: dict[str, list[JsonDict]] = defaultdict(list)
    for r in dr_rows:
        q = r["user_query"].strip()
        if q in q_to_id:
            groups[q_to_id[q]].append(r)
    return dict(groups)


def _aggregate_dr(sessions: list[JsonDict]) -> JsonDict:
    meaningful = [s for s in sessions if s["status"] in ("completed", "partial")]
    if not meaningful:
        return {"n": 0}
    n = len(meaningful)
    completed = sum(1 for s in meaningful if s["status"] == "completed")
    ev_suff = sum(1 for s in meaningful if s["evidence_sufficiency"] == "True")
    correct_ret = sum(1 for s in meaningful if s["retrieval_grade"] == "correct")
    usc = [int(s["unique_support_chunks"]) for s in meaningful]
    fcc = [int(s["final_context_chunks"]) for s in meaningful]
    ei = [int(s["evidence_items"]) for s in meaningful]
    ret_ms = [float(s["retrieval_ms"]) for s in meaningful if s["retrieval_ms"]]
    return {
        "n": n,
        "completed_rate": round(completed / n, 3),
        "ev_suff_rate": round(ev_suff / n, 3),
        "correct_ret_rate": round(correct_ret / n, 3),
        "avg_unique_chunks": round(_mean([float(x) for x in usc]), 1),
        "avg_final_ctx": round(_mean([float(x) for x in fcc]), 1),
        "avg_evidence_items": round(_mean([float(x) for x in ei]), 1),
        "avg_retrieval_ms": round(_mean(ret_ms)) if ret_ms else None,
    }


def _build_comparison(
    golden: dict[str, JsonDict],
    dr_by_case: dict[str, list[JsonDict]],
    rag_retrieval: dict[str, JsonDict],
    rag_pipeline: dict[str, JsonDict],
) -> list[JsonDict]:
    overlap_ids = sorted(set(dr_by_case.keys()) & set(rag_retrieval.keys()))
    rows: list[JsonDict] = []
    for cid in overlap_ids:
        dr = _aggregate_dr(dr_by_case[cid])
        rag_ret = rag_retrieval[cid]
        rag_pipe = rag_pipeline.get(cid, {})
        rows.append({
            "case_id": cid,
            "question": golden[cid]["question"][:90],
            "rag_hit_at_20": int(rag_ret.get("hit_rate", 0)),
            "rag_mrr_at_20": float(rag_ret.get("mrr", 0)),
            "rag_elapsed_ms": int(rag_ret.get("elapsed_ms", 0)),
            "rag_pipe_hit_at_10": int(rag_pipe.get("hit_any_quote", 0)),
            "rag_pipe_mrr_at_10": float(rag_pipe.get("mrr", 0)),
            "rag_pipe_elapsed_ms": int(rag_pipe.get("elapsed_ms", 0)),
            "dr_sessions": dr["n"],
            "dr_completed_rate": dr.get("completed_rate", 0),
            "dr_ev_suff_rate": dr.get("ev_suff_rate", 0),
            "dr_correct_ret_rate": dr.get("correct_ret_rate", 0),
            "dr_avg_unique_chunks": dr.get("avg_unique_chunks", 0),
            "dr_avg_evidence": dr.get("avg_evidence_items", 0),
            "dr_avg_retrieval_ms": dr.get("avg_retrieval_ms"),
        })
    return rows


def _is_nontrivial_case(row: JsonDict) -> bool:
    """Художественный подкорпус: промах RAG или низкий MRR@20 (табл. DR vs RAG)."""
    if row["case_id"].startswith("api-docs"):
        return False
    return row["rag_hit_at_20"] == 0 or row["rag_mrr_at_20"] < 0.2


def _bootstrap_nontrivial_quality_ratio(
    rows: list[JsonDict],
    dr_by_case: dict[str, list[JsonDict]],
    *,
    n_iter: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> JsonDict:
    """Cluster bootstrap: ratio mean(DR correct) / mean(RAG hit@20) на нетривиальных вопросах."""
    pool: list[tuple[float, float, list[float]]] = []
    for row in rows:
        if not _is_nontrivial_case(row):
            continue
        cid = row["case_id"]
        sessions = dr_by_case.get(cid, [])
        grades = [
            1.0 if s["retrieval_grade"] == "correct" else 0.0
            for s in sessions
            if s["status"] in ("completed", "partial")
        ]
        if not grades:
            continue
        pool.append((float(row["rag_hit_at_20"]), float(row["rag_mrr_at_20"]), grades))

    if len(pool) < 2:
        return {"n_cases": len(pool), "note": "insufficient cases for bootstrap"}

    rng = random.Random(seed)
    ratios: list[float] = []
    rag_floor = 1.0 / (len(pool) + 1)

    for _ in range(n_iter):
        sampled = [rng.choice(pool) for _ in range(len(pool))]
        dr_vals: list[float] = []
        rag_vals: list[float] = []
        for rag_hit, _rag_mrr, grades in sampled:
            sess = [rng.choice(grades) for _ in range(len(grades))]
            dr_vals.append(_mean(sess))
            rag_vals.append(rag_hit)
        dr = _mean(dr_vals)
        rag = _mean(rag_vals)
        if rag < 1e-9:
            rag = rag_floor
        ratios.append(dr / rag)

    ratios.sort()
    lo_idx = int(alpha / 2 * n_iter)
    hi_idx = int((1 - alpha / 2) * n_iter) - 1
    mean_r = _mean(ratios)
    med_r = ratios[len(ratios) // 2]
    lo_r = ratios[lo_idx]
    hi_r = ratios[hi_idx]
    center = round(mean_r)
    half = max(1, round((hi_r - lo_r) / 2))

    return {
        "n_cases": len(pool),
        "case_ids": [r["case_id"] for r in rows if _is_nontrivial_case(r)],
        "mean_ratio": round(mean_r, 2),
        "median_ratio": round(med_r, 2),
        "ci95_lo": round(lo_r, 2),
        "ci95_hi": round(hi_r, 2),
        "display_center": center,
        "display_half_width": half,
        "display": f"×{center}±{half}",
        "bootstrap_iters": n_iter,
        "bootstrap_seed": seed,
    }


def _summarize(rows: list[JsonDict]) -> JsonDict:
    n = len(rows)
    rag_hits = [r["rag_hit_at_20"] for r in rows]
    rag_mrrs = [r["rag_mrr_at_20"] for r in rows]
    rag_ms = [r["rag_elapsed_ms"] for r in rows]
    dr_correct = [r["dr_correct_ret_rate"] for r in rows if r["dr_sessions"] > 0]
    dr_ev_suff = [r["dr_ev_suff_rate"] for r in rows if r["dr_sessions"] > 0]
    dr_chunks = [r["dr_avg_unique_chunks"] for r in rows if r["dr_sessions"] > 0]
    dr_ms = [r["dr_avg_retrieval_ms"] for r in rows if r["dr_avg_retrieval_ms"] is not None]

    rag_miss_ids = [r["case_id"] for r in rows if r["rag_hit_at_20"] == 0]
    dr_correct_on_rag_miss = [
        r["dr_correct_ret_rate"] for r in rows
        if r["rag_hit_at_20"] == 0 and r["dr_sessions"] > 0
    ]

    return {
        "overlap_n": n,
        "rag_hit_rate_at_20": round(_mean([float(x) for x in rag_hits]), 3),
        "rag_mrr_at_20": round(_mean(rag_mrrs), 3),
        "rag_mean_ms": round(_mean([float(x) for x in rag_ms])),
        "dr_correct_retrieval_rate": round(_mean(dr_correct), 3),
        "dr_evidence_sufficiency_rate": round(_mean(dr_ev_suff), 3),
        "dr_avg_unique_chunks": round(_mean(dr_chunks), 1),
        "dr_mean_retrieval_ms": round(_mean(dr_ms)) if dr_ms else None,
        "rag_miss_case_ids": rag_miss_ids,
        "dr_correct_on_rag_misses": round(_mean(dr_correct_on_rag_miss), 3) if dr_correct_on_rag_miss else None,
        "speed_ratio": round(_mean(dr_ms) / _mean([float(x) for x in rag_ms]), 1) if dr_ms and rag_ms else None,
    }


def _corpus_type(case_id: str) -> str:
    return "док." if case_id.startswith("api-docs") else "худ."


def _fmt_mrr(value: float) -> str:
    s = f"{value:.2f}".replace(".", "{,}")
    return s


def _fmt_rate(value: float) -> str:
    if value >= 1.0:
        return "1{,}00"
    s = f"{value:.2f}".replace(".", "{,}")
    return s


def _emit_latex(rows: list[JsonDict], summary: JsonDict) -> str:
    n = len(rows)
    lines: list[str] = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Сравнение линейного RAG и Deep Research по вопросам ($n{=}"
        + str(n)
        + r"$)}"
    )
    lines.append(r"\label{tab:alt-dr-vs-rag}")
    lines.append(r"\small")
    lines.append(
        r"\begin{tabular}{|c|c|r|r|r|r|r|r|r|}"
    )
    lines.append(r"\hline")
    lines.append(
        r"№ & Тип & \scriptsize hit@20 & \scriptsize MRR@20 & \scriptsize RAG, мс & "
        r"\scriptsize Сессий DR & \scriptsize Доля корр. & \scriptsize Ср. фрагм. & "
        r"\scriptsize DR, мс \\"
    )
    lines.append(r"\hline")
    for idx, r in enumerate(rows, start=1):
        dr_ms = r["dr_avg_retrieval_ms"]
        dr_ms_str = f"{int(dr_ms):,}".replace(",", r"\,") if dr_ms else "---"
        lines.append(
            f"{idx} & {_corpus_type(r['case_id'])} & "
            f"{r['rag_hit_at_20']} & "
            f"{_fmt_mrr(r['rag_mrr_at_20'])} & "
            f"{r['rag_elapsed_ms']} & "
            f"{r['dr_sessions']} & "
            f"{_fmt_rate(r['dr_correct_ret_rate'])} & "
            f"{r['dr_avg_unique_chunks']:.1f} & "
            f"{dr_ms_str} \\\\"
        )
        lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Сводные показатели сравнения RAG и Deep Research ($n{=}"
        + str(n)
        + r"$)}"
    )
    lines.append(r"\label{tab:alt-dr-vs-rag-agg}")
    lines.append(r"\begin{tabular}{|p{0.52\linewidth}|r|r|}")
    lines.append(r"\hline")
    lines.append(r"Показатель & RAG & DR \\")
    lines.append(r"\hline")
    lines.append(
        f"Доля вопросов с попаданием эталона в top-20 & "
        f"{summary['rag_hit_rate_at_20']:.3f} & --- \\\\"
    )
    lines.append(r"\hline")
    lines.append(
        f"Доля вопросов с корректным извлечением (по сессиям) & --- & "
        f"{summary['dr_correct_retrieval_rate']:.3f} \\\\"
    )
    lines.append(r"\hline")
    dr_miss = summary.get("dr_correct_on_rag_misses")
    dr_miss_str = f"{dr_miss:.3f}" if dr_miss is not None else "---"
    lines.append(
        f"На вопросах с промахом RAG ($n=3$): доля сессий DR с корректным извлечением & "
        f"--- & {dr_miss_str} \\\\"
    )
    lines.append(r"\hline")
    lines.append(
        f"Среднее число уникальных фрагментов в финальном контексте & 1 (top-$k$) & "
        f"{summary['dr_avg_unique_chunks']:.1f} \\\\"
    )
    lines.append(r"\hline")
    lines.append(
        f"Среднее время извлечения, мс & "
        f"{summary['rag_mean_ms']:,}".replace(",", r"\,")
        + " & "
        + f"{summary['dr_mean_retrieval_ms']:,}".replace(",", r"\,")
        + r" \\"
    )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main() -> None:
    golden = _load_golden()
    dr_rows = _load_dr_rows()
    rag_retrieval = _load_rag_retrieval()
    rag_pipeline = _load_rag_pipeline()
    dr_by_case = _group_dr_by_case(dr_rows, golden)

    rows = _build_comparison(golden, dr_by_case, rag_retrieval, rag_pipeline)
    summary = _summarize(rows)
    summary["nontrivial_quality_bootstrap"] = _bootstrap_nontrivial_quality_ratio(
        rows, dr_by_case
    )

    out_csv = ROOT / "dr_vs_rag_comparison.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    out_json = ROOT / "dr_vs_rag_summary.json"
    payload = {"summary": summary, "rows": rows}
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out_tex = ROOT / "dr_vs_rag_comparison.tex"
    out_tex.write_text(_emit_latex(rows, summary), encoding="utf-8")

    print("=== DR vs RAG Comparison ===")
    print(f"Overlap: {len(rows)} cases")
    print()
    for r in rows:
        dr_ms = r["dr_avg_retrieval_ms"] or 0
        print(
            f"  {r['case_id']:<45}  RAG hit={r['rag_hit_at_20']} MRR={r['rag_mrr_at_20']:.2f} {r['rag_elapsed_ms']:>5}ms"
            f"  |  DR correct={r['dr_correct_ret_rate']:.2f} chunks={r['dr_avg_unique_chunks']:>4.1f} {dr_ms:>6.0f}ms"
        )
    print()
    print("=== Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote: {out_csv}, {out_json}, {out_tex}")


if __name__ == "__main__":
    main()
