# ruff: noqa: BLE001,C408,C901,COM812,E731,EM101,FBT003,PIE808,PLC0415,PLR0912,PLR0915,PLR2004,RUF005,S311,SIM102,TRY003,UP035
# mypy: ignore-errors
# pylint: skip-file
"""Compact Kirana retrieval dashboard: curves, per-book breakdown, LLM score distributions."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from vkr_panel_style import PANEL_LETTERS, add_panel_label

AUTONOMOUS_EVAL = Path(__file__).resolve().parent

MERGED_NDCG_CANDIDATES: tuple[Path, ...] = (
    AUTONOMOUS_EVAL / "merged_eval_all_v3/pipeline_evaluation_results_rrf_rag_answers_by_book.json",
    AUTONOMOUS_EVAL / "merged_eval_all_v3/pipeline_evaluation_results_reranker_rag_answers_by_book.json",
)

RETRIEVAL_NDCG_CANDIDATES: tuple[Path, ...] = (
    AUTONOMOUS_EVAL / "retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg_reranker_by_book.json",
    AUTONOMOUS_EVAL / "retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg_rrf.json",
    AUTONOMOUS_EVAL / "retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg_reranker.json",
    AUTONOMOUS_EVAL / "retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg.json",
)

LLM_METRIC_RU: dict[str, str] = {
    "Answer Relevancy": "Релевантность ответа",
    "Faithfulness": "Верность контексту",
    "Contextual Relevancy": "Релевантность контекста",
}

def extract_rank(metrics: dict[str, Any]) -> int | None:
    m = metrics.get("Retrieval Rank")
    if m is None:
        return None
    if not isinstance(m, dict):
        raise SystemExit("Invalid JSON: metrics['Retrieval Rank'] must be a dict")
    rank = m.get("rank")
    if rank is None:
        return None
    return int(rank)


def extract_relevances(metrics: dict[str, Any]) -> list[int] | None:
    m = metrics.get("NDCG Scores")
    if m is None:
        return None
    if not isinstance(m, dict):
        raise SystemExit("Invalid JSON: metrics['NDCG Scores'] must be a dict")
    scores = m.get("relevance_scores")
    if scores is None:
        return None
    if not isinstance(scores, list):
        raise SystemExit("Invalid JSON: metrics['NDCG Scores'].relevance_scores must be a list")
    if not scores:
        return None
    return [int(s) for s in scores]


def relevance_list_length(result: dict[str, Any], k_max: int) -> int:
    rc = result.get("retrieval_context")
    if isinstance(rc, list) and rc:
        return min(len(rc), k_max)
    return k_max


def relevances_from_rank(rank: int | None, n: int) -> list[int]:
    """Binary relevance for gold-at-rank retrieval when NDCG Scores are absent."""
    rels = [0] * n
    if rank is not None and 1 <= rank <= n:
        rels[rank - 1] = 1
    return rels


def resolve_relevances(
    metrics: dict[str, Any],
    result: dict[str, Any],
    k_max: int,
) -> tuple[list[int], bool]:
    """Return per-position relevance scores and whether they were inferred from rank."""
    rels = extract_relevances(metrics)
    if rels is not None:
        return rels[:k_max], False
    rank = extract_rank(metrics)
    n = relevance_list_length(result, k_max)
    return relevances_from_rank(rank, n), True


def count_graded_ndcg(payload: dict[str, Any]) -> tuple[int, int]:
    results = payload.get("results", [])
    if not isinstance(results, list):
        return 0, 0
    graded = 0
    for row in results:
        if not isinstance(row, dict):
            continue
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            continue
        rels = extract_relevances(metrics)
        if rels:
            graded += 1
    return graded, len(results)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _merge_key(row: dict[str, Any]) -> tuple[str, str]:
    meta = row.get("additional_metadata")
    if not isinstance(meta, dict):
        meta = {}
    source_id = str(meta.get("source_id") or row.get("source_id") or "")
    return source_id, str(row.get("question") or "")


def merge_ndcg_into_deepeval(
    deepeval_payload: dict[str, Any],
    retrieval_payload: dict[str, Any],
) -> dict[str, Any]:
    """Attach graded NDCG metrics from retrieval JSON onto DeepEval rows."""
    deepeval_results = deepeval_payload.get("results")
    retrieval_results = retrieval_payload.get("results")
    if not isinstance(deepeval_results, list) or not isinstance(retrieval_results, list):
        msg = "Both payloads must contain a list in 'results'"
        raise TypeError(msg)

    retrieval_by_key = {
        _merge_key(row): row for row in retrieval_results if isinstance(row, dict)
    }
    merged_results: list[dict[str, Any]] = []
    for deepeval_row in deepeval_results:
        if not isinstance(deepeval_row, dict):
            continue
        retrieval_row = retrieval_by_key.get(_merge_key(deepeval_row))
        if retrieval_row is None:
            merged_results.append(deepeval_row)
            continue
        row = dict(deepeval_row)
        metrics = dict(row.get("metrics") or {})
        retrieval_metrics = retrieval_row.get("metrics")
        if isinstance(retrieval_metrics, dict):
            for name in ("Retrieval Rank", "NDCG Scores", "Gold Rank Details"):
                metric = retrieval_metrics.get(name)
                if isinstance(metric, dict):
                    metrics[name] = metric
        row["metrics"] = metrics
        merged_results.append(row)

    return {
        **deepeval_payload,
        "results": merged_results,
    }


def resolve_payload(
    input_path: Path,
    ndcg_input: Path | None = None,
) -> tuple[dict[str, Any], str, bool]:
    """Pick the best payload for NDCG curves; return (payload, source_label, rank_fallback)."""
    payload = load_json(input_path)
    graded, total = count_graded_ndcg(payload)
    if total and graded >= max(1, int(total * 0.9)):
        return payload, str(input_path.resolve()), False

    if ndcg_input is not None:
        merged = merge_ndcg_into_deepeval(payload, load_json(ndcg_input))
        g2, t2 = count_graded_ndcg(merged)
        if g2:
            label = f"merge({ndcg_input.name} + {input_path.name})"
            return merged, label, False

    for candidate in MERGED_NDCG_CANDIDATES:
        if not candidate.is_file():
            continue
        merged_payload = load_json(candidate)
        g3, t3 = count_graded_ndcg(merged_payload)
        if t3 and g3 >= max(1, int(t3 * 0.9)):
            return merged_payload, str(candidate.resolve()), False

    for retrieval_path in RETRIEVAL_NDCG_CANDIDATES:
        if not retrieval_path.is_file():
            continue
        merged = merge_ndcg_into_deepeval(payload, load_json(retrieval_path))
        g4, t4 = count_graded_ndcg(merged)
        if g4:
            label = f"auto-merge({retrieval_path.name} + {input_path.name})"
            return merged, label, False

    print(
        "WARN: graded NDCG Scores not found; falling back to binary relevance from Retrieval Rank.",
    )
    return payload, str(input_path.resolve()), True


def dcg(rels: Sequence[int], k: int, gain_fn: Callable[[int], float]) -> float:
    s = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        s += gain_fn(int(rel)) / math.log(i + 1)
    return s


def ndcg_at_k(rels: Sequence[int], k: int, gain_fn: Callable[[int], float]) -> float:
    d = dcg(rels, k, gain_fn=gain_fn)
    id_ = dcg(sorted(rels, reverse=True), k, gain_fn=gain_fn)
    return d / id_ if id_ > 0 else 0.0


def baseline_worst(rels: list[int], k: int, gain_fn: Callable[[int], float]) -> float:
    desc = sorted(rels, reverse=True)
    asc = list(reversed(desc))
    idcg = dcg(desc, k, gain_fn=gain_fn)
    wdcg = dcg(asc, k, gain_fn=gain_fn)
    return wdcg / idcg if idcg > 0 else 0.0


def baseline_shuffled_rels(
    rels: list[int],
    k: int,
    gain_fn: Callable[[int], float],
    *,
    rng: random.Random,
    trials: int = 3,
) -> float:
    vals: list[float] = []
    for _ in range(trials):
        shuf = list(rels)
        rng.shuffle(shuf)
        vals.append(ndcg_at_k(shuf, k, gain_fn=gain_fn))
    return float(sum(vals) / len(vals)) if vals else 0.0


def hr_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return hits / len(ranks)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def build_dashboard(
    payload: dict[str, Any],
    out_path: Path,
    k_max: int = 10,
    *,
    ndcg_source: str = "",
    rank_fallback: bool = False,
) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.ticker import MultipleLocator
    except ModuleNotFoundError as e:
        raise SystemExit(
            "matplotlib (and numpy) are required. Install in evaluation env:\n"
            "  cd src/evaluation && poetry add matplotlib numpy\n"
        ) from e

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        },
    )

    results = payload.get("results", [])
    if not isinstance(results, list):
        raise SystemExit("Invalid JSON: expected payload['results'] to be a list")

    products = [r.get("product") for r in results]
    products = [p for p in products if isinstance(p, str)]
    unique_products = sorted(set(products))

    ranks: list[int | None] = []
    relevances: list[list[int]] = []
    ndcg_inferred_from_rank = rank_fallback
    by_product_idx: dict[str, list[int]] = defaultdict(list)

    llm_metric_names: list[str] = [
        "Answer Relevancy",
        "Faithfulness",
        "Contextual Relevancy",
    ]
    llm_scores: dict[str, list[float]] = {m: [] for m in llm_metric_names}
    llm_thresholds: dict[str, float | None] = dict.fromkeys(llm_metric_names)

    for idx, r in enumerate(results):
        metrics = r.get("metrics") or {}
        if not isinstance(metrics, dict):
            metrics = {}
        rank = extract_rank(metrics)
        rels, inferred = resolve_relevances(metrics, r, k_max)
        if inferred:
            ndcg_inferred_from_rank = True
        ranks.append(rank)
        relevances.append(rels)
        p = r.get("product")
        if isinstance(p, str):
            by_product_idx[p].append(idx)

        for m in llm_metric_names:
            mdata = metrics.get(m)
            if not isinstance(mdata, dict):
                continue
            thr = mdata.get("threshold")
            if llm_thresholds.get(m) is None and isinstance(thr, int | float):
                llm_thresholds[m] = float(thr)

            sc = mdata.get("score")
            if isinstance(sc, int | float):
                llm_scores[m].append(float(sc))

    ks = list(range(1, k_max + 1))

    def summarize(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        mu = float(np.mean(vals))
        std = float(np.std(vals))
        ci = float(1.96 * std / (len(vals) ** 0.5)) if len(vals) > 1 else 0.0
        return mu, ci

    hr_curve: list[float] = []
    hr_curve_found: list[float] = []
    found_only_ranks = [r for r in ranks if r is not None]
    for k in ks:
        vals = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        mu, _ = summarize(vals)
        hr_curve.append(mu)
        vals_found = [1.0 if r <= k else 0.0 for r in found_only_ranks]
        mu_f, _ = summarize(vals_found)
        hr_curve_found.append(mu_f)

    gain_lin = lambda rel: float(rel)
    ndcg_curve_lin: list[float] = []
    for k in ks:
        ndcg_vals_lin = [ndcg_at_k(rels, k, gain_fn=gain_lin) for rels in relevances]
        mu, _ = summarize(ndcg_vals_lin)
        ndcg_curve_lin.append(mu)

    rng = random.Random(42)
    worst_lin: list[float] = []
    shuffled_lin: list[float] = []
    for k in ks:
        worst_vals = [baseline_worst(r, k, gain_fn=gain_lin) for r in relevances if r]
        shuf_vals = [
            baseline_shuffled_rels(r, k, gain_fn=gain_lin, rng=rng) for r in relevances if r
        ]
        worst_lin.append(float(np.mean(worst_vals)) if worst_vals else 0.0)
        shuffled_lin.append(float(np.mean(shuf_vals)) if shuf_vals else 0.0)

    mean_rank_found = mean([float(r) for r in found_only_ranks]) if found_only_ranks else 0.0

    height_ratios = [8.0, 4.0, 5.0, 5.0]
    fig = plt.figure(figsize=(28, 22), dpi=180)

    plot_hspace = 0.35
    gs = fig.add_gridspec(
        nrows=len(height_ratios),
        ncols=12,
        height_ratios=height_ratios,
        hspace=plot_hspace,
        wspace=0.85,
    )

    fig.subplots_adjust(
        left=0.04,
        right=0.98,
        top=0.98,
        bottom=0.06,
        hspace=plot_hspace,
    )

    panel_idx = 0

    ax_hr = fig.add_subplot(gs[0, 0:6])
    ax_hr.set_title(f"HR@k (k=1…{k_max})")
    ax_hr.plot(
        ks,
        hr_curve,
        marker="o",
        linewidth=3,
        label="по полной выборке",
        color="#8B5CF6",
    )
    ax_hr.plot(
        ks,
        hr_curve_found,
        marker="o",
        linewidth=2.5,
        linestyle="--",
        label="среди найденных эталонов",
        color="#A78BFA",
        alpha=0.95,
    )
    ax_hr.set_xlabel("k")
    ax_hr.set_ylabel("HR@k")
    ax_hr.set_ylim(0.0, 1.0)
    ax_hr.set_xticks(list(range(1, k_max + 1, 1)))
    ax_hr.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_hr.grid(True, alpha=0.25)
    ax_hr.legend(loc="lower right")
    add_panel_label(ax_hr, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_ndcg = fig.add_subplot(gs[0, 6:12])
    ndcg_title = f"NDCG@k, линейный gain (k=1…{k_max})"
    if ndcg_inferred_from_rank:
        ndcg_title += " [ранг → бинарная rel]"
    ax_ndcg.set_title(ndcg_title, fontsize=14)
    lin_color = "#ff7f0e"
    ax_ndcg.plot(
        ks,
        ndcg_curve_lin,
        marker="o",
        linewidth=2.5,
        label="Kirana",
        color=lin_color,
    )
    ax_ndcg.plot(
        ks,
        worst_lin,
        linestyle=":",
        linewidth=2.2,
        label="Худшая сортировка",
        color="#64748B",
    )
    ax_ndcg.plot(
        ks,
        shuffled_lin,
        linestyle="--",
        linewidth=2.2,
        label="Случайная перестановка",
        color="#94A3B8",
    )
    ax_ndcg.set_xlabel("k")
    ax_ndcg.set_ylabel("NDCG@k")
    ax_ndcg.set_ylim(0.0, 1.0)
    ax_ndcg.set_xticks(list(range(1, k_max + 1, 1)))
    ax_ndcg.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_ndcg.grid(True, alpha=0.25)
    ax_ndcg.legend(loc="lower right")
    add_panel_label(ax_ndcg, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_prod = fig.add_subplot(gs[1, 0:8])
    ax_prod.set_title("Метрики по книгам (среднее)")
    x = np.arange(len(unique_products))
    hr10_by_p = []
    ndcg10_by_p = []
    for p in unique_products:
        idxs = by_product_idx.get(p, [])
        pranks = [ranks[i] for i in idxs]
        prels = [relevances[i] for i in idxs]
        hr10_by_p.append(hr_at_k(pranks, 10))
        ndcg_vals = [ndcg_at_k(rels, 10, gain_fn=gain_lin) for rels in prels]
        ndcg10_by_p.append(mean(ndcg_vals))

    width = 0.35
    ax_prod.bar(x - width / 2, hr10_by_p, width, label="HR@10", color="#3B82F6")
    ax_prod.bar(x + width / 2, ndcg10_by_p, width, label="NDCG@10", color="#10B981")
    ax_prod.set_xticks(x)
    ax_prod.set_xticklabels(unique_products, rotation=15, ha="right")
    ax_prod.set_ylim(0.0, 1.0)
    ax_prod.grid(True, axis="y", alpha=0.25)
    ax_prod.legend(loc="lower right")
    add_panel_label(ax_prod, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_rank_hist = fig.add_subplot(gs[1, 8:12])
    ax_rank_hist.set_title("Распределение рангов (только найденные)")
    if found_only_ranks:
        bins = np.arange(1, k_max + 2) - 0.5
        ranks_capped = [min(r, k_max) for r in found_only_ranks]
        ax_rank_hist.hist(ranks_capped, bins=bins, color="#60A5FA", edgecolor="white")
        ax_rank_hist.set_xticks(list(range(1, k_max + 1, 1)))
        ax_rank_hist.set_xlabel("Ранг (с 1)")
        ax_rank_hist.set_ylabel("Число кейсов")
        ax_rank_hist.grid(True, axis="y", alpha=0.25)
        ax_rank_hist.text(
            0.02,
            0.95,
            f"Средний ранг (найденные): {mean_rank_found:.2f}",
            transform=ax_rank_hist.transAxes,
            fontsize=12,
            va="top",
        )
    else:
        ax_rank_hist.text(0.5, 0.5, "Нет найденных рангов", ha="center", va="center")
        ax_rank_hist.set_axis_off()
    add_panel_label(ax_rank_hist, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_rel_hist = fig.add_subplot(gs[2, 0:6])
    ax_rel_hist.set_title("Распределение оценок релевантности")
    all_rels: list[int] = []
    for rels in relevances:
        all_rels.extend(rels)
    max_rel = int(max(all_rels)) if all_rels else 10
    max_rel = max(max_rel, 1)
    if all_rels:
        ax_rel_hist.hist(
            all_rels,
            bins=list(range(0, max_rel + 2)),
            color="#A78BFA",
            edgecolor="white",
        )
        ax_rel_hist.set_xlabel(f"rel_i (0…{max_rel})")
        ax_rel_hist.set_ylabel("Число позиций")
        ax_rel_hist.grid(True, axis="y", alpha=0.25)
        ax_rel_hist.text(
            0.02,
            0.95,
            f"Средняя rel: {mean([float(v) for v in all_rels]):.2f}",
            transform=ax_rel_hist.transAxes,
            fontsize=12,
            va="top",
        )
        ax_rel_hist.set_xticks(list(range(0, max_rel + 1)))
    else:
        ax_rel_hist.text(0.5, 0.5, "Нет оценок релевантности", ha="center", va="center")
        ax_rel_hist.set_axis_off()
    add_panel_label(ax_rel_hist, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    llm_colors = {
        "Answer Relevancy": "#3B82F6",
        "Faithfulness": "#10B981",
        "Contextual Relevancy": "#F59E0B",
    }

    def plot_score_hist(
        ax: Any,
        scores: list[float],
        title: str,
        color: str,
        threshold: float | None,
    ) -> None:
        ax.set_title(title)
        if not scores:
            ax.text(0.5, 0.5, "Нет оценок", ha="center", va="center", fontsize=12)
            ax.set_axis_off()
            return

        arr = np.array(scores, dtype=float)
        x_min, x_max = float(np.min(arr)), float(np.max(arr))
        if x_min >= 0.0 and x_max <= 1.0:
            ax.set_xlim(0.0, 1.0)
            bins = np.linspace(0.0, 1.0, 21)
        else:
            bins = 20

        ax.hist(
            arr,
            bins=bins,
            color=color,
            alpha=0.9,
            edgecolor="white",
        )
        ax.set_xlabel("Оценка")
        ax.set_ylabel("Число кейсов")
        ax.grid(True, axis="y", alpha=0.25)

        if threshold is not None and 0.0 <= threshold <= 1.0:
            ax.axvline(threshold, linestyle="--", linewidth=1.5, color="black")
            pass_rate = float(np.mean(arr >= threshold))
            thr_txt = f" | порог={threshold:.2f}, pass={pass_rate*100:.1f}%"
        else:
            thr_txt = ""

        ax.text(
            0.02,
            0.95,
            f"n={len(scores)} | среднее={float(np.mean(arr)):.2f}{thr_txt}",
            transform=ax.transAxes,
            fontsize=12,
            va="top",
        )

    ax_llm_hist_ar = fig.add_subplot(gs[2, 6:12])
    plot_score_hist(
        ax_llm_hist_ar,
        llm_scores["Answer Relevancy"],
        f"{LLM_METRIC_RU['Answer Relevancy']}: распределение",
        llm_colors["Answer Relevancy"],
        llm_thresholds["Answer Relevancy"],
    )
    add_panel_label(ax_llm_hist_ar, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_llm_hist_fa = fig.add_subplot(gs[3, 0:6])
    plot_score_hist(
        ax_llm_hist_fa,
        llm_scores["Faithfulness"],
        f"{LLM_METRIC_RU['Faithfulness']}: распределение",
        llm_colors["Faithfulness"],
        llm_thresholds["Faithfulness"],
    )
    add_panel_label(ax_llm_hist_fa, PANEL_LETTERS[panel_idx])
    panel_idx += 1

    ax_llm_hist_cr = fig.add_subplot(gs[3, 6:12])
    plot_score_hist(
        ax_llm_hist_cr,
        llm_scores["Contextual Relevancy"],
        f"{LLM_METRIC_RU['Contextual Relevancy']}: распределение",
        llm_colors["Contextual Relevancy"],
        llm_thresholds["Contextual Relevancy"],
    )
    add_panel_label(ax_llm_hist_cr, PANEL_LETTERS[panel_idx])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a compact retrieval dashboard from pipeline_evaluation_results.json",
    )
    repo_root = AUTONOMOUS_EVAL.parent
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root
        / "autonomous_eval/rag_deepeval_incremental_all_v3/pipeline_evaluation_results.json",
        help="Primary DeepEval / pipeline JSON (LLM scores; NDCG merged if absent)",
    )
    parser.add_argument(
        "--ndcg-input",
        type=Path,
        default=AUTONOMOUS_EVAL
        / "merged_eval_all_v3/pipeline_evaluation_results_rrf_rag_answers_by_book.json",
        help="Retrieval JSON with NDCG Scores.relevance_scores (graded rel 0–3)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root
        / "autonomous_eval/rag_deepeval_incremental_all_v3/executive_summary_compact.png",
        help="Output compact dashboard PNG path",
    )
    parser.add_argument("--k-max", type=int, default=10)
    args = parser.parse_args()

    payload, ndcg_source, rank_fallback = resolve_payload(args.input, args.ndcg_input)
    build_dashboard(
        payload,
        args.out,
        k_max=args.k_max,
        ndcg_source=ndcg_source,
        rank_fallback=rank_fallback,
    )
    graded, total = count_graded_ndcg(payload)
    print(f"Saved dashboard to {args.out}")
    print(f"NDCG data source: {ndcg_source}")
    print(f"Graded NDCG cases: {graded}/{total}")
    print(f"Rank fallback used: {rank_fallback}")
    print(f"NDCG baselines: worst sort + random shuffle (k=1..{args.k_max})")
    print(
        "HR curves: полная выборка (все запросы; промах = 0) + "
        "среди найденных (только rank≠None; доля с rank≤k)",
    )


if __name__ == "__main__":
    main()
