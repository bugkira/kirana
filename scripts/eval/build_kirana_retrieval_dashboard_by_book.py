# ruff: noqa: BLE001,C408,C901,COM812,E731,EM101,FBT003,PIE808,PLC0415,PLR0912,PLR0915,PLR2004,RUF005,S311,SIM102,TRY003,UP035
# mypy: ignore-errors
# pylint: skip-file
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence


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
    if not isinstance(scores, list):
        raise SystemExit(
            "Missing metrics['NDCG Scores'].relevance_scores in input JSON. "
            "Run migration script or re-run evaluation."
        )
    return scores


def dcg(rels: Sequence[int], k: int, gain_fn: Callable[[int], float]) -> float:
    s = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        # DCG_k = sum gain(rel_i) / ln(i+1)
        s += gain_fn(int(rel)) / math.log(i + 1)
    return s


def ndcg_at_k(rels: Sequence[int], k: int, gain_fn: Callable[[int], float]) -> float:
    d = dcg(rels, k, gain_fn=gain_fn)
    id_ = dcg(sorted(rels, reverse=True), k, gain_fn=gain_fn)
    return d / id_ if id_ > 0 else 0.0


def hr_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and r <= k)
    return hits / len(ranks)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def safe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def build_dashboard(
    payload: dict[str, Any],
    out_path: Path,
    k_max: int = 20,
    title: str = "EXECUTIVE_SUMMARY",
) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ModuleNotFoundError as e:
        raise SystemExit(
            "matplotlib (and numpy) are required. Install in evaluation env:\n"
            "  cd src/evaluation && poetry add matplotlib numpy\n"
        ) from e

    results = payload.get("results", [])
    if not isinstance(results, list):
        raise SystemExit("Invalid JSON: expected payload['results'] to be a list")

    products = [r.get("product") for r in results]
    products = [p for p in products if isinstance(p, str)]
    unique_products = sorted(set(products))

    ranks: list[int | None] = []
    relevances: list[list[int] | None] = []
    by_product_idx: dict[str, list[int]] = defaultdict(list)

    # LLM metric scores for distribution plots.
    llm_metric_names: list[str] = [
        "Answer Relevancy",
        "Faithfulness",
        "Contextual Relevancy",
    ]
    llm_scores: dict[str, list[float]] = {m: [] for m in llm_metric_names}
    llm_thresholds: dict[str, float | None] = dict.fromkeys(llm_metric_names)
    llm_scores_by_product: dict[str, dict[str, list[float]]] = {
        m: defaultdict(list) for m in llm_metric_names
    }

    # Per-case correlation data: Contextual Relevancy vs number of retrieved chunks.
    # We prefer the raw retrieval_context length if present in JSON; otherwise fall
    # back to len(relevances) (derived from NDCG "Scores: [...]").
    cr_chunk_counts: list[int] = []
    cr_scores: list[float] = []

    for idx, r in enumerate(results):
        metrics = r.get("metrics") or {}
        if not isinstance(metrics, dict):
            metrics = {}
        rank = extract_rank(metrics)
        rels = extract_relevances(metrics)
        ranks.append(rank)
        relevances.append(rels)
        p = r.get("product")
        if isinstance(p, str):
            by_product_idx[p].append(idx)

        # Collect (num_chunks, Contextual Relevancy score) per case.
        cr_m = metrics.get("Contextual Relevancy")
        cr_score = None
        if isinstance(cr_m, dict):
            sc = cr_m.get("score")
            if isinstance(sc, int | float):
                cr_score = float(sc)

        num_chunks = None
        rc = r.get("retrieval_context")
        if isinstance(rc, list):
            num_chunks = len(rc)
        elif isinstance(rels, list):
            num_chunks = len(rels)

        if cr_score is not None and num_chunks is not None:
            # Keep only lengths <= 20 for this correlation plot.
            if int(num_chunks) <= 20:
                cr_chunk_counts.append(int(num_chunks))
                cr_scores.append(float(cr_score))

        # Extract LLM metric scores if present (DeepEval can fail with score=None).
        for m in llm_metric_names:
            mdata = metrics.get(m)
            if not isinstance(mdata, dict):
                continue
            thr = mdata.get("threshold")
            if llm_thresholds.get(m) is None and isinstance(thr, int | float):
                llm_thresholds[m] = float(thr)

            sc = mdata.get("score")
            if isinstance(sc, int | float):
                sc_f = float(sc)
                llm_scores[m].append(sc_f)
                if isinstance(p, str):
                    llm_scores_by_product[m][p].append(sc_f)

    ks = list(range(1, k_max + 1))
    # Per-k uncertainty: compute per-case values, then mean and 95% CI.
    def summarize(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return 0.0, 0.0
        mu = float(np.mean(vals))
        std = float(np.std(vals))
        ci = float(1.96 * std / (len(vals) ** 0.5)) if len(vals) > 1 else 0.0
        return mu, ci

    hr_curve = []
    hr_ci = []
    hr_curve_found = []
    hr_ci_found = []
    found_only_ranks = [r for r in ranks if r is not None]
    for k in ks:
        vals = [1.0 if (r is not None and r <= k) else 0.0 for r in ranks]
        mu, ci = summarize(vals)
        hr_curve.append(mu)
        hr_ci.append(ci)
        vals_found = [1.0 if r <= k else 0.0 for r in found_only_ranks]
        mu_f, ci_f = summarize(vals_found)
        hr_curve_found.append(mu_f)
        hr_ci_found.append(ci_f)
    ndcg_curve_exp: list[float] = []
    ndcg_curve_exp_ci: list[float] = []
    ndcg_curve_lin: list[float] = []
    ndcg_curve_lin_ci: list[float] = []

    gain_exp = lambda rel: 2.0**float(rel) - 1.0
    gain_lin = lambda rel: float(rel)
    for k in ks:
        ndcg_vals_exp = []
        ndcg_vals_lin = []
        for rels in relevances:
            if rels is None:
                ndcg_vals_exp.append(0.0)
                ndcg_vals_lin.append(0.0)
            else:
                ndcg_vals_exp.append(ndcg_at_k(rels, k, gain_fn=gain_exp))
                ndcg_vals_lin.append(ndcg_at_k(rels, k, gain_fn=gain_lin))
        mu, ci = summarize(ndcg_vals_exp)
        ndcg_curve_exp.append(mu)
        ndcg_curve_exp_ci.append(ci)
        mu, ci = summarize(ndcg_vals_lin)
        ndcg_curve_lin.append(mu)
        ndcg_curve_lin_ci.append(ci)

    found_rate = len(found_only_ranks) / len(ranks) if ranks else 0.0
    mean_rank_found = mean([float(r) for r in found_only_ranks]) if found_only_ranks else 0.0

    # Show a single summary NDCG@10 value: use linear variant (more interpretable).
    ndcg10 = (
        ndcg_curve_lin[9]
        if len(ndcg_curve_lin) >= 10
        else (ndcg_curve_lin[-1] if ndcg_curve_lin else 0.0)
    )
    hr10 = hr_curve[9] if len(hr_curve) >= 10 else (hr_curve[-1] if hr_curve else 0.0)

    # Figure layout: expand canvas (add rows), but keep existing axes absolute
    # sizes close to unchanged by scaling figure height proportionally.
    # Make plots wider overall.
    old_fig_w = 44
    old_fig_h = 51
    # Drop:
    # - NDCG@k distribution heatmap row (old row index 6)
    # - "Examples of failures" rows (old row indices 7..8)
    # Row 0 is the KPI header: tall enough to read, but not a "half-page" banner.
    height_ratios_old = [1.6, 8.4, 2.2, 11.0, 12.5, 6.6]
    # Extra rows (after the original 0..5):
    # - row 6..7: LLM metric distributions
    # - row 8: Contextual Relevancy vs num_chunks correlation
    height_ratios_new = height_ratios_old + [5.0, 5.0, 6.0]
    fig_h = old_fig_h * (sum(height_ratios_new) / sum(height_ratios_old))

    fig = plt.figure(figsize=(old_fig_w, fig_h), dpi=180)
    # Figure title: LaTeX \\caption only (appendix_rag_experiments.tex).

    plot_hspace = 0.35
    gs = fig.add_gridspec(
        nrows=len(height_ratios_new),
        ncols=12,
        # Make the curves row noticeably taller.
        # Make relevance row (row index 3) much taller.
        # Add larger rows for recall diagnostics.
        height_ratios=height_ratios_new,
        # Keep vertical gaps modest; large hspace makes the header feel "empty".
        hspace=plot_hspace,
        wspace=0.85,
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.995,
        top=0.98,
        bottom=0.02,
        hspace=plot_hspace,
    )

    def card(ax, label: str, value: str, color: str) -> None:
        ax.set_facecolor(color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            0.05,
            0.78,
            label,
            fontsize=12,
            color="white",
            fontweight="bold",
            va="top",
        )
        ax.text(
            0.05,
            0.34,
            value,
            fontsize=22,
            color="white",
            fontweight="bold",
            va="center",
        )

    # Top summary cards
    card(fig.add_subplot(gs[0, 0:3]), "TOTAL_CASES", str(len(results)), "#3B82F6")
    card(
        fig.add_subplot(gs[0, 3:6]),
        "FOUND_RATE",
        f"{found_rate*100:.1f}%",
        "#10B981",
    )
    card(
        fig.add_subplot(gs[0, 6:9]),
        "HR@10",
        f"{hr10:.3f}",
        "#8B5CF6",
    )
    card(
        fig.add_subplot(gs[0, 9:12]),
        "NDCG@10",
        f"{ndcg10:.3f}",
        "#F59E0B",
    )

    # Pie: found vs not found
    ax_pie = fig.add_subplot(gs[1, 0:2])
    ax_pie.set_title("Распределение результатов (Found vs NotFound)")
    sizes = [len(found_only_ranks), len(ranks) - len(found_only_ranks)]
    labels = ["Found", "NotFound"]
    ax_pie.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        startangle=90,
        colors=["#10B981", "#EF4444"],
        textprops={"fontsize": 11},
    )

    # HR@k curve
    ax_hr = fig.add_subplot(gs[1, 2:7])
    ax_hr.set_title("HR@k (k=1..20)")
    ax_hr.plot(ks, hr_curve, marker="o", linewidth=3, label="full")
    ax_hr.plot(
        ks,
        hr_curve_found,
        marker="o",
        linewidth=2.5,
        linestyle="--",
        label="only found",
        alpha=0.9,
    )
    ax_hr.set_xlabel("k")
    ax_hr.set_ylabel("HR@k")
    ax_hr.set_ylim(0.0, 1.0)
    ax_hr.set_xticks(list(range(1, k_max + 1, 1)))
    from matplotlib.ticker import MultipleLocator
    ax_hr.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_hr.grid(True, alpha=0.25)
    ax_hr.legend(loc="lower right", fontsize=10)

    # NDCG@k curve
    ax_ndcg = fig.add_subplot(gs[1, 7:11])
    ax_ndcg.set_title("NDCG@k variants (k=1..20)")
    exp_color = "#1f77b4"  # blue
    lin_color = "#ff7f0e"  # orange
    ax_ndcg.plot(
        ks,
        ndcg_curve_exp,
        marker="o",
        linewidth=2.5,
        label="exp: (2^rel - 1) / ln(i+1)",
        color=exp_color,
    )
    ax_ndcg.plot(
        ks,
        ndcg_curve_lin,
        marker="o",
        linewidth=2.5,
        label="linear: rel / ln(i+1)",
        color=lin_color,
    )
    # Baselines for sorting intuition: worst order (asc) and shuffled rels.
    def baseline_random(rels: list[int], k: int, gain_fn: Callable[[int], float]) -> float:
        import random
        rng = random.Random(42)
        rels_copy = list(rels)
        vals = []
        for _ in range(3):
            rng.shuffle(rels_copy)
            vals.append(ndcg_at_k(rels_copy, k, gain_fn=gain_fn))
        return float(np.mean(vals)) if vals else 0.0

    def baseline_uniform_scores(n: int, k: int, gain_fn: Callable[[int], float]) -> float:
        import random
        rng = random.Random(1337)
        vals = []
        for _ in range(3):
            rels = [rng.randint(0, 10) for _ in range(n)]
            vals.append(ndcg_at_k(rels, k, gain_fn=gain_fn))
        return float(np.mean(vals)) if vals else 0.0

    def baseline_worst(rels: list[int], k: int, gain_fn: Callable[[int], float]) -> float:
        desc = sorted(rels, reverse=True)
        asc = list(reversed(desc))
        idcg = dcg(desc, k, gain_fn=gain_fn)
        wdcg = dcg(asc, k, gain_fn=gain_fn)
        return wdcg / idcg if idcg > 0 else 0.0

    def baseline_shuffled_rels(rels: list[int], k: int, gain_fn: Callable[[int], float]) -> float:
        import random
        rng = random.Random(42)
        vals = []
        rels_copy = list(rels)
        for _ in range(3):
            rng.shuffle(rels_copy)
            vals.append(ndcg_at_k(rels_copy, k, gain_fn=gain_fn))
        return float(np.mean(vals)) if vals else 0.0

    worst_exp = []
    worst_lin = []
    shuffled_exp = []
    shuffled_lin = []
    for k in ks:
        vals = [baseline_worst(r, k, gain_fn=gain_exp) if r is not None else 0.0 for r in relevances]
        worst_exp.append(float(np.mean(vals)) if vals else 0.0)
        vals = [baseline_worst(r, k, gain_fn=gain_lin) if r is not None else 0.0 for r in relevances]
        worst_lin.append(float(np.mean(vals)) if vals else 0.0)
        vals = [baseline_shuffled_rels(r, k, gain_fn=gain_exp) if r is not None else 0.0 for r in relevances]
        shuffled_exp.append(float(np.mean(vals)) if vals else 0.0)
        vals = [baseline_shuffled_rels(r, k, gain_fn=gain_lin) if r is not None else 0.0 for r in relevances]
        shuffled_lin.append(float(np.mean(vals)) if vals else 0.0)

    ax_ndcg.plot(
        ks,
        worst_exp,
        linestyle=":",
        linewidth=2.2,
        label="exp worst(asc)/ideal",
        color=exp_color,
    )
    ax_ndcg.plot(
        ks,
        worst_lin,
        linestyle=":",
        linewidth=2.2,
        label="linear worst(asc)/ideal",
        color=lin_color,
    )
    ax_ndcg.plot(
        ks,
        shuffled_exp,
        linestyle="--",
        linewidth=2.2,
        label="exp shuffled_rels(mean of 3)",
        color=exp_color,
    )
    ax_ndcg.plot(
        ks,
        shuffled_lin,
        linestyle="--",
        linewidth=2.2,
        label="linear shuffled_rels(mean of 3)",
        color=lin_color,
    )
    ax_ndcg.set_xlabel("k")
    ax_ndcg.set_ylabel("NDCG@k")
    ax_ndcg.set_ylim(0.0, 1.0)
    ax_ndcg.set_xticks(list(range(1, k_max + 1, 1)))
    ax_ndcg.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_ndcg.grid(True, alpha=0.25)
    ax_ndcg.legend(loc="lower right", fontsize=10, ncols=2)

    # Rank histogram (found only)
    ax_rank_hist = fig.add_subplot(gs[1, 11:12])
    ax_rank_hist.set_title("Распределение рангов (Found only)")
    if found_only_ranks:
        bins = np.arange(1, k_max + 2) - 0.5
        ax_rank_hist.hist(found_only_ranks, bins=bins, color="#60A5FA", edgecolor="white")
        ax_rank_hist.set_xticks(list(range(1, k_max + 1, 1)))
        ax_rank_hist.set_xlabel("Rank (1-based)")
        ax_rank_hist.set_ylabel("Count")
        ax_rank_hist.grid(True, axis="y", alpha=0.25)
        ax_rank_hist.text(
            0.02,
            0.95,
            f"Mean rank (found): {mean_rank_found:.2f}",
            transform=ax_rank_hist.transAxes,
            fontsize=9,
            va="top",
        )
    else:
        ax_rank_hist.text(0.5, 0.5, "No found ranks", ha="center", va="center")
        ax_rank_hist.set_axis_off()

    # Per-product bars: HR@10 and NDCG@10
    ax_prod = fig.add_subplot(gs[2, 0:6])
    ax_prod.set_title("Retrieval metrics by book (mean)")
    x = np.arange(len(unique_products))
    hr10_by_p = []
    ndcg10_by_p = []
    for p in unique_products:
        idxs = by_product_idx.get(p, [])
        pranks = [ranks[i] for i in idxs]
        prels = [relevances[i] for i in idxs]
        hr10_by_p.append(hr_at_k(pranks, 10))
        ndcg_vals = [
            ndcg_at_k(rels, 10, gain_fn=gain_lin) if rels is not None else 0.0
            for rels in prels
        ]
        ndcg10_by_p.append(mean(ndcg_vals))

    width = 0.35
    ax_prod.bar(x - width / 2, hr10_by_p, width, label="HR@10", color="#3B82F6")
    ax_prod.bar(x + width / 2, ndcg10_by_p, width, label="NDCG@10", color="#10B981")
    ax_prod.set_xticks(x)
    ax_prod.set_xticklabels(unique_products)
    ax_prod.set_ylim(0.0, 1.0)
    ax_prod.grid(True, axis="y", alpha=0.25)
    ax_prod.legend(loc="lower right", fontsize=9)

    # Heatmap: product x k for HR@k
    ax_heat_hr = fig.add_subplot(gs[2, 6:12])
    ax_heat_hr.set_title("HR@k heatmap (book x k)")
    if unique_products:
        matrix = []
        for p in unique_products:
            idxs = by_product_idx.get(p, [])
            pranks = [ranks[i] for i in idxs]
            matrix.append([hr_at_k(pranks, k) for k in ks])
        mat = np.array(matrix, dtype=float)
        im = ax_heat_hr.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax_heat_hr.set_yticks(np.arange(len(unique_products)))
        ax_heat_hr.set_yticklabels(unique_products)
        ax_heat_hr.set_xticks(np.arange(0, len(ks), 2))
        ax_heat_hr.set_xticklabels([str(ks[i]) for i in range(0, len(ks), 2)])
        ax_heat_hr.set_xlabel("k")
        cbar = fig.colorbar(im, ax=ax_heat_hr, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
    else:
        ax_heat_hr.text(0.5, 0.5, "No books", ha="center", va="center")
        ax_heat_hr.set_axis_off()

    # Relevance distribution + Rank vs Relevance (stacked)
    left_bottom = gs[3, 0:6].subgridspec(
        2,
        1,
        height_ratios=[1.0, 4.0],
        hspace=0.55,
    )

    ax_rel_hist = fig.add_subplot(left_bottom[0, 0])
    ax_rel_hist.set_title("Relevance score distribution (flattened)")
    all_rels: list[int] = []
    for rels in relevances:
        if rels is not None:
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
        ax_rel_hist.set_xlabel(f"rel_i (0..{max_rel})")
        ax_rel_hist.set_ylabel("Count")
        ax_rel_hist.grid(True, axis="y", alpha=0.25)
        ax_rel_hist.text(
            0.02,
            0.95,
            f"Mean rel: {mean([float(x) for x in all_rels]):.2f}",
            transform=ax_rel_hist.transAxes,
            fontsize=12,
            va="top",
        )
        ax_rel_hist.set_xticks(list(range(0, max_rel + 1)))
    else:
        ax_rel_hist.text(0.5, 0.5, "No relevance scores", ha="center", va="center")
        ax_rel_hist.set_axis_off()

    ax_rank_rel = fig.add_subplot(left_bottom[1, 0])
    ax_rank_rel.set_title("Chunk position vs relevance (all retrieved chunks)")

    xs: list[int] = []
    ys: list[int] = []
    for rels in relevances:
        if rels is None or not rels:
            continue
        for i, rel in enumerate(rels, start=1):
            if i > k_max:
                break
            xs.append(i)
            ys.append(int(rel))

    if xs:
        rng = np.random.default_rng(42)
        jitter = rng.uniform(-0.18, 0.18, size=len(xs))
        xj = np.array(xs, dtype=float) + jitter

        ax_rank_rel.scatter(
            xj,
            ys,
            s=14,
            alpha=0.16,
            color="#2563EB",
            edgecolors="none",
        )

        # Overlay mean rel per position with 95% CI band for the mean.
        means = []
        cis = []
        for pos in range(1, k_max + 1):
            vals = [float(y) for x, y in zip(xs, ys, strict=False) if x == pos]
            if vals:
                mu = float(np.mean(vals))
                sd = float(np.std(vals))
                n = max(1, len(vals))
                ci = 1.96 * sd / (n**0.5) if n > 1 else 0.0
            else:
                mu = 0.0
                ci = 0.0
            means.append(mu)
            cis.append(ci)

        pos_x = np.array(list(range(1, k_max + 1)), dtype=float)
        lo = [max(0.0, m - c) for m, c in zip(means, cis, strict=False)]
        hi = [min(float(max_rel), m + c) for m, c in zip(means, cis, strict=False)]
        ax_rank_rel.plot(pos_x, means, color="#10B981", linewidth=2.5, label="mean(rel)")
        ax_rank_rel.fill_between(pos_x, lo, hi, color="#10B981", alpha=0.12, label="95% CI (mean)")

        ax_rank_rel.set_xlabel("chunk position i (1-based)")
        ax_rank_rel.set_ylabel(f"rel_i (0..{max_rel})")
        ax_rank_rel.set_xlim(0.5, float(k_max) + 0.5)
        ax_rank_rel.set_ylim(-0.2, float(max_rel) + 0.2)
        ax_rank_rel.set_xticks(list(range(1, k_max + 1, 1)))
        ax_rank_rel.set_yticks(list(range(0, max_rel + 1)))
        ax_rank_rel.grid(True, alpha=0.25)
        ax_rank_rel.legend(loc="upper right", fontsize=12)
    else:
        ax_rank_rel.text(
            0.5,
            0.5,
            "No relevance scores",
            ha="center",
            va="center",
        )
        ax_rank_rel.set_axis_off()

    # NDCG@k heatmap (book x k)
    ax_heat_ndcg = fig.add_subplot(gs[3, 6:12])
    ax_heat_ndcg.set_title("NDCG@k heatmap (book x k)")
    if unique_products:
        matrix = []
        for p in unique_products:
            idxs = by_product_idx.get(p, [])
            prels = [relevances[i] for i in idxs]
            row = []
            for k in ks:
                vals = [
                    ndcg_at_k(rels, k, gain_fn=gain_lin) if rels is not None else 0.0
                    for rels in prels
                ]
                row.append(mean(vals))
            matrix.append(row)
        mat = np.array(matrix, dtype=float)
        im = ax_heat_ndcg.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="magma")
        ax_heat_ndcg.set_yticks(np.arange(len(unique_products)))
        ax_heat_ndcg.set_yticklabels(unique_products)
        ax_heat_ndcg.set_xticks(np.arange(0, len(ks), 2))
        ax_heat_ndcg.set_xticklabels([str(ks[i]) for i in range(0, len(ks), 2)])
        ax_heat_ndcg.set_xlabel("k")
        cbar = fig.colorbar(im, ax=ax_heat_ndcg, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
    else:
        ax_heat_ndcg.text(0.5, 0.5, "No books", ha="center", va="center")
        ax_heat_ndcg.set_axis_off()

    # ---------------------------------------------------------------------
    # Recall diagnostics (expanded):
    # - Relative Recall (rel==0 fraction)
    # - Recall@k curve + heatmap (rel==0 fraction in top-k)
    # - Hit Rate / HR@k / MRR derived from relevance scores (hit = rel>=2)
    # ---------------------------------------------------------------------
    # Relative Recall per query: (#chunks with rel==0) / (#chunks)
    rr_vals: list[float] = []
    rr_chunk_counts: list[int] = []

    # Hit rank per query: first position where rel>=2 (1-based), else None
    hit_ranks: list[int | None] = []

    for rels in relevances:
        if rels is None:
            hit_ranks.append(None)
            continue
        n = len(rels)
        if n <= 0:
            hit_ranks.append(None)
            continue
        rr = sum(1 for r in rels if int(r) == 0) / n
        rr_vals.append(float(rr))
        rr_chunk_counts.append(int(n))

        rank_hit = None
        for i, rel in enumerate(rels, start=1):
            if int(rel) >= 2:
                rank_hit = i
                break
        hit_ranks.append(rank_hit)

    hit_only = [r for r in hit_ranks if r is not None]
    hit_rate = len(hit_only) / len(hit_ranks) if hit_ranks else 0.0
    mrr = mean([1.0 / float(r) for r in hit_only]) if hit_only else 0.0

    # Big Recall/Hit block (curves only) in row 4
    recall_grid = gs[4, 0:12].subgridspec(1, 2, hspace=0.55, wspace=0.35)
    ax_recall_k = fig.add_subplot(recall_grid[0, 0])
    ax_hr_k = fig.add_subplot(recall_grid[0, 1])

    # Relative Recall block in row 5 (dist + scatter + chunk-length distribution)
    rr_grid = gs[5, 0:12].subgridspec(1, 3, wspace=0.35)
    ax_rr_dist = fig.add_subplot(rr_grid[0, 0])
    ax_rr_scatter = fig.add_subplot(rr_grid[0, 1])
    ax_len_hist = fig.add_subplot(rr_grid[0, 2])

    # 1a) Relative Recall distribution curve (frequency)
    ax_rr_dist.set_title("Relative Recall distribution (rel==0 fraction)")
    if rr_vals:
        bins = np.linspace(0.0, 1.0, 21)  # 0..1 step 0.05
        hist, edges = np.histogram(rr_vals, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        freq = hist / max(1, hist.sum())
        ax_rr_dist.plot(centers, freq, marker="o", linewidth=2.5, color="#EF4444")
        ax_rr_dist.set_xlabel("Relative Recall (fraction of rel==0)")
        ax_rr_dist.set_ylabel("Frequency")
        ax_rr_dist.set_xlim(-0.02, 1.02)
        ax_rr_dist.grid(True, alpha=0.25)
    else:
        ax_rr_dist.text(0.5, 0.5, "No relevance scores", ha="center", va="center")
        ax_rr_dist.set_axis_off()

    # 1b) Scatter: num_chunks vs Relative Recall
    ax_rr_scatter.set_title("num_chunks vs Relative Recall")
    if rr_vals:
        ax_rr_scatter.scatter(
            rr_chunk_counts,
            rr_vals,
            s=22,
            alpha=0.22,
            color="#DC2626",
            edgecolors="none",
        )
        ax_rr_scatter.set_xlabel("num_chunks")
        ax_rr_scatter.set_ylabel("Relative Recall")
        ax_rr_scatter.set_ylim(-0.02, 1.02)
        ax_rr_scatter.grid(True, alpha=0.25)
    else:
        ax_rr_scatter.text(0.5, 0.5, "No data", ha="center", va="center")
        ax_rr_scatter.set_axis_off()

    # Distribution of chunk list lengths (len(rels))
    ax_len_hist.set_title("Chunk list length distribution")
    if rr_chunk_counts:
        bins = np.arange(1, k_max + 2) - 0.5
        ax_len_hist.hist(
            rr_chunk_counts,
            bins=bins,
            color="#60A5FA",
            edgecolor="white",
        )
        ax_len_hist.set_xlabel("num_chunks (len(relevances))")
        ax_len_hist.set_ylabel("Count")
        ax_len_hist.set_xticks(list(range(1, k_max + 1, 1)))
        ax_len_hist.grid(True, axis="y", alpha=0.25)
        ax_len_hist.text(
            0.02,
            0.95,
            f"Mean: {mean([float(x) for x in rr_chunk_counts]):.2f}",
            transform=ax_len_hist.transAxes,
            fontsize=11,
            va="top",
        )
    else:
        ax_len_hist.text(0.5, 0.5, "No data", ha="center", va="center")
        ax_len_hist.set_axis_off()

    # 2a) Recall@k curve:
    # For each query and k: fraction of rel==0 among first min(k, n_chunks) chunks.
    # Then mean over queries (missing rels treated as 0.0).
    ax_recall_k.set_title("Recall@k (mean rel==0 fraction in top-k)")
    recall_curve = []
    recall_ci = []
    for k in ks:
        vals = []
        for rels in relevances:
            if rels is None or not rels:
                vals.append(0.0)
                continue
            kk = min(k, len(rels))
            zeros = sum(1 for r in rels[:kk] if int(r) == 0)
            vals.append(zeros / kk if kk > 0 else 0.0)
        mu, ci = summarize(vals)
        recall_curve.append(mu)
        recall_ci.append(ci)

    ax_recall_k.plot(ks, recall_curve, marker="o", linewidth=3, color="#EF4444")
    ax_recall_k.fill_between(
        ks,
        [max(0.0, m - c) for m, c in zip(recall_curve, recall_ci, strict=False)],
        [min(1.0, m + c) for m, c in zip(recall_curve, recall_ci, strict=False)],
        alpha=0.12,
        color="#EF4444",
        label="95% CI (mean)",
    )
    ax_recall_k.set_xlabel("k")
    ax_recall_k.set_ylabel("Recall@k")
    ax_recall_k.set_ylim(0.0, 1.0)
    ax_recall_k.set_xticks(list(range(1, k_max + 1, 1)))
    ax_recall_k.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_recall_k.grid(True, alpha=0.25)
    ax_recall_k.legend(loc="lower right", fontsize=10)

    # Hit-based HR@k curve (rel>=2)
    ax_hr_k.set_title("HR@k (hit = rel>=2) + MRR")
    hr_curve = []
    hr_ci = []
    for k in ks:
        vals = [1.0 if (r is not None and r <= k) else 0.0 for r in hit_ranks]
        mu, ci = summarize(vals)
        hr_curve.append(mu)
        hr_ci.append(ci)
    ax_hr_k.plot(ks, hr_curve, marker="o", linewidth=3, color="#10B981")
    ax_hr_k.fill_between(
        ks,
        [max(0.0, m - c) for m, c in zip(hr_curve, hr_ci, strict=False)],
        [min(1.0, m + c) for m, c in zip(hr_curve, hr_ci, strict=False)],
        alpha=0.12,
        color="#10B981",
        label="95% CI (mean)",
    )
    ax_hr_k.set_xlabel("k")
    ax_hr_k.set_ylabel("HR@k")
    ax_hr_k.set_ylim(0.0, 1.0)
    ax_hr_k.set_xticks(list(range(1, k_max + 1, 1)))
    ax_hr_k.yaxis.set_major_locator(MultipleLocator(0.05))
    ax_hr_k.grid(True, alpha=0.25)
    ax_hr_k.text(
        0.02,
        0.06,
        f"HitRate={hit_rate*100:.1f}%  MRR={mrr:.3f}",
        transform=ax_hr_k.transAxes,
        fontsize=11,
        va="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
    )
    ax_hr_k.legend(loc="lower right", fontsize=10)

    # ---------------------------------------------------------------------
    # LLM metrics distributions (rows 6..7)
    # ---------------------------------------------------------------------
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
            ax.text(0.5, 0.5, "No scores", ha="center", va="center", fontsize=10)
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
        ax.set_xlabel("score")
        ax.set_ylabel("count")
        ax.grid(True, axis="y", alpha=0.25)

        if threshold is not None and 0.0 <= threshold <= 1.0:
            ax.axvline(threshold, linestyle="--", linewidth=1.5, color="black")
            pass_rate = float(np.mean(arr >= threshold))
            thr_txt = f" | thr={threshold:.2f}, pass={pass_rate*100:.1f}%"
        else:
            thr_txt = ""

        ax.text(
            0.02,
            0.95,
            f"n={len(scores)} | mean={float(np.mean(arr)):.2f}{thr_txt}",
            transform=ax.transAxes,
            fontsize=10,
            va="top",
        )

    def plot_score_box_by_product(
        ax: Any,
        scores_by_product: dict[str, list[float]],
        title: str,
        y_label: str,
    ) -> None:
        ax.set_title(title)
        products_with_scores = [
            p for p in unique_products if scores_by_product.get(p)
        ]
        if not products_with_scores:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)
            ax.set_axis_off()
            return

        data = [scores_by_product[p] for p in products_with_scores]
        ax.boxplot(
            data,
            labels=products_with_scores,
            showmeans=True,
            meanline=True,
            showfliers=False,
        )
        ax.set_xlabel("book")
        ax.set_ylabel(y_label)
        ax.grid(True, axis="y", alpha=0.25)
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_fontsize(8)

    ax_llm_hist_ar = fig.add_subplot(gs[6, 0:4])
    plot_score_hist(
        ax_llm_hist_ar,
        llm_scores["Answer Relevancy"],
        "Answer Relevancy distribution",
        llm_colors["Answer Relevancy"],
        llm_thresholds["Answer Relevancy"],
    )

    ax_llm_hist_fa = fig.add_subplot(gs[6, 4:8])
    plot_score_hist(
        ax_llm_hist_fa,
        llm_scores["Faithfulness"],
        "Faithfulness distribution",
        llm_colors["Faithfulness"],
        llm_thresholds["Faithfulness"],
    )

    ax_llm_hist_cr = fig.add_subplot(gs[6, 8:12])
    plot_score_hist(
        ax_llm_hist_cr,
        llm_scores["Contextual Relevancy"],
        "Contextual Relevancy distribution",
        llm_colors["Contextual Relevancy"],
        llm_thresholds["Contextual Relevancy"],
    )

    ax_llm_box_ar = fig.add_subplot(gs[7, 0:4])
    plot_score_box_by_product(
        ax_llm_box_ar,
        llm_scores_by_product["Answer Relevancy"],
        "Answer Relevancy by book (boxplot)",
        "score",
    )

    ax_llm_box_fa = fig.add_subplot(gs[7, 4:8])
    plot_score_box_by_product(
        ax_llm_box_fa,
        llm_scores_by_product["Faithfulness"],
        "Faithfulness by book (boxplot)",
        "score",
    )

    ax_llm_box_cr = fig.add_subplot(gs[7, 8:12])
    plot_score_box_by_product(
        ax_llm_box_cr,
        llm_scores_by_product["Contextual Relevancy"],
        "Contextual Relevancy by book (boxplot)",
        "score",
    )

    # ---------------------------------------------------------------------
    # Correlation: Contextual Relevancy vs chunk list length
    # ---------------------------------------------------------------------
    def _rankdata_average_ties(xs: "np.ndarray") -> "np.ndarray":
        """Rank data with average ranks for ties (1..n)."""
        order = np.argsort(xs, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        n = int(xs.shape[0])
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            # average rank for the tie group; ranks are 1-based
            avg = (i + j) / 2.0 + 1.0
            ranks[order[i : j + 1]] = avg
            i = j + 1
        return ranks

    ax_corr = fig.add_subplot(gs[8, 0:12])
    ax_corr.set_title("Contextual Relevancy vs num_chunks (correlation)")

    if cr_chunk_counts and cr_scores:
        # Sort by num_chunks for a cleaner trend line and easier reading.
        pairs = sorted(zip(cr_chunk_counts, cr_scores, strict=False), key=lambda t: t[0])
        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)

        # Scatter with slight x-jitter for readability.
        rng = np.random.default_rng(7)
        xj = x + rng.uniform(-0.18, 0.18, size=x.shape[0])
        ax_corr.scatter(
            xj,
            y,
            s=20,
            alpha=0.22,
            color=llm_colors["Contextual Relevancy"],
            edgecolors="none",
        )

        # Mean + 95% CI per integer num_chunks bucket.
        buckets = sorted({int(v) for v in x.tolist()})
        bx: list[int] = []
        bmean: list[float] = []
        bci: list[float] = []
        for b in buckets:
            vals = [float(yy) for xx, yy in pairs if int(xx) == int(b)]
            if not vals:
                continue
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            n = len(vals)
            ci = float(1.96 * sd / (n**0.5)) if n > 1 else 0.0
            bx.append(int(b))
            bmean.append(mu)
            bci.append(ci)
        if bx:
            ax_corr.plot(bx, bmean, linewidth=2.5, color="#111827", label="mean(score)")
            ax_corr.fill_between(
                bx,
                [max(0.0, m - c) for m, c in zip(bmean, bci, strict=False)],
                [min(1.0, m + c) for m, c in zip(bmean, bci, strict=False)],
                alpha=0.12,
                color="#111827",
                label="95% CI (mean)",
            )

        # Correlations.
        pearson = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else 0.0
        rx = _rankdata_average_ties(x)
        ry = _rankdata_average_ties(y)
        spearman = float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 1 else 0.0

        ax_corr.set_xlabel("num_chunks (retrieval_context length)")
        ax_corr.set_ylabel("Contextual Relevancy score")
        # Force integer ticks with step=1 for readability.
        from matplotlib.ticker import MultipleLocator

        ax_corr.xaxis.set_major_locator(MultipleLocator(1))
        ax_corr.set_ylim(-0.02, 1.02)
        ax_corr.grid(True, alpha=0.25)
        ax_corr.text(
            0.02,
            0.95,
            f"n={len(x)} | Pearson r={pearson:.3f} | Spearman ρ={spearman:.3f}",
            transform=ax_corr.transAxes,
            fontsize=11,
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
        )
        ax_corr.legend(loc="lower right", fontsize=10)
    else:
        ax_corr.text(0.5, 0.5, "No data", ha="center", va="center")
        ax_corr.set_axis_off()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a single executive dashboard from pipeline_evaluation_results.json"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("src/evaluation/pipeline_evaluation_results.json"),
        help="Path to pipeline_evaluation_results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("src/evaluation/plots/executive_summary.png"),
        help="Output dashboard PNG path",
    )
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--title", type=str, default="EXECUTIVE_SUMMARY")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    build_dashboard(payload, args.out, k_max=args.k_max, title=args.title)
    print(f"Saved dashboard to {args.out}")


if __name__ == "__main__":
    main()

