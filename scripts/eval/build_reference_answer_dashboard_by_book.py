"""Build dashboard for reference-answer similarity metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np

from vkr_panel_style import PANEL_LETTERS, add_panel_label

DEFAULT_METRICS = [
    ("token_f1", "Token F1"),
    ("fmr", "Fact Match Rate"),
    ("bertscore_f1", "BERTScore F1"),
]

COMPARISON_SERIES = [
    ("qwen35_397b", "matched", "Qwen35 reference", "#4C78A8", "-"),
    ("qwen35_397b", "shuffled", "Qwen35 shuffled", "#4C78A8", "--"),
    ("gpt_oss_120b", "matched", "gpt-oss reference", "#F58518", "-"),
    ("gpt_oss_120b", "shuffled", "gpt-oss shuffled", "#F58518", "--"),
]

COMPARISON_METRICS = [
    ("token_f1", "Token F1"),
    ("fmr", "Fact Match Rate"),
    ("bertscore_f1_rescaled", "BERTScore F1 (rescaled)"),
]

FRACTION_TICK_EPSILON = 1e-6


def _load(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _attach_fmr(rows: list[dict[str, Any]], fmr_payload: dict[str, Any] | None) -> None:  # noqa: C901, PLR0912
    if not fmr_payload:
        return
    fmr_results = fmr_payload.get("results")
    if not isinstance(fmr_results, list):
        return

    fmr_by_test_name: dict[str, dict[str, Any]] = {}
    for row in fmr_results:
        if not isinstance(row, dict):
            continue
        test_name = row.get("test_name")
        if isinstance(test_name, str):
            fmr_by_test_name[test_name] = row

    for row in rows:
        test_name = row.get("test_name")
        if not isinstance(test_name, str):
            continue
        fmr_row = fmr_by_test_name.get(test_name)
        if not isinstance(fmr_row, dict):
            continue
        score = fmr_row.get("score")
        if not isinstance(score, dict):
            continue
        fmr = score.get("fmr")
        if not isinstance(fmr, int | float):
            continue
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {}
            row["metrics"] = metrics
        metrics["fmr"] = float(fmr)
        row["fmr_score"] = score


def _metric(row: dict[str, Any], name: str) -> float | None:
    metrics = row.get("metrics")
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(name)
    if isinstance(value, int | float):
        return float(value)
    return None


def _answer_len(row: dict[str, Any], field: str) -> int:
    value = row.get(field)
    if not isinstance(value, str):
        return 0
    return len(value.split())


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _quantiles(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    qs = np.quantile(np.array(values, dtype=np.float64), [0.25, 0.5, 0.75])
    return (float(qs[0]), float(qs[1]), float(qs[2]))


def _metric_specs(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    has_rescaled_bertscore = any(_metric(row, "bertscore_f1_rescaled") is not None for row in rows)
    if not has_rescaled_bertscore:
        return DEFAULT_METRICS
    return [
        ("token_f1", "Token F1"),
        ("fmr", "Fact Match Rate"),
        ("bertscore_f1_rescaled", "BERTScore F1 (rescaled)"),
    ]


def _comparison_values(
    rows: list[dict[str, Any]],
    reference_key: str,
    kind: str,
    metric_name: str,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        comparison = row.get("reference_comparison")
        if not isinstance(comparison, dict):
            continue
        by_reference = comparison.get(reference_key)
        if not isinstance(by_reference, dict):
            continue
        by_kind = by_reference.get(kind)
        if not isinstance(by_kind, dict):
            continue
        value = by_kind.get(metric_name)
        if isinstance(value, int | float):
            values.append(float(value))
    return values


def _metric_values(rows: list[dict[str, Any]], metric_name: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _metric(row, metric_name)
        if value is not None:
            values.append(value)
    return values


def _plot_density(ax: Any, values: list[float], *, label: str, color: str, linestyle: str) -> None:
    if not values:
        return
    xs = np.array(values, dtype=np.float64)
    lower = min(0.0, float(np.min(xs)))
    upper = max(1.0, float(np.max(xs)))
    bins = np.linspace(lower, upper, 31)
    density, edges = np.histogram(xs, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    ax.plot(
        centers,
        density,
        label=f"{label} (n={len(xs)}, mean={float(np.mean(xs)):.3f})",
        color=color,
        linestyle=linestyle,
        linewidth=2,
    )
    ax.fill_between(centers, density, color=color, alpha=0.08)


def _plot_discrete_distribution(ax: Any, values: list[float], *, label: str, color: str) -> None:
    if not values:
        return
    counts = Counter(round(value, 6) for value in values)
    xs = np.array(sorted(counts), dtype=np.float64)
    probabilities = np.array([counts[float(value)] / len(values) for value in xs], dtype=np.float64)
    ax.bar(
        xs,
        probabilities,
        width=0.045,
        label=f"{label} (n={len(values)}, mean={float(np.mean(values)):.3f})",
        color=color,
        alpha=0.72,
        edgecolor="#222222",
        linewidth=0.7,
    )
    for x_value, probability in zip(xs, probabilities, strict=True):
        ax.text(x_value, probability + 0.01, str(counts[float(x_value)]), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(0.35, float(np.max(probabilities)) + 0.08))
    ax.set_xticks(xs)
    ax.set_xticklabels([_format_fraction_tick(float(value)) for value in xs])


def _format_fraction_tick(value: float) -> str:
    known_fractions = {
        0.0: "0",
        1 / 4: "1/4",
        1 / 3: "1/3",
        1 / 2: "1/2",
        2 / 3: "2/3",
        3 / 4: "3/4",
        1.0: "1",
    }
    for fraction_value, label in known_fractions.items():
        if abs(value - fraction_value) < FRACTION_TICK_EPSILON:
            return label
    return f"{value:.2f}"


def _build_comparison_dashboard(  # noqa: PLR0912
    payload: dict[str, Any],
    rows: list[dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    # Summary table: LaTeX tab:appendix_ref_answer_summary (appendix_rag_experiments.tex).
    # Figure title: LaTeX \\caption only (appendix_rag_experiments.tex).
    _ = payload
    _ = title
    fig = plt.figure(figsize=(18, 6))
    grid = fig.add_gridspec(1, 3, hspace=0.38, wspace=0.28)
    panel_idx = 0

    for idx, (metric_name, metric_label) in enumerate(COMPARISON_METRICS):
        ax = fig.add_subplot(grid[0, idx])
        if metric_name == "fmr":
            _plot_discrete_distribution(ax, _metric_values(rows, metric_name), label="FMR (RAG)", color="#54A24B")
            ax.set_xlabel("FMR: доля подтверждённых обязательных фактов")
            ax.set_ylabel("Доля ответов")
        else:
            for reference_key, kind, label, color, linestyle in COMPARISON_SERIES:
                values = _comparison_values(rows, reference_key, kind, metric_name)
                _plot_density(ax, values, label=label, color=color, linestyle=linestyle)
            ax.set_xlabel(f"{metric_label}")
            ax.set_ylabel("Плотность")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        add_panel_label(ax, PANEL_LETTERS[panel_idx])
        panel_idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_dashboard(  # noqa: PLR0915
    payload: dict[str, Any],
    out_path: Path,
    title: str,
    fmr_payload: dict[str, Any] | None = None,
) -> None:
    results = payload.get("results")
    if not isinstance(results, list):
        msg = "Invalid JSON: expected payload['results'] to be a list"
        raise SystemExit(msg)
    rows = [row for row in results if isinstance(row, dict)]
    _attach_fmr(rows, fmr_payload)
    if any(isinstance(row.get("reference_comparison"), dict) for row in rows):
        _build_comparison_dashboard(payload, rows, out_path, title)
        return

    metric_specs = _metric_specs(rows)
    scored = [
        row
        for row in rows
        if all(_metric(row, metric_name) is not None for metric_name, _label in metric_specs)
    ]
    missing = [row for row in rows if row.get("reference_answer_error") == "missing_gold_chunk"]

    values_by_metric = {
        metric_name: [cast("float", _metric(row, metric_name)) for row in scored]
        for metric_name, _label in metric_specs
    }
    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        product = row.get("product")
        by_book[str(product) if isinstance(product, str) else "unknown"].append(row)

    books = sorted(by_book)
    book_labels = [book.replace("_", " ") for book in books]
    x = np.arange(len(books))

    # Figure title: LaTeX \\caption only (appendix_rag_experiments.tex).
    _ = title
    fig = plt.figure(figsize=(18, 18))
    grid = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.3)

    ax_summary = fig.add_subplot(grid[0, 0])
    ax_summary.axis("off")
    summary_lines = [
        ("Total cases", len(rows)),
        ("Scored", len(scored)),
        ("Missing gold chunk", len(missing)),
    ]
    for metric_name, label in metric_specs:
        vals = values_by_metric[metric_name]
        q25, q50, q75 = _quantiles(vals)
        summary_lines.append((f"{label} mean", f"{_mean(vals):.3f}"))
        summary_lines.append((f"{label} median/IQR", f"{q50:.3f} [{q25:.3f}, {q75:.3f}]"))
    table = ax_summary.table(
        cellText=[[name, value] for name, value in summary_lines],
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(value=False)
    table.set_fontsize(10)
    table.scale(1.15, 1.55)
    ax_summary.set_title("Summary", fontweight="bold")

    ax_hist = fig.add_subplot(grid[0, 1])
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for (metric_name, label), color in zip(metric_specs, colors, strict=True):
        vals = values_by_metric[metric_name]
        ax_hist.hist(vals, bins=18, alpha=0.45, label=label, color=color)
    ax_hist.set_title("Metric Distributions", fontweight="bold")
    ax_hist.set_xlabel("score")
    ax_hist.set_ylabel("cases")
    ax_hist.legend()
    ax_hist.grid(alpha=0.25)

    ax_status = fig.add_subplot(grid[0, 2])
    ax_status.bar(["scored", "missing gold chunk"], [len(scored), len(missing)], color=["#54A24B", "#E45756"])
    ax_status.set_title("Coverage", fontweight="bold")
    ax_status.set_ylabel("cases")
    ax_status.grid(axis="y", alpha=0.25)

    ax_book = fig.add_subplot(grid[1, 0])
    width = 0.25
    for offset, (metric_name, label), color in zip((-width, 0, width), metric_specs, colors, strict=True):
        means = [_mean([cast("float", _metric(row, metric_name)) for row in by_book[book]]) for book in books]
        ax_book.bar(x + offset, means, width=width, label=label, color=color)
    ax_book.set_title("Mean Scores By Book", fontweight="bold")
    ax_book.set_xticks(x)
    ax_book.set_xticklabels(book_labels, rotation=25, ha="right")
    ax_book.set_ylim(0, 1)
    ax_book.legend()
    ax_book.grid(axis="y", alpha=0.25)

    ax_box = fig.add_subplot(grid[1, 1])
    middle_metric_name, middle_metric_label = metric_specs[1]
    box_data = [[cast("float", _metric(row, middle_metric_name)) for row in by_book[book]] for book in books]
    ax_box.boxplot(box_data, tick_labels=book_labels, showmeans=True)
    ax_box.set_title(f"{middle_metric_label} By Book", fontweight="bold")
    ax_box.set_ylim(0, 1)
    ax_box.tick_params(axis="x", rotation=25)
    ax_box.grid(axis="y", alpha=0.25)

    ax_scatter = fig.add_subplot(grid[1, 2])
    token_vals = values_by_metric["token_f1"]
    middle_vals = values_by_metric[middle_metric_name]
    bert_metric_name, bert_label = metric_specs[2]
    bert_vals = values_by_metric[bert_metric_name]
    scatter = ax_scatter.scatter(token_vals, middle_vals, c=bert_vals, cmap="viridis", alpha=0.85)
    ax_scatter.set_title(f"Token F1 vs {middle_metric_label}", fontweight="bold")
    ax_scatter.set_xlabel("Token F1")
    ax_scatter.set_ylabel(middle_metric_label)
    ax_scatter.grid(alpha=0.25)
    cbar = fig.colorbar(scatter, ax=ax_scatter)
    cbar.set_label(bert_label)

    ax_len = fig.add_subplot(grid[2, 0])
    rag_lengths = [_answer_len(row, "rag_answer") for row in scored]
    ref_lengths = [_answer_len(row, "reference_answer") for row in scored]
    ax_len.hist(rag_lengths, bins=20, alpha=0.55, label="RAG answer", color="#4C78A8")
    ax_len.hist(ref_lengths, bins=20, alpha=0.55, label="Reference answer", color="#F58518")
    ax_len.set_title("Answer Lengths", fontweight="bold")
    ax_len.set_xlabel("tokens")
    ax_len.set_ylabel("cases")
    ax_len.legend()
    ax_len.grid(alpha=0.25)

    ax_len_score = fig.add_subplot(grid[2, 1])
    ratios = [
        (rag_len / ref_len) if ref_len else 0.0
        for rag_len, ref_len in zip(rag_lengths, ref_lengths, strict=True)
    ]
    ax_len_score.scatter(ratios, bert_vals, alpha=0.8, color="#B279A2")
    ax_len_score.axvline(1.0, color="#222222", linestyle="--", linewidth=1)
    ax_len_score.set_title(f"Length Ratio vs {bert_label}", fontweight="bold")
    ax_len_score.set_xlabel("RAG tokens / reference tokens")
    ax_len_score.set_ylabel(bert_label)
    ax_len_score.grid(alpha=0.25)

    ax_worst = fig.add_subplot(grid[2, 2])
    worst = sorted(scored, key=lambda row: cast("float", _metric(row, middle_metric_name)))[:10]
    labels = [str(row.get("test_name") or idx) for idx, row in enumerate(worst)]
    worst_vals = [cast("float", _metric(row, middle_metric_name)) for row in worst]
    ax_worst.barh(labels[::-1], worst_vals[::-1], color="#E45756")
    ax_worst.set_title(f"Lowest {middle_metric_label} Cases", fontweight="bold")
    ax_worst.set_xlabel(middle_metric_label)
    ax_worst.set_xlim(0, 1)
    ax_worst.grid(axis="x", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("autonomous_eval/reference_answer_eval_all_v3/reference_answer_metrics.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("autonomous_eval/reference_answer_eval_all_v3/reference_answer_dashboard_by_book.png"),
    )
    parser.add_argument("--title", default="RAG Answers vs Gold-Chunk Reference Answers")
    parser.add_argument(
        "--fmr-input",
        type=Path,
        default=Path("autonomous_eval/fmr_eval_all_gpt_oss_120b_medium_prompt_v3_v3/fmr_results.json"),
    )
    args = parser.parse_args()

    fmr_payload = _load(args.fmr_input) if args.fmr_input.exists() else None
    build_dashboard(_load(args.input), args.out, args.title, fmr_payload)
    print(f"saved={args.out}")


if __name__ == "__main__":
    main()
