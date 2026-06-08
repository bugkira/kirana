"""Aggregate FMR metrics from fmr_results.json (direct + bootstrap).

Полный набор: для каждой доли метки — micro (по фактам) и macro (среднее по кейсам);
прямые оценки + bootstrap case-level + bootstrap fact-level IID.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

JsonDict = dict[str, Any]
LABELS = ("entailment", "neutral", "contradiction")
Aggregation = Literal["micro", "macro"]


@dataclass(frozen=True)
class RateMetricSpec:
    id: str
    label: str
    micro_key: str
    macro_key: str
    case_attr: str
    micro_fn: Callable[["CaseRecord"], float]
    macro_fn: Callable[["CaseRecord"], float]


RATE_METRICS: tuple[RateMetricSpec, ...] = (
    RateMetricSpec(
        id="fmr",
        label="FMR (entailment)",
        micro_key="micro_fmr",
        macro_key="macro_fmr",
        case_attr="fmr",
        micro_fn=lambda c: c.entailment / c.total_facts,
        macro_fn=lambda c: c.fmr,
    ),
    RateMetricSpec(
        id="entailment",
        label="entailment rate",
        micro_key="micro_entailment_rate",
        macro_key="macro_entailment_rate",
        case_attr="fmr",
        micro_fn=lambda c: c.entailment / c.total_facts,
        macro_fn=lambda c: c.fmr,
    ),
    RateMetricSpec(
        id="neutral",
        label="neutral rate",
        micro_key="micro_neutral_rate",
        macro_key="macro_neutral_rate",
        case_attr="neutral_rate",
        micro_fn=lambda c: c.neutral / c.total_facts,
        macro_fn=lambda c: c.neutral_rate,
    ),
    RateMetricSpec(
        id="contradiction",
        label="contradiction rate",
        micro_key="micro_contradiction_rate",
        macro_key="macro_contradiction_rate",
        case_attr="contradiction_rate",
        micro_fn=lambda c: c.contradiction / c.total_facts,
        macro_fn=lambda c: c.contradiction_rate,
    ),
    RateMetricSpec(
        id="positive_neutral",
        label="positive+neutral (no contradiction)",
        micro_key="micro_positive_neutral_rate",
        macro_key="macro_positive_neutral_rate",
        case_attr="positive_neutral_rate",
        micro_fn=lambda c: (c.entailment + c.neutral) / c.total_facts,
        macro_fn=lambda c: c.positive_neutral_rate,
    ),
)

# fmr и entailment — одна величина; в сводной таблице оставляем оба id для совместимости,
# в «канонической» матрице используем только уникальные micro_key.
CANONICAL_METRIC_IDS = ("fmr", "neutral", "contradiction", "positive_neutral")


@dataclass(frozen=True)
class CaseRecord:
    test_name: str
    product: str
    total_facts: int
    entailment: int
    neutral: int
    contradiction: int
    fmr: float
    neutral_rate: float
    contradiction_rate: float
    positive_neutral_rate: float


def _load_json(path: Path) -> JsonDict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    if f == c:
        return xs[f]
    return xs[f] * (c - k) + xs[c] * (k - f)


def _case_records(rows: list[JsonDict]) -> list[CaseRecord]:
    out: list[CaseRecord] = []
    for row in rows:
        score = row.get("score")
        if not isinstance(score, dict):
            continue
        fmr = score.get("fmr")
        if not isinstance(fmr, int | float):
            continue
        total = int(score.get("total_facts") or 0)
        if total <= 0:
            continue
        ent = int(score.get("entailment") or 0)
        neu = int(score.get("neutral") or 0)
        out.append(
            CaseRecord(
                test_name=str(row.get("test_name") or ""),
                product=str(row.get("product") or "unknown"),
                total_facts=total,
                entailment=ent,
                neutral=neu,
                contradiction=int(score.get("contradiction") or 0),
                fmr=float(fmr),
                neutral_rate=float(score.get("neutral_rate") or 0.0),
                contradiction_rate=float(score.get("contradiction_rate") or 0.0),
                positive_neutral_rate=(ent + neu) / total,
            ),
        )
    return out


def _micro_value(cases: list[CaseRecord], spec: RateMetricSpec) -> float | None:
    total_facts = sum(c.total_facts for c in cases)
    if not total_facts:
        return None
    if spec.id in ("fmr", "entailment"):
        return sum(c.entailment for c in cases) / total_facts
    if spec.id == "neutral":
        return sum(c.neutral for c in cases) / total_facts
    if spec.id == "contradiction":
        return sum(c.contradiction for c in cases) / total_facts
    return sum(c.entailment + c.neutral for c in cases) / total_facts


def _macro_value(cases: list[CaseRecord], spec: RateMetricSpec) -> float | None:
    if not cases:
        return None
    return statistics.fmean(spec.macro_fn(c) for c in cases)


def _median_case_value(cases: list[CaseRecord], spec: RateMetricSpec) -> float | None:
    if not cases:
        return None
    return statistics.median(spec.macro_fn(c) for c in cases)


def _all_rates(cases: list[CaseRecord]) -> dict[str, float | None]:
    flat: dict[str, float | None] = {}
    for spec in RATE_METRICS:
        flat[spec.micro_key] = _micro_value(cases, spec)
        flat[spec.macro_key] = _macro_value(cases, spec)
    return flat


def _rates_block(cases: list[CaseRecord]) -> JsonDict:
    total_facts = sum(c.total_facts for c in cases)
    label_counts = {label: 0 for label in LABELS}
    for case in cases:
        label_counts["entailment"] += case.entailment
        label_counts["neutral"] += case.neutral
        label_counts["contradiction"] += case.contradiction

    by_metric: JsonDict = {}
    for spec in RATE_METRICS:
        if spec.id not in CANONICAL_METRIC_IDS:
            continue
        case_values = [spec.macro_fn(c) for c in cases]
        by_metric[spec.id] = {
            "label": spec.label,
            "micro": _micro_value(cases, spec),
            "macro": _macro_value(cases, spec),
            "median_case": _median_case_value(cases, spec),
            "case_distribution": _distribution(case_values),
        }

    return {
        "total_facts": total_facts,
        "label_counts": label_counts,
        "label_rates_micro": {
            k: (label_counts[k] / total_facts if total_facts else None) for k in LABELS
        },
        "by_metric": by_metric,
    }


def _distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p10": _pct(values, 0.10),
        "p25": _pct(values, 0.25),
        "p75": _pct(values, 0.75),
        "p90": _pct(values, 0.90),
    }


def _case_counts(cases: list[CaseRecord]) -> JsonDict:
    fmr_values = [c.fmr for c in cases]
    pn_values = [c.positive_neutral_rate for c in cases]
    return {
        "perfect_cases_fmr_eq_1": sum(1 for v in fmr_values if v >= 1.0 - 1e-9),
        "zero_cases_fmr_eq_0": sum(1 for v in fmr_values if v <= 1e-9),
        "perfect_cases_positive_neutral_eq_1": sum(1 for v in pn_values if v >= 1.0 - 1e-9),
        "cases_with_any_contradiction": sum(1 for c in cases if c.contradiction > 0),
        "cases_with_all_neutral": sum(
            1 for c in cases if c.entailment == 0 and c.contradiction == 0 and c.total_facts > 0
        ),
        "cases_with_any_neutral": sum(1 for c in cases if c.neutral > 0),
        "cases_with_zero_entailment": sum(1 for c in cases if c.entailment == 0),
    }


def _direct_summary(cases: list[CaseRecord], *, all_rows: int) -> JsonDict:
    rates = _rates_block(cases)
    flat = _all_rates(cases)
    return {
        "processed_cases": all_rows,
        "scored_cases": len(cases),
        "unscored_cases": all_rows - len(cases),
        "facts_per_case": _distribution([float(c.total_facts) for c in cases]),
        "rates": rates,
        "case_counts": _case_counts(cases),
        **flat,
        **{f"case_{spec.case_attr}_distribution": rates["by_metric"][spec.id]["case_distribution"]
           for spec in RATE_METRICS
           if spec.id in CANONICAL_METRIC_IDS},
    }


def _group_by_product(cases: list[CaseRecord]) -> dict[str, list[CaseRecord]]:
    groups: dict[str, list[CaseRecord]] = {}
    for case in cases:
        groups.setdefault(case.product, []).append(case)
    return dict(sorted(groups.items()))


def _bootstrap_ci(samples: np.ndarray, *, alpha: float = 0.05) -> dict[str, float]:
    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0
    return {
        "mean": float(np.mean(samples)),
        "std": float(np.std(samples, ddof=0)),
        "ci_low": float(np.quantile(samples, lo_q)),
        "ci_high": float(np.quantile(samples, hi_q)),
    }


def _spec_by_id(metric_id: str) -> RateMetricSpec:
    for spec in RATE_METRICS:
        if spec.id == metric_id:
            return spec
    raise KeyError(metric_id)


def _bootstrap_case_level(
    cases: list[CaseRecord],
    *,
    iters: int,
    seed: int,
    alpha: float,
) -> JsonDict:
    n = len(cases)
    if n == 0:
        return {"n_cases": 0, "iters": iters, "metrics": {}}

    rng = np.random.default_rng(seed)
    indices = np.arange(n)

    collectors: dict[str, list[float]] = {}
    for spec in RATE_METRICS:
        if spec.id not in CANONICAL_METRIC_IDS:
            continue
        collectors[f"micro_{spec.id}"] = []
        collectors[f"macro_{spec.id}"] = []
        collectors[f"median_case_{spec.id}"] = []

    collectors["perfect_case_fmr_rate"] = []
    collectors["zero_case_fmr_rate"] = []
    collectors["perfect_case_positive_neutral_rate"] = []
    collectors["any_contradiction_case_rate"] = []

    for _ in range(iters):
        sample = [cases[int(i)] for i in rng.choice(indices, size=n, replace=True)]
        for spec in RATE_METRICS:
            if spec.id not in CANONICAL_METRIC_IDS:
                continue
            micro = _micro_value(sample, spec)
            macro = _macro_value(sample, spec)
            collectors[f"micro_{spec.id}"].append(float(micro or 0.0))
            collectors[f"macro_{spec.id}"].append(float(macro or 0.0))
            collectors[f"median_case_{spec.id}"].append(float(_median_case_value(sample, spec) or 0.0))

        fmr_values = [c.fmr for c in sample]
        pn_values = [c.positive_neutral_rate for c in sample]
        collectors["perfect_case_fmr_rate"].append(sum(1 for v in fmr_values if v >= 1.0 - 1e-9) / n)
        collectors["zero_case_fmr_rate"].append(sum(1 for v in fmr_values if v <= 1e-9) / n)
        collectors["perfect_case_positive_neutral_rate"].append(
            sum(1 for v in pn_values if v >= 1.0 - 1e-9) / n,
        )
        collectors["any_contradiction_case_rate"].append(
            sum(1 for c in sample if c.contradiction > 0) / n,
        )

    metrics = {name: _bootstrap_ci(np.array(vals), alpha=alpha) for name, vals in collectors.items()}
    return {
        "method": "resample_cases_with_replacement",
        "n_cases": n,
        "iters": iters,
        "seed": seed,
        "alpha": alpha,
        "ci_percent": (1.0 - alpha) * 100.0,
        "metrics": metrics,
    }


def _bootstrap_fact_level(
    cases: list[CaseRecord],
    *,
    iters: int,
    seed: int,
    alpha: float,
) -> JsonDict:
    """IID bootstrap over facts (без кластеризации по вопросам)."""
    labels: list[int] = []
    for case in cases:
        labels.extend([1] * case.entailment + [0] * case.neutral + [2] * case.contradiction)
    n = len(labels)
    if n == 0:
        return {"n_facts": 0, "iters": iters, "metrics": {}}

    arr = np.array(labels, dtype=np.int8)
    rng = np.random.default_rng(seed)

    collectors = {
        "micro_fmr": [],
        "micro_entailment": [],
        "micro_neutral": [],
        "micro_contradiction": [],
        "micro_positive_neutral": [],
    }

    for _ in range(iters):
        sample = arr[rng.integers(0, n, size=n)]
        ent = int(np.sum(sample == 1))
        neu = int(np.sum(sample == 0))
        con = int(np.sum(sample == 2))
        collectors["micro_fmr"].append(ent / n)
        collectors["micro_entailment"].append(ent / n)
        collectors["micro_neutral"].append(neu / n)
        collectors["micro_contradiction"].append(con / n)
        collectors["micro_positive_neutral"].append((ent + neu) / n)

    metrics = {name: _bootstrap_ci(np.array(vals), alpha=alpha) for name, vals in collectors.items()}
    return {
        "method": "resample_facts_iid",
        "n_facts": n,
        "iters": iters,
        "seed": seed,
        "alpha": alpha,
        "ci_percent": (1.0 - alpha) * 100.0,
        "metrics": metrics,
    }


def _lookup_bootstrap(
    boot: JsonDict | None,
    metric_id: str,
    aggregation: Aggregation,
) -> dict[str, float] | None:
    if not boot:
        return None
    metrics = boot.get("metrics")
    if not isinstance(metrics, dict):
        return None
    key = f"{aggregation}_{metric_id}"
    block = metrics.get(key)
    return block if isinstance(block, dict) else None


def _lookup_fact_bootstrap(
    boot: JsonDict | None,
    metric_id: str,
) -> dict[str, float] | None:
    if not boot:
        return None
    metrics = boot.get("metrics")
    if not isinstance(metrics, dict):
        return None
    key = f"micro_{metric_id}" if metric_id != "fmr" else "micro_fmr"
    block = metrics.get(key)
    return block if isinstance(block, dict) else None


def _build_metrics_matrix(
    *,
    scope: str,
    direct: JsonDict,
    case_boot: JsonDict | None,
    fact_boot: JsonDict | None,
) -> list[JsonDict]:
    rates = direct.get("rates") or {}
    by_metric = rates.get("by_metric") or {}
    rows: list[JsonDict] = []

    for metric_id in CANONICAL_METRIC_IDS:
        spec = _spec_by_id(metric_id)
        block = by_metric.get(metric_id) or {}
        for agg in ("micro", "macro"):
            direct_val = block.get(agg)
            row: JsonDict = {
                "scope": scope,
                "metric_id": metric_id,
                "metric_label": spec.label,
                "aggregation": agg,
                "direct": direct_val,
            }
            boot_block = _lookup_bootstrap(case_boot, metric_id, agg)  # type: ignore[arg-type]
            if boot_block:
                row["bootstrap_case"] = boot_block
            if agg == "micro":
                fact_block = _lookup_fact_bootstrap(fact_boot, metric_id)
                if fact_block:
                    row["bootstrap_fact_iid"] = fact_block
            rows.append(row)

        median = block.get("median_case")
        row_med: JsonDict = {
            "scope": scope,
            "metric_id": metric_id,
            "metric_label": spec.label,
            "aggregation": "median_case",
            "direct": median,
        }
        med_boot = _lookup_bootstrap(case_boot, metric_id, "median_case")  # type: ignore[arg-type]
        if med_boot:
            row_med["bootstrap_case"] = med_boot
        rows.append(row_med)

    return rows


def _fmt_num(value: Any, *, width: int = 10) -> str:
    if isinstance(value, int | float):
        return f"{value:>{width}.4f}"
    return f"{'n/a':>{width}}"


def _print_metrics_table(title: str, rows: list[JsonDict], *, ci_pct: float) -> None:
    print(title)
    header = (
        f"{'metric':<22} {'agg':<12} {'direct':>8} "
        f"{'case_CI_lo':>10} {'case_CI_hi':>10} {'fact_CI_lo':>10} {'fact_CI_hi':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        case_boot = row.get("bootstrap_case") or {}
        fact_boot = row.get("bootstrap_fact_iid") or {}
        print(
            f"{row.get('metric_id', ''):<22} "
            f"{row.get('aggregation', ''):<12} "
            f"{_fmt_num(row.get('direct'), width=8)} "
            f"{_fmt_num(case_boot.get('ci_low'))} "
            f"{_fmt_num(case_boot.get('ci_high'))} "
            f"{_fmt_num(fact_boot.get('ci_low'))} "
            f"{_fmt_num(fact_boot.get('ci_high'))}",
        )
    print(f"(case bootstrap: {ci_pct:.0f}% CI; fact column — IID micro only)")
    print()


def _print_report(payload: JsonDict) -> None:
    meta = payload.get("meta") or {}
    direct = payload.get("direct") or {}
    bootstrap = payload.get("bootstrap") or {}
    matrix = payload.get("metrics_matrix") or []

    print("=== FMR statistics (full) ===")
    print(f"input: {meta.get('input_path')}")
    print(f"cases: {direct.get('scored_cases')} scored / {direct.get('processed_cases')} total")
    rates = direct.get("rates") or {}
    print(f"facts: {rates.get('total_facts')}")
    print(f"labels: {rates.get('label_counts')}")
    print()

    case_boot = bootstrap.get("case_level") or {}
    fact_boot = bootstrap.get("fact_level_iid") or {}
    ci_pct = case_boot.get("ci_percent", 95)
    overall_rows = [r for r in matrix if r.get("scope") == "overall"]
    _print_metrics_table("Overall rates (micro / macro / median):", overall_rows, ci_pct=ci_pct)

    counts = direct.get("case_counts") or {}
    print("Case counts:")
    for key, val in counts.items():
        print(f"  {key}: {val}")
    print()

    by_product = payload.get("by_product") or {}
    if by_product:
        print("By product (micro / macro):")
        for product, block in by_product.items():
            rb = (block.get("rates") or {}).get("by_metric") or {}
            fmr = rb.get("fmr") or {}
            pn = rb.get("positive_neutral") or {}
            print(
                f"  {product}: n={block.get('scored_cases')} "
                f"fmr micro={fmr.get('micro'):.4f} macro={fmr.get('macro'):.4f} | "
                f"pos+neu micro={pn.get('micro'):.4f} macro={pn.get('macro'):.4f}",
            )
        print()

    by_product_matrix = payload.get("by_product_metrics_matrix") or {}
    for product, rows in by_product_matrix.items():
        _print_metrics_table(f"Product: {product}", rows, ci_pct=ci_pct)


def build_stats(
    payload: JsonDict,
    *,
    bootstrap_iters: int,
    bootstrap_seed: int,
    bootstrap_alpha: float,
    include_fact_bootstrap: bool,
    min_product_bootstrap_cases: int,
) -> JsonDict:
    rows = [row for row in payload.get("results", []) if isinstance(row, dict)]
    cases = _case_records(rows)

    direct = _direct_summary(cases, all_rows=len(rows))
    by_product_direct = {
        product: _direct_summary(group, all_rows=len(group))
        for product, group in _group_by_product(cases).items()
    }

    case_boot = _bootstrap_case_level(
        cases,
        iters=bootstrap_iters,
        seed=bootstrap_seed,
        alpha=bootstrap_alpha,
    )
    bootstrap: JsonDict = {"case_level": case_boot}
    fact_boot: JsonDict | None = None
    if include_fact_bootstrap:
        fact_boot = _bootstrap_fact_level(
            cases,
            iters=bootstrap_iters,
            seed=bootstrap_seed + 1,
            alpha=bootstrap_alpha,
        )
        bootstrap["fact_level_iid"] = fact_boot

    metrics_matrix = _build_metrics_matrix(
        scope="overall",
        direct=direct,
        case_boot=case_boot,
        fact_boot=fact_boot,
    )

    by_product_bootstrap: JsonDict = {}
    by_product_matrix: JsonDict = {}
    for product, group in _group_by_product(cases).items():
        prod_boot = _bootstrap_case_level(
            group,
            iters=bootstrap_iters,
            seed=bootstrap_seed + abs(hash(product)) % 10_000,
            alpha=bootstrap_alpha,
        )
        if len(group) >= min_product_bootstrap_cases:
            by_product_bootstrap[product] = prod_boot
        by_product_matrix[product] = _build_metrics_matrix(
            scope=product,
            direct=by_product_direct[product],
            case_boot=prod_boot if len(group) >= min_product_bootstrap_cases else None,
            fact_boot=None,
        )

    return {
        "meta": {
            "input_path": payload.get("input_path"),
            "timestamp": payload.get("timestamp"),
            "fact_model": payload.get("fact_model"),
            "judge_model": payload.get("judge_model"),
            "reasoning_effort": payload.get("reasoning_effort"),
            "prompt_version": payload.get("prompt_version"),
            "bootstrap_iters": bootstrap_iters,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_alpha": bootstrap_alpha,
            "metric_ids": list(CANONICAL_METRIC_IDS),
            "aggregations": ["micro", "macro", "median_case"],
            "notes": {
                "micro": "pool all facts: sum(label) / sum(total_facts)",
                "macro": "mean per-case rate",
                "median_case": "median of per-case rates",
                "positive_neutral": "(entailment + neutral) / total_facts = 1 - contradiction_rate",
                "bootstrap_case": "resample cases with replacement (cluster bootstrap for micro)",
                "bootstrap_fact_iid": "resample facts independently (micro only)",
            },
        },
        "direct": direct,
        "by_product": by_product_direct,
        "bootstrap": bootstrap,
        "by_product_bootstrap": by_product_bootstrap,
        "metrics_matrix": metrics_matrix,
        "by_product_metrics_matrix": by_product_matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(
            "autonomous_eval/fmr_eval_all_gpt_oss_120b_medium_prompt_v3_v3/fmr_results.json",
        ),
        help="Path to fmr_results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write JSON report (default: <input_dir>/fmr_stats.json)",
    )
    parser.add_argument("--bootstrap-iters", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--bootstrap-alpha",
        type=float,
        default=0.05,
        help="Two-sided alpha for percentile CI (default 0.05 -> 95%% CI)",
    )
    parser.add_argument(
        "--no-fact-bootstrap",
        action="store_true",
        help="Skip IID fact-level bootstrap",
    )
    parser.add_argument(
        "--min-product-bootstrap-cases",
        type=int,
        default=20,
        help="Min cases per product for product-level bootstrap in matrix",
    )
    parser.add_argument("--quiet", action="store_true", help="Do not print human-readable report")
    args = parser.parse_args()

    input_path = args.input.resolve()
    payload = _load_json(input_path)
    report = build_stats(
        payload,
        bootstrap_iters=args.bootstrap_iters,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_alpha=args.bootstrap_alpha,
        include_fact_bootstrap=not args.no_fact_bootstrap,
        min_product_bootstrap_cases=args.min_product_bootstrap_cases,
    )
    report["meta"]["input_path"] = str(input_path)

    out_path = args.out or input_path.parent / "fmr_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        _print_report(report)
        print(f"JSON saved: {out_path}")


if __name__ == "__main__":
    main()
