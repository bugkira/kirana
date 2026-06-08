"""Offline learning of per-source weights (and optional RRF offset) for hybrid fusion.

Uses existing artifacts only — no LLM / retrieval API calls:
  - vector/text ranked lists: search_ablation_eval_v1/{vector,text}_outputs/
  - NDCG relevance labels + gold: retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg_rrf.json

Fusion: score(c) = sum_i w_i / (offset + rank_i(c))  over legs where c appears.
Baseline: w_vector = w_text = 1, offset = 60 (kirana.rag.retriever.RRF_K).

Train/test split: per book (source_id), n_train questions (default 20), rest held out.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

DEFAULT_RRF_K = 60
LEG_NAMES = ("vector", "text")
K_METRICS = (1, 3, 5, 10, 20)


@dataclass
class CaseData:
    case_id: str
    source_id: str
    gold_chunk_id: str
    rank_maps: list[dict[str, int]]
    relevance_by_chunk: dict[str, int]


@dataclass
class Split:
    source_id: str
    train: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)


def _gain_linear(rel: int) -> float:
    return float(rel)


def _dcg_at_k(rels: list[int], k: int) -> float:
    return sum(_gain_linear(rel) / math.log2(i + 2) for i, rel in enumerate(rels[:k]))


def ndcg_at_k(rels: list[int], k: int) -> float:
    if not rels:
        return 0.0
    dcg = _dcg_at_k(rels, k)
    ideal = _dcg_at_k(sorted(rels, reverse=True), k)
    return dcg / ideal if ideal > 0 else 0.0


def _hr(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def _mrr(rank: int | None, k: int) -> float:
    return (1.0 / rank) if rank is not None and rank <= k else 0.0


def _rank_of_gold(order: list[str], gold_chunk_id: str) -> int | None:
    for idx, cid in enumerate(order, start=1):
        if cid == gold_chunk_id:
            return idx
    return None


def weighted_rrf_fuse(
    rank_maps: list[dict[str, int]],
    *,
    weights: np.ndarray,
    offset: float,
) -> list[str]:
    all_ids: set[str] = set()
    for rm in rank_maps:
        all_ids |= set(rm.keys())
    if not all_ids:
        return []

    scored: list[tuple[str, float]] = []
    for chunk_id in all_ids:
        score = 0.0
        for leg_idx, rm in enumerate(rank_maps):
            if chunk_id in rm:
                score += float(weights[leg_idx]) / (offset + rm[chunk_id])
        scored.append((chunk_id, score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [cid for cid, _ in scored]


def _relevances_for_order(order: list[str], relevance_by_chunk: dict[str, int], k: int) -> list[int]:
    return [int(relevance_by_chunk.get(cid, 0)) for cid in order[:k]]


def evaluate_weights(
    cases: list[CaseData],
    *,
    weights: np.ndarray,
    offset: float,
    k_max: int = 20,
) -> dict[str, Any]:
    ranks_gold: list[int | None] = []
    ndcg10: list[float] = []
    hr: dict[int, list[float]] = {k: [] for k in K_METRICS}
    mrr: dict[int, list[float]] = {k: [] for k in K_METRICS}

    for case in cases:
        order = weighted_rrf_fuse(case.rank_maps, weights=weights, offset=offset)
        rank = _rank_of_gold(order, case.gold_chunk_id)
        ranks_gold.append(rank)
        rels = _relevances_for_order(order, case.relevance_by_chunk, k_max)
        ndcg10.append(ndcg_at_k(rels, min(10, len(rels) or 10)))
        for k in K_METRICS:
            hr[k].append(_hr(rank, k))
            mrr[k].append(_mrr(rank, k))

    n = len(cases)
    return {
        "n": n,
        "ndcg_at_10": sum(ndcg10) / n if n else 0.0,
        **{f"hr_at_{k}": sum(hr[k]) / n if n else 0.0 for k in K_METRICS},
        **{f"mrr_at_{k}": sum(mrr[k]) / n if n else 0.0 for k in K_METRICS},
        "mean_gold_rank_hits": (
            sum(rank for rank in ranks_gold if rank is not None) / sum(1 for r in ranks_gold if r is not None)
            if any(r is not None for r in ranks_gold)
            else None
        ),
    }


def _load_rank_map(path: Path) -> dict[str, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("results") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        msg = f"{path}: expected results list"
        raise TypeError(msg)
    ranks: dict[str, int] = {}
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        cid = str(row.get("chunk_id") or "").strip()
        if not cid:
            meta = row.get("metadata")
            if isinstance(meta, dict):
                cid = str(meta.get("chunk_id") or "").strip()
        if cid and cid not in ranks:
            ranks[cid] = idx
    return ranks


def _load_cases(
    *,
    ablation_dir: Path,
    ndcg_path: Path,
) -> dict[str, CaseData]:
    ndcg_rows = json.loads(ndcg_path.read_text(encoding="utf-8"))
    results = ndcg_rows["results"] if isinstance(ndcg_rows, dict) else ndcg_rows
    by_case: dict[str, CaseData] = {}

    for row in results:
        meta = row.get("additional_metadata") or {}
        case_id = str(meta.get("case_id") or "")
        if not case_id:
            continue
        frc = meta.get("full_retrieval_context") or []
        metric = (row.get("metrics") or {}).get("NDCG Scores") or {}
        rels = metric.get("relevance_scores") or []
        if not isinstance(frc, list) or not isinstance(rels, list):
            continue
        relevance_by_chunk: dict[str, int] = {}
        for chunk_row, rel in zip(frc, rels, strict=False):
            if not isinstance(chunk_row, dict):
                continue
            cid = str(chunk_row.get("chunk_id") or "").strip()
            if cid:
                relevance_by_chunk[cid] = int(rel)

        vector_files = list((ablation_dir / "vector_outputs").glob(f"*_{case_id}.json"))
        text_files = list((ablation_dir / "text_outputs").glob(f"*_{case_id}.json"))
        if not vector_files or not text_files:
            continue
        rank_maps = [
            _load_rank_map(vector_files[0]),
            _load_rank_map(text_files[0]),
        ]
        by_case[case_id] = CaseData(
            case_id=case_id,
            source_id=str(meta.get("source_id") or ""),
            gold_chunk_id=str(meta.get("ground_truth_chunk_id") or ""),
            rank_maps=rank_maps,
            relevance_by_chunk=relevance_by_chunk,
        )
    return by_case


def _split_by_source(
    cases: dict[str, CaseData],
    *,
    n_train: int,
    seed: int,
) -> tuple[list[Split], list[str]]:
    by_source: dict[str, list[str]] = {}
    for case_id, case in cases.items():
        by_source.setdefault(case.source_id, []).append(case_id)

    splits: list[Split] = []
    skipped_sources: list[str] = []
    for source_id in sorted(by_source):
        ids = sorted(by_source[source_id])
        if len(ids) < n_train + 1:
            skipped_sources.append(source_id)
            continue
        rng = random.Random(seed)  # noqa: S311
        shuffled = list(ids)
        rng.shuffle(shuffled)
        splits.append(
            Split(
                source_id=source_id,
                train=shuffled[:n_train],
                test=shuffled[n_train:],
            ),
        )
    return splits, skipped_sources


def _objective_value(metrics: dict[str, Any], objective: str) -> float:
    if objective == "ndcg":
        return float(metrics["ndcg_at_10"])
    if objective == "hr10":
        return float(metrics["hr_at_10"])
    if objective == "mrr10":
        return float(metrics["mrr_at_10"])
    if objective == "combined":
        return float(metrics["ndcg_at_10"]) + 0.25 * float(metrics["hr_at_10"]) + 0.25 * float(metrics["mrr_at_10"])
    msg = f"unknown objective: {objective}"
    raise ValueError(msg)


def _train_objective(
    x: np.ndarray,
    *,
    train_cases: list[CaseData],
    fix_offset: bool,
    objective: str,
) -> float:
    # x = [log_w_vector, log_w_text] or [log_w_vector, log_w_text, log_offset_shift]
    w = np.exp(x[:2])
    offset = DEFAULT_RRF_K if fix_offset else float(np.clip(np.exp(x[2]), 1.0, 200.0))
    metrics = evaluate_weights(train_cases, weights=w, offset=offset)
    return -_objective_value(metrics, objective)


def _grid_search_train(
    train_cases: list[CaseData],
    *,
    objective: str,
    offset: float,
    n_grid: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Coarse grid over w_text with w_vector=1 (scale-invariant for RRF)."""
    best_w: np.ndarray | None = None
    best_val = -1.0
    best_metrics: dict[str, Any] = {}
    for w_text in np.linspace(0.05, 8.0, n_grid):
        w = np.array([1.0, float(w_text)])
        metrics = evaluate_weights(train_cases, weights=w, offset=offset)
        val = _objective_value(metrics, objective)
        if val > best_val:
            best_val = val
            best_w = w
            best_metrics = metrics
    assert best_w is not None
    return best_w, best_val, best_metrics


def _fit_weights(
    train_cases: list[CaseData],
    *,
    fix_offset: bool,
    objective: str,
    optimizer: str,
    grid_points: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    baseline_w = np.ones(2, dtype=float)
    baseline_offset = float(DEFAULT_RRF_K)
    baseline_metrics = evaluate_weights(train_cases, weights=baseline_w, offset=baseline_offset)

    if optimizer == "grid":
        offset = baseline_offset
        w, _best_val, train_metrics = _grid_search_train(
            train_cases,
            objective=objective,
            offset=offset,
            n_grid=grid_points,
        )
        return w, offset, {
            "optimizer": "grid",
            "objective": objective,
            "baseline_train": baseline_metrics,
            "learned_train": train_metrics,
        }

    x0 = np.zeros(2 if fix_offset else 3)
    bounds = [(-3.0, 3.0)] * 2
    if not fix_offset:
        x0 = np.array([0.0, 0.0, math.log(DEFAULT_RRF_K)])
        bounds.append((math.log(1.0), math.log(200.0)))

    opt_fn = partial(
        _train_objective,
        train_cases=train_cases,
        fix_offset=fix_offset,
        objective=objective,
    )
    result = minimize(
        opt_fn,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500},
    )

    w = np.exp(result.x[:2])
    offset = baseline_offset if fix_offset else float(np.clip(np.exp(result.x[2]), 1.0, 200.0))
    train_metrics = evaluate_weights(train_cases, weights=w, offset=offset)
    return w, offset, {
        "optimizer": "lbfgs",
        "objective": objective,
        "success": bool(result.success),
        "message": str(result.message),
        "nit": int(result.nit),
        "baseline_train": baseline_metrics,
        "learned_train": train_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=Path("autonomous_eval/search_ablation_eval_v1"),
    )
    parser.add_argument(
        "--ndcg-json",
        type=Path,
        default=Path("autonomous_eval/retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg_rrf.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("autonomous_eval/weighted_rrf_learning_v1/results"),
    )
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learn-offset", action="store_true", help="Also fit RRF offset (default: fixed at 60)")
    parser.add_argument(
        "--objective",
        choices=("ndcg", "hr10", "mrr10", "combined"),
        default="ndcg",
        help="Train objective on the 20-per-book sample",
    )
    parser.add_argument(
        "--optimizer",
        choices=("lbfgs", "grid"),
        default="lbfgs",
        help="lbfgs: smooth opt on log-weights; grid: w_text in [0.05,8] with w_vector=1",
    )
    parser.add_argument("--grid-points", type=int, default=80)
    args = parser.parse_args()

    cases = _load_cases(ablation_dir=args.ablation_dir, ndcg_path=args.ndcg_json)
    splits, skipped = _split_by_source(cases, n_train=args.n_train, seed=args.seed)

    train_ids = [cid for sp in splits for cid in sp.train]
    test_ids = [cid for sp in splits for cid in sp.test]
    train_cases = [cases[cid] for cid in train_ids]
    test_cases = [cases[cid] for cid in test_ids]

    w, offset, fit_info = _fit_weights(
        train_cases,
        fix_offset=not args.learn_offset,
        objective=args.objective,
        optimizer=args.optimizer,
        grid_points=args.grid_points,
    )
    baseline_w = np.ones(2)

    test_baseline = evaluate_weights(test_cases, weights=baseline_w, offset=float(DEFAULT_RRF_K))
    test_learned = evaluate_weights(test_cases, weights=w, offset=offset)
    train_learned = evaluate_weights(train_cases, weights=w, offset=offset)

    def _delta(learned: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
        return float(learned[key]) - float(baseline[key])

    report = {
        "config": {
            "ablation_dir": str(args.ablation_dir),
            "ndcg_json": str(args.ndcg_json),
            "n_train_per_book": args.n_train,
            "seed": args.seed,
            "learn_offset": args.learn_offset,
            "objective": args.objective,
            "optimizer": args.optimizer,
            "legs": list(LEG_NAMES),
            "note": (
                "Per-leg lists are top-k from search_ablation (top_k=10). "
                "Chunks outside both lists cannot enter fused ranking offline."
            ),
        },
        "learned": {
            "w_vector": float(w[0]),
            "w_text": float(w[1]),
            "offset": offset,
            "w_vector_normalized": float(w[0] / (w[0] + w[1])) if (w[0] + w[1]) > 0 else 0.5,
        },
        "baseline": {"w_vector": 1.0, "w_text": 1.0, "offset": DEFAULT_RRF_K},
        "split": {
            "sources": [
                {
                    "source_id": sp.source_id,
                    "train_n": len(sp.train),
                    "test_n": len(sp.test),
                    "train_case_ids": sp.train,
                    "test_case_ids": sp.test,
                }
                for sp in splits
            ],
            "skipped_sources": skipped,
            "train_total": len(train_ids),
            "test_total": len(test_ids),
        },
        "fit": fit_info,
        "metrics": {
            "train_learned": train_learned,
            "test_baseline_rrf": test_baseline,
            "test_learned": test_learned,
            "test_delta": {
                "ndcg_at_10": _delta(test_learned, test_baseline, "ndcg_at_10"),
                **{f"hr_at_{k}": _delta(test_learned, test_baseline, f"hr_at_{k}") for k in K_METRICS},
                **{f"mrr_at_{k}": _delta(test_learned, test_baseline, f"mrr_at_{k}") for k in K_METRICS},
            },
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "weighted_rrf_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Weighted RRF offline learning",
        "",
        f"- Train: {len(train_ids)} questions ({args.n_train} per book)",
        f"- Test: {len(test_ids)} questions (hold-out per book)",
        "",
        "## Learned parameters",
        f"- w_vector = {w[0]:.4f}, w_text = {w[1]:.4f}, offset = {offset:.2f}",
        "",
        "## Test set (hold-out)",
        "| metric | baseline RRF | weighted | delta |",
        "|--------|--------------|----------|-------|",
    ]
    for key in ("ndcg_at_10", "hr_at_1", "hr_at_3", "hr_at_10", "mrr_at_10"):
        b = test_baseline[key]
        l = test_learned[key]
        lines.append(f"| {key} | {b:.4f} | {l:.4f} | {l - b:+.4f} |")
    (args.out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report["learned"], ensure_ascii=False, indent=2))
    print("test_delta", json.dumps(report["metrics"]["test_delta"], ensure_ascii=False, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
