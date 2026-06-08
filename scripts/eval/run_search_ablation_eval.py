"""Evaluate vector-only, text-only, and RRF search strategies."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from autonomous_eval.run_kirana_retrieval_eval import (  # noqa: E402
    _build_retriever,
    _close_retriever,
    _load_dotenv_if_present,
)
from kirana.core.cache import close_cache, init_cache  # noqa: E402
from kirana.rag.retriever import _resolve_chunk_text_for_candidate  # noqa: E402
from kirana.rag.text_enrichment import fetch_chunk_texts_bulk  # noqa: E402

if TYPE_CHECKING:
    from uuid import UUID

PRODUCTS = ("vector", "text", "rrf")
K_VALUES = tuple(range(1, 11))


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    source_id: str
    question: str
    gold_chunk_id: str
    dataset_file: str


def _load_cases(dataset_dir: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for path in sorted(dataset_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            msg = f"{path}: expected JSON array"
            raise TypeError(msg)
        for row in raw:
            if not isinstance(row, dict):
                continue
            gold = str(row.get("gold_chunk_id") or "").strip()
            if not gold:
                continue
            cases.append(
                EvalCase(
                    case_id=str(row["case_id"]),
                    source_id=str(row["source_id"]),
                    question=str(row["question"]),
                    gold_chunk_id=gold,
                    dataset_file=path.name,
                ),
            )
    return cases


def _select_cases(cases: list[EvalCase], *, limit: int | None, min_source_cases: int, seed: int) -> list[EvalCase]:
    by_source: dict[str, list[EvalCase]] = defaultdict(list)
    for case in cases:
        by_source[case.source_id].append(case)
    filtered_sources = {
        source_id: source_cases
        for source_id, source_cases in by_source.items()
        if len(source_cases) >= min_source_cases
    }
    selected = [case for source_id in sorted(filtered_sources) for case in filtered_sources[source_id]]
    if limit is None or len(selected) <= limit:
        return selected

    rng = random.Random(seed)  # noqa: S311 - deterministic sampling for reproducible evaluation.
    sampled: list[EvalCase] = []
    sources = sorted(filtered_sources)
    base_quota = max(1, limit // len(sources))
    for source_id in sources:
        source_cases = list(filtered_sources[source_id])
        rng.shuffle(source_cases)
        sampled.extend(source_cases[:base_quota])
    if len(sampled) < limit:
        sampled_ids = {case.case_id for case in sampled}
        rest = [case for case in selected if case.case_id not in sampled_ids]
        rng.shuffle(rest)
        sampled.extend(rest[: limit - len(sampled)])
    return sampled[:limit]


def _chunk_id(row: dict[str, Any]) -> str:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return str(row.get("chunk_id") or metadata.get("chunk_id") or "")


def _rank_of_gold(rows: list[dict[str, Any]], gold_chunk_id: str) -> int | None:
    for idx, row in enumerate(rows, start=1):
        if _chunk_id(row) == gold_chunk_id:
            return idx
    return None


def _hr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def _mrr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum((1.0 / rank) if rank is not None and rank <= k else 0.0 for rank in ranks) / len(ranks)


async def _ranked_to_rows(
    retriever: Any,
    ranked: list[tuple[UUID, float, dict[str, Any]]],
    *,
    product: str,
    top_k: int,
) -> list[dict[str, Any]]:
    top_ranked = ranked[:top_k]
    ids = [chunk_id for chunk_id, _score, _meta in top_ranked]
    id_to_text = await fetch_chunk_texts_bulk(retriever._es_client, chunk_ids=ids)  # noqa: SLF001
    rows: list[dict[str, Any]] = []
    for idx, (chunk_id, score, meta) in enumerate(top_ranked, start=1):
        metadata = dict(meta or {})
        text = _resolve_chunk_text_for_candidate(chunk_id, id_to_text, metadata) or ""
        metadata.update(
            {
                "chunk_id": str(chunk_id),
                "search_strategy": product,
                f"{product}_rank": idx,
                f"{product}_score": score,
            },
        )
        rows.append(
            {
                "chunk_id": str(chunk_id),
                "content": text,
                "score": score,
                "metadata": metadata,
            },
        )
    return rows


def _pipeline_row(*, product: str, idx: int, case: EvalCase, rows: list[dict[str, Any]], elapsed_ms: int) -> dict[str, Any]:
    rank = _rank_of_gold(rows, case.gold_chunk_id)
    metrics: dict[str, Any] = {
        "Gold Rank Details": {
            "score": float(rank) if rank else 0.0,
            "success": rank is not None,
            "reason": json.dumps({"strategy": product, "rank": rank}, ensure_ascii=False),
        },
    }
    if rank is not None:
        metrics["Retrieval Rank"] = {
            "score": float(rank),
            "rank": rank,
            "success": True,
            "reason": "Matched gold_chunk_id",
        }
    return {
        "test_name": f"{product}_test_case_{idx}",
        "product": product,
        "product_version": None,
        "success": rank is not None,
        "conversational": False,
        "multimodal": False,
        "question": case.question,
        "actual_output": "",
        "expected_output": "",
        "retrieval_context": [str(row.get("content") or "") for row in rows],
        "context": None,
        "metrics": metrics,
        "additional_metadata": {
            "case_id": case.case_id,
            "source_id": case.source_id,
            "dataset_file": case.dataset_file,
            "ground_truth_chunk_id": case.gold_chunk_id,
            "full_retrieval_context": rows,
            "elapsed_ms": elapsed_ms,
        },
    }


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_product: dict[str, list[int | None]] = defaultdict(list)
    for row in results:
        metric = row.get("metrics", {}).get("Retrieval Rank", {})
        rank = metric.get("rank") if isinstance(metric, dict) else None
        parsed_rank = int(rank) if isinstance(rank, int | float) and rank > 0 else None
        by_product[str(row.get("product"))].append(parsed_rank)

    return {
        product: {
            "n": len(ranks),
            **{f"hr_at_{k}": _hr(ranks, k) for k in K_VALUES},
            **{f"mrr_at_{k}": _mrr(ranks, k) for k in K_VALUES},
            "mean_rank_for_hits": statistics.mean([rank for rank in ranks if rank is not None])
            if any(rank is not None for rank in ranks)
            else 0.0,
        }
        for product, ranks in sorted(by_product.items())
    }


def _write_csv(path: Path, summary: dict[str, Any]) -> None:
    fieldnames = ["product", "n", *[f"hr_at_{k}" for k in K_VALUES], *[f"mrr_at_{k}" for k in K_VALUES], "mean_rank_for_hits"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for product, row in summary.items():
            writer.writerow({"product": product, **row})


def _plot(summary: dict[str, Any], *, metric_prefix: str, out_path: Path) -> None:
    labels = {
        "vector": "vector only",
        "text": "full-text only",
        "rrf": "hybrid RRF",
    }
    colors = {
        "vector": "#4C78A8",
        "text": "#F58518",
        "rrf": "#54A24B",
    }
    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    for product in PRODUCTS:
        if product not in summary:
            continue
        ax.plot(
            K_VALUES,
            [summary[product][f"{metric_prefix}_at_{k}"] for k in K_VALUES],
            marker="o",
            linewidth=2.0,
            color=colors[product],
            label=labels[product],
        )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("k")
    ax.set_ylabel("Share of queries" if metric_prefix == "hr" else "Mean reciprocal rank")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


async def run(args: argparse.Namespace) -> None:
    _load_dotenv_if_present(_ROOT / ".env")
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _select_cases(
        _load_cases(Path(args.dataset_dir)),
        limit=args.limit_cases,
        min_source_cases=args.min_source_cases,
        seed=args.seed,
    )
    (out_dir / "cases.json").write_text(
        json.dumps([case.__dict__ for case in cases], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    retriever = await _build_retriever(reranker_enabled=False)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    await init_cache()
    try:
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{len(cases)}] {case.question[:100]}")
            filter_metadata = {"source_id": case.source_id}
            started = time.monotonic()
            try:
                vector_results, text_results = await asyncio.gather(
                    retriever._vector_search(case.question, filter_metadata=filter_metadata),  # noqa: SLF001
                    retriever._text_search(case.question, filter_metadata=filter_metadata),  # noqa: SLF001
                )
                vector_ranked, text_ranked = vector_results[0], text_results[0]
                product_ranked = {
                    "vector": vector_ranked,
                    "text": text_ranked,
                    "rrf": retriever._merge_candidates(vector_ranked, text_ranked),  # noqa: SLF001
                }
                for product, ranked in product_ranked.items():
                    rows = await _ranked_to_rows(retriever, ranked, product=product, top_k=args.top_k)
                    product_dir = out_dir / f"{product}_outputs"
                    product_dir.mkdir(parents=True, exist_ok=True)
                    (product_dir / f"{idx:04d}_{case.case_id}.json").write_text(
                        json.dumps({"results": rows}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    results.append(
                        _pipeline_row(
                            product=product,
                            idx=idx - 1,
                            case=case,
                            rows=rows,
                            elapsed_ms=int((time.monotonic() - started) * 1000),
                        ),
                    )
            except (RuntimeError, OSError, ValueError, TypeError) as exc:
                errors.append({"case_id": case.case_id, "error": repr(exc)})

        summary = _summary(results)
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "total_cases": len(results),
            "original_cases": len(cases),
            "products": list(PRODUCTS),
            "summary": summary,
            "results": results,
        }
        (out_dir / "search_ablation_results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_csv(out_dir / "search_ablation_summary.csv", summary)
        _plot(summary, metric_prefix="hr", out_path=out_dir / "search_ablation_hr_dashboard.png")
        _plot(summary, metric_prefix="mrr", out_path=out_dir / "search_ablation_mrr_dashboard.png")
        (out_dir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"summary": summary, "errors": len(errors)}, ensure_ascii=False, indent=2))
    finally:
        await _close_retriever(retriever)
        await close_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("autonomous_eval/synthetic_batch_v3"))
    parser.add_argument("--out-dir", type=Path, default=Path("autonomous_eval/search_ablation_eval_v1"))
    parser.add_argument("--limit-cases", type=int, default=160)
    parser.add_argument("--min-source-cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
