from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_API_BASE = "http://127.0.0.1:8000"
DEFAULT_SEARCH_K = [1, 3, 5, 10, 20, 40]
DEFAULT_RAG_K = [1, 3, 5, 10, 20]


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    source_id: str
    question: str
    gold_chunk_id: str
    dataset_file: str


def _load_cases(dataset_dir: Path, *, limit: int | None = None) -> list[EvalCase]:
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
            if limit is not None and len(cases) >= limit:
                return cases
    return cases


def _chunk_id(row: dict[str, Any]) -> str:
    meta = row.get("metadata")
    if not isinstance(meta, dict):
        meta = {}
    return str(row.get("chunk_id") or row.get("id") or meta.get("chunk_id") or "")


def _rank_of_gold(results: list[dict[str, Any]], gold_chunk_id: str) -> int | None:
    for idx, row in enumerate(results, start=1):
        if _chunk_id(row) == gold_chunk_id:
            return idx
    return None


def _ndcg_binary(rank: int | None, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def _metrics_for_case(
    *,
    case: EvalCase,
    method: str,
    elapsed_ms: int,
    results: list[dict[str, Any]],
    k_values: list[int],
) -> list[dict[str, Any]]:
    rank = _rank_of_gold(results, case.gold_chunk_id)
    rows: list[dict[str, Any]] = []
    for k in k_values:
        hit = int(rank is not None and rank <= k)
        rows.append(
            {
                "method": method,
                "dataset_file": case.dataset_file,
                "case_id": case.case_id,
                "source_id": case.source_id,
                "query": case.question,
                "gold_chunk_id": case.gold_chunk_id,
                "k": k,
                "results_n": len(results),
                "gold_rank": rank or "",
                "hit": hit,
                "mrr": round((1.0 / rank) if rank is not None and rank <= k else 0.0, 6),
                "ndcg": round(_ndcg_binary(rank, k), 6),
                "elapsed_ms": elapsed_ms,
            },
        )
    return rows


def _summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    methods = sorted({str(r["method"]) for r in rows})
    for method in methods:
        ks = sorted({int(r["k"]) for r in rows if r["method"] == method})
        for k in ks:
            subset = [r for r in rows if r["method"] == method and int(r["k"]) == k]
            n = len(subset)
            summary.append(
                {
                    "method": method,
                    "k": k,
                    "cases_n": n,
                    "hr": round(sum(float(r["hit"]) for r in subset) / n, 6) if n else 0.0,
                    "mrr": round(sum(float(r["mrr"]) for r in subset) / n, 6) if n else 0.0,
                    "ndcg": round(sum(float(r["ndcg"]) for r in subset) / n, 6) if n else 0.0,
                    "mean_elapsed_ms": round(sum(float(r["elapsed_ms"]) for r in subset) / n, 2)
                    if n
                    else 0.0,
                },
            )
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _pipeline_result(
    *,
    case: EvalCase,
    product: str,
    elapsed_ms: int,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    rank = _rank_of_gold(results, case.gold_chunk_id)
    relevance_scores = [10 if _chunk_id(row) == case.gold_chunk_id else 0 for row in results]
    metrics: dict[str, Any] = {
        "NDCG Scores": {
            "score": _ndcg_binary(rank, min(20, len(results))) if results else 0.0,
            "relevance_scores": relevance_scores,
        },
        "Latency": {"elapsed_ms": elapsed_ms},
    }
    if rank is not None:
        metrics["Retrieval Rank"] = {"rank": rank}
    return {
        "case_id": case.case_id,
        "product": product,
        "input": case.question,
        "actual_output": "",
        "expected_output": "",
        "retrieval_context": [str(row.get("content") or "") for row in results],
        "metrics": metrics,
        "metadata": {
            "source_id": case.source_id,
            "dataset_file": case.dataset_file,
            "gold_chunk_id": case.gold_chunk_id,
            "results_n": len(results),
        },
    }


def _write_pipeline_payloads(out_dir: Path, results: list[dict[str, Any]]) -> None:
    payload = {"results": results}
    (out_dir / "pipeline_evaluation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for product in sorted({str(row["product"]) for row in results}):
        product_payload = {"results": [row for row in results if row["product"] == product]}
        (out_dir / f"pipeline_evaluation_results_{product}.json").write_text(
            json.dumps(product_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _result_list(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
    items = payload.get(key) or []
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def run_eval(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    search_dir = out_dir / "search_outputs"
    rag_dir = out_dir / "rag_retrieve_outputs"
    search_dir.mkdir(parents=True, exist_ok=True)
    rag_dir.mkdir(parents=True, exist_ok=True)

    cases = _load_cases(dataset_dir, limit=args.limit_cases)
    (out_dir / "cases.json").write_text(json.dumps([c.__dict__ for c in cases], ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    pipeline_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with httpx.Client(timeout=float(args.timeout_sec)) as client:
        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{len(cases)}] {case.question[:100]}")
            safe_name = f"{idx:04d}_{case.case_id[:80]}"

            start = time.monotonic()
            try:
                response = client.post(
                    f"{args.api_base.rstrip('/')}/api/v1/search",
                    json={
                        "query": case.question,
                        "limit": int(args.search_limit),
                        "filter_metadata": {"source_id": case.source_id},
                    },
                )
                elapsed = int((time.monotonic() - start) * 1000)
                response.raise_for_status()
                payload = response.json()
                (search_dir / f"{safe_name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                search_results = _result_list(payload, "results")
                rows.extend(
                    _metrics_for_case(
                        case=case,
                        method="search",
                        elapsed_ms=elapsed,
                        results=search_results,
                        k_values=DEFAULT_SEARCH_K,
                    ),
                )
                pipeline_results.append(
                    _pipeline_result(case=case, product="search", elapsed_ms=elapsed, results=search_results),
                )
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                errors.append({"method": "search", "case_id": case.case_id, "error": repr(exc)})

            start = time.monotonic()
            try:
                response = client.post(
                    f"{args.api_base.rstrip('/')}/api/v1/rag/retrieve",
                    json={
                        "mode": "rag",
                        "query": case.question,
                        "top_k": int(args.rag_top_k),
                        "filter_metadata": {"source_id": case.source_id},
                    },
                )
                elapsed = int((time.monotonic() - start) * 1000)
                response.raise_for_status()
                payload = response.json()
                (rag_dir / f"{safe_name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                rag_results = _result_list(payload, "sources")
                rows.extend(
                    _metrics_for_case(
                        case=case,
                        method="rag_retrieve",
                        elapsed_ms=elapsed,
                        results=rag_results,
                        k_values=DEFAULT_RAG_K,
                    ),
                )
                pipeline_results.append(
                    _pipeline_result(case=case, product="rag_retrieve", elapsed_ms=elapsed, results=rag_results),
                )
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                errors.append({"method": "rag_retrieve", "case_id": case.case_id, "error": repr(exc)})

    metric_fields = [
        "method",
        "dataset_file",
        "case_id",
        "source_id",
        "query",
        "gold_chunk_id",
        "k",
        "results_n",
        "gold_rank",
        "hit",
        "mrr",
        "ndcg",
        "elapsed_ms",
    ]
    _write_csv(out_dir / "metrics_by_case.csv", rows, metric_fields)
    summary = _summary_rows(rows)
    _write_csv(
        out_dir / "summary.csv",
        summary,
        ["method", "k", "cases_n", "hr", "mrr", "ndcg", "mean_elapsed_ms"],
    )
    (out_dir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_pipeline_payloads(out_dir, pipeline_results)
    print(f"rows={len(rows)} errors={len(errors)} out={out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="autonomous_eval/synthetic_batch_v3")
    parser.add_argument("--out-dir", default="autonomous_eval/gold_chunk_eval_all_v3")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--search-limit", type=int, default=40)
    parser.add_argument("--rag-top-k", type=int, default=20)
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--limit-cases", type=int, default=None)
    run_eval(parser.parse_args())


if __name__ == "__main__":
    main()
