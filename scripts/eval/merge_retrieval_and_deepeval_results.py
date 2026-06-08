"""Merge retrieval/NDCG metrics with RAG answer DeepEval metrics."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

ANSWER_METRICS = ("Answer Relevancy", "Faithfulness", "Contextual Relevancy")


def _load(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _source_id(row: dict[str, Any]) -> str:
    meta = row.get("additional_metadata")
    if not isinstance(meta, dict):
        meta = {}
    return str(meta.get("source_id") or row.get("source_id") or "")


def _key(row: dict[str, Any]) -> tuple[str, str]:
    return (_source_id(row), str(row.get("question") or ""))


def _copy_metric(metrics: dict[str, Any], name: str) -> dict[str, Any] | None:
    value = metrics.get(name)
    return value if isinstance(value, dict) else None


def _merge_row(retrieval_row: dict[str, Any], deepeval_row: dict[str, Any]) -> dict[str, Any]:
    raw_retrieval_metrics = retrieval_row.get("metrics")
    raw_deepeval_metrics = deepeval_row.get("metrics")
    retrieval_metrics: dict[str, Any] = raw_retrieval_metrics if isinstance(raw_retrieval_metrics, dict) else {}
    deepeval_metrics: dict[str, Any] = raw_deepeval_metrics if isinstance(raw_deepeval_metrics, dict) else {}

    merged_metrics: dict[str, Any] = {}
    for name in ("Retrieval Rank", "NDCG Scores", "Gold Rank Details"):
        metric = _copy_metric(retrieval_metrics, name)
        if metric is not None:
            merged_metrics[name] = metric

    rag_rank = _copy_metric(deepeval_metrics, "Retrieval Rank")
    if rag_rank is not None:
        merged_metrics["RAG Answer Retrieval Rank"] = rag_rank

    for name in ANSWER_METRICS:
        metric = _copy_metric(deepeval_metrics, name)
        if metric is not None:
            merged_metrics[name] = metric

    retrieval_meta = retrieval_row.get("additional_metadata")
    if not isinstance(retrieval_meta, dict):
        retrieval_meta = {}
    deepeval_meta = deepeval_row.get("additional_metadata")
    if not isinstance(deepeval_meta, dict):
        deepeval_meta = {}

    merged_meta = dict(deepeval_meta)
    merged_meta.update(
        {
            "case_id": retrieval_meta.get("case_id"),
            "dataset_file": retrieval_meta.get("dataset_file"),
            "source_id": retrieval_meta.get("source_id") or deepeval_meta.get("source_id"),
            "ground_truth_chunk_id": retrieval_meta.get("ground_truth_chunk_id")
            or deepeval_meta.get("ground_truth_chunk_id"),
            "retrieval_metrics_variant": retrieval_row.get("retrieval_variant") or "rrf",
            "retrieval_metrics_context": retrieval_row.get("retrieval_context"),
            "retrieval_metrics_full_context": retrieval_meta.get("full_retrieval_context"),
            "rag_answer_full_context": deepeval_meta.get("full_retrieval_context"),
        },
    )

    success_values = [
        metric.get("success")
        for metric in merged_metrics.values()
        if isinstance(metric, dict) and metric.get("success") is not None
    ]
    return {
        "test_name": str(retrieval_row.get("test_name") or deepeval_row.get("test_name")),
        "product": retrieval_row.get("product") or deepeval_row.get("product"),
        "product_version": retrieval_row.get("product_version") or deepeval_row.get("product_version"),
        "success": all(bool(v) for v in success_values) if success_values else None,
        "conversational": bool(deepeval_row.get("conversational", False)),
        "multimodal": bool(deepeval_row.get("multimodal", False)),
        "question": deepeval_row.get("question") or retrieval_row.get("question"),
        "actual_output": deepeval_row.get("actual_output"),
        "expected_output": deepeval_row.get("expected_output") or retrieval_row.get("expected_output"),
        # Keep the RAG answer context as the primary context because answer metrics were judged on it.
        "retrieval_context": deepeval_row.get("retrieval_context"),
        "context": deepeval_row.get("context"),
        "metrics": merged_metrics,
        "additional_metadata": merged_meta,
    }


def merge_payloads(retrieval_payload: dict[str, Any], deepeval_payload: dict[str, Any]) -> dict[str, Any]:
    retrieval_results = retrieval_payload.get("results")
    deepeval_results = deepeval_payload.get("results")
    if not isinstance(retrieval_results, list) or not isinstance(deepeval_results, list):
        msg = "Both payloads must contain a list in 'results'"
        raise TypeError(msg)

    deepeval_by_key = {_key(row): row for row in deepeval_results if isinstance(row, dict)}
    merged_results: list[dict[str, Any]] = []
    missing: list[tuple[str, str]] = []

    for retrieval_row in retrieval_results:
        if not isinstance(retrieval_row, dict):
            continue
        key = _key(retrieval_row)
        deepeval_row = deepeval_by_key.get(key)
        if deepeval_row is None:
            missing.append(key)
            continue
        merged_results.append(_merge_row(retrieval_row, deepeval_row))

    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "total_cases": len(merged_results),
        "expected_total_cases": len(retrieval_results),
        "merge": {
            "retrieval_source_timestamp": retrieval_payload.get("timestamp"),
            "deepeval_source_timestamp": deepeval_payload.get("timestamp"),
            "missing_deepeval_matches": missing,
            "retrieval_metrics_source": "direct retrieval payload",
            "answer_metrics_source": "RAG answer DeepEval payload",
        },
        "results": merged_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-json", type=Path, required=True)
    parser.add_argument("--deepeval-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    merged = merge_payloads(_load(args.retrieval_json), _load(args.deepeval_json))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged={merged['total_cases']} out={args.out}")
    if merged["merge"]["missing_deepeval_matches"]:
        print(f"missing={len(merged['merge']['missing_deepeval_matches'])}")


if __name__ == "__main__":
    main()
