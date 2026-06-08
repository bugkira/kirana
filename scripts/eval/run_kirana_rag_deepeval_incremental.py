# ruff: noqa: E402,I001
"""Incremental DeepEval runner for Kirana RAG answer metrics."""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
from dotenv import load_dotenv
from loguru import logger

from kirana.evaluation.dataset_loader import read_eval_dataset
from kirana.evaluation.deepeval_embeddings import KiranaJudgeEmbeddings
from kirana.evaluation.deepeval_llm import KiranaJudgeLLM
from kirana.evaluation.deepeval_metrics import KiranaRetrievalRankMetric
from kirana.evaluation.kirana_rag_evaluator import KiranaRAGEvaluator
from kirana.evaluation.settings import KiranaDeepEvalSettings


_METRIC_NAMES = {
    "AnswerRelevancyMetric": "Answer Relevancy",
    "FaithfulnessMetric": "Faithfulness",
    "ContextualRelevancyMetric": "Contextual Relevancy",
    "KiranaRetrievalRankMetric": "Retrieval Rank",
}


def _metric_name(metric: Any) -> str:
    return _METRIC_NAMES.get(metric.__class__.__name__, getattr(metric, "name", metric.__class__.__name__))


def _metric_payload(metric: Any, error: str | None = None) -> dict[str, Any]:
    rank = getattr(metric, "rank", None)
    payload: dict[str, Any] = {
        "score": getattr(metric, "score", None),
        "threshold": getattr(metric, "threshold", None),
        "success": bool(metric.is_successful()) if hasattr(metric, "is_successful") else getattr(metric, "success", None),
        "reason": getattr(metric, "reason", ""),
        "strict_mode": getattr(metric, "strict_mode", None),
        "evaluation_model": getattr(metric, "evaluation_model", None),
        "error": error or getattr(metric, "error", None),
    }
    if rank is not None:
        payload["rank"] = rank
    return payload


def _case_payload(index: int, case: Any, metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    additional_metadata = getattr(case, "additional_metadata", None)
    source_id = additional_metadata.get("source_id") if additional_metadata else None
    formatted_question = (
        additional_metadata.get("formatted_question")
        if additional_metadata
        else getattr(case, "input", None)
    )
    success_values = [m.get("success") for m in metrics.values() if m.get("success") is not None]
    return {
        "test_name": f"test_case_{index}",
        "product": str(source_id) if source_id else None,
        "product_version": None,
        "success": all(success_values) if success_values else None,
        "conversational": getattr(case, "conversational", False),
        "multimodal": getattr(case, "multimodal", False),
        "question": formatted_question,
        "actual_output": getattr(case, "actual_output", None),
        "expected_output": getattr(case, "expected_output", None),
        "retrieval_context": getattr(case, "retrieval_context", None),
        "context": getattr(case, "context", None),
        "metrics": metrics,
        "additional_metadata": additional_metadata,
    }


def _save(path: Path, rows: list[dict[str, Any]], expected_total: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "total_cases": len(rows),
        "expected_total_cases": expected_total,
        "results": sorted(rows, key=lambda row: int(str(row["test_name"]).rsplit("_", 1)[1])),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
    tmp.replace(path)


async def _measure_with_retries(metric: Any, case: Any, *, retries: int) -> dict[str, Any]:
    delay = float(os.environ.get("DEEPEVAL_RETRY_BASE_SECONDS", "20"))
    metric_name = _metric_name(metric)
    for attempt in range(retries + 1):
        try:
            try:
                await metric.a_measure(case, _show_indicator=False, _log_metric_to_confident=False)
            except TypeError as exc:
                if "unexpected keyword argument" not in str(exc):
                    raise
                await metric.a_measure(case)
            return _metric_payload(metric)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            if attempt >= retries:
                logger.exception("Metric {} failed after {} attempts", metric_name, attempt + 1)
                return _metric_payload(metric, error=f"{type(exc).__name__}: {exc}")
            sleep_for = delay * (2**attempt) + random.uniform(0, 3)  # noqa: S311
            logger.warning(
                "Metric {} failed on attempt {}/{}: {}. Retrying in {:.1f}s",
                metric_name,
                attempt + 1,
                retries + 1,
                exc,
                sleep_for,
            )
            await asyncio.sleep(sleep_for)

    return _metric_payload(metric, error="unreachable retry state")


async def _async_main() -> None:
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")

    settings = KiranaDeepEvalSettings()
    items = read_eval_dataset(settings.eval_dataset_path)
    results_path = settings.eval_results_path
    retries = int(os.environ.get("DEEPEVAL_METRIC_RETRIES", "3"))
    start_at = int(os.environ.get("EVAL_START_AT", "0"))
    limit_env = os.environ.get("EVAL_LIMIT")
    end_at = len(items) if not limit_env else min(len(items), start_at + int(limit_env))

    eval_llm = KiranaJudgeLLM(
        settings.eval_llm_model_name,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )
    embeddings = KiranaJudgeEmbeddings(settings.eval_embeddings_model_name)
    evaluator = KiranaRAGEvaluator(
        api_base=settings.kirana_api_base,
        eval_llm=eval_llm,
        eval_embeddings=embeddings,
        rag_top_k=settings.rag_top_k,
        mlflow_experiment=settings.mlflow_experiment_name,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
    )

    existing_rows: list[dict[str, Any]] = []
    if results_path.exists() and os.environ.get("EVAL_RESUME", "true").lower() != "false":
        existing = json.loads(results_path.read_text(encoding="utf-8"))
        existing_rows = list(existing.get("results") or [])
    done_indexes = {
        int(str(row["test_name"]).rsplit("_", 1)[1])
        for row in existing_rows
        if str(row.get("test_name", "")).startswith("test_case_")
    }

    rows_by_index = {
        int(str(row["test_name"]).rsplit("_", 1)[1]): row
        for row in existing_rows
        if str(row.get("test_name", "")).startswith("test_case_")
    }
    for index in range(start_at, end_at):
        if index in done_indexes:
            logger.info("Skipping already completed case {}/{}", index + 1, len(items))
            continue

        item = items[index]
        logger.info("Evaluating case {}/{}: {}", index + 1, len(items), str(item.get("question", ""))[:90])
        try:
            case = await evaluator.create_test_case(item)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.exception("Failed to create RAG test case {}", index)
            rows_by_index[index] = {
                "test_name": f"test_case_{index}",
                "product": str(item.get("source_id")) if item.get("source_id") else None,
                "product_version": None,
                "success": False,
                "conversational": False,
                "multimodal": False,
                "question": item.get("question"),
                "actual_output": None,
                "expected_output": item.get("expected_output"),
                "retrieval_context": [],
                "context": None,
                "metrics": {
                    "case_creation": {
                        "score": None,
                        "threshold": None,
                        "success": False,
                        "reason": "",
                        "strict_mode": None,
                        "evaluation_model": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                },
                "additional_metadata": None,
            }
            _save(results_path, list(rows_by_index.values()), len(items))
            continue

        metric_objects = [
            AnswerRelevancyMetric(model=eval_llm, threshold=0.7),
            FaithfulnessMetric(model=eval_llm, threshold=0.5),
            ContextualRelevancyMetric(model=eval_llm, threshold=0.5),
            KiranaRetrievalRankMetric(threshold=0.0),
        ]
        metric_results: dict[str, dict[str, Any]] = {}
        for metric in metric_objects:
            name = _metric_name(metric)
            metric_results[name] = await _measure_with_retries(metric, case, retries=retries)

        rows_by_index[index] = _case_payload(index, case, metric_results)
        _save(results_path, list(rows_by_index.values()), len(items))
        await asyncio.sleep(float(os.environ.get("DEEPEVAL_CASE_THROTTLE_SECONDS", "1")))

    _save(results_path, list(rows_by_index.values()), len(items))
    logger.info("Incremental RAG DeepEval saved {} rows to {}", len(rows_by_index), results_path)


def main() -> None:
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
