"""Сохранение результатов DeepEval в JSON."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Optional

from loguru import logger


def _natural_sort_key(test_result: dict) -> list:
    test_name = test_result["test_name"]
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", test_name)
    ]


def save_evaluation_results(
    results: Any,
    path: str,
    metrics: Optional[list[Any]] = None,
) -> None:
    """Сохраняет ``test_results`` в JSON (совместимо с офлайн-скриптами assist3)."""
    _ = metrics
    try:
        dirname = os.path.dirname(os.path.abspath(path)) if os.path.dirname(path) else "."
        os.makedirs(dirname, exist_ok=True)

        test_results = results.test_results if hasattr(results, "test_results") else results

        output: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "total_cases": len(test_results),
            "results": [],
        }

        for i, result in enumerate(test_results):
            metrics_scores: dict[str, Any] = {}

            if hasattr(result, "metrics_data") and result.metrics_data:
                for metric_idx, metric_data in enumerate(result.metrics_data):
                    metric_name = getattr(metric_data, "name", f"metric_{metric_idx}")
                    if metric_name in metrics_scores:
                        metric_name = f"{metric_name}_{metric_idx}"

                    reason = getattr(metric_data, "reason", "")
                    rank = getattr(metric_data, "rank", None)
                    relevance_scores = getattr(metric_data, "relevance_scores", None)

                    if "Retrieval Rank" in metric_name:
                        if rank is None:
                            score = getattr(metric_data, "score", None)
                            if score is not None and float(score) > 0:
                                rank = int(score)

                    if "NDCG Scores" in metric_name:
                        if relevance_scores is None:
                            msg = "Missing relevance_scores for NDCG Scores metric"
                            raise ValueError(msg)

                    metric_info: dict[str, Any] = {
                        "score": getattr(metric_data, "score", None),
                        "threshold": getattr(metric_data, "threshold", None),
                        "success": getattr(metric_data, "success", None),
                        "reason": reason,
                        "strict_mode": getattr(metric_data, "strict_mode", None),
                        "evaluation_model": getattr(metric_data, "evaluation_model", None),
                        "error": getattr(metric_data, "error", None),
                    }
                    if rank is not None:
                        metric_info["rank"] = rank
                    if relevance_scores is not None:
                        metric_info["relevance_scores"] = relevance_scores
                    metrics_scores[metric_name] = metric_info

            additional_metadata = getattr(result, "additional_metadata", None)
            source_id = additional_metadata.get("source_id") if additional_metadata else None
            formatted_question = (
                additional_metadata.get("formatted_question")
                if additional_metadata
                else getattr(result, "input", None)
            )

            case_result = {
                "test_name": getattr(result, "name", f"test_case_{i}"),
                "product": str(source_id) if source_id else None,
                "product_version": None,
                "success": getattr(result, "success", None),
                "conversational": getattr(result, "conversational", False),
                "multimodal": getattr(result, "multimodal", False),
                "question": formatted_question,
                "actual_output": getattr(result, "actual_output", None),
                "expected_output": getattr(result, "expected_output", None),
                "retrieval_context": getattr(result, "retrieval_context", None),
                "context": getattr(result, "context", None),
                "metrics": metrics_scores,
                "additional_metadata": additional_metadata,
            }
            output["results"].append(case_result)

        output["results"].sort(key=_natural_sort_key)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=4, ensure_ascii=False)

        logger.info("Results saved to {}", path)
    except PermissionError:
        logger.error("Permission denied writing {}", path)
        raise
    except OSError as e:
        logger.error("Could not write {}: {}", path, e)
        raise
