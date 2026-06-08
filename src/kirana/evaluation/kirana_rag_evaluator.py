"""Асинхронный оценщик: Kirana ``POST /api/v1/rag/query`` + DeepEval."""

from __future__ import annotations

import asyncio
import os
import statistics
import traceback
from datetime import datetime
from typing import Any, Optional

import httpx
import mlflow
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, ErrorConfig
from deepeval.test_case import LLMTestCase
from loguru import logger
from tqdm.asyncio import tqdm_asyncio

from kirana.evaluation.deepeval_embeddings import KiranaJudgeEmbeddings
from kirana.evaluation.deepeval_llm import KiranaJudgeLLM
from kirana.evaluation.mlflow_artifacts import log_metrics_py_for_mlflow
from kirana.evaluation.rag_response_adapter import (
    build_test_case_metadata,
    rag_query_response_to_parts,
)
from kirana.evaluation.results_saver import save_evaluation_results


class KiranaRAGEvaluator:
    """Вызывает Kirana RAG API и прогоняет метрики DeepEval."""

    def __init__(
        self,
        *,
        api_base: str,
        eval_llm: KiranaJudgeLLM,
        eval_embeddings: KiranaJudgeEmbeddings,
        rag_top_k: int = 10,
        mlflow_experiment: str = "kirana_rag_evaluation",
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.eval_llm = eval_llm
        self.eval_embeddings = eval_embeddings
        self.rag_top_k = min(max(1, rag_top_k), 20)
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment)

    async def call_rag(self, question: str, source_id: str) -> dict[str, Any]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        token = os.environ.get("KIRANA_API_TOKEN") or os.environ.get("API_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        payload: dict[str, Any] = {
            "query": question,
            "top_k": self.rag_top_k,
            "filter_metadata": {"source_id": str(source_id)},
            "mode": "rag",
        }
        timeout_total = float(os.environ.get("KIRANA_RAG_TIMEOUT_TOTAL", "300.0"))
        timeout_connect = float(os.environ.get("KIRANA_RAG_TIMEOUT_CONNECT", "15.0"))
        timeout = httpx.Timeout(timeout_total, connect=timeout_connect)
        url = f"{self.api_base}/api/v1/rag/query"
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()

    async def create_test_case(self, item: dict[str, Any]) -> LLMTestCase:
        question = str(item["question"])
        source_id = str(item["source_id"])
        expected_output = item.get("expected_output")
        gold_chunk_id = item.get("gold_chunk_id")

        data = await self.call_rag(question, source_id)
        answer, texts, full_docs = rag_query_response_to_parts(data)
        meta = build_test_case_metadata(
            full_retrieval_context=full_docs,
            source_id=source_id,
            gold_chunk_id=str(gold_chunk_id) if gold_chunk_id else None,
            formatted_question=question,
            original_question=question,
        )
        return LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output=expected_output if isinstance(expected_output, str) else None,
            retrieval_context=texts,
            additional_metadata=meta,
        )

    async def run_evaluation(
        self,
        items: list[dict[str, Any]],
        metrics: list,
        *,
        save_results: bool = True,
        results_path: Optional[str] = None,
        max_concurrent: int = 4,
        retrieval_k_values: tuple[int, ...] = (1, 3, 5, 10),
        eval_dataset_artifact_path: str | None = None,
    ) -> Any:
        semaphore = asyncio.Semaphore(max_concurrent)

        async def safe_create(row: dict[str, Any]) -> LLMTestCase | None:
            async with semaphore:
                try:
                    return await self.create_test_case(row)
                except Exception as e:
                    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    logger.error("Failed test case for question={!r}\n{}", row.get("question", "")[:60], tb)
                    return None

        cases = await tqdm_asyncio.gather(*(safe_create(x) for x in items), desc="Kirana RAG cases")
        valid = [c for c in cases if c is not None]
        if not valid:

            class Empty:
                def __init__(self) -> None:
                    self.test_results: list[Any] = []

            return Empty()

        throttle = float(os.environ.get("DEEPEVAL_THROTTLE_VALUE", "2.0"))
        if throttle <= 0:
            throttle = 0.01

        with mlflow.start_run(run_name=f"kirana_rag_{datetime.now().isoformat()}"):
            mlflow.log_params(
                {
                    "kirana_api_base": self.api_base,
                    "num_items": len(items),
                    "num_valid_cases": len(valid),
                    "eval_llm_model": self.eval_llm.model_name,
                    "eval_embeddings_model": self.eval_embeddings.model_name,
                    "max_concurrent_requests": max_concurrent,
                    "rag_top_k": self.rag_top_k,
                },
            )
            log_metrics_py_for_mlflow(artifact_subpath="evaluation_code")
            if eval_dataset_artifact_path and os.path.isfile(eval_dataset_artifact_path):
                mlflow.log_artifact(eval_dataset_artifact_path)

            results = evaluate(
                test_cases=valid,
                metrics=metrics,
                async_config=AsyncConfig(
                    run_async=True,
                    max_concurrent=max_concurrent,
                    throttle_value=throttle,
                ),
                cache_config=CacheConfig(use_cache=False, write_cache=False),
                error_config=ErrorConfig(ignore_errors=True),
            )
            self._log_mlflow_metrics(results, retrieval_k_values=retrieval_k_values)

            if save_results:
                path = results_path or os.environ.get(
                    "EVAL_RESULTS_PATH",
                    "kirana_pipeline_evaluation_results.json",
                )
                save_evaluation_results(results, path, metrics)
                mlflow.log_artifact(path)
            return results

    def _log_mlflow_metrics(self, results: Any, retrieval_k_values: tuple[int, ...]) -> None:
        metric_scores: dict[str, list[dict[str, Any]]] = {}
        for result in results.test_results:
            for metric_data in result.metrics_data:
                name = getattr(metric_data, "name", "metric")
                metric_scores.setdefault(name, []).append(
                    {
                        "score": metric_data.score,
                        "success": metric_data.success,
                        "threshold": getattr(metric_data, "threshold", None),
                        "reason": getattr(metric_data, "reason", ""),
                        "rank": getattr(metric_data, "rank", None),
                        "relevance_scores": getattr(metric_data, "relevance_scores", None),
                    },
                )

        retrieval_ranks: list[int] = []
        total_rr = 0
        for mlist in metric_scores.get("Retrieval Rank", []):
            total_rr += 1
            rank = mlist.get("rank")
            if rank is None:
                sc = mlist.get("score")
                if sc is not None and float(sc) > 0:
                    rank = int(sc)
            if rank is not None and int(rank) > 0:
                retrieval_ranks.append(int(rank))

        if total_rr > 0:
            mrr_full = sum(1.0 / r for r in retrieval_ranks) / total_rr
            mlflow.log_metric("Retrieval_MRR.mean", float(mrr_full))
            found = len(retrieval_ranks)
            mlflow.log_metric("Retrieval_MRR.found_len", float(found))
            if found > 0:
                mlflow.log_metric(
                    "Retrieval_MRR.found_mean",
                    float(statistics.mean(1.0 / r for r in retrieval_ranks)),
                )
            for k in retrieval_k_values:
                hits = sum(1 for r in retrieval_ranks if r <= k)
                mlflow.log_metric(f"Retrieval_HR@{k}", hits / total_rr)
                mlflow.log_metric(
                    f"Retrieval_HR_found@{k}",
                    hits / found if found > 0 else 0.0,
                )

        for name, mlist in metric_scores.items():
            if name == "Retrieval Rank":
                continue
            scores = [float(m["score"]) for m in mlist if m.get("score") is not None]
            if scores:
                mlflow.log_metric(f"{name.replace(' ', '_')}.mean", float(statistics.mean(scores)))
