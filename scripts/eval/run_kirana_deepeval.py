#!/usr/bin/env python3
"""DeepEval-прогон против живого Kirana API (требует ``poetry install --with evaluation``)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _require_eval_group() -> None:
    try:
        import deepeval  # noqa: F401
    except ImportError as e:
        msg = "Install optional deps: poetry install --with evaluation"
        raise SystemExit(msg) from e


async def _async_main() -> None:
    _require_eval_group()
    from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric

    from dotenv import load_dotenv

    from kirana.evaluation.dataset_loader import read_eval_dataset
    from kirana.evaluation.deepeval_embeddings import KiranaJudgeEmbeddings
    from kirana.evaluation.deepeval_llm import KiranaJudgeLLM
    from kirana.evaluation.deepeval_metrics import KiranaNDCGMetric, KiranaRetrievalRankMetric
    from kirana.evaluation.kirana_rag_evaluator import KiranaRAGEvaluator
    from kirana.evaluation.settings import KiranaDeepEvalSettings

    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")

    settings = KiranaDeepEvalSettings()
    items = read_eval_dataset(settings.eval_dataset_path)

    eval_llm = KiranaJudgeLLM(
        settings.eval_llm_model_name,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )
    embeddings = KiranaJudgeEmbeddings(settings.eval_embeddings_model_name)

    metrics = []
    if settings.with_default_llm_metrics:
        metrics.extend(
            [
                AnswerRelevancyMetric(model=eval_llm, threshold=0.7),
                FaithfulnessMetric(model=eval_llm, threshold=0.5),
                ContextualRelevancyMetric(model=eval_llm, threshold=0.5),
            ],
        )
    if settings.with_retrieval_metrics:
        metrics.append(KiranaRetrievalRankMetric(threshold=0.0))
    if settings.with_ndcg_metric:
        cache = str(settings.ndcg_relevance_cache_path) if settings.ndcg_relevance_cache_path else None
        metrics.append(KiranaNDCGMetric(eval_llm=eval_llm, threshold=0.0, cache_path=cache))

    ev = KiranaRAGEvaluator(
        api_base=settings.kirana_api_base,
        eval_llm=eval_llm,
        eval_embeddings=embeddings,
        rag_top_k=settings.rag_top_k,
        mlflow_experiment=settings.mlflow_experiment_name,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
    )

    ds_path = str(settings.eval_dataset_path.resolve())
    await ev.run_evaluation(
        items,
        metrics,
        save_results=settings.save_results_json,
        results_path=str(settings.eval_results_path),
        max_concurrent=settings.max_concurrent_requests,
        retrieval_k_values=settings.retrieval_k_values,
        eval_dataset_artifact_path=ds_path if Path(ds_path).is_file() else None,
    )


def main() -> None:
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
