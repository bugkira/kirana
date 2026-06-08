"""Retrieval evaluation in the assist3 style, adapted to Kirana internals.

Unlike the old smoke script, this does not compare different API endpoints.
It builds the same HybridRetriever path directly and records both the RRF order
and the final reranker order in every retrieved document metadata.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    source_id: str
    question: str
    gold_chunk_id: str
    dataset_file: str


def _load_dotenv_if_present(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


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
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return str(row.get("chunk_id") or metadata.get("chunk_id") or "")


def _rank_of_gold(results: list[dict[str, Any]], gold_chunk_id: str) -> int | None:
    for idx, row in enumerate(results, start=1):
        if _chunk_id(row) == gold_chunk_id:
            return idx
    return None


def _gold_metadata(results: list[dict[str, Any]], gold_chunk_id: str) -> dict[str, Any]:
    for row in results:
        if _chunk_id(row) == gold_chunk_id:
            metadata = row.get("metadata")
            return metadata if isinstance(metadata, dict) else {}
    return {}


def _dcg_exp(relevances: list[int]) -> float:
    return sum((2**float(rel) - 1.0) / math.log2(i + 2) for i, rel in enumerate(relevances))


def _ndcg_exp(relevances: list[int]) -> float:
    if not relevances:
        return 0.0
    dcg = _dcg_exp(relevances)
    idcg = _dcg_exp(sorted(relevances, reverse=True))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _docs_to_rows(docs: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for doc in docs:
        metadata = getattr(doc, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
        rows.append(
            {
                "chunk_id": str(metadata.get("chunk_id") or ""),
                "content": str(getattr(doc, "page_content", "") or ""),
                "score": metadata.get("score", 0.0),
                "metadata": metadata,
            },
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _metric_row(
    *,
    product: str,
    case: EvalCase,
    results: list[dict[str, Any]],
    k: int,
    elapsed_ms: int,
) -> dict[str, Any]:
    rank = _rank_of_gold(results, case.gold_chunk_id)
    gold_meta = _gold_metadata(results, case.gold_chunk_id)
    hit = int(rank is not None and rank <= k)
    return {
        "product": product,
        "dataset_file": case.dataset_file,
        "case_id": case.case_id,
        "source_id": case.source_id,
        "query": case.question,
        "gold_chunk_id": case.gold_chunk_id,
        "k": k,
        "results_n": len(results),
        "gold_rank": rank or "",
        "gold_rrf_rank": gold_meta.get("rrf_rank", ""),
        "gold_rrf_score": gold_meta.get("rrf_score", ""),
        "gold_reranker_rank": gold_meta.get("reranker_rank", ""),
        "gold_reranker_score": gold_meta.get("reranker_score", ""),
        "hit": hit,
        "mrr": round((1.0 / rank) if rank is not None and rank <= k else 0.0, 6),
        "elapsed_ms": elapsed_ms,
    }


def _summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for product in sorted({str(r["product"]) for r in rows}):
        for k in sorted({int(r["k"]) for r in rows if r["product"] == product}):
            subset = [r for r in rows if r["product"] == product and int(r["k"]) == k]
            n = len(subset)
            summary.append(
                {
                    "product": product,
                    "k": k,
                    "cases_n": n,
                    "hr": round(sum(float(r["hit"]) for r in subset) / n, 6) if n else 0.0,
                    "mrr": round(sum(float(r["mrr"]) for r in subset) / n, 6) if n else 0.0,
                    "mean_elapsed_ms": round(sum(float(r["elapsed_ms"]) for r in subset) / n, 2)
                    if n
                    else 0.0,
                },
            )
    return summary


async def _score_relevances(
    *,
    question: str,
    contents: list[str],
    metric: Any | None,
) -> tuple[float, list[int], str]:
    if metric is None:
        return 0.0, [], "NDCG disabled"
    from deepeval.test_case import LLMTestCase

    case = LLMTestCase(
        input=question,
        actual_output="",
        retrieval_context=contents,
    )
    score = await metric.a_measure(case)
    return float(score), list(metric.relevance_scores), str(getattr(metric, "reason", ""))


async def _build_retriever(*, reranker_enabled: bool) -> Any:
    from kirana.database.elastic_search.client import ElasticsearchClient
    from kirana.database.qdrant.client import VectorDBClient
    from kirana.processing.vectorizers.vectorizer_factory import build_embedding_vectorizer
    from kirana.rag.http_reranker import HttpOpenAiCompatibleReranker
    from kirana.rag.retriever import HybridRetriever

    es = ElasticsearchClient(hosts=[os.environ.get("ELASTICSEARCH_URL", "http://127.0.0.1:9200")])
    qdrant = VectorDBClient(
        host=os.environ.get("QDRANT_HOST", "127.0.0.1"),
        port=int(os.environ.get("QDRANT_PORT", "6333")),
        api_key=os.environ.get("QDRANT_API_KEY") or None,
    )
    embedding = build_embedding_vectorizer(
        model_name_or_path=os.environ.get("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-4B"),
        device=os.environ.get("EMBEDDING_DEVICE") or None,
        provider=os.environ.get("EMBEDDING_PROVIDER", "openai"),
        batch_size=int(os.environ.get("EMBEDDING_BATCH_SIZE", "32")),
        normalize_embeddings=str(os.environ.get("EMBEDDING_NORMALIZE", "true")).lower()
        in {"1", "true", "yes"},
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
        openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
        vector_size_hint=int(os.environ["EMBEDDING_VECTOR_SIZE_HINT"])
        if os.environ.get("EMBEDDING_VECTOR_SIZE_HINT")
        else None,
    )

    reranker = None
    if reranker_enabled:
        base = os.environ.get("RAG_RERANKER_HTTP_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
        reranker = HttpOpenAiCompatibleReranker(
            base_url=base,
            api_key=os.environ.get("OPENAI_API_KEY"),
            model_name=os.environ.get("RAG_RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B"),
            timeout_sec=float(os.environ.get("RAG_RERANKER_HTTP_TIMEOUT_SEC", "120")),
            max_documents=int(os.environ.get("RAG_RERANKER_HTTP_MAX_DOCUMENTS", "10000")),
        )

    return HybridRetriever(
        vector_db_client=qdrant,
        es_client=es,
        embedding_vectorizer=embedding,
        qdrant_collection_name=os.environ.get("QDRANT_COLLECTION_NAME", "kirana_chunks_default"),
        top_k_vector=int(os.environ.get("RAG_TOP_K_VECTOR", "20")),
        top_k_text=int(os.environ.get("RAG_TOP_K_TEXT", "20")),
        top_k_candidates=int(os.environ.get("RAG_TOP_K_CANDIDATES", "40")),
        reranker=reranker,
    )


async def _close_retriever(retriever: Any) -> None:
    reranker = getattr(retriever, "_reranker", None)
    close = getattr(reranker, "aclose", None)
    if close is not None:
        await close()
    for attr in ("_vector_db_client", "_es_client"):
        client = getattr(retriever, attr, None)
        client_close = getattr(client, "close", None)
        if client_close is not None:
            await client_close()


async def run(args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915
    from kirana.core.cache import close_cache, init_cache
    from kirana.evaluation.deepeval_llm import KiranaJudgeLLM
    from kirana.evaluation.deepeval_metrics import KiranaNDCGMetric

    _load_dotenv_if_present(_ROOT / ".env")
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_cases(Path(args.dataset_dir), limit=args.limit_cases)
    (out_dir / "cases.json").write_text(
        json.dumps([c.__dict__ for c in cases], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    eval_llm = None
    if args.with_ndcg:
        eval_llm = KiranaJudgeLLM(
            os.environ.get("EVAL_LLM_MODEL_NAME") or os.environ.get("LLM_MODEL_NAME") or os.environ["LLM_MODEL"],
            base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        )
    ndcg_cache = args.ndcg_cache or str(out_dir / "ndcg_relevance_cache.json")

    products = ["rrf", "reranker"] if args.product == "both" else [args.product]
    retrievers: dict[str, Any] = {}
    await init_cache()
    try:
        for product in products:
            retrievers[product] = await _build_retriever(reranker_enabled=product == "reranker")

        k_values = [int(x) for x in args.k_values.split(",") if x.strip()]
        metric_rows: list[dict[str, Any]] = []
        pipeline_results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for idx, case in enumerate(cases, start=1):
            print(f"[{idx}/{len(cases)}] {case.question[:100]}")
            for product, retriever in retrievers.items():
                start = time.monotonic()
                try:
                    docs = await retriever.aget_relevant_documents(
                        case.question,
                        filter_metadata={"source_id": case.source_id},
                        top_k=int(args.top_k),
                    )
                    elapsed_ms = int((time.monotonic() - start) * 1000)
                    rows = _docs_to_rows(list(docs))
                    raw_dir = out_dir / f"{product}_outputs"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    (raw_dir / f"{idx:04d}_{case.case_id}.json").write_text(
                        json.dumps({"results": rows}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                    metric = (
                        KiranaNDCGMetric(eval_llm=eval_llm, threshold=0.0, cache_path=ndcg_cache)
                        if eval_llm is not None
                        else None
                    )
                    ndcg_score, relevance_scores, ndcg_reason = await _score_relevances(
                        question=case.question,
                        contents=[str(row.get("content") or "") for row in rows],
                        metric=metric,
                    )
                    final_rank = _rank_of_gold(rows, case.gold_chunk_id)
                    gold_meta = _gold_metadata(rows, case.gold_chunk_id)
                    gold_rank_details: dict[str, Any] = {
                        "score": float(final_rank) if final_rank else 0.0,
                        "success": final_rank is not None,
                        "reason": json.dumps(
                            {
                                "rrf_rank": gold_meta.get("rrf_rank"),
                                "rrf_score": gold_meta.get("rrf_score"),
                                "reranker_rank": gold_meta.get("reranker_rank"),
                                "reranker_score": gold_meta.get("reranker_score"),
                            },
                            ensure_ascii=False,
                        ),
                    }
                    if final_rank is not None:
                        gold_rank_details["rank"] = final_rank
                    metrics: dict[str, Any] = {
                        "NDCG Scores": {
                            "score": ndcg_score,
                            "threshold": 0.0,
                            "success": bool(relevance_scores),
                            "reason": ndcg_reason,
                            "relevance_scores": relevance_scores,
                        },
                        "Gold Rank Details": gold_rank_details,
                    }
                    if final_rank is not None:
                        metrics["Retrieval Rank"] = {
                            "score": float(final_rank),
                            "rank": final_rank,
                            "success": True,
                            "reason": "Matched gold_chunk_id",
                        }
                    pipeline_results.append(
                        {
                            "test_name": f"{product}_test_case_{idx - 1}",
                            "product": product,
                            "product_version": None,
                            "success": final_rank is not None,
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
                            },
                        },
                    )
                    metric_rows.extend(
                        _metric_row(
                            product=product,
                            case=case,
                            results=rows,
                            k=k,
                            elapsed_ms=elapsed_ms,
                        )
                        for k in k_values
                    )
                except (RuntimeError, OSError, ValueError, TypeError) as exc:
                    errors.append({"product": product, "case_id": case.case_id, "error": repr(exc)})

        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_cases": len(pipeline_results),
            "results": pipeline_results,
        }
        (out_dir / "pipeline_evaluation_results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for product in products:
            product_payload = {
                **payload,
                "total_cases": sum(1 for row in pipeline_results if row["product"] == product),
                "results": [row for row in pipeline_results if row["product"] == product],
            }
            (out_dir / f"pipeline_evaluation_results_{product}.json").write_text(
                json.dumps(product_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        _write_csv(
            out_dir / "metrics_by_case.csv",
            metric_rows,
            [
                "product",
                "dataset_file",
                "case_id",
                "source_id",
                "query",
                "gold_chunk_id",
                "k",
                "results_n",
                "gold_rank",
                "gold_rrf_rank",
                "gold_rrf_score",
                "gold_reranker_rank",
                "gold_reranker_score",
                "hit",
                "mrr",
                "elapsed_ms",
            ],
        )
        _write_csv(
            out_dir / "summary.csv",
            _summary_rows(metric_rows),
            ["product", "k", "cases_n", "hr", "mrr", "mean_elapsed_ms"],
        )
        (out_dir / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"results={len(pipeline_results)} errors={len(errors)} out={out_dir}")
    finally:
        for retriever in retrievers.values():
            await _close_retriever(retriever)
        await close_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="autonomous_eval/synthetic_batch_v3")
    parser.add_argument("--out-dir", default="autonomous_eval/retrieval_eval_all_v3")
    parser.add_argument("--product", choices=["rrf", "reranker", "both"], default="both")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--k-values", default="1,3,5,10,20")
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--with-ndcg", action="store_true")
    parser.add_argument("--ndcg-cache", default="")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
