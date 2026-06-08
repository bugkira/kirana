"""Add assist3-style multi-level LLM NDCG relevance scores to retrieval results."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from kirana.evaluation.deepeval_llm import KiranaJudgeLLM  # noqa: E402
from kirana.evaluation.deepeval_metrics import (  # noqa: E402
    DocRelevanceJudgementVPro,
    _fiction_relevance_prompt_v_pro,
    calculate_final_relevance,
)

CACHE_VERSION = 5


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


def _cache_key(question: str, chunk: str) -> str:
    normalized = (question.strip() + "\n---\n" + chunk.strip()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:  # noqa: PLR0911
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION:
        return {}
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return {}
    return {str(k): v for k, v in entries.items() if isinstance(v, dict) and "score" in v}


def _save_cache(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": CACHE_VERSION, "entries": entries}, ensure_ascii=False),
        encoding="utf-8",
    )


def _dcg_exp(relevances: list[int]) -> float:
    return sum((2**float(rel) - 1.0) / math.log2(i + 2) for i, rel in enumerate(relevances))


def _ndcg_exp(relevances: list[int]) -> float:
    if not relevances:
        return 0.0
    dcg = _dcg_exp(relevances)
    idcg = _dcg_exp(sorted(relevances, reverse=True))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _split_by_product(payload: dict[str, Any], out_path: Path) -> None:
    results = payload.get("results")
    if not isinstance(results, list):
        return
    for product in sorted({str(row.get("product")) for row in results if isinstance(row, dict)}):
        product_results = [row for row in results if isinstance(row, dict) and str(row.get("product")) == product]
        product_payload = {
            **payload,
            "total_cases": len(product_results),
            "results": product_results,
        }
        product_path = out_path.with_name(f"{out_path.stem}_{product}{out_path.suffix}")
        product_path.write_text(json.dumps(product_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _contexts_for_result(row: dict[str, Any], max_chunks: int) -> list[str]:
    raw = row.get("retrieval_context") or []
    if not isinstance(raw, list):
        return []
    return [str(x) for x in raw[:max_chunks] if str(x).strip()]


async def _score_pair(
    *,
    eval_llm: Any,
    question: str,
    chunk: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    max_attempts = int(os.environ.get("LLM_NDCG_MAX_RETRIES", "8"))
    response = None
    async with semaphore:
        for attempt in range(1, max_attempts + 1):
            try:
                response = await eval_llm.async_client.chat.completions.create(
                    model=eval_llm.model_name,
                    messages=[{"role": "user", "content": _fiction_relevance_prompt_v_pro(question, chunk)}],
                    temperature=0.0,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "doc_relevance_judgement_v_pro",
                            "strict": True,
                            "schema": DocRelevanceJudgementVPro.model_json_schema(),
                        },
                    },
                )
                break
            except RateLimitError:
                if attempt >= max_attempts:
                    raise
                await asyncio.sleep(60.0 + random.uniform(0.0, 5.0))  # noqa: S311
            except (APIConnectionError, APIStatusError, APITimeoutError):
                if attempt >= max_attempts:
                    raise
                await asyncio.sleep(min(60.0, 2.0**attempt) + random.uniform(0.0, 1.0))  # noqa: S311
    if response is None:
        return {
            "score": 0,
            "entity_match": None,
            "intent_match": None,
            "informational_value": None,
            "error": "empty_response_after_retries",
        }
    content = response.choices[0].message.content
    if content is None:
        return {"score": 0, "entity_match": None, "intent_match": None, "informational_value": None}
    parsed = DocRelevanceJudgementVPro.model_validate_json(content)
    score = calculate_final_relevance(parsed.scores)
    return {
        "score": int(score),
        "entity_match": int(parsed.scores.entity_match),
        "intent_match": int(parsed.scores.intent_match),
        "informational_value": int(parsed.scores.informational_value),
    }


async def _score_missing_pairs(
    *,
    eval_llm: Any,
    pairs: dict[str, tuple[str, str]],
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    concurrency: int,
    save_every: int,
) -> None:
    missing = [(key, pair) for key, pair in pairs.items() if key not in cache]
    total = len(missing)
    if total == 0:
        print(f"All {len(pairs)} relevance pairs are already cached")
        return

    semaphore = asyncio.Semaphore(max(1, concurrency))
    completed = 0
    started = time.monotonic()

    async def worker(key: str, question: str, chunk: str) -> None:
        nonlocal completed
        try:
            cache[key] = await _score_pair(
                eval_llm=eval_llm,
                question=question,
                chunk=chunk,
                semaphore=semaphore,
            )
        except (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
            RuntimeError,
            OSError,
            ValueError,
            TypeError,
        ) as exc:
            cache[key] = {
                "score": 0,
                "entity_match": None,
                "intent_match": None,
                "informational_value": None,
                "error": repr(exc),
            }
        completed += 1
        if completed % save_every == 0 or completed == total:
            _save_cache(cache_path, cache)
            elapsed = time.monotonic() - started
            rate = completed / elapsed if elapsed > 0 else 0.0
            print(f"scored {completed}/{total} missing pairs ({rate:.2f}/s), cache={cache_path}")

    await asyncio.gather(*(worker(key, question, chunk) for key, (question, chunk) in missing))
    _save_cache(cache_path, cache)


async def run(args: argparse.Namespace) -> None:
    _load_dotenv_if_present(_ROOT / ".env")
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")

    input_path = Path(args.input)
    out_path = Path(args.out)
    cache_path = Path(args.cache)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, list):
        msg = "Expected payload['results'] list"
        raise TypeError(msg)

    if args.limit_results is not None:
        results = results[: args.limit_results]
        payload["results"] = results
        payload["total_cases"] = len(results)

    pairs: dict[str, tuple[str, str]] = {}
    for row in results:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or row.get("input") or "")
        for chunk in _contexts_for_result(row, args.max_chunks):
            pairs.setdefault(_cache_key(question, chunk), (question, chunk))

    cache = _load_cache(cache_path)
    eval_llm = KiranaJudgeLLM(
        os.environ.get("EVAL_LLM_MODEL_NAME") or os.environ.get("LLM_MODEL_NAME") or os.environ["LLM_MODEL"],
        base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
    )

    print(f"results={len(results)} unique_pairs={len(pairs)} cached={sum(1 for key in pairs if key in cache)}")
    await _score_missing_pairs(
        eval_llm=eval_llm,
        pairs=pairs,
        cache=cache,
        cache_path=cache_path,
        concurrency=args.concurrency,
        save_every=args.save_every,
    )

    for row in results:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or row.get("input") or "")
        contexts = _contexts_for_result(row, args.max_chunks)
        entries = [cache.get(_cache_key(question, chunk), {"score": 0}) for chunk in contexts]
        relevance_scores = [int(entry.get("score", 0)) for entry in entries]
        eiv = [
            (
                entry.get("entity_match"),
                entry.get("intent_match"),
                entry.get("informational_value"),
            )
            for entry in entries
        ]
        metrics = row.setdefault("metrics", {})
        if isinstance(metrics, dict):
            metrics["NDCG Scores"] = {
                "score": _ndcg_exp(relevance_scores),
                "threshold": 0.0,
                "success": bool(relevance_scores),
                "reason": f"Scored {len(relevance_scores)} chunks: {relevance_scores}. EIV: {eiv}",
                "relevance_scores": relevance_scores,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _split_by_product(payload, out_path)
    print(f"saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="autonomous_eval/retrieval_eval_all_v3/pipeline_evaluation_results.json")
    parser.add_argument("--out", default="autonomous_eval/retrieval_eval_all_v3/pipeline_evaluation_results_llm_ndcg.json")
    parser.add_argument("--cache", default="autonomous_eval/retrieval_eval_all_v3/ndcg_relevance_cache.json")
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--limit-results", type=int, default=None)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
