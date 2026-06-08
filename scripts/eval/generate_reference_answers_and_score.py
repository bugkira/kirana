"""Generate gold-chunk reference answers and compare RAG answers against them."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
from bert_score import score as bert_score  # pylint: disable=import-error
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from loguru import logger
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


REFERENCE_MODEL = "Qwen/Qwen35-397B-A17B-FP8"


def _load_json(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[\wёЁ]+", text.lower(), flags=re.UNICODE)


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    ref_counts: dict[str, int] = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    overlap = 0
    for token in pred_tokens:
        count = ref_counts.get(token, 0)
        if count > 0:
            overlap += 1
            ref_counts[token] = count - 1

    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _extract_gold_chunk(row: dict[str, Any]) -> str:
    meta = row.get("additional_metadata")
    if not isinstance(meta, dict):
        return ""
    gold_chunk_id = str(meta.get("ground_truth_chunk_id") or "")
    candidates = meta.get("retrieval_metrics_full_context") or meta.get("full_retrieval_context") or []
    if not isinstance(candidates, list):
        return ""
    for item in candidates:
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id") or (item.get("metadata") or {}).get("chunk_id") or "")
        if chunk_id == gold_chunk_id:
            return str(item.get("content") or item.get("page_content") or "")
    return ""


def _source_id(row: dict[str, Any]) -> str:
    meta = row.get("additional_metadata")
    if not isinstance(meta, dict):
        return ""
    return str(meta.get("source_id") or "")


def _case_id(row: dict[str, Any]) -> str:
    meta = row.get("additional_metadata")
    if not isinstance(meta, dict):
        return str(row.get("test_name") or "")
    return str(meta.get("case_id") or row.get("test_name") or "")


def _reference_prompt(question: str, gold_chunk: str) -> str:
    return f"""Ты отвечаешь на вопрос строго по эталонному фрагменту текста.

Требования:
- Дай краткий, прямой ответ на русском языке.
- Используй только информацию из фрагмента.
- Не пересказывай весь фрагмент.
- Если в фрагменте недостаточно данных, явно скажи, чего не хватает.

Вопрос:
{question}

Эталонный фрагмент:
{gold_chunk}

Ответ:"""


async def _generate_reference_answer(
    *,
    client: AsyncOpenAI,
    model: str,
    question: str,
    gold_chunk: str,
) -> str:
    max_attempts = int(os.environ.get("REFERENCE_ANSWER_MAX_RETRIES", "6"))
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": _reference_prompt(question, gold_chunk)}],
                temperature=0.0,
            )
            content = response.choices[0].message.content
            return content.strip() if isinstance(content, str) else ""
        except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError) as exc:
            if attempt >= max_attempts:
                raise
            delay = min(90.0, 2.0**attempt)
            logger.warning(
                "Reference answer generation failed on attempt {}/{}: {}. Sleeping {:.1f}s",
                attempt,
                max_attempts,
                repr(exc),
                delay,
            )
            await asyncio.sleep(delay)
    return ""


def _empty_payload(*, input_path: Path, model: str, embeddings_model: str, bertscore_model: str) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "input_path": str(input_path),
        "reference_answer_model": model,
        "embedding_model": embeddings_model,
        "bertscore_model": bertscore_model,
        "total_cases": 0,
        "results": [],
        "summary": {},
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "token_f1",
        "embedding_cosine",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
        "bertscore_precision_rescaled",
        "bertscore_recall_rescaled",
        "bertscore_f1_rescaled",
    ]
    summary: dict[str, Any] = {"cases": len(rows)}
    for metric in metrics:
        vals = [
            float(row["metrics"][metric])
            for row in rows
            if isinstance(row.get("metrics"), dict) and row["metrics"].get(metric) is not None
        ]
        summary[metric] = {
            "n": len(vals),
            "mean": float(sum(vals) / len(vals)) if vals else None,
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
        }
    return summary


async def _generate_missing_references(
    *,
    rows: list[dict[str, Any]],
    client: AsyncOpenAI,
    model: str,
    out_path: Path,
    payload: dict[str, Any],
    limit: int | None,
) -> None:
    generated = 0
    for idx, row in enumerate(rows, start=1):
        if row.get("reference_answer"):
            continue
        if limit is not None and generated >= limit:
            break
        gold_chunk = str(row.get("gold_chunk") or "")
        if not gold_chunk.strip():
            row["reference_answer"] = ""
            row["reference_answer_error"] = "missing_gold_chunk"
        else:
            logger.info("Generating reference answer {}/{}: {}", idx, len(rows), row.get("question", "")[:80])
            row["reference_answer"] = await _generate_reference_answer(
                client=client,
                model=model,
                question=str(row.get("question") or ""),
                gold_chunk=gold_chunk,
            )
            row["reference_answer_error"] = None
        generated += 1
        payload["timestamp"] = datetime.now(UTC).isoformat()
        payload["total_cases"] = len(rows)
        payload["summary"] = _summarize(rows)
        _save_json(out_path, payload)
        await asyncio.sleep(float(os.environ.get("REFERENCE_ANSWER_THROTTLE_SECONDS", "0.2")))


async def _score_embeddings(
    *,
    rows: list[dict[str, Any]],
    embeddings: OpenAIEmbeddings,
    batch_size: int,
) -> None:
    pending = [
        row for row in rows
        if row.get("reference_answer") and row.get("rag_answer") and row["metrics"].get("embedding_cosine") is None
    ]
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        texts: list[str] = []
        for row in batch:
            texts.extend([str(row["rag_answer"]), str(row["reference_answer"])])
        vectors = await embeddings.aembed_documents(texts)
        for offset, row in enumerate(batch):
            row["metrics"]["embedding_cosine"] = _cosine(
                list(vectors[offset * 2]),
                list(vectors[offset * 2 + 1]),
            )


def _score_bertscore(
    *,
    rows: list[dict[str, Any]],
    model_type: str,
    batch_size: int,
    rescale_with_baseline: bool,
    lang: str,
    baseline_path: Path | None,
    force: bool,
) -> None:
    precision_key = "bertscore_precision_rescaled" if rescale_with_baseline else "bertscore_precision"
    recall_key = "bertscore_recall_rescaled" if rescale_with_baseline else "bertscore_recall"
    f1_key = "bertscore_f1_rescaled" if rescale_with_baseline else "bertscore_f1"
    pending = [
        row for row in rows
        if row.get("reference_answer")
        and row.get("rag_answer")
        and (force or row["metrics"].get(f1_key) is None)
    ]
    if not pending:
        return
    candidates = [str(row["rag_answer"]) for row in pending]
    references = [str(row["reference_answer"]) for row in pending]
    precision, recall, f1 = bert_score(
        candidates,
        references,
        lang=lang,
        model_type=model_type,
        batch_size=batch_size,
        verbose=True,
        rescale_with_baseline=rescale_with_baseline,
        baseline_path=str(baseline_path) if baseline_path is not None else None,
    )
    for idx, row in enumerate(pending):
        row["metrics"][precision_key] = float(precision[idx])
        row["metrics"][recall_key] = float(recall[idx])
        row["metrics"][f1_key] = float(f1[idx])


def _prepare_rows(input_payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_rows = input_payload.get("results")
    if not isinstance(raw_rows, list):
        msg = "input payload must contain results list"
        raise TypeError(msg)

    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, dict):
            continue
        rag_answer = str(raw.get("actual_output") or "")
        reference_answer = str(raw.get("reference_answer") or "")
        rows.append(
            {
                "test_name": str(raw.get("test_name") or f"test_case_{index}"),
                "case_id": _case_id(raw),
                "source_id": _source_id(raw),
                "product": raw.get("product"),
                "question": str(raw.get("question") or ""),
                "gold_chunk_id": str((raw.get("additional_metadata") or {}).get("ground_truth_chunk_id") or ""),
                "gold_chunk": _extract_gold_chunk(raw),
                "rag_answer": rag_answer,
                "reference_answer": reference_answer,
                "reference_answer_error": None,
                "metrics": {
                    "token_f1": _token_f1(rag_answer, reference_answer) if reference_answer else None,
                    "embedding_cosine": None,
                    "bertscore_precision": None,
                    "bertscore_recall": None,
                    "bertscore_f1": None,
                    "bertscore_precision_rescaled": None,
                    "bertscore_recall_rescaled": None,
                    "bertscore_f1_rescaled": None,
                },
            },
        )
    return rows


async def run(args: argparse.Namespace) -> None:
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")

    input_payload = _load_json(args.input)
    embeddings_model = args.embedding_model or os.environ.get("EVAL_EMBEDDINGS_MODEL_NAME") or "Qwen/Qwen3-Embedding-4B"
    bertscore_model = args.bertscore_model or os.environ.get("BERTSCORE_MODEL") or "xlm-roberta-large"

    if args.out.exists() and not args.no_resume:
        payload = _load_json(args.out)
        rows = cast("list[dict[str, Any]]", payload.get("results") or [])
    else:
        rows = _prepare_rows(input_payload)
        payload = _empty_payload(
            input_path=args.input,
            model=args.reference_model,
            embeddings_model=embeddings_model,
            bertscore_model=bertscore_model,
        )
        payload["results"] = rows

    llm_client = AsyncOpenAI(
        base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
    )
    await _generate_missing_references(
        rows=rows,
        client=llm_client,
        model=args.reference_model,
        out_path=args.out,
        payload=payload,
        limit=args.limit,
    )

    for row in rows:
        if row.get("reference_answer"):
            row["metrics"]["token_f1"] = _token_f1(str(row.get("rag_answer") or ""), str(row["reference_answer"]))

    if not args.skip_embeddings:
        embeddings = OpenAIEmbeddings(
            model=embeddings_model,
            openai_api_base=os.environ.get("EMBEDDINGS_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            openai_api_key=os.environ.get("EMBEDDINGS_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY"),
        )
        await _score_embeddings(rows=rows, embeddings=embeddings, batch_size=args.embedding_batch_size)

    if not args.skip_bertscore:
        _score_bertscore(
            rows=rows,
            model_type=bertscore_model,
            batch_size=args.bertscore_batch_size,
            rescale_with_baseline=args.bertscore_rescale,
            lang=args.bertscore_lang,
            baseline_path=args.bertscore_baseline_path,
            force=args.force_bertscore,
        )

    payload["timestamp"] = datetime.now(UTC).isoformat()
    payload["total_cases"] = len(rows)
    payload["bertscore_rescaled_available"] = any(
        isinstance(row.get("metrics"), dict) and row["metrics"].get("bertscore_f1_rescaled") is not None
        for row in rows
    )
    if args.bertscore_rescale:
        payload["bertscore_rescale"] = {
            "lang": args.bertscore_lang,
            "baseline_path": str(args.bertscore_baseline_path) if args.bertscore_baseline_path else None,
        }
    payload["summary"] = _summarize(rows)
    _save_json(args.out, payload)
    print(f"saved={args.out} cases={len(rows)}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("autonomous_eval/merged_eval_all_v3/pipeline_evaluation_results_rrf_rag_answers_by_book.json"))
    parser.add_argument("--out", type=Path, default=Path("autonomous_eval/reference_answer_eval_all_v3/reference_answer_metrics.json"))
    parser.add_argument("--reference-model", default=REFERENCE_MODEL)
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--bertscore-model", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--bertscore-batch-size", type=int, default=8)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--bertscore-rescale", action="store_true")
    parser.add_argument("--bertscore-lang", default="ru")
    parser.add_argument("--bertscore-baseline-path", type=Path, default=None)
    parser.add_argument("--force-bertscore", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
