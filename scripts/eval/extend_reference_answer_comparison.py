"""Add same-model references and matched/shuffled comparison metrics."""

# mypy: ignore-errors

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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


QWEN_REFERENCE_KEY = "qwen35_397b"
GPT_OSS_REFERENCE_KEY = "gpt_oss_120b"
DEFAULT_GPT_OSS_MODEL = "openai/gpt-oss-120b"
DEFAULT_QWEN_MODEL = "Qwen/Qwen35-397B-A17B-FP8"
MIN_SHUFFLE_ROWS = 2


def _load_json(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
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
    temperature: float,
) -> str:
    max_attempts = int(os.environ.get("REFERENCE_ANSWER_MAX_RETRIES", "6"))
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": _reference_prompt(question, gold_chunk)}],
                temperature=temperature,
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


def _reference_answers(row: dict[str, Any]) -> dict[str, str]:
    refs = row.get("reference_answers")
    if not isinstance(refs, dict):
        refs = {}
        row["reference_answers"] = refs
    qwen_reference = row.get("reference_answer")
    if isinstance(qwen_reference, str) and qwen_reference:
        refs.setdefault(QWEN_REFERENCE_KEY, qwen_reference)
    return cast("dict[str, str]", refs)


def _comparison(row: dict[str, Any]) -> dict[str, Any]:
    comparison = row.get("reference_comparison")
    if not isinstance(comparison, dict):
        comparison = {}
        row["reference_comparison"] = comparison
    return comparison


def _valid_rows(rows: list[dict[str, Any]], reference_key: str) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    for row in rows:
        refs = _reference_answers(row)
        if row.get("rag_answer") and refs.get(reference_key):
            valid.append(row)
    return valid


def _shuffle_map(rows: list[dict[str, Any]], *, seed: int) -> dict[str, dict[str, Any]]:
    if len(rows) < MIN_SHUFFLE_ROWS:
        return {}
    shuffled = rows[:]
    rng = random.Random(seed)  # noqa: S311 - deterministic eval baseline, not security.
    while True:
        rng.shuffle(shuffled)
        if all(a.get("test_name") != b.get("test_name") for a, b in zip(rows, shuffled, strict=True)):
            break
    return {str(row.get("test_name")): shuffled_row for row, shuffled_row in zip(rows, shuffled, strict=True)}


async def _generate_missing_gpt_references(
    *,
    rows: list[dict[str, Any]],
    client: AsyncOpenAI,
    model: str,
    out_path: Path,
    payload: dict[str, Any],
    limit: int | None,
    temperature: float,
) -> None:
    generated = 0
    for idx, row in enumerate(rows, start=1):
        refs = _reference_answers(row)
        if refs.get(GPT_OSS_REFERENCE_KEY):
            continue
        if limit is not None and generated >= limit:
            break

        gold_chunk = str(row.get("gold_chunk") or "")
        if not gold_chunk.strip():
            refs[GPT_OSS_REFERENCE_KEY] = ""
            row["gpt_oss_reference_answer_error"] = "missing_gold_chunk"
        else:
            logger.info("Generating gpt-oss reference {}/{}: {}", idx, len(rows), row.get("question", "")[:80])
            refs[GPT_OSS_REFERENCE_KEY] = await _generate_reference_answer(
                client=client,
                model=model,
                question=str(row.get("question") or ""),
                gold_chunk=gold_chunk,
                temperature=temperature,
            )
            row["gpt_oss_reference_answer_error"] = None
        generated += 1
        payload["timestamp"] = datetime.now(UTC).isoformat()
        _save_json(out_path, payload)
        await asyncio.sleep(float(os.environ.get("REFERENCE_ANSWER_THROTTLE_SECONDS", "0.2")))


async def _score_embedding_pairs(
    *,
    pairs: list[tuple[dict[str, Any], str, str, str]],
    embeddings: OpenAIEmbeddings,
    batch_size: int,
) -> None:
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        texts: list[str] = []
        for _row, _reference_key, _kind, reference_text in batch:
            texts.extend([str(_row.get("rag_answer") or ""), reference_text])
        vectors = await embeddings.aembed_documents(texts)
        for offset, (row, reference_key, kind, _reference_text) in enumerate(batch):
            comparison = _comparison(row).setdefault(reference_key, {}).setdefault(kind, {})
            comparison["embedding_cosine"] = _cosine(
                list(vectors[offset * 2]),
                list(vectors[offset * 2 + 1]),
            )


def _score_bertscore_pairs(
    *,
    pairs: list[tuple[dict[str, Any], str, str, str]],
    model_type: str,
    baseline_path: Path | None,
    batch_size: int,
) -> None:
    if not pairs:
        return
    candidates = [str(row.get("rag_answer") or "") for row, _reference_key, _kind, _reference_text in pairs]
    references = [reference_text for _row, _reference_key, _kind, reference_text in pairs]
    precision, recall, f1 = bert_score(
        candidates,
        references,
        lang="ru",
        model_type=model_type,
        batch_size=batch_size,
        verbose=True,
        rescale_with_baseline=baseline_path is not None,
        baseline_path=str(baseline_path) if baseline_path is not None else None,
    )
    for idx, (row, reference_key, kind, _reference_text) in enumerate(pairs):
        comparison = _comparison(row).setdefault(reference_key, {}).setdefault(kind, {})
        comparison["bertscore_precision_rescaled"] = float(precision[idx])
        comparison["bertscore_recall_rescaled"] = float(recall[idx])
        comparison["bertscore_f1_rescaled"] = float(f1[idx])


async def _score_comparison_sets(
    *,
    rows: list[dict[str, Any]],
    reference_keys: list[str],
    embeddings: OpenAIEmbeddings,
    embedding_batch_size: int,
    bertscore_model: str,
    bertscore_baseline_path: Path | None,
    bertscore_batch_size: int,
    seed: int,
) -> None:
    embedding_pairs: list[tuple[dict[str, Any], str, str, str]] = []
    bertscore_pairs: list[tuple[dict[str, Any], str, str, str]] = []

    for reference_key in reference_keys:
        valid = _valid_rows(rows, reference_key)
        shuffled_by_name = _shuffle_map(valid, seed=seed)
        for row in valid:
            refs = _reference_answers(row)
            matched_reference = refs[reference_key]
            shuffled_row = shuffled_by_name.get(str(row.get("test_name")))
            shuffled_reference = (
                _reference_answers(shuffled_row).get(reference_key, "") if shuffled_row is not None else ""
            )
            for kind, reference_text in (("matched", matched_reference), ("shuffled", shuffled_reference)):
                if not reference_text:
                    continue
                comparison = _comparison(row).setdefault(reference_key, {}).setdefault(kind, {})
                comparison["reference_test_name"] = str(
                    row.get("test_name") if kind == "matched" else shuffled_row.get("test_name"),
                )
                comparison["token_f1"] = _token_f1(str(row.get("rag_answer") or ""), reference_text)
                embedding_pairs.append((row, reference_key, kind, reference_text))
                bertscore_pairs.append((row, reference_key, kind, reference_text))

    await _score_embedding_pairs(pairs=embedding_pairs, embeddings=embeddings, batch_size=embedding_batch_size)
    _score_bertscore_pairs(
        pairs=bertscore_pairs,
        model_type=bertscore_model,
        baseline_path=bertscore_baseline_path,
        batch_size=bertscore_batch_size,
    )


def _summarize_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for reference_key in (QWEN_REFERENCE_KEY, GPT_OSS_REFERENCE_KEY):
        summary[reference_key] = {}
        for kind in ("matched", "shuffled"):
            summary[reference_key][kind] = {}
            for metric in ("token_f1", "embedding_cosine", "bertscore_f1_rescaled"):
                values = [
                    float(row["reference_comparison"][reference_key][kind][metric])
                    for row in rows
                    if isinstance(row.get("reference_comparison"), dict)
                    and isinstance(row["reference_comparison"].get(reference_key), dict)
                    and isinstance(row["reference_comparison"][reference_key].get(kind), dict)
                    and row["reference_comparison"][reference_key][kind].get(metric) is not None
                ]
                summary[reference_key][kind][metric] = {
                    "n": len(values),
                    "mean": float(np.mean(values)) if values else None,
                    "median": float(np.median(values)) if values else None,
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                }
    return summary


async def run(args: argparse.Namespace) -> None:
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")

    payload = _load_json(args.input)
    rows = [row for row in payload.get("results", []) if isinstance(row, dict)]

    payload["reference_answer_models"] = {
        QWEN_REFERENCE_KEY: payload.get("reference_answer_model") or DEFAULT_QWEN_MODEL,
        GPT_OSS_REFERENCE_KEY: args.gpt_oss_model,
    }
    payload["comparison_baselines"] = {
        "shuffle_seed": args.shuffle_seed,
        "bertscore_baseline_path": str(args.bertscore_baseline_path) if args.bertscore_baseline_path else None,
    }

    if not args.skip_generation:
        llm_client = AsyncOpenAI(
            base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        )
        await _generate_missing_gpt_references(
            rows=rows,
            client=llm_client,
            model=args.gpt_oss_model,
            out_path=args.input,
            payload=payload,
            limit=args.limit,
            temperature=args.reference_temperature,
        )

    embeddings_model = args.embedding_model or os.environ.get("EVAL_EMBEDDINGS_MODEL_NAME") or "Qwen/Qwen3-Embedding-4B"
    embeddings = OpenAIEmbeddings(
        model=embeddings_model,
        openai_api_base=os.environ.get("EMBEDDINGS_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        openai_api_key=os.environ.get("EMBEDDINGS_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY"),
    )
    await _score_comparison_sets(
        rows=rows,
        reference_keys=[QWEN_REFERENCE_KEY, GPT_OSS_REFERENCE_KEY],
        embeddings=embeddings,
        embedding_batch_size=args.embedding_batch_size,
        bertscore_model=args.bertscore_model,
        bertscore_baseline_path=args.bertscore_baseline_path,
        bertscore_batch_size=args.bertscore_batch_size,
        seed=args.shuffle_seed,
    )

    payload["timestamp"] = datetime.now(UTC).isoformat()
    payload["comparison_summary"] = _summarize_comparisons(rows)
    _save_json(args.input, payload)
    print(json.dumps(payload["comparison_summary"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("autonomous_eval/reference_answer_eval_all_v3/reference_answer_metrics.json"))
    parser.add_argument("--gpt-oss-model", default=DEFAULT_GPT_OSS_MODEL)
    parser.add_argument("--reference-temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--embedding-model", default="")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--bertscore-model", default="xlm-roberta-large")
    parser.add_argument("--bertscore-baseline-path", type=Path, default=Path("autonomous_eval/reference_answer_eval_all_v3/bertscore_custom_ru_xlm_roberta_large_baseline.tsv"))
    parser.add_argument("--bertscore-batch-size", type=int, default=8)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
