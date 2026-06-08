"""Run a quick LLM-assisted NER evaluation over exported system mentions."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv
from loguru import logger
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

DEFAULT_MODEL = "Qwen/Qwen35-397B-A17B-FP8"
ENTITY_TYPES = {"PERSON", "LOCATION", "ORGANIZATION", "ARTIFACT", "EVENT", "OTHER"}
NER_PROMPT_VERSION = "llm_gold_mentions_v1"
MIN_CONTEXT_CHARS = 120


def _load_json(path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(path.read_text(encoding="utf-8")))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    return match.group(1).strip() if match else stripped


def _loads_llm_json(text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(text)
    try:
        return cast("dict[str, Any]", json.loads(cleaned))
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return cast("dict[str, Any]", json.loads(cleaned[start : end + 1]))


def _norm(text: str) -> str:
    value = text.casefold().replace("ё", "е")
    value = re.sub(r"[^\wа-яА-Я-]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _canonical_type(value: object) -> str:
    text = str(value or "OTHER").strip().upper()
    return text if text in ENTITY_TYPES else "OTHER"


def _normalise_entities(raw: object) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        norm = _norm(text)
        if not norm:
            continue
        typ = _canonical_type(item.get("type"))
        key = (norm, typ)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "text": text,
                "type": typ,
                "normalized": norm,
            },
        )
    return out


def _prompt(context: str) -> str:
    return f"""Разметь именованные сущности в русском художественном фрагменте.

Правила:
- Извлекай только сущности, явно присутствующие в тексте.
- Не включай обычные нарицательные слова без имени: "дворецкий", "конногвардеец", "хозяин".
- Если нарицательное слово используется как устойчивое имя персонажа, можно включить его как PERSON.
- Типы: PERSON, LOCATION, ORGANIZATION, ARTIFACT, EVENT, OTHER.
- Для каждого уникального упоминания верни короткую форму ровно из текста.
- Не выдумывай сущности из контекста вне фрагмента.

Фрагмент:
{context}

Верни строго JSON:
{{
  "entities": [
    {{"text": "имя из текста", "type": "PERSON|LOCATION|ORGANIZATION|ARTIFACT|EVENT|OTHER"}}
  ]
}}"""


async def _chat_json(client: AsyncOpenAI, model: str, prompt: str) -> dict[str, Any]:
    max_attempts = int(os.environ.get("NER_LLM_MAX_RETRIES", "5"))
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                msg = "LLM response content is not a string"
                raise TypeError(msg)
            return _loads_llm_json(content)
        except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError, json.JSONDecodeError) as exc:
            if attempt >= max_attempts:
                raise
            delay = min(45.0, 2.0**attempt)
            logger.warning("NER LLM call failed on attempt {}/{}: {}. Sleeping {:.1f}s", attempt, max_attempts, repr(exc), delay)
            await asyncio.sleep(delay)
    msg = "unreachable retry state"
    raise RuntimeError(msg)


def _build_cases(payload: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for mention in payload.get("mentions", []):
        if not isinstance(mention, dict):
            continue
        context = str(mention.get("context") or "").strip()
        chunk_id = str(mention.get("chunk_id") or "")
        if not context or len(context) < MIN_CONTEXT_CHARS or not chunk_id:
            continue
        case = grouped.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "context": context,
                "system_entities": [],
            },
        )
        case["system_entities"].append(
            {
                "text": str(mention.get("entity_text") or "").strip(),
                "type": _canonical_type(mention.get("entity_type")),
            },
        )
    cases = list(grouped.values())
    cases.sort(key=lambda c: str(c["chunk_id"]))
    return cases[:limit]


def _match_entities(system_entities: list[dict[str, str]], gold_entities: list[dict[str, str]]) -> dict[str, Any]:
    unmatched_gold = gold_entities.copy()
    matches: list[dict[str, Any]] = []
    false_positive: list[dict[str, str]] = []
    for entity in system_entities:
        sys_norm = entity["normalized"]
        match_idx = next(
            (
                idx
                for idx, gold in enumerate(unmatched_gold)
                if sys_norm == gold["normalized"] or sys_norm in gold["normalized"] or gold["normalized"] in sys_norm
            ),
            None,
        )
        if match_idx is None:
            false_positive.append(entity)
            continue
        gold = unmatched_gold.pop(match_idx)
        matches.append(
            {
                "system": entity,
                "gold": gold,
                "type_match": entity["type"] == gold["type"],
            },
        )
    return {
        "matches": matches,
        "false_positive": false_positive,
        "false_negative": unmatched_gold,
    }


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(len(r["matches"]) for r in results)
    fp = sum(len(r["false_positive"]) for r in results)
    fn = sum(len(r["false_negative"]) for r in results)
    type_matches = sum(1 for r in results for m in r["matches"] if m["type_match"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    type_accuracy = type_matches / tp if tp else 0.0
    return {
        "cases": len(results),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "type_accuracy_on_matched": type_accuracy,
    }


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "chunk_id",
                "system_count",
                "gold_count",
                "matches",
                "false_positive",
                "false_negative",
                "precision",
                "recall",
                "f1",
                "type_accuracy",
            ],
        )
        writer.writeheader()
        for row in results:
            tp = len(row["matches"])
            fp = len(row["false_positive"])
            fn = len(row["false_negative"])
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            type_matches = sum(1 for match in row["matches"] if match["type_match"])
            writer.writerow(
                {
                    "chunk_id": row["chunk_id"],
                    "system_count": len(row["system_entities"]),
                    "gold_count": len(row["gold_entities"]),
                    "matches": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "precision": f"{precision:.6f}",
                    "recall": f"{recall:.6f}",
                    "f1": f"{f1:.6f}",
                    "type_accuracy": f"{(type_matches / tp if tp else 0.0):.6f}",
                },
            )


async def run(args: argparse.Namespace) -> None:
    load_dotenv(_ROOT / ".env")
    payload = _load_json(args.input)
    cases = _build_cases(payload, args.limit)
    client = AsyncOpenAI(
        base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        timeout=float(os.environ.get("NER_LLM_TIMEOUT_SEC", "120")),
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def process(case: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            gold_payload = await _chat_json(client, args.model, _prompt(str(case["context"])))
        system_entities = _normalise_entities(case["system_entities"])
        gold_entities = _normalise_entities(gold_payload.get("entities"))
        matched = _match_entities(system_entities, gold_entities)
        return {
            "chunk_id": case["chunk_id"],
            "context": case["context"],
            "system_entities": system_entities,
            "gold_entities": gold_entities,
            **matched,
        }

    results = await asyncio.gather(*(process(case) for case in cases))
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for row in results:
        for match in row["matches"]:
            by_type[match["gold"]["type"]]["tp"] += 1
        for entity in row["false_positive"]:
            by_type[entity["type"]]["fp"] += 1
        for entity in row["false_negative"]:
            by_type[entity["type"]]["fn"] += 1
    per_type = {}
    for typ, counts in sorted(by_type.items()):
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_type[typ] = {
            **counts,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    summary = {
        "schema": "ner_llm_eval_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "input_path": str(args.input),
        "model": args.model,
        "prompt_version": NER_PROMPT_VERSION,
        "summary": _aggregate(results),
        "per_type": per_type,
        "results": results,
    }
    _save_json(args.out_dir / "ner_llm_eval_results.json", summary)
    _write_csv(args.out_dir / "ner_llm_eval_summary.csv", results)
    print(json.dumps({"summary": summary["summary"], "per_type": per_type}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("ner_mentions.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("autonomous_eval/ner_llm_eval_v1"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default=os.environ.get("NER_LLM_MODEL", DEFAULT_MODEL))
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
