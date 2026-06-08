"""Evaluate Fact Match Rate for saved RAG answers."""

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

from dotenv import load_dotenv
from loguru import logger
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


DEFAULT_JUDGE_MODEL = "Qwen/Qwen35-397B-A17B-FP8"
FMR_PROMPT_VERSION = "question_focused_v3"
LABELS = {"entailment", "neutral", "contradiction"}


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
    if match:
        return match.group(1).strip()
    return stripped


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


def _fact_generation_prompt(question: str, gold_chunk: str) -> str:
    return f"""Извлеки обязательные факты для оценки ответа на вопрос.

Цель FMR: проверить, покрывает ли RAG-ответ смысл эталонного ответа на вопрос,
а не пересказывает ли он все детали эталонного фрагмента.

Требования:
- Используй только эталонный фрагмент.
- Сначала мысленно сформулируй краткий эталонный ответ на вопрос, но не выводи его.
- Верни 2-4 атомарных факта, без которых ответ на вопрос был бы неполным или неверным.
- Каждый факт должен быть проверяемым по RAG-ответу даже при переформулировке.
- Не включай фоновые детали, описание сцены, цитатную атрибуцию и сведения о том, кто именно сказал/спросил,
  если это не требуется самим вопросом.
- В поле text не переноси provenance из фрагмента: избегай формулировок "X говорит/объявляет/сообщает/спрашивает",
  если вопрос не спрашивает именно о говорящем. Пиши сам проверяемый смысл: "сегодня полнолуние",
  а не "мышь объявляет, что сегодня полнолуние".
- Для вопросов "почему" включай причинные факты; для "кто" - идентичность и роль; для "как" - механизм.
- Не делай факт слишком широким: один факт = одно утверждение.
- Не добавляй факт только потому, что он есть в фрагменте: он должен быть нужен именно для ответа на вопрос.

Вопрос:
{question}

Эталонный фрагмент:
{gold_chunk}

Верни строго JSON:
{{
  "required_facts": [
    {{
      "id": "f1",
      "text": "атомарный факт",
      "source_quote": "короткая цитата из фрагмента, на которой основан факт"
    }}
  ]
}}"""


def _fact_judge_prompt(question: str, rag_answer: str, facts: list[dict[str, str]]) -> str:
    return f"""Оцени, подтверждает ли RAG-ответ обязательные факты.

Метки:
- entailment: факт явно следует из ответа;
- neutral: ответ не противоречит факту, но не подтверждает его достаточно явно;
- contradiction: ответ противоречит факту.

Важно:
- Оцени только RAG-ответ, не эталонный фрагмент.
- Считай entailment, если факт следует из ответа по смыслу, даже если он выражен другими словами.
- Не требуй дословных цитат, ссылок, имён говорящих или source_quote: оцени только содержание факта.
- Если факт отсутствует в ответе, ставь neutral.
- Если ответ говорит обратное, заменяет ключевую сущность/причину на несовместимую или явно отрицает факт,
  ставь contradiction.

Вопрос:
{question}

RAG-ответ:
{rag_answer}

Факты:
{json.dumps(facts, ensure_ascii=False, indent=2)}

Верни строго JSON:
{{
  "judgments": [
    {{
      "id": "f1",
      "label": "entailment|neutral|contradiction",
      "reason": "краткое объяснение"
    }}
  ]
}}"""


async def _chat_json(client: AsyncOpenAI, model: str, prompt: str, extra_body: dict[str, Any] | None) -> dict[str, Any]:
    max_attempts = int(os.environ.get("FMR_MAX_RETRIES", "5"))
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                extra_body=extra_body,
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                msg = "LLM response content is not a string"
                raise TypeError(msg)
            return _loads_llm_json(content)
        except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError, json.JSONDecodeError) as exc:
            if attempt >= max_attempts:
                raise
            delay = min(60.0, 2.0**attempt)
            logger.warning("LLM JSON call failed on attempt {}/{}: {}. Sleeping {:.1f}s", attempt, max_attempts, repr(exc), delay)
            await asyncio.sleep(delay)
    msg = "unreachable retry state"
    raise RuntimeError(msg)


def _normalise_facts(payload: dict[str, Any]) -> list[dict[str, str]]:
    raw = payload.get("required_facts")
    if not isinstance(raw, list):
        return []
    facts: list[dict[str, str]] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        facts.append(
            {
                "id": str(item.get("id") or f"f{idx}"),
                "text": text,
                "source_quote": str(item.get("source_quote") or "").strip(),
            },
        )
    return facts[:5]


def _normalise_judgments(payload: dict[str, Any], facts: list[dict[str, str]]) -> list[dict[str, str]]:
    raw = payload.get("judgments")
    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        by_id = {str(item.get("id")): item for item in raw if isinstance(item, dict)}

    judgments: list[dict[str, str]] = []
    for fact in facts:
        raw_judgment = by_id.get(fact["id"], {})
        label = str(raw_judgment.get("label") or "neutral").strip().lower()
        if label not in LABELS:
            label = "neutral"
        judgments.append(
            {
                "id": fact["id"],
                "label": label,
                "reason": str(raw_judgment.get("reason") or "").strip(),
            },
        )
    return judgments


def _score_case(facts: list[dict[str, str]], judgments: list[dict[str, str]]) -> dict[str, Any]:
    total = len(facts)
    counts = dict.fromkeys(sorted(LABELS), 0)
    for judgment in judgments:
        counts[judgment["label"]] = counts.get(judgment["label"], 0) + 1
    return {
        "total_facts": total,
        "entailment": counts.get("entailment", 0),
        "neutral": counts.get("neutral", 0),
        "contradiction": counts.get("contradiction", 0),
        "fmr": counts.get("entailment", 0) / total if total else None,
        "neutral_rate": counts.get("neutral", 0) / total if total else None,
        "contradiction_rate": counts.get("contradiction", 0) / total if total else None,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if isinstance(row.get("score"), dict) and row["score"].get("fmr") is not None]
    total_facts = sum(int(row["score"]["total_facts"]) for row in scored)
    entailment = sum(int(row["score"]["entailment"]) for row in scored)
    neutral = sum(int(row["score"]["neutral"]) for row in scored)
    contradiction = sum(int(row["score"]["contradiction"]) for row in scored)
    case_scores = [float(row["score"]["fmr"]) for row in scored]
    return {
        "processed_cases": len(rows),
        "cases": len(scored),
        "unscored_cases": len(rows) - len(scored),
        "total_facts": total_facts,
        "micro_fmr": entailment / total_facts if total_facts else None,
        "macro_fmr": sum(case_scores) / len(case_scores) if case_scores else None,
        "neutral_rate": neutral / total_facts if total_facts else None,
        "contradiction_rate": contradiction / total_facts if total_facts else None,
    }


async def run(args: argparse.Namespace) -> None:
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")

    source = _load_json(args.input)
    source_rows = [row for row in source.get("results", []) if isinstance(row, dict)]
    eligible = [
        row
        for row in source_rows
        if isinstance(row.get("gold_chunk"), str)
        and row["gold_chunk"].strip()
        and isinstance(row.get("rag_answer"), str)
        and row["rag_answer"].strip()
    ]
    if args.limit is not None:
        eligible = eligible[: args.limit]

    if args.out.exists() and not args.no_resume:
        payload = _load_json(args.out)
        results = [row for row in payload.get("results", []) if isinstance(row, dict)]
    else:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "input_path": str(args.input),
            "fact_model": args.fact_model,
            "judge_model": args.judge_model,
            "reasoning_effort": args.reasoning_effort or "none",
            "prompt_version": FMR_PROMPT_VERSION,
            "results": [],
            "summary": {},
        }
        results = []

    done = {str(row.get("test_name")) for row in results}
    client = AsyncOpenAI(
        base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
    )
    extra_body = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None

    for idx, row in enumerate(eligible, start=1):
        test_name = str(row.get("test_name") or f"case_{idx}")
        if test_name in done:
            continue
        logger.info("FMR case {}/{}: {}", idx, len(eligible), str(row.get("question", ""))[:90])
        facts_payload = await _chat_json(
            client,
            args.fact_model,
            _fact_generation_prompt(str(row.get("question") or ""), str(row.get("gold_chunk") or "")),
            extra_body,
        )
        facts = _normalise_facts(facts_payload)
        judgments_payload = await _chat_json(
            client,
            args.judge_model,
            _fact_judge_prompt(str(row.get("question") or ""), str(row.get("rag_answer") or ""), facts),
            extra_body,
        )
        judgments = _normalise_judgments(judgments_payload, facts)
        result = {
            "test_name": test_name,
            "product": row.get("product"),
            "question": row.get("question"),
            "rag_answer": row.get("rag_answer"),
            "required_facts": facts,
            "judgments": judgments,
            "score": _score_case(facts, judgments),
        }
        results.append(result)
        payload["timestamp"] = datetime.now(UTC).isoformat()
        payload["results"] = results
        payload["summary"] = _summarize(results)
        _save_json(args.out, payload)
        await asyncio.sleep(float(os.environ.get("FMR_CASE_THROTTLE_SECONDS", "0.2")))

    payload["timestamp"] = datetime.now(UTC).isoformat()
    payload["results"] = results
    payload["summary"] = _summarize(results)
    _save_json(args.out, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("autonomous_eval/reference_answer_eval_all_v3/reference_answer_metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("autonomous_eval/fmr_eval_smoke_v3/fmr_results.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fact-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--no-resume", action="store_true")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
