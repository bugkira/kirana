"""Generate query reformulations and summarize retrieval robustness."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

VARIANT_TYPES = ("short", "conversational", "synonymic", "focus_shift")
DEFAULT_MODEL = "openai/gpt-oss-120b"
STABILITY_TOP_K = 7
K_VALUES = tuple(range(1, 11))


@dataclass(frozen=True)
class SourceCase:
    case_id: str
    source_id: str
    question: str
    gold_chunk_id: str
    dataset_file: str
    notes: str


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


def _load_cases(dataset_dir: Path) -> list[SourceCase]:
    cases: list[SourceCase] = []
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
                SourceCase(
                    case_id=str(row["case_id"]),
                    source_id=str(row["source_id"]),
                    question=str(row["question"]),
                    gold_chunk_id=gold,
                    dataset_file=path.name,
                    notes=str(row.get("notes") or ""),
                ),
            )
    return cases


def _select_cases(
    cases: list[SourceCase],
    *,
    limit: int,
    seed: int,
    min_source_cases: int,
) -> list[SourceCase]:
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling for reproducible evaluation.
    by_source: dict[str, list[SourceCase]] = defaultdict(list)
    for case in cases:
        by_source[case.source_id].append(case)
    by_source = {
        source_id: source_cases
        for source_id, source_cases in by_source.items()
        if len(source_cases) >= min_source_cases
    }

    selected: list[SourceCase] = []
    sources = sorted(by_source)
    base_quota = max(1, limit // max(1, len(sources)))
    for source_id in sources:
        source_cases = list(by_source[source_id])
        rng.shuffle(source_cases)
        selected.extend(source_cases[:base_quota])

    if len(selected) < limit:
        selected_ids = {case.case_id for case in selected}
        remaining = [case for case in cases if case.case_id not in selected_ids]
        rng.shuffle(remaining)
        selected.extend(remaining[: limit - len(selected)])

    return selected[:limit]


def _prompt(question: str) -> str:
    return f"""Сгенерируй четыре переформулировки вопроса для проверки устойчивости поиска.

Требования:
- Сохрани тот же смысл и тот же ожидаемый ответ.
- Не добавляй новых фактов, имён или деталей.
- Не делай вопрос шире исходного.
- Верни строго JSON без markdown.

Типы:
- short: короткая поисковая формулировка.
- conversational: естественная разговорная формулировка.
- synonymic: формулировка с синонимами и другой грамматикой.
- focus_shift: тот же вопрос, но с другим порядком акцентов.

Исходный вопрос:
{question}

Формат:
{{"variants":[{{"type":"short","query":"..."}},{{"type":"conversational","query":"..."}},{{"type":"synonymic","query":"..."}},{{"type":"focus_shift","query":"..."}}]}}"""


def _json_from_text(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        stripped = stripped[start : end + 1]
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        msg = "LLM response is not a JSON object"
        raise TypeError(msg)
    return parsed


def _require_variants_list(payload: dict[str, Any]) -> list[Any]:
    raw_variants = payload.get("variants")
    if not isinstance(raw_variants, list):
        msg = "missing variants list"
        raise TypeError(msg)
    return raw_variants


async def _generate_variants(client: AsyncOpenAI, *, model: str, question: str) -> list[dict[str, str]]:
    max_attempts = int(os.environ.get("QUERY_FORMULATION_MAX_RETRIES", "5"))
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": _prompt(question)}],
                temperature=0.2,
            )
            content = response.choices[0].message.content or ""
            payload = _json_from_text(content)
            raw_variants = _require_variants_list(payload)
            by_type: dict[str, str] = {}
            for item in raw_variants:
                if not isinstance(item, dict):
                    continue
                variant_type = str(item.get("type") or "").strip()
                query = str(item.get("query") or "").strip()
                if variant_type in VARIANT_TYPES and query:
                    by_type[variant_type] = query
            return [{"type": variant_type, "query": by_type[variant_type]} for variant_type in VARIANT_TYPES if variant_type in by_type]
        except (APIConnectionError, APIStatusError, APITimeoutError, RateLimitError, TypeError, json.JSONDecodeError) as exc:
            if attempt >= max_attempts:
                raise
            delay = min(60.0, 2.0**attempt)
            print(f"variant generation failed attempt={attempt}/{max_attempts}: {exc!r}; sleep={delay:.1f}s")
            await asyncio.sleep(delay)
    return []


def _dataset_row(case: SourceCase, *, query: str, variant_type: str, variant_index: int) -> dict[str, Any]:
    return {
        "case_id": f"{case.case_id}__qf_{variant_type}_{variant_index}",
        "source_id": case.source_id,
        "question": query,
        "must_have_quotes": [],
        "must_have_keywords": [],
        "notes": (
            "query-formulation-eval"
            f" | original_case_id={case.case_id}"
            f" | variant_type={variant_type}"
            f" | variant_index={variant_index}"
            f" | original_question={case.question}"
            f" | source_dataset_file={case.dataset_file}"
        ),
        "gold_chunk_id": case.gold_chunk_id,
        "dataset_file": case.dataset_file,
    }


async def generate(args: argparse.Namespace) -> None:
    _load_dotenv_if_present(_ROOT / ".env")
    _load_dotenv_if_present(Path(__file__).resolve().parent / ".env")

    out_dir = Path(args.out_dir)
    dataset_out = out_dir / "dataset"
    dataset_out.mkdir(parents=True, exist_ok=True)

    cases = _select_cases(
        _load_cases(Path(args.dataset_dir)),
        limit=args.limit_originals,
        seed=args.seed,
        min_source_cases=args.min_source_cases,
    )
    client = AsyncOpenAI(
        base_url=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        timeout=float(os.environ.get("QUERY_FORMULATION_LLM_TIMEOUT_SEC", "120")),
    )

    rows: list[dict[str, Any]] = []
    paraphrases: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {case.question}")
        variants = await _generate_variants(client, model=args.model, question=case.question)
        variants = variants[: args.variants_per_case]
        rows.append(_dataset_row(case, query=case.question, variant_type="original", variant_index=0))
        for variant_index, variant in enumerate(variants, start=1):
            rows.append(
                _dataset_row(
                    case,
                    query=variant["query"],
                    variant_type=variant["type"],
                    variant_index=variant_index,
                ),
            )
        paraphrases.append(
            {
                "case_id": case.case_id,
                "source_id": case.source_id,
                "gold_chunk_id": case.gold_chunk_id,
                "original_question": case.question,
                "variants": variants,
            },
        )

        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "model": args.model,
            "limit_originals": args.limit_originals,
            "variants_per_case": args.variants_per_case,
            "seed": args.seed,
            "min_source_cases": args.min_source_cases,
            "selected_originals": [case.__dict__ for case in cases],
            "paraphrases": paraphrases,
            "dataset_rows": rows,
        }
        (out_dir / "query_formulation_cases.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (dataset_out / "query_formulation_variants.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"wrote dataset rows={len(rows)} out={dataset_out}")


def _variant_info(case_id: str) -> tuple[str, str]:
    marker = "__qf_"
    if marker not in case_id:
        return case_id, "unknown"
    original_id, suffix = case_id.split(marker, 1)
    parts = suffix.rsplit("_", 1)
    return original_id, parts[0] if parts else suffix


def _rank(row: dict[str, Any]) -> int | None:
    metric = row.get("metrics", {}).get("Retrieval Rank", {})
    rank = metric.get("rank") if isinstance(metric, dict) else None
    return int(rank) if isinstance(rank, int | float) and rank > 0 else None


def _top_ids(row: dict[str, Any], k: int) -> list[str]:
    metadata = row.get("additional_metadata")
    if not isinstance(metadata, dict):
        return []
    context = metadata.get("full_retrieval_context")
    if not isinstance(context, list):
        return []
    ids: list[str] = []
    for item in context[:k]:
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id") or (item.get("metadata") or {}).get("chunk_id") or "")
        if chunk_id:
            ids.append(chunk_id)
    return ids


def _mrr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum((1.0 / rank) if rank is not None and rank <= k else 0.0 for rank in ranks) / len(ranks)


def _hr(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= k) / len(ranks)


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:  # noqa: C901, PLR0912
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_original: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in results:
        metadata = row.get("additional_metadata")
        if not isinstance(metadata, dict):
            continue
        original_id, variant_type = _variant_info(str(metadata.get("case_id") or row.get("test_name") or ""))
        by_variant[variant_type].append(row)
        by_original[original_id][variant_type] = row

    variant_summary: dict[str, dict[str, float | int]] = {}
    for variant_type, rows in sorted(by_variant.items()):
        ranks = [_rank(row) for row in rows]
        variant_summary[variant_type] = {
            "n": len(rows),
            **{f"hr_at_{k}": _hr(ranks, k) for k in K_VALUES},
            **{f"mrr_at_{k}": _mrr(ranks, k) for k in K_VALUES},
            "mean_rank_for_hits": _mean([float(rank) for rank in ranks if rank is not None]),
        }

    deltas: list[float] = []
    top7_jaccards: list[float] = []
    dropped_top7 = 0
    comparable_variants = 0
    for variants in by_original.values():
        original = variants.get("original")
        if original is None:
            continue
        original_rank = _rank(original)
        original_top7 = set(_top_ids(original, STABILITY_TOP_K))
        original_hit7 = original_rank is not None and original_rank <= STABILITY_TOP_K
        for variant_type, row in variants.items():
            if variant_type == "original":
                continue
            comparable_variants += 1
            variant_rank = _rank(row)
            if original_rank is not None and variant_rank is not None:
                deltas.append(float(variant_rank - original_rank))
            if original_hit7 and not (variant_rank is not None and variant_rank <= STABILITY_TOP_K):
                dropped_top7 += 1
            variant_top7 = set(_top_ids(row, STABILITY_TOP_K))
            union = original_top7 | variant_top7
            if union:
                top7_jaccards.append(len(original_top7 & variant_top7) / len(union))

    return {
        "variant_summary": variant_summary,
        "robustness": {
            "original_groups": len(by_original),
            "comparable_variants": comparable_variants,
            "mean_rank_delta_when_found": _mean(deltas),
            "median_rank_delta_when_found": statistics.median(deltas) if deltas else 0.0,
            "dropped_top7_count": dropped_top7,
            "dropped_top7_rate": dropped_top7 / comparable_variants if comparable_variants else 0.0,
            "mean_top7_jaccard": _mean(top7_jaccards),
        },
    }


def _plot_hr(summary: dict[str, Any], out_path: Path) -> None:
    variants = [v for v in ("original", *VARIANT_TYPES) if v in summary["variant_summary"]]
    labels = {
        "original": "original",
        "short": "short",
        "conversational": "conversational",
        "synonymic": "synonymic",
        "focus_shift": "focus shift",
    }
    colors = {
        "original": "#4C78A8",
        "short": "#72B7B2",
        "conversational": "#54A24B",
        "synonymic": "#E45756",
        "focus_shift": "#F58518",
    }

    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    for variant in variants:
        ax.plot(
            K_VALUES,
            [summary["variant_summary"][variant][f"hr_at_{k}"] for k in K_VALUES],
            marker="o",
            linewidth=2.0,
            color=colors.get(variant),
            label=labels[variant],
        )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("k")
    ax.set_ylabel("Share of queries with gold chunk in top-k")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_mrr(summary: dict[str, Any], out_path: Path) -> None:
    variants = [v for v in ("original", *VARIANT_TYPES) if v in summary["variant_summary"]]
    labels = {
        "original": "original",
        "short": "short",
        "conversational": "conversational",
        "synonymic": "synonymic",
        "focus_shift": "focus shift",
    }
    colors = {
        "original": "#4C78A8",
        "short": "#72B7B2",
        "conversational": "#54A24B",
        "synonymic": "#E45756",
        "focus_shift": "#F58518",
    }

    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    for variant in variants:
        ax.plot(
            K_VALUES,
            [summary["variant_summary"][variant][f"mrr_at_{k}"] for k in K_VALUES],
            marker="o",
            linewidth=2.0,
            color=colors.get(variant),
            label=labels[variant],
        )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("k")
    ax.set_ylabel("Mean reciprocal rank")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def summarize(args: argparse.Namespace) -> None:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    results = payload.get("results")
    if not isinstance(results, list):
        msg = "input JSON does not contain results list"
        raise TypeError(msg)
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "input": str(args.input),
        "summary": _summarize(results),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.hr_dashboard:
        _plot_hr(summary["summary"], Path(args.hr_dashboard))
    if args.mrr_dashboard:
        _plot_mrr(summary["summary"], Path(args.mrr_dashboard))
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--dataset-dir", type=Path, default=Path("autonomous_eval/synthetic_batch_v3"))
    generate_parser.add_argument("--out-dir", type=Path, default=Path("autonomous_eval/query_formulation_eval_v1"))
    generate_parser.add_argument("--limit-originals", type=int, default=30)
    generate_parser.add_argument("--variants-per-case", type=int, default=4)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument(
        "--min-source-cases",
        type=int,
        default=0,
        help="Ignore sources with fewer cases; use 10 to drop the 3-question technical subset.",
    )
    generate_parser.add_argument("--model", default=os.environ.get("QUERY_FORMULATION_MODEL", DEFAULT_MODEL))
    generate_parser.set_defaults(func=generate)

    summarize_parser = subparsers.add_parser("summarize")
    summarize_parser.add_argument(
        "--input",
        type=Path,
        default=Path("autonomous_eval/query_formulation_eval_v1/retrieval/pipeline_evaluation_results_rrf.json"),
    )
    summarize_parser.add_argument(
        "--out",
        type=Path,
        default=Path("autonomous_eval/query_formulation_eval_v1/query_formulation_summary.json"),
    )
    summarize_parser.add_argument(
        "--hr-dashboard",
        type=Path,
        default=Path("autonomous_eval/query_formulation_eval_v1/query_formulation_hr_dashboard.png"),
    )
    summarize_parser.add_argument(
        "--mrr-dashboard",
        type=Path,
        default=Path("autonomous_eval/query_formulation_eval_v1/query_formulation_mrr_dashboard.png"),
    )
    summarize_parser.set_defaults(func=summarize)

    args = parser.parse_args()
    result = args.func(args)
    if asyncio.iscoroutine(result):
        asyncio.run(result)


if __name__ == "__main__":
    main()
