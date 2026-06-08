"""Evaluate deterministic citation and quote validation on controlled cases."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from langchain_core.documents import Document

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from kirana.rag.postprocess import validate_answer  # noqa: E402

CASE_TYPES = (
    "valid_quote",
    "invalid_ref",
    "missing_ref",
    "quote_from_outside_context",
    "slightly_changed_quote",
    "invented_quote",
)
CASE_TYPE_LABELS = {
    "valid_quote": "correct",
    "invalid_ref": "invalid ref",
    "missing_ref": "missing ref",
    "quote_from_outside_context": "outside quote",
    "slightly_changed_quote": "changed quote",
    "invented_quote": "invented quote",
}
MIN_QUOTE_CHARS = 45
MAX_QUOTE_CHARS = 220
MIN_WORDS_FOR_MUTATION = 8
MIN_CONTEXT_DOCS = 4
MIN_CONTEXTS = 2


@dataclass(frozen=True)
class EvalConfig:
    rag_validate_citations: bool = True
    rag_validate_quotes: bool = True
    rag_quote_similarity_threshold: float = 0.95
    rag_validate_consistency: bool = False


@dataclass(frozen=True)
class EvidenceCase:
    case_id: str
    case_type: str
    answer: str
    expected_citation_check: str
    expected_quote_check: str
    source_docs: list[dict[str, Any]]
    target_quote: str
    outside_quote: str | None = None


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _sentences(text: str) -> list[str]:
    compact = _normalize_spaces(text)
    parts = re.split(r"(?<=[.!?…])\s+", compact)
    return [
        part.strip(" \t\n\r")
        for part in parts
        if MIN_QUOTE_CHARS <= len(part.strip(" \t\n\r")) <= MAX_QUOTE_CHARS
        and "[" not in part
        and "]" not in part
    ]


def _quote_from_text(text: str) -> str | None:
    sentences = _sentences(text)
    if not sentences:
        return None
    sentences.sort(key=lambda value: (abs(len(value) - 100), len(value)))
    return sentences[0]


def _mutate_quote(quote: str) -> str:
    words = quote.split()
    if len(words) < MIN_WORDS_FOR_MUTATION:
        return quote + " неожиданно"
    idx = min(4, len(words) - 1)
    words[idx] = "заметно"
    return " ".join(words)


def _invented_quote(seed: int) -> str:
    variants = [
        "этого утверждения нет ни в одном из предоставленных фрагментов",
        "персонаж прямо объяснил все причины происходящего заранее",
        "в источнике однозначно сказано о невозможном событии",
        "данная цитата создана только для проверки валидатора",
    ]
    return variants[seed % len(variants)]


def _load_contexts(input_path: Path) -> list[list[dict[str, Any]]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    contexts: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    for row in payload.get("results", []):
        if row.get("product") != "rrf":
            continue
        meta = row.get("additional_metadata") or {}
        raw_context = meta.get("full_retrieval_context") or []
        docs: list[dict[str, Any]] = []
        for item in raw_context:
            content = str(item.get("content") or "").strip()
            chunk_id = str(item.get("chunk_id") or item.get("metadata", {}).get("chunk_id") or "")
            quote = _quote_from_text(content)
            if content and chunk_id and quote:
                docs.append({"chunk_id": chunk_id, "content": content, "quote": quote})
        if len(docs) < MIN_CONTEXT_DOCS:
            continue
        signature = "|".join(doc["chunk_id"] for doc in docs[:4])
        if signature in seen:
            continue
        seen.add(signature)
        contexts.append(docs[:4])
    return contexts


def _source_docs_payload(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": str(doc["chunk_id"]),
            "content": str(doc["content"]),
        }
        for doc in docs
    ]


def _make_case(case_type: str, docs: list[dict[str, Any]], outside_doc: dict[str, Any], idx: int) -> EvidenceCase:
    quote = str(docs[0]["quote"])
    outside_quote = str(outside_doc["quote"])
    if case_type == "valid_quote":
        answer = f"Ответ подтверждается цитатой «{quote}» [1]."
        expected_citation_check = "ok"
        expected_quote_check = "ok"
        target_quote = quote
    elif case_type == "invalid_ref":
        answer = f"Ответ содержит ссылку на несуществующий фрагмент «{quote}» [99]."
        expected_citation_check = "invalid_refs"
        expected_quote_check = "ok"
        target_quote = quote
    elif case_type == "missing_ref":
        answer = f"Ответ содержит цитату, но не содержит ссылки: «{quote}»."
        expected_citation_check = "no_refs"
        expected_quote_check = "ok"
        target_quote = quote
    elif case_type == "quote_from_outside_context":
        answer = f"Ответ содержит цитату из другого контекста «{outside_quote}» [1]."
        expected_citation_check = "ok"
        expected_quote_check = "quote_not_found"
        target_quote = outside_quote
    elif case_type == "slightly_changed_quote":
        target_quote = _mutate_quote(quote)
        answer = f"Ответ содержит изменённую цитату «{target_quote}» [1]."
        expected_citation_check = "ok"
        expected_quote_check = "quote_not_found"
    elif case_type == "invented_quote":
        target_quote = _invented_quote(idx)
        answer = f"Ответ содержит неподтверждённую цитату «{target_quote}» [1]."
        expected_citation_check = "ok"
        expected_quote_check = "quote_not_found"
    else:
        msg = f"Unknown case type: {case_type}"
        raise ValueError(msg)

    return EvidenceCase(
        case_id=f"evidence_{idx:04d}_{case_type}",
        case_type=case_type,
        answer=answer,
        expected_citation_check=expected_citation_check,
        expected_quote_check=expected_quote_check,
        source_docs=_source_docs_payload(docs[:3]),
        target_quote=target_quote,
        outside_quote=outside_quote if case_type == "quote_from_outside_context" else None,
    )


def build_cases(input_path: Path, *, limit: int, seed: int) -> list[EvidenceCase]:
    contexts = _load_contexts(input_path)
    if len(contexts) < MIN_CONTEXTS:
        msg = "Not enough contexts with extractable quotes"
        raise ValueError(msg)
    rng = random.Random(seed)  # noqa: S311 - deterministic experiment sampling.
    rng.shuffle(contexts)

    cases: list[EvidenceCase] = []
    idx = 0
    while len(cases) < limit:
        context = contexts[idx % len(contexts)]
        outside_context = contexts[(idx + 1) % len(contexts)]
        outside_doc = outside_context[-1]
        case_type = CASE_TYPES[idx % len(CASE_TYPES)]
        cases.append(_make_case(case_type, context, outside_doc, idx))
        idx += 1
    return cases


def _to_documents(source_docs: list[dict[str, Any]]) -> list[Document]:
    return [
        Document(
            page_content=str(doc["content"]),
            metadata={"chunk_id": str(doc["chunk_id"])},
        )
        for doc in source_docs
    ]


def _expected_passed(case: EvidenceCase) -> bool:
    return case.expected_citation_check == "ok" and case.expected_quote_check != "quote_not_found"


def run_cases(cases: list[EvidenceCase], config: EvalConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        result = validate_answer(case.answer, _to_documents(case.source_docs), config)
        report = result.validation_report
        expected_passed = _expected_passed(case)
        predicted_passed = bool(result.validation_passed)
        rows.append(
            {
                "case_id": case.case_id,
                "case_type": case.case_type,
                "answer": case.answer,
                "expected_passed": expected_passed,
                "predicted_passed": predicted_passed,
                "passed_matches_expected": predicted_passed == expected_passed,
                "expected_citation_check": case.expected_citation_check,
                "actual_citation_check": report.citation_check,
                "citation_check_matches": report.citation_check == case.expected_citation_check,
                "expected_quote_check": case.expected_quote_check,
                "actual_quote_check": report.quote_check,
                "quote_check_matches": report.quote_check == case.expected_quote_check,
                "invalid_ref_numbers": report.invalid_ref_numbers,
                "quote_violations": report.quote_violations,
                "target_quote": case.target_quote,
                "source_chunk_ids": [doc["chunk_id"] for doc in case.source_docs],
            },
        )
    return rows


def _mean(values: list[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row["case_type"])].append(row)

    per_type: dict[str, dict[str, Any]] = {}
    for case_type, type_rows in sorted(by_type.items()):
        per_type[case_type] = {
            "n": len(type_rows),
            "acceptance_accuracy": _mean([bool(row["passed_matches_expected"]) for row in type_rows]),
            "citation_check_accuracy": _mean([bool(row["citation_check_matches"]) for row in type_rows]),
            "quote_check_accuracy": _mean([bool(row["quote_check_matches"]) for row in type_rows]),
            "expected_accept_rate": _mean([bool(row["expected_passed"]) for row in type_rows]),
            "actual_accept_rate": _mean([bool(row["predicted_passed"]) for row in type_rows]),
        }

    return {
        "n": len(rows),
        "overall_acceptance_accuracy": _mean([bool(row["passed_matches_expected"]) for row in rows]),
        "overall_citation_check_accuracy": _mean([bool(row["citation_check_matches"]) for row in rows]),
        "overall_quote_check_accuracy": _mean([bool(row["quote_check_matches"]) for row in rows]),
        "actual_citation_checks": dict(Counter(str(row["actual_citation_check"]) for row in rows)),
        "actual_quote_checks": dict(Counter(str(row["actual_quote_check"]) for row in rows)),
        "by_case_type": per_type,
    }


def write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    fields = [
        "case_type",
        "n",
        "acceptance_accuracy",
        "citation_check_accuracy",
        "quote_check_accuracy",
        "expected_accept_rate",
        "actual_accept_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case_type, row in summary["by_case_type"].items():
            writer.writerow({"case_type": case_type, **row})


def plot(summary: dict[str, Any], out_path: Path) -> None:
    case_types = [case_type for case_type in CASE_TYPES if case_type in summary["by_case_type"]]
    x_positions = list(range(len(case_types)))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    series = [
        ("acceptance_accuracy", "decision"),
        ("citation_check_accuracy", "citation"),
        ("quote_check_accuracy", "quote"),
    ]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for offset, (key, label) in enumerate(series):
        values = [summary["by_case_type"][case_type][key] for case_type in case_types]
        ax.bar(
            [x + (offset - 1) * width for x in x_positions],
            values,
            width=width,
            label=label,
            color=colors[offset],
        )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([CASE_TYPE_LABELS[case_type] for case_type in case_types], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("autonomous_eval/search_ablation_eval_v1/search_ablation_results.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("autonomous_eval/evidence_validation_eval_v1"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = EvalConfig()
    cases = build_cases(args.input, limit=args.limit, seed=args.seed)
    rows = run_cases(cases, config)
    summary = summarize(rows)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "summary": summary,
        "results": rows,
    }

    (args.out_dir / "evidence_cases.json").write_text(
        json.dumps([asdict(case) for case in cases], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "evidence_validation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_summary_csv(args.out_dir / "evidence_validation_summary.csv", summary)
    plot(summary, args.out_dir / "evidence_validation_dashboard.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
