from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


API_BASE = "http://127.0.0.1:8000"
K_VALUES = [3, 5, 10, 20, 40]


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    source_id: str
    question: str
    must_have_quotes: list[str]
    must_have_keywords: list[str]
    notes: str | None = None


def _load_cases(path: Path) -> list[GoldenCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[GoldenCase] = []
    for c in raw:
        out.append(
            GoldenCase(
                case_id=str(c["case_id"]),
                source_id=str(c["source_id"]),
                question=str(c["question"]),
                must_have_quotes=[str(x) for x in (c.get("must_have_quotes") or [])],
                must_have_keywords=[str(x) for x in (c.get("must_have_keywords") or [])],
                notes=(str(c.get("notes")) if c.get("notes") is not None else None),
            ),
        )
    return out


def _norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def _search(*, client: httpx.Client, query: str, source_id: str, limit: int) -> dict[str, Any]:
    r = client.post(
        f"{API_BASE}/api/v1/search",
        json={"query": query, "limit": int(limit), "filter_metadata": {"source_id": source_id}},
        timeout=60.0,
    )
    r.raise_for_status()
    return r.json()


def _eval_case_at_k(*, case: GoldenCase, results: list[dict[str, Any]], k: int) -> dict[str, Any]:
    quotes = [q for q in case.must_have_quotes if q and q.strip()]
    quotes_n = len(quotes)
    # For retrieval eval we treat each quote as a "fact"; coverage counts hits across facts.
    hit_quotes: set[str] = set()
    first_hit_rank: int | None = None

    for idx, res in enumerate(results[:k], start=1):
        content = _norm(str(res.get("content") or ""))
        for q in quotes:
            if _norm(q) in content:
                hit_quotes.add(q)
                if first_hit_rank is None:
                    first_hit_rank = idx

    hit_any = 1 if (first_hit_rank is not None) else 0
    recall_at_k = hit_any  # binary recall for at-least-one fact hit
    coverage = (len(hit_quotes) / quotes_n) if quotes_n else 0.0
    mrr = (1.0 / first_hit_rank) if first_hit_rank else 0.0

    return {
        "case_id": case.case_id,
        "source_id": case.source_id,
        "k": k,
        "query": case.question,
        "results_n": len(results),
        "must_quotes_n": quotes_n,
        "hit_any_quote": hit_any,
        "quotes_hit_n": len(hit_quotes),
        "coverage_quotes": round(coverage, 4),
        "first_hit_rank": first_hit_rank or "",
        "mrr": round(mrr, 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    cases = _load_cases(root / "golden_cases.json")

    out_csv = root / "retrieval_metrics.csv"
    out_dir = root / "retrieval_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for case in cases:
            for k in K_VALUES:
                t0 = time.monotonic()
                payload = _search(client=client, query=case.question, source_id=case.source_id, limit=k)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                results = payload.get("results") or []
                if not isinstance(results, list):
                    results = []

                # save raw once per (case,k) for audit
                (out_dir / f"{case.case_id}.k{k}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                row = _eval_case_at_k(case=case, results=results, k=k)
                row["elapsed_ms"] = elapsed_ms
                rows.append(row)

    # Write CSV
    fieldnames = [
        "case_id",
        "source_id",
        "k",
        "query",
        "elapsed_ms",
        "results_n",
        "must_quotes_n",
        "hit_any_quote",
        "quotes_hit_n",
        "coverage_quotes",
        "first_hit_rank",
        "mrr",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


if __name__ == "__main__":
    main()

