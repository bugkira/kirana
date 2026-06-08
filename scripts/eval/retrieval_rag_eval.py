from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

API_BASE = "http://127.0.0.1:8000"
HTTP_422 = 422
K_VALUES = [10, 20]


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    source_id: str
    question: str
    must_have_quotes: list[str]


def _load_cases(path: Path) -> list[GoldenCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenCase(
            case_id=str(c["case_id"]),
            source_id=str(c["source_id"]),
            question=str(c["question"]),
            must_have_quotes=[str(x) for x in (c.get("must_have_quotes") or [])],
        )
        for c in raw
    ]


def _norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def _rag_query(
    *,
    client: httpx.Client,
    query: str,
    source_id: str,
    top_k: int,
) -> dict[str, Any]:
    r = client.post(
        f"{API_BASE}/api/v1/rag/retrieve",
        json={
            "mode": "rag",
            "query": query,
            "top_k": int(top_k),
            "filter_metadata": {"source_id": source_id},
        },
        timeout=180.0,
    )
    if r.status_code == HTTP_422:
        msg = f"422 from rag/retrieve: {r.text[:2000]}"
        raise RuntimeError(msg)
    r.raise_for_status()
    return r.json()


def _eval_case_at_k(*, case: GoldenCase, sources: list[dict[str, Any]], k: int) -> dict[str, Any]:
    quotes = [q for q in case.must_have_quotes if q and q.strip()]
    quotes_n = len(quotes)
    hit_quotes: set[str] = set()
    first_hit_rank: int | None = None

    for idx, src in enumerate(sources[:k], start=1):
        content = _norm(str(src.get("content") or ""))
        for q in quotes:
            if _norm(q) in content:
                hit_quotes.add(q)
                if first_hit_rank is None:
                    first_hit_rank = idx

    hit_any = 1 if (first_hit_rank is not None) else 0
    coverage = (len(hit_quotes) / quotes_n) if quotes_n else 0.0
    mrr = (1.0 / first_hit_rank) if first_hit_rank else 0.0

    return {
        "case_id": case.case_id,
        "source_id": case.source_id,
        "k": k,
        "query": case.question,
        "sources_n": len(sources),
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

    out_csv = root / "retrieval_rag_metrics.csv"
    out_dir = root / "retrieval_rag_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for case in cases:
            for k in K_VALUES:
                t0 = time.monotonic()
                payload = _rag_query(client=client, query=case.question, source_id=case.source_id, top_k=k)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                sources = payload.get("sources") or []
                if not isinstance(sources, list):
                    sources = []

                (out_dir / f"{case.case_id}.k{k}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                row = _eval_case_at_k(case=case, sources=sources, k=k)
                row["elapsed_ms"] = elapsed_ms
                rows.append(row)

    fieldnames = [
        "case_id",
        "source_id",
        "k",
        "query",
        "elapsed_ms",
        "sources_n",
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

    # Aggregates for report: hit_rate@k, mrr@k + mean latency.
    def _mean(xs: list[float]) -> float:
        return (sum(xs) / len(xs)) if xs else 0.0

    by_k: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        kk = int(r["k"])
        by_k.setdefault(kk, []).append(r)

    summary_csv = root / "retrieval_rag_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "k",
                "cases_n",
                "hit_rate",
                "mrr",
                "mean_elapsed_ms",
            ],
        )
        w.writeheader()
        for kk in sorted(by_k):
            rs = by_k[kk]
            w.writerow(
                {
                    "k": kk,
                    "cases_n": len(rs),
                    "hit_rate": round(_mean([float(x["hit_any_quote"]) for x in rs]), 6),
                    "mrr": round(_mean([float(x["mrr"]) for x in rs]), 6),
                    "mean_elapsed_ms": round(_mean([float(x["elapsed_ms"]) for x in rs]), 2),
                },
            )


if __name__ == "__main__":
    main()

