from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

API_BASE = "http://127.0.0.1:8000"
HTTP_422 = 422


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


def _first_hit_rank(*, sources: list[dict[str, Any]], must_have_quotes: list[str], k: int) -> int | None:
    quotes = [q for q in must_have_quotes if q and q.strip()]
    if not quotes:
        return None
    qn = [_norm(q) for q in quotes]
    for idx, src in enumerate(sources[:k], start=1):
        content = _norm(str(src.get("content") or ""))
        if any(q in content for q in qn):
            return idx
    return None


def _rag_retrieve(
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
        raise RuntimeError(f"422 from rag/retrieve: {r.text[:2000]}")
    r.raise_for_status()
    return r.json()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-id", action="append", required=True, help="Filter golden cases by source_id")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", default="chunking_subset_metrics.csv")
    args = ap.parse_args()

    k = int(args.k)
    source_ids = {str(x).strip() for x in args.source_id if str(x).strip()}

    root = Path(__file__).resolve().parent
    cases_all = _load_cases(root / "golden_cases.json")
    cases = [c for c in cases_all if c.source_id in source_ids]
    if not cases:
        raise SystemExit("No cases match given --source-id")

    rows: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for case in cases:
            t0 = time.monotonic()
            payload = _rag_retrieve(client=client, query=case.question, source_id=case.source_id, top_k=k)
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            sources = payload.get("sources") or []
            if not isinstance(sources, list):
                sources = []
            first_rank = _first_hit_rank(sources=sources, must_have_quotes=case.must_have_quotes, k=k)
            rows.append(
                {
                    "case_id": case.case_id,
                    "source_id": case.source_id,
                    "k": k,
                    "elapsed_ms": elapsed_ms,
                    "hit_rate": 1 if first_rank is not None else 0,
                    "first_hit_rank": first_rank or "",
                    "mrr": round((1.0 / first_rank) if first_rank else 0.0, 6),
                }
            )

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["case_id", "source_id", "k", "elapsed_ms", "hit_rate", "first_hit_rank", "mrr"],
        )
        w.writeheader()
        w.writerows(rows)

    hit_rate = sum(int(r["hit_rate"]) for r in rows) / len(rows)
    mrr = sum(float(r["mrr"]) for r in rows) / len(rows)
    mean_elapsed = sum(int(r["elapsed_ms"]) for r in rows) / len(rows)
    print(
        json.dumps(
            {
                "cases_n": len(rows),
                "k": k,
                "hit_rate": round(hit_rate, 6),
                "mrr": round(mrr, 6),
                "mean_elapsed_ms": round(mean_elapsed, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

