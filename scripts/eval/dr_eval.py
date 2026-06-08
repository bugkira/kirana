from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


API_BASE = "http://127.0.0.1:8000"


@dataclass(frozen=True)
class GoldenCase:
    case_id: str
    source_id: str
    question: str
    must_have_quotes: list[str]
    must_have_keywords: list[str]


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
            ),
        )
    return out


def _norm(s: str) -> str:
    return " ".join((s or "").split()).casefold()


def _coverage_in_text(items: list[str], text: str) -> tuple[int, int, float]:
    xs = [x for x in items if x and x.strip()]
    if not xs:
        return 0, 0, 0.0
    t = _norm(text)
    hit = 0
    for x in xs:
        if _norm(x) in t:
            hit += 1
    return hit, len(xs), hit / len(xs)


def _run_dr(*, client: httpx.Client, case: GoldenCase) -> dict[str, Any]:
    # "Fiction-ish" profile: give DR time and allow multiple iterations.
    body = {
        "query": case.question,
        "top_k": 10,  # reader context size (DR also does internal retrieval)
        "filter_metadata": {"source_id": case.source_id},
        "mode": "deep_research",
        "deep_research_trace_level": "full",
        # deadline_sec=120 часто кончается до synthesis даже при валидных evidence (см. trace: deadline_timeout stage=synthesis).
        "deep_research_options": {"max_iterations": 4, "deadline_sec": 300},
    }
    r = client.post(f"{API_BASE}/api/v1/rag/query", json=body, timeout=300.0)
    r.raise_for_status()
    return r.json()


def main() -> None:
    root = Path(__file__).resolve().parent
    cases_all = _load_cases(root / "golden_cases.json")

    # Focus subset: key fiction + ideal-doc + dalayn.
    want_ids = {
        "ya-basilisk-kills-by-gaze",
        "ya-pyh-not-pyh-but-pyhtoriy",
        "ya-baroness-known-personally",
        "dalayn-curse-of-ilbech",
        "dalayn-poison-the-water",
        "api-docs-documents-process-endpoint",
        "api-docs-search-endpoint",
        "api-docs-rag-response-chunks-used",
    }
    cases = [c for c in cases_all if c.case_id in want_ids]

    traces_dir = root / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    out_csv = root / "dr_metrics.csv"

    rows: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for case in cases:
            t0 = time.monotonic()
            resp = _run_dr(client=client, case=case)
            elapsed_ms = int((time.monotonic() - t0) * 1000)

            answer = str(resp.get("answer") or "")
            chunks_used = resp.get("chunks_used") or []
            if not isinstance(chunks_used, list):
                chunks_used = []
            chunks_used_len = len(chunks_used)
            context_text = "\n\n".join(str(c.get("content") or "") for c in chunks_used if isinstance(c, dict))

            q_hit, q_n, q_cov = _coverage_in_text(case.must_have_quotes, context_text)
            k_hit, k_n, k_cov = _coverage_in_text(case.must_have_keywords, answer)

            row = {
                "case_id": case.case_id,
                "source_id": case.source_id,
                "elapsed_ms": elapsed_ms,
                "status": resp.get("status"),
                "chunks_used_len": chunks_used_len,
                "quotes_hit_in_chunks": q_hit,
                "quotes_total": q_n,
                "quotes_coverage_in_chunks": round(q_cov, 4),
                "keywords_hit_in_answer": k_hit,
                "keywords_total": k_n,
                "keywords_coverage_in_answer": round(k_cov, 4),
            }
            rows.append(row)

            (traces_dir / f"dr_{case.case_id}.json").write_text(
                json.dumps(resp, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    fieldnames = list(rows[0].keys()) if rows else []
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    main()

