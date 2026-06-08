"""Несколько повторов DR для basilisk / baroness: статус, validation_report, trace_light, ответ.

Требует в API: RAG_VALIDATION_REPORT_IN_RESPONSE=1 (см. .env).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent
API_BASE = "http://127.0.0.1:8000"
CLIENT_TIMEOUT_SEC = 650.0
HTTP_OK = 200

# Только два флуктуирующих кейса
CASES = [
    ("basilisk", "ya-basilisk-kills-by-gaze"),
    ("baroness", "ya-baroness-known-personally"),
]
DEADLINE_SECS = (120, 300)
REPEATS = 3


def _summarize_validation(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict):
        return {}
    return {
        "citation_check": v.get("citation_check"),
        "invalid_ref_numbers": v.get("invalid_ref_numbers"),
        "quote_check": v.get("quote_check"),
        "quote_violations_head": (v.get("quote_violations") or [])[:3],
        "consistency_check": v.get("consistency_check"),
        "refine_attempts": v.get("refine_attempts"),
        "quality_gate_status": v.get("quality_gate_status"),
    }


def _trace_tail(light: Any, n: int = 3) -> list[dict[str, Any]]:
    if not isinstance(light, list) or not light:
        return []
    out: list[dict[str, Any]] = []
    for row in light[-n:]:
        if not isinstance(row, dict):
            continue
        sd = row.get("summary_dict") if isinstance(row.get("summary_dict"), dict) else {}
        out.append(
            {
                "iteration": sd.get("iteration"),
                "next_action": sd.get("next_action"),
                "evidence_count": sd.get("evidence_count"),
                "retrieval_grade": sd.get("retrieval_grade"),
                "tasks_pending": sd.get("tasks_pending"),
            },
        )
    return out


def main() -> None:
    raw = json.loads((ROOT / "golden_cases.json").read_text(encoding="utf-8"))
    golden = {str(c["case_id"]): c for c in raw}
    rows: list[dict[str, Any]] = []

    for deadline_sec in DEADLINE_SECS:
        for short, cid in CASES:
            c = golden[cid]
            for rep in range(REPEATS):
                body = {
                    "query": str(c["question"]),
                    "top_k": 10,
                    "filter_metadata": {"source_id": str(c["source_id"])},
                    "mode": "deep_research",
                    "deep_research_trace_level": "light",
                    "deep_research_options": {"max_iterations": 3, "deadline_sec": deadline_sec},
                }
                t0 = time.monotonic()
                with httpx.Client(timeout=CLIENT_TIMEOUT_SEC) as client:
                    r = client.post(f"{API_BASE}/api/v1/rag/query", json=body)
                wall = time.monotonic() - t0
                j: dict[str, Any] = r.json() if r.status_code == HTTP_OK else {}
                vr = j.get("validation_report")
                rows.append(
                    {
                        "case_short": short,
                        "case_id": cid,
                        "deadline_sec": deadline_sec,
                        "repeat": rep,
                        "http_status": r.status_code,
                        "wall_sec": round(wall, 3),
                        "status": j.get("status"),
                        "chunks_used_len": (
                            len(j["chunks_used"])
                            if isinstance(j.get("chunks_used"), list)
                            else 0
                        ),
                        "timings_ms": j.get("timings_ms"),
                        "validation": _summarize_validation(vr),
                        "answer_preview": (j.get("answer") or "")[:1200],
                        "trace_light_tail": _trace_tail(j.get("deep_research_trace_light")),
                    },
                )
                print(
                    f"d={deadline_sec} {short} rep={rep} status={j.get('status')} "
                    f"wall={wall:.1f}s chunks={rows[-1]['chunks_used_len']} "
                    f"cit={rows[-1]['validation'].get('citation_check')} "
                    f"quote={rows[-1]['validation'].get('quote_check')}",
                )

    out_json = ROOT / "dr_variability_runs.json"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
