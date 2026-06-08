"""One-off DR timing batch (same cases as dr_rerun_times.md)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

HTTP_OK = 200

ROOT = Path(__file__).resolve().parent
API_BASE = "http://127.0.0.1:8000"
CLIENT_TIMEOUT_SEC = 650.0

CASES = [
    ("basilisk", "ya-basilisk-kills-by-gaze"),
    ("pyh-name", "ya-pyh-not-pyh-but-pyhtoriy"),
    ("baroness", "ya-baroness-known-personally"),
    ("dalayn-curse", "dalayn-curse-of-ilbech"),
    ("api-search", "api-docs-search-endpoint"),
]


def main() -> None:
    raw = json.loads((ROOT / "golden_cases.json").read_text(encoding="utf-8"))
    golden = {str(c["case_id"]): c for c in raw}

    for deadline_sec in (120, 300):
        print(f"\n=== deadline_sec={deadline_sec} (models=gpt-oss-120b DR) ===")
        with httpx.Client(timeout=CLIENT_TIMEOUT_SEC) as client:
            for short, cid in CASES:
                c = golden[cid]
                body = {
                    "query": str(c["question"]),
                    "top_k": 10,
                    "filter_metadata": {"source_id": str(c["source_id"])},
                    "mode": "deep_research",
                    "deep_research_trace_level": "light",
                    "deep_research_options": {"max_iterations": 3, "deadline_sec": deadline_sec},
                }
                t0 = time.monotonic()
                r = client.post(f"{API_BASE}/api/v1/rag/query", json=body)
                wall = time.monotonic() - t0
                j: dict[str, Any] = {}
                if r.status_code == HTTP_OK:
                    j = r.json()
                cu = j.get("chunks_used") or []
                nchunks = len(cu) if isinstance(cu, list) else -1
                print(
                    f"{short:12} http={r.status_code} wall={wall:.3f}s "
                    f"status={j.get('status')} chunks_used_len={nchunks}",
                )


if __name__ == "__main__":
    main()
