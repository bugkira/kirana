from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx


API_BASE = "http://127.0.0.1:8000"


def _load_cases(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_rag_query(*, client: httpx.Client, query: str, source_id: str, top_k: int) -> dict[str, Any]:
    r = client.post(
        f"{API_BASE}/api/v1/rag/query",
        json={"query": query, "top_k": top_k, "filter_metadata": {"source_id": source_id}, "mode": "rag"},
        timeout=300.0,
    )
    r.raise_for_status()
    return r.json()


def _docker_logs_since(*, since_seconds_ago: int) -> str:
    cmd = [
        "bash",
        "-lc",
        "cd /home/maxwell/hexlet/linter_polygon/src/kirana/infra/docker && "
        f"docker compose logs --since {since_seconds_ago}s api",
    ]
    return subprocess.check_output(cmd, text=True, errors="replace")


def main() -> None:
    root = Path(__file__).resolve().parent
    cases = _load_cases(root / "golden_cases.json")

    # Use a small representative subset (fixed order): first 12 cases.
    subset = cases[:12]

    out_dir = root / "reranker_eval_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_ts = time.time()
    with httpx.Client() as client:
        for c in subset:
            case_id = c["case_id"]
            sid = c["source_id"]
            q = c["question"]
            resp = _run_rag_query(client=client, query=q, source_id=sid, top_k=10)
            (out_dir / f"{case_id}.rag.json").write_text(
                json.dumps(resp, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # Pull docker logs since start (rounded up).
    elapsed = int(time.time() - start_ts) + 5
    logs = _docker_logs_since(since_seconds_ago=elapsed)
    (out_dir / "api_logs.txt").write_text(logs, encoding="utf-8")


if __name__ == "__main__":
    main()

