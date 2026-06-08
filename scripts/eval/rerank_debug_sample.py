from __future__ import annotations

import csv
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


API_BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RerankReq1:
    status: int
    time_s: float
    docs: int
    resp_bytes: int | None
    endpoint: str
    query: str
    raw_line: str


def _docker_logs_since(seconds_ago: int) -> str:
    cmd = (
        "cd /home/maxwell/hexlet/linter_polygon/src/kirana/infra/docker && "
        f"docker compose logs --since {seconds_ago}s api"
    )
    return subprocess.check_output(["bash", "-lc", cmd], text=True, errors="replace")


def _run_queries(queries: list[str], *, source_id: str) -> None:
    # Intentionally sequential: keep the log window simple.
    with httpx.Client(timeout=180.0) as c:
        # health
        h = c.get(f"{API_BASE}/api/v1/health/")
        h.raise_for_status()
        for q in queries:
            body = {
                "query": q,
                "top_k": 10,
                "filter_metadata": {"source_id": source_id},
                "mode": "rag",
            }
            r = c.post(f"{API_BASE}/api/v1/rag/query", json=body)
            r.raise_for_status()


def _parse_req1_lines(log_text: str) -> list[RerankReq1]:
    out: list[RerankReq1] = []
    # Example line:
    # HTTP rerank req1: status=200 time=4.585s docs=23 endpoint=... query='...' ... resp_bytes=189453
    pat = re.compile(
        r"HTTP rerank req1: status=(\d+)\s+time=([0-9.]+)s\s+docs=(\d+)\s+endpoint=([^\s]+)\s+query=(.+?)\s+body_preview=.*?\s+resp_bytes=(\d+|None)",
    )
    for ln in log_text.splitlines():
        if "HTTP rerank req1:" not in ln:
            continue
        m = pat.search(ln)
        if not m:
            continue
        status = int(m.group(1))
        t = float(m.group(2))
        docs = int(m.group(3))
        endpoint = m.group(4)
        query = m.group(5).strip()
        rb_raw = m.group(6)
        resp_bytes = None if rb_raw == "None" else int(rb_raw)
        out.append(
            RerankReq1(
                status=status,
                time_s=t,
                docs=docs,
                resp_bytes=resp_bytes,
                endpoint=endpoint,
                query=query,
                raw_line=ln,
            ),
        )
    return out


def main() -> None:
    # Use queries known to produce heavy rerank tail in earlier logs.
    # Keep it short-ish to avoid hitting LLM RPM limiter too hard.
    queries = [
        "обеты василисков",
        "женщина василисков",
        "выбор женщины василиск",
        "взгляд василиска",
        "глаза василисков",
        "культура василисков",
        "традиции василисков",
        "как Пых себя называет",
        "Пых говорит: это не Пых",
        "Пых исправляет ошибку",
    ]
    # Repeat the list a couple times to sample queue variability.
    queries = queries * 3
    source_id = "1eda8341-a27a-45f9-bf72-b2a5dc0ef706"

    started = time.time()
    _run_queries(queries, source_id=source_id)
    elapsed = int(time.time() - started) + 10

    logs = _docker_logs_since(elapsed)
    out_dir = ROOT / "rerank_debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "api_logs.txt").write_text(logs, encoding="utf-8")

    req1 = _parse_req1_lines(logs)
    # Save parsed table
    csv_path = out_dir / "rerank_req1.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["status", "time_s", "docs", "resp_bytes", "endpoint", "query"],
        )
        w.writeheader()
        for r in sorted(req1, key=lambda x: x.time_s, reverse=True):
            w.writerow(
                {
                    "status": r.status,
                    "time_s": f"{r.time_s:.3f}",
                    "docs": r.docs,
                    "resp_bytes": "" if r.resp_bytes is None else r.resp_bytes,
                    "endpoint": r.endpoint,
                    "query": r.query,
                },
            )

    # Minimal markdown summary
    md = []
    md.append("# Rerank debug sample\n\n")
    md.append(f"- queries_sent: {len(queries)}\n")
    md.append(f"- parsed_req1_lines: {len(req1)}\n")
    if req1:
        times = sorted(r.time_s for r in req1)
        docs = sorted(r.docs for r in req1)

        def pct(xs: list[float], p: float) -> float:
            if not xs:
                return float("nan")
            k = int((len(xs) - 1) * p)
            return xs[k]

        md.append("\n## Distributions\n\n")
        md.append(
            f"- time_s: min={times[0]:.3f} p50={pct(times,0.5):.3f} p90={pct(times,0.9):.3f} max={times[-1]:.3f}\n",
        )
        md.append(
            f"- docs: min={docs[0]} p50={docs[len(docs)//2]} p90={docs[int(len(docs)*0.9)-1]} max={docs[-1]}\n",
        )

        md.append("\n## Top slow req1\n\n")
        for r in sorted(req1, key=lambda x: x.time_s, reverse=True)[:15]:
            md.append(f"- {r.time_s:.3f}s docs={r.docs} status={r.status} query={r.query}\n")

    (out_dir / "SUMMARY.md").write_text("".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()

