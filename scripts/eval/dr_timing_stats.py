from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
TRACES_DIR = ROOT / "traces"
API_LOGS_PATH = ROOT / "api_logs_last_3h.txt"


def _safe_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip()
        if not s:
            return None
        return float(s)
    except Exception:
        return None


def _pct(values: list[float], p: float) -> float:
    if not values:
        return math.nan
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    d0 = xs[f] * (c - k)
    d1 = xs[c] * (k - f)
    return d0 + d1


@dataclass(frozen=True)
class Dist:
    n: int
    min: float
    p50: float
    p90: float
    p99: float
    max: float
    mean: float


def _dist(values: Iterable[float]) -> Dist:
    xs = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not xs:
        return Dist(n=0, min=math.nan, p50=math.nan, p90=math.nan, p99=math.nan, max=math.nan, mean=math.nan)
    return Dist(
        n=len(xs),
        min=min(xs),
        p50=_pct(xs, 0.50),
        p90=_pct(xs, 0.90),
        p99=_pct(xs, 0.99),
        max=max(xs),
        mean=statistics.fmean(xs),
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_api_logs(text: str) -> dict[str, Dist]:
    # LLM chat completions elapsed_ms
    llm_ms: list[float] = []
    for m in re.finditer(r"LLM HTTP end .*? elapsed_ms=(\d+)", text):
        llm_ms.append(float(m.group(1)))

    # HTTP rerank: time=Ts, docs=N
    rr_s: list[float] = []
    rr_docs: list[float] = []
    for m in re.finditer(r"HTTP rerank: .*? документов=(\d+) время=([0-9.]+)s", text):
        rr_docs.append(float(m.group(1)))
        rr_s.append(float(m.group(2)))

    # Elasticsearch durations in seconds
    es_s: list[float] = []
    es_pat = re.compile(r"POST http://elasticsearch:9200/\S+ \[status:\d+ duration:([0-9.]+)s\]")
    for m in es_pat.finditer(text):
        es_s.append(float(m.group(1)))

    return {
        "api.llm_http_end_ms": _dist(llm_ms),
        "api.http_rerank_time_s": _dist(rr_s),
        "api.http_rerank_docs": _dist(rr_docs),
        "api.es_http_duration_s": _dist(es_s),
    }


def _parse_trace(trace_obj: dict[str, Any]) -> dict[str, Any]:
    tr = trace_obj.get("deep_research_trace") or {}
    timings = tr.get("timings_ms") or {}

    retrieval_query_ms = [float(x.get("elapsed_ms")) for x in (tr.get("retrieval_query_timings") or []) if x.get("elapsed_ms") is not None]
    reader_task_ms = [float(x.get("elapsed_ms")) for x in (tr.get("reader_task_timings") or []) if x.get("elapsed_ms") is not None]

    errors = tr.get("errors") or []
    error_kinds = [str(e.get("kind")) for e in errors if isinstance(e, dict) and e.get("kind")]

    return {
        "status": trace_obj.get("status"),
        "deadline_sec": (tr.get("options") or {}).get("deadline_sec"),
        "timings_ms": {
            "planner_ms": _safe_float(timings.get("planner_ms")),
            "retrieval_ms": _safe_float(timings.get("retrieval_ms")),
            "reader_ms": _safe_float(timings.get("reader_ms")),
            "verifier_ms": _safe_float(timings.get("verifier_ms")),
            "synthesis_ms": _safe_float(timings.get("synthesis_ms")),
        },
        "retrieval_query_elapsed_ms_dist": vars(_dist(retrieval_query_ms)),
        "reader_task_elapsed_ms_dist": vars(_dist(reader_task_ms)),
        "errors": error_kinds,
    }


def main() -> None:
    api_text = API_LOGS_PATH.read_text(encoding="utf-8", errors="replace") if API_LOGS_PATH.exists() else ""
    api_dists = _parse_api_logs(api_text)

    traces: dict[str, Any] = {}
    for p in sorted(TRACES_DIR.glob("dr_*.json")):
        try:
            obj = _load_json(p)
        except Exception:
            continue
        traces[p.name] = _parse_trace(obj)

    # Aggregate trace-level timings
    planner_ms = []
    retrieval_ms = []
    reader_ms = []
    synthesis_ms = []
    for t in traces.values():
        tm = t.get("timings_ms") or {}
        for key, acc in [
            ("planner_ms", planner_ms),
            ("retrieval_ms", retrieval_ms),
            ("reader_ms", reader_ms),
            ("synthesis_ms", synthesis_ms),
        ]:
            v = _safe_float(tm.get(key))
            if v is not None:
                acc.append(v)

    out = {
        "api_log_window": str(API_LOGS_PATH),
        "api_distributions": {k: vars(v) for k, v in api_dists.items()},
        "trace_files_n": len(traces),
        "trace_timings_distributions_ms": {
            "planner_ms": vars(_dist(planner_ms)),
            "retrieval_ms": vars(_dist(retrieval_ms)),
            "reader_ms": vars(_dist(reader_ms)),
            "synthesis_ms": vars(_dist(synthesis_ms)),
        },
        "traces": traces,
    }

    (ROOT / "dr_timing_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Minimal markdown report
    md = []
    md.append("# DR timing stats\n")
    md.append(f"- api logs: `{API_LOGS_PATH}`\n")
    md.append(f"- traces: `{TRACES_DIR}` (n={len(traces)})\n")

    def _md_dist(name: str, d: Dist, unit: str) -> None:
        md.append(f"## {name}\n")
        md.append(f"- n={d.n}\n")
        md.append(f"- min={d.min:.3f}{unit} p50={d.p50:.3f}{unit} p90={d.p90:.3f}{unit} p99={d.p99:.3f}{unit} max={d.max:.3f}{unit} mean={d.mean:.3f}{unit}\n")

    _md_dist("API: LLM HTTP end elapsed", api_dists["api.llm_http_end_ms"], "ms")
    _md_dist("API: HTTP rerank time", api_dists["api.http_rerank_time_s"], "s")
    _md_dist("API: HTTP rerank documents per call", api_dists["api.http_rerank_docs"], "")
    _md_dist("API: Elasticsearch HTTP duration", api_dists["api.es_http_duration_s"], "s")

    md.append("## Trace timings (per DR run, wall-clock components)\n")
    for k, dct in out["trace_timings_distributions_ms"].items():
        d = Dist(**dct)
        _md_dist(f"Trace: {k}", d, "ms")

    (ROOT / "dr_timing_stats.md").write_text("".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()

