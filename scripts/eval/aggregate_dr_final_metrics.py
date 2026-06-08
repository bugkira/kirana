from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT.parent / "src/kirana/library/_artifacts/deep_research"
OUT_DIR = ROOT / "dr_final_metrics_v1"
JsonDict = dict[str, Any]


def _as_dict(value: Any) -> JsonDict:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _load_json(path: Path) -> JsonDict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def _status_counts(rows: list[JsonDict], key: str) -> dict[str, int]:
    return dict(Counter(str(row.get(key)) for row in rows))


def _aspect_counts(data: JsonDict) -> tuple[int, int]:
    value_report = _as_dict(data.get("value_report"))
    covered = _as_list(value_report.get("covered_aspect_ids"))
    missing = _as_list(value_report.get("missing_aspect_ids"))
    if covered or missing:
        return len(covered), len(missing)

    aspect_plan = _as_dict(data.get("aspect_plan"))
    aspects = _as_list(aspect_plan.get("aspects"))
    covered_n = sum(1 for item in aspects if isinstance(item, dict) and item.get("status") == "covered")
    missing_n = sum(1 for item in aspects if isinstance(item, dict) and item.get("status") == "missing")
    return covered_n, missing_n


def _support_chunk_ids(scratchpad: list[Any]) -> set[str]:
    out: set[str] = set()
    for evidence in scratchpad:
        if not isinstance(evidence, dict):
            continue
        for support in evidence.get("supports") or []:
            if not isinstance(support, dict):
                continue
            chunk_id = support.get("chunk_id")
            if chunk_id:
                out.add(str(chunk_id))
    return out


def _row_from_file(path: Path, data: JsonDict) -> JsonDict:
    plan = _as_dict(data.get("plan"))
    tasks = _as_list(plan.get("tasks"))
    verification = _as_dict(data.get("verification"))
    options = _as_dict(data.get("options"))
    scratchpad = _as_list(data.get("scratchpad"))
    final_context = _as_list(data.get("final_context_chunk_ids"))
    timings = _as_dict(data.get("timings_ms"))
    errors = _as_list(data.get("errors"))
    covered_aspects, missing_aspects = _aspect_counts(data)
    support_chunks = _support_chunk_ids(scratchpad)
    iteration_value = data.get("iteration")
    iteration = iteration_value if isinstance(iteration_value, int) else 0
    observed_iterations = max(iteration + 1, 1)

    return {
        "filename": path.name,
        "status": data.get("status"),
        "user_query": str(data.get("user_query") or "")[:200],
        "iteration": iteration,
        "observed_iterations": observed_iterations,
        "max_iterations": options.get("max_iterations"),
        "deadline_sec": options.get("deadline_sec"),
        "tasks_total": len(tasks),
        "tasks_completed": sum(1 for task in tasks if isinstance(task, dict) and task.get("status") == "completed"),
        "evidence_sufficiency": bool(verification.get("evidence_sufficiency")),
        "retrieval_grade": verification.get("retrieval_grade"),
        "final_context_chunks": len(final_context),
        "evidence_items": len(scratchpad),
        "unique_support_chunks": len(support_chunks),
        "covered_aspects": covered_aspects,
        "missing_aspects": missing_aspects,
        "aspect_coverage_proxy": _ratio(covered_aspects, covered_aspects + missing_aspects),
        "evidence_items_per_iteration": len(scratchpad) / observed_iterations,
        "support_chunks_per_iteration": len(support_chunks) / observed_iterations,
        "has_errors": bool(errors),
        "errors_count": len(errors),
        "planner_ms": _num(timings.get("planner_ms")),
        "retrieval_ms": _num(timings.get("retrieval_ms")),
        "reader_ms": _num(timings.get("reader_ms")),
        "verifier_ms": _num(timings.get("verifier_ms")),
        "synthesis_ms": _num(timings.get("synthesis_ms")),
    }


def _summarize(rows: list[JsonDict]) -> JsonDict:
    total = len(rows)

    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows if isinstance(row.get(key), int | float)]

    aspect_rows = [row for row in rows if int(row["covered_aspects"]) + int(row["missing_aspects"]) > 0]

    return {
        "source_dir": str(DEFAULT_INPUT_DIR),
        "sessions_total": total,
        "status_counts": _status_counts(rows, "status"),
        "retrieval_grade_counts": _status_counts(rows, "retrieval_grade"),
        "completed_rate": _ratio(sum(1 for row in rows if row.get("status") == "completed"), total),
        "completed_or_partial_rate": _ratio(
            sum(1 for row in rows if row.get("status") in {"completed", "partial"}),
            total,
        ),
        "running_rate": _ratio(sum(1 for row in rows if row.get("status") == "running"), total),
        "evidence_sufficiency_rate": _ratio(sum(1 for row in rows if row["evidence_sufficiency"]), total),
        "correct_retrieval_rate": _ratio(sum(1 for row in rows if row.get("retrieval_grade") == "correct"), total),
        "avg_observed_iterations": _mean(values("observed_iterations")),
        "median_observed_iterations": _median(values("observed_iterations")),
        "avg_tasks_total": _mean(values("tasks_total")),
        "avg_tasks_completed": _mean(values("tasks_completed")),
        "avg_final_context_chunks": _mean(values("final_context_chunks")),
        "avg_evidence_items": _mean(values("evidence_items")),
        "avg_unique_support_chunks": _mean(values("unique_support_chunks")),
        "avg_evidence_items_per_iteration": _mean(values("evidence_items_per_iteration")),
        "avg_support_chunks_per_iteration": _mean(values("support_chunks_per_iteration")),
        "error_rate": _ratio(sum(1 for row in rows if row["has_errors"]), total),
        "aspect_coverage_proxy_sessions": len(aspect_rows),
        "avg_aspect_coverage_proxy": _mean([float(row["aspect_coverage_proxy"]) for row in aspect_rows]),
        "timings_ms_mean": {
            "planner_ms": _mean(values("planner_ms")),
            "retrieval_ms": _mean(values("retrieval_ms")),
            "reader_ms": _mean(values("reader_ms")),
            "verifier_ms": _mean(values("verifier_ms")),
            "synthesis_ms": _mean(values("synthesis_ms")),
        },
    }


def _write_csv(path: Path, rows: list[JsonDict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows: list[JsonDict] = []
    for path in sorted(DEFAULT_INPUT_DIR.glob("*.final.json")):
        data = _load_json(path)
        if data is None:
            continue
        rows.append(_row_from_file(path, data))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = _summarize(rows)
    payload = {
        "schema": "dr_final_metrics_v1",
        "summary": summary,
        "notes": {
            "fact_coverage": "Strict Fact Coverage is not reported: most sessions do not contain a full gold fact list.",
            "token_efficiency": "Token Efficiency is not reported: token usage is not consistently stored in final artifacts.",
            "aspect_coverage_proxy": "Computed only for sessions with covered/missing aspect ids.",
        },
        "rows": rows,
    }
    (OUT_DIR / "dr_final_metrics_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_csv(OUT_DIR / "dr_final_metrics_rows.csv", rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
