#!/usr/bin/env python3
"""Stratified coref metrics report by taxonomy tags."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from coref_case_lib import eval_dir, read_json  # noqa: E402

METRIC_KEYS = [
    "link_accuracy",
    "pairwise_f1",
    "b3_f1",
    "cluster_purity",
    "expected_detect_rate",
]


def _index_cases(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(case.get("case_id")): case for case in cases if case.get("case_id")}


def _aggregate(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    if not rows:
        return {"cases": 0}
    return {
        "cases": len(rows),
        **{key: sum(float(row[key]) for row in rows) / len(rows) for key in METRIC_KEYS if key in rows[0]},
    }


def build_report(*, metrics_path: Path, cases_path: Path) -> dict[str, Any]:
    metrics_payload = read_json(metrics_path)
    case_metrics = metrics_payload.get("cases") or []
    cases = read_json(cases_path)
    if not isinstance(cases, list):
        cases = []
    by_id = _index_cases(cases)

    overall = _aggregate(case_metrics)
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_phenomenon: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in case_metrics:
        case_id = str(row.get("case_id") or "")
        meta = by_id.get(case_id) or {}
        taxonomy = meta.get("taxonomy") or {}
        scene = str(taxonomy.get("scene_type") or "unknown")
        by_scene[scene].append(row)
        for phenomenon in taxonomy.get("phenomena") or ["unknown"]:
            by_phenomenon[str(phenomenon)].append(row)

    return {
        "source_metrics": str(metrics_path),
        "source_cases": str(cases_path),
        "overall": overall,
        "by_scene_type": {key: _aggregate(items) for key, items in sorted(by_scene.items())},
        "by_phenomenon": {key: _aggregate(items) for key, items in sorted(by_phenomenon.items())},
    }


def write_csv(report: dict[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for bucket, payload in report.get("by_scene_type", {}).items():
        rows.append({"bucket_type": "scene_type", "bucket": bucket, **payload})
    for bucket, payload in report.get("by_phenomenon", {}).items():
        rows.append({"bucket_type": "phenomenon", "bucket": bucket, **payload})
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stratified coref metrics report.")
    parser.add_argument("--metrics", type=Path, default=eval_dir() / "coref_real_metrics.json")
    parser.add_argument("--cases-v2", type=Path, default=eval_dir() / "coref_cases_v2.json")
    parser.add_argument("--out-json", type=Path, default=eval_dir() / "coref_report_strata.json")
    parser.add_argument("--out-csv", type=Path, default=eval_dir() / "coref_report_strata.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(metrics_path=args.metrics, cases_path=args.cases_v2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(__import__("json").dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(report, args.out_csv)
    print(f"Wrote {args.out_json} and {args.out_csv}")


if __name__ == "__main__":
    main()
