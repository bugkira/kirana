#!/usr/bin/env python3
"""Build or merge coref v2 cases from candidates and manual review files."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_case_lib import (  # noqa: E402
    case_v2_from_candidate,
    clusters_from_links,
    eval_dir,
    lemma_hint,
    read_json,
    read_jsonl,
    write_json,
)


def _apply_review_tsv(case: dict[str, Any], review_rows: list[dict[str, str]]) -> dict[str, Any]:
    links: dict[str, str] = {}
    cluster_members: dict[str, set[str]] = {}
    for row in review_rows:
        if row.get("case_id") != case.get("case_id"):
            continue
        span = (row.get("span") or "").strip()
        canonical = (row.get("canonical") or "").strip()
        if not span:
            continue
        if canonical:
            canon = lemma_hint(canonical)
            cluster_members.setdefault(canon, set()).add(span)
            cluster_members[canon].add(canon)
            if (row.get("link") or "").strip().lower() in {"1", "true", "yes", "y", "да"}:
                links[span] = canon
    clusters = [{"canonical": canon, "members": sorted(members)} for canon, members in sorted(cluster_members.items())]
    if not clusters and links:
        clusters = clusters_from_links(links)
    case.setdefault("gold_coref", {})
    case["gold_coref"]["clusters"] = clusters
    case["gold_coref"]["links_to_score"] = links
    status = (review_rows[0].get("status") if review_rows else "") or case.get("status")
    if status:
        case["status"] = status
    return case


def _read_review_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _import_baseline_v1(path: Path) -> list[dict[str, Any]]:
    raw = read_json(path)
    cases: list[dict[str, Any]] = []
    for item in raw:
        links = item.get("expected_links") or {}
        candidate = {
            "candidate_id": item.get("case_id"),
            "source_path": item.get("source_path"),
            "fragments": item.get("fragments") or [],
            "surfaces": item.get("seed_person_mentions") or [],
            "phenomena": ["legacy_baseline"],
            "notes": item.get("notes") or "",
        }
        case = case_v2_from_candidate(
            candidate,
            gold_coref={"clusters": clusters_from_links(links), "links_to_score": links},
            status="frozen",
        )
        case["review"]["notes"] = item.get("notes") or ""
        cases.append(case)
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build coref v2 cases.")
    parser.add_argument("--candidates", type=Path, default=eval_dir() / "coref_candidates.jsonl")
    parser.add_argument("--draft", type=Path, default=None, help="Optional preannotated v2 JSON array.")
    parser.add_argument("--review-tsv", type=Path, default=None, help="Manual review TSV: case_id,span,canonical,link,status")
    parser.add_argument("--import-v1", type=Path, default=None, help="Import existing coref_real_cases.json")
    parser.add_argument("--case-ids", nargs="*", default=[], help="Only include these candidate/case ids.")
    parser.add_argument("--status", default="draft")
    parser.add_argument("--out", type=Path, default=eval_dir() / "coref_cases_v2.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases: list[dict[str, Any]] = []

    if args.import_v1:
        cases.extend(_import_baseline_v1(args.import_v1))

    if args.draft:
        draft_cases = read_json(args.draft)
        if isinstance(draft_cases, list):
            cases.extend(draft_cases)

    if args.candidates and not args.draft:
        selected = {item.strip() for item in args.case_ids if item.strip()}
        for candidate in read_jsonl(args.candidates):
            if selected and candidate.get("candidate_id") not in selected:
                continue
            cases.append(case_v2_from_candidate(candidate, status=args.status))

    if args.review_tsv:
        review_rows = _read_review_tsv(args.review_tsv)
        cases = [_apply_review_tsv(case, review_rows) for case in cases]

    # dedupe by case_id, later entries win
    merged: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = str(case.get("case_id") or "")
        if case_id:
            merged[case_id] = case
    final_cases = list(merged.values())
    write_json(args.out, final_cases)
    print(f"Wrote {len(final_cases)} v2 cases -> {args.out}")


if __name__ == "__main__":
    main()
