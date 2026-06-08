#!/usr/bin/env python3
"""Export review TSV from coref candidates or v2 draft cases."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import csv
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parent
if str(_EVAL) not in sys.path:
    sys.path.insert(0, str(_EVAL))

from coref_case_lib import eval_dir, read_json, read_jsonl  # noqa: E402


def _rows_from_candidate(candidate: dict) -> list[dict[str, str]]:
    case_id = str(candidate.get("candidate_id") or candidate.get("case_id") or "")
    surfaces = candidate.get("surfaces") or []
    rows: list[dict[str, str]] = []
    for surface in surfaces:
        rows.append(
            {
                "case_id": case_id,
                "fragment_idx": "",
                "span": surface,
                "canonical": "",
                "link": "",
                "status": "draft",
                "comment": candidate.get("notes") or "",
            },
        )
    return rows


def _rows_from_v2_case(case: dict) -> list[dict[str, str]]:
    case_id = str(case.get("case_id") or "")
    gold = case.get("gold_coref") or {}
    links = gold.get("links_to_score") or {}
    clusters = {member: cluster.get("canonical") for cluster in gold.get("clusters") or [] for member in cluster.get("members") or []}
    rows: list[dict[str, str]] = []
    mentions_by_fragment = (case.get("ner_input") or {}).get("mentions_by_fragment") or []
    for fragment_idx, fragment_mentions in enumerate(mentions_by_fragment):
        for mention in fragment_mentions:
            if mention.get("is_pronoun"):
                continue
            span = str(mention.get("text") or "")
            canonical = str(links.get(span) or clusters.get(span) or "")
            link_flag = "yes" if span in links else ""
            rows.append(
                {
                    "case_id": case_id,
                    "fragment_idx": str(fragment_idx),
                    "span": span,
                    "canonical": canonical,
                    "link": link_flag,
                    "status": str(case.get("status") or "draft"),
                    "comment": (case.get("review") or {}).get("notes") or "",
                },
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export expert review TSV for coref cases.")
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--cases-v2", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=eval_dir() / "coref_review.tsv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []
    if args.candidates:
        for candidate in read_jsonl(args.candidates):
            rows.extend(_rows_from_candidate(candidate))
    if args.cases_v2:
        payload = read_json(args.cases_v2)
        if isinstance(payload, list):
            for case in payload:
                rows.extend(_rows_from_v2_case(case))
    if not rows:
        raise SystemExit("No input rows produced; pass --candidates and/or --cases-v2")
    fieldnames = ["case_id", "fragment_idx", "span", "canonical", "link", "status", "comment"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} review rows -> {args.out}")


if __name__ == "__main__":
    main()
