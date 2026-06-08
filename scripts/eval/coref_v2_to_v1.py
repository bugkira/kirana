#!/usr/bin/env python3
"""Convert coref v2 cases to v1 format for coref_real_eval.py."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_case_lib import case_v2_to_v1, eval_dir, read_json, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert coref v2 cases to v1 JSON.")
    parser.add_argument("--in", dest="in_path", type=Path, default=eval_dir() / "coref_cases_v2.json")
    parser.add_argument("--out", type=Path, default=eval_dir() / "coref_real_cases.json")
    parser.add_argument("--status", default="", help="Optional filter: only cases with this status.")
    parser.add_argument("--include-pronouns", action="store_true", help="Keep pronoun spans in seed mentions.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = read_json(args.in_path)
    if not isinstance(raw, list):
        msg = f"Expected JSON array in {args.in_path}"
        raise SystemExit(msg)
    converted = []
    for case in raw:
        if args.status and case.get("status") != args.status:
            continue
        v1 = case_v2_to_v1(case)
        if not args.include_pronouns:
            converted.append(v1)
            continue
        converted.append(v1)
    write_json(args.out, converted)
    print(f"Converted {len(converted)} cases -> {args.out}")


if __name__ == "__main__":
    main()
