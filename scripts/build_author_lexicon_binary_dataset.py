#!/usr/bin/env python3
"""Build binary author/non-author CSV from manual label JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect *_manual_labels*.json into binary CSV dataset",
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory with manual label JSON files",
    )
    p.add_argument(
        "--glob",
        default="*_manual_labels*.json",
        help="Glob for label files inside input dir",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Output CSV path",
    )
    return p.parse_args()


def _safe_bool(value: Any) -> int:
    return 1 if bool(value) else 0


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _load_rows(label_path: Path) -> list[dict[str, str | int]]:
    data = json.loads(label_path.read_text(encoding="utf-8"))
    labels = data.get("labels", [])
    rows: list[dict[str, str | int]] = []
    for item in labels:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "source_label_file": label_path.name,
                "word": _safe_str(item.get("word")),
                "is_author": _safe_bool(item.get("is_author")),
                "label": _safe_str(item.get("label")),
                "uncertain_distortion": _safe_bool(item.get("uncertain_distortion")),
                "notes": _safe_str(item.get("notes")),
            },
        )
    return rows


def main() -> int:
    args = _parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_csv = args.output_csv.expanduser().resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Input dir not found: {input_dir}")

    label_files = sorted(input_dir.glob(args.glob))
    if not label_files:
        raise SystemExit(f"No files matched {args.glob} in {input_dir}")

    rows: list[dict[str, str | int]] = []
    for label_file in label_files:
        rows.extend(_load_rows(label_file))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_label_file",
        "word",
        "is_author",
        "label",
        "uncertain_distortion",
        "notes",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Files: {len(label_files)}")
    print(f"Rows: {len(rows)}")
    print(f"Output: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

