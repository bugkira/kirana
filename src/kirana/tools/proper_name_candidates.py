#!/usr/bin/env python3
"""CLI: эвристики как указки → Natasha NER; подсказки без NER — отдельным списком."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kirana.processing.ner_support.proper_name_candidates import (
    extract_proper_name_candidates,
    gliner_disambiguation_payload,
)


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Имена: ner_candidates (Natasha) + heuristic_hints_only (без пересечения с NER). "
            "Без слияния source в одну строку."
        ),
    )
    p.add_argument("path", type=Path, help="UTF-8 текст")
    p.add_argument(
        "--window",
        type=int,
        default=120,
        help="Полуширина контекста для gliner_disambiguation_payload",
    )
    p.add_argument(
        "--payload-only",
        action="store_true",
        help="Только gliner_payload (ner + heuristic_hints_only), без сырых кандидатов",
    )
    args = p.parse_args()
    text = args.path.read_text(encoding="utf-8")
    extraction = extract_proper_name_candidates(text)
    if args.payload_only:
        out = {
            "ner": gliner_disambiguation_payload(
                text,
                list(extraction.ner_candidates),
                window=args.window,
                tier="ner",
            ),
            "heuristic_hints_only": gliner_disambiguation_payload(
                text,
                list(extraction.heuristic_hints_only),
                window=args.window,
                tier="heuristic_hint",
            ),
        }
    else:
        out = {
            **extraction.as_dict(),
            "gliner_payload": {
                "ner": gliner_disambiguation_payload(
                    text,
                    list(extraction.ner_candidates),
                    window=args.window,
                    tier="ner",
                ),
                "heuristic_hints_only": gliner_disambiguation_payload(
                    text,
                    list(extraction.heuristic_hints_only),
                    window=args.window,
                    tier="heuristic_hint",
                ),
            },
        }
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
