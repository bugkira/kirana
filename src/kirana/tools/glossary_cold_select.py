#!/usr/bin/env python3
# ruff: noqa: T201
"""CLI: cold glossary / OOV candidates (бывший author_lexicon_cold_select)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from datetime import timezone as _timezone
from pathlib import Path

from pymorphy3 import MorphAnalyzer  # type: ignore[import-untyped]

from kirana.glossary.cold import (
    GlossaryColdConfig,
    extract_candidates_with_config,
    write_cold_artifacts,
)

EXIT_INPUT_NOT_FOUND = 2
MIN_FILES_FOR_INTERSECTION = 2


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_out = Path.cwd() / "cold_runs"
    p = argparse.ArgumentParser(description="Cold glossary candidate selection (OOV)")
    p.add_argument("--input", action="append", type=Path, required=True, help="Input .txt")
    p.add_argument("--out-dir", type=Path, default=default_out, help="Output directory")
    p.add_argument("--oov-mode", choices=("known", "score"), default="known")
    p.add_argument("--oov-threshold", type=float, default=0.2)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--examples", type=int, default=5)
    p.add_argument("--drop-all-caps", action="store_true")
    p.add_argument("--yo-to-e", action="store_true")
    p.add_argument("--capitalized", action="store_true")
    p.add_argument("--min-lower-start-ratio", type=float, default=0.15)
    p.add_argument("--merge-oov-mode", choices=("none", "stem", "jw", "lexeme"), default="stem")
    p.add_argument("--stem-min-len", type=int, default=4)
    p.add_argument("--merge-oov-jw-distance-threshold", type=float, default=0.12)
    p.add_argument("--merge-oov-jw-prefix-len", type=int, default=3)
    p.add_argument("--merge-oov-lexeme-max-parses", type=int, default=5)
    p.add_argument("--filter-oov-near-known", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--oov-near-known-max-edits", type=int, choices=(1, 2), default=2)
    p.add_argument("--oov-near-known-check-all-surfaces", action="store_true")
    p.add_argument("--filter-oov-hyphen-known-parts", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--filter-oov-pol-prefix-known-base", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-hunspell-ru", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hunspell-aff-path", type=str, default=None)
    p.add_argument("--hunspell-dic-path", type=str, default=None)
    p.add_argument("--enable-aot-morph-dict", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aot-word-data-path", type=str, default=None)
    p.add_argument("--filter-oov-likely-typo", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--oov-likely-typo-max-edits", type=int, choices=(1, 2), default=2)
    p.add_argument("--oov-likely-typo-max-suggestions", type=int, default=5)
    p.add_argument("--min-occurrences", type=int, default=2)
    p.add_argument("--min-occurrences-scope", choices=("oov", "all"), default="oov")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    morph = MorphAnalyzer()
    cfg = GlossaryColdConfig(
        oov_mode=args.oov_mode,
        oov_threshold=args.oov_threshold,
        min_len=args.min_len,
        examples_per_candidate=args.examples,
        drop_all_caps=bool(args.drop_all_caps),
        yo_to_e=bool(args.yo_to_e),
        use_capitalized=bool(args.capitalized),
        min_lower_start_ratio=args.min_lower_start_ratio,
        merge_oov_mode=args.merge_oov_mode,
        stem_min_len=args.stem_min_len,
        merge_oov_jw_distance_threshold=args.merge_oov_jw_distance_threshold,
        merge_oov_jw_prefix_len=args.merge_oov_jw_prefix_len,
        merge_oov_lexeme_max_parses=args.merge_oov_lexeme_max_parses,
        filter_oov_near_known=args.filter_oov_near_known,
        oov_near_known_max_edits=args.oov_near_known_max_edits,
        oov_near_known_check_all_surfaces=bool(args.oov_near_known_check_all_surfaces),
        filter_oov_hyphen_known_parts=bool(args.filter_oov_hyphen_known_parts),
        filter_oov_pol_prefix_known_base=bool(args.filter_oov_pol_prefix_known_base),
        enable_hunspell_ru=bool(args.enable_hunspell_ru),
        hunspell_aff_path=args.hunspell_aff_path,
        hunspell_dic_path=args.hunspell_dic_path,
        enable_aot_morph_dict=bool(args.enable_aot_morph_dict),
        aot_word_data_path=args.aot_word_data_path,
        filter_oov_likely_typo=bool(args.filter_oov_likely_typo),
        oov_likely_typo_max_edits=args.oov_likely_typo_max_edits,
        oov_likely_typo_max_suggestions=args.oov_likely_typo_max_suggestions,
        min_occurrences=args.min_occurrences,
        min_occurrences_scope=args.min_occurrences_scope,
    )

    run_out_dir = args.out_dir.expanduser().resolve()
    per_file_norms: dict[Path, set[str]] = {}
    intersections: dict[str, dict[str, object]] = {}
    run_meta: dict[str, object] = {
        "generated_at": datetime.now(_timezone.utc).isoformat(),
        "inputs": [str(p) for p in args.input],
        "out_dir": str(run_out_dir),
        "params": {
            "oov_mode": args.oov_mode,
            "oov_threshold": args.oov_threshold,
            "min_len": args.min_len,
            "top_k": args.top_k,
            "examples": args.examples,
            "drop_all_caps": bool(args.drop_all_caps),
            "yo_to_e": bool(args.yo_to_e),
            "capitalized": bool(args.capitalized),
            "min_lower_start_ratio": args.min_lower_start_ratio,
            "merge_oov_mode": args.merge_oov_mode,
            "stem_min_len": args.stem_min_len,
            "merge_oov_jw_distance_threshold": args.merge_oov_jw_distance_threshold,
            "merge_oov_jw_prefix_len": args.merge_oov_jw_prefix_len,
            "merge_oov_lexeme_max_parses": args.merge_oov_lexeme_max_parses,
            "filter_oov_near_known": bool(args.filter_oov_near_known),
            "oov_near_known_max_edits": args.oov_near_known_max_edits,
            "oov_near_known_check_all_surfaces": bool(args.oov_near_known_check_all_surfaces),
            "filter_oov_hyphen_known_parts": bool(args.filter_oov_hyphen_known_parts),
            "filter_oov_pol_prefix_known_base": bool(args.filter_oov_pol_prefix_known_base),
            "enable_hunspell_ru": bool(args.enable_hunspell_ru),
            "hunspell_aff_path": args.hunspell_aff_path,
            "hunspell_dic_path": args.hunspell_dic_path,
            "enable_aot_morph_dict": bool(args.enable_aot_morph_dict),
            "aot_word_data_path": args.aot_word_data_path,
            "filter_oov_likely_typo": bool(args.filter_oov_likely_typo),
            "oov_likely_typo_max_edits": args.oov_likely_typo_max_edits,
            "oov_likely_typo_max_suggestions": args.oov_likely_typo_max_suggestions,
            "min_occurrences": args.min_occurrences,
            "min_occurrences_scope": args.min_occurrences_scope,
        },
    }

    for p in args.input:
        input_path = p.resolve()
        if not input_path.is_file():
            print(f"Input not found: {input_path}", file=sys.stderr)
            return EXIT_INPUT_NOT_FOUND
        text = input_path.read_text(encoding="utf-8", errors="replace")
        candidates, metrics = extract_candidates_with_config(text, morph, cfg)
        write_cold_artifacts(
            out_dir=run_out_dir,
            input_path=input_path,
            candidates=candidates,
            metrics=metrics,
            top_k=args.top_k,
            morph=morph,
        )
        per_file_norms[input_path] = set(candidates.keys())
        print(f"OK: {input_path} -> {run_out_dir} (candidates={len(candidates)})")

    paths = list(per_file_norms.keys())
    if len(paths) >= MIN_FILES_FOR_INTERSECTION:
        base = per_file_norms[paths[0]]
        for other in paths[1:]:
            inter = sorted(base & per_file_norms[other])
            intersections[f"{paths[0].name}__{other.name}"] = {
                "count": len(inter),
                "sample": inter[:50],
            }
    if intersections:
        run_meta["intersections"] = intersections

    run_out_dir.mkdir(parents=True, exist_ok=True)
    (run_out_dir / "_run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
