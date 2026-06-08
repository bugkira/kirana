#!/usr/bin/env python3
"""Mine coref candidate windows from FB2/TXT using sentence sliding windows."""

from __future__ import annotations

# ruff: noqa: E402,I001

import argparse
import random
import re
import sys
from pathlib import Path

_EVAL = Path(__file__).resolve().parent
_ROOT = _EVAL.parents[0]
for path in (_ROOT / "src", _EVAL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from coref_case_lib import (  # noqa: E402
    CandidateWindow,
    eval_dir,
    find_surface_hits,
    infer_phenomena,
    jaccard,
    lemma_hint,
    load_document_text,
    norm_surface,
    person_surfaces,
    repo_root,
    score_window,
    split_sentences,
    unique_surfaces,
    write_jsonl,
)

DIALOGUE_MARK = re.compile(r"[«\"—\-]")


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower())
    return cleaned.strip("-") or "doc"


def mine_document(
    *,
    path: Path,
    window_sentences: int,
    stride: int,
    rel_root: Path,
) -> list[CandidateWindow]:
    text = load_document_text(path)
    sentences = split_sentences(text)
    rel_path = str(path.resolve().relative_to(rel_root.resolve()))
    doc_slug = _slug(path.stem)
    candidates: list[CandidateWindow] = []

    for start in range(0, max(1, len(sentences) - window_sentences + 1), stride):
        end = start + window_sentences
        window = sentences[start:end]
        if len(window) < 3:
            continue
        joined = "\n".join(window)
        hits = find_surface_hits(joined)
        named = [hit for hit in hits if hit.kind == "named"]
        roles = [hit for hit in hits if hit.kind == "role"]
        named_surfaces = unique_surfaces(named)
        named_lemmas = {lemma_hint(surface) for surface in named_surfaces}
        if len(named_surfaces) < 2 or len(named_lemmas) < 2:
            continue
        surfaces = person_surfaces(hits)
        if len(surfaces) < 2 or len(surfaces) > 14:
            continue
        if not roles and not DIALOGUE_MARK.search(joined):
            continue
        unique_named = len(named_lemmas)
        has_dialogue = bool(DIALOGUE_MARK.search(joined))
        phenomena = infer_phenomena(hits=hits, unique_named=unique_named, has_dialogue=has_dialogue)
        score = score_window(
            named_count=len(named_surfaces),
            role_count=len(roles),
            unique_named=unique_named,
            has_dialogue=has_dialogue,
        )
        candidate_id = f"{doc_slug}-s{start:04d}-s{end - 1:04d}"
        candidates.append(
            CandidateWindow(
                candidate_id=candidate_id,
                source_path=rel_path,
                sentence_start=start,
                sentence_end=end - 1,
                sentences=window,
                surfaces=surfaces,
                phenomena=phenomena,
                score=score,
                notes=f"named={len(named_surfaces)} roles={len(roles)} surfaces={len(surfaces)}",
            ),
        )
    return candidates


def dedupe_candidates(candidates: list[CandidateWindow], *, jaccard_threshold: float = 0.72) -> list[CandidateWindow]:
    ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
    kept: list[CandidateWindow] = []
    for candidate in ranked:
        surface_set = {norm_surface(item) for item in candidate.surfaces}
        if any(jaccard(surface_set, {norm_surface(x) for x in other.surfaces}) >= jaccard_threshold for other in kept):
            continue
        kept.append(candidate)
    return kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine coref candidate windows from corpus documents.")
    parser.add_argument(
        "--source",
        type=Path,
        action="append",
        default=[],
        help="Document path (FB2/TXT). Repeatable. Default: library/raw corpus.",
    )
    parser.add_argument("--window-sentences", type=int, default=12)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=60, help="Keep top-K candidates after dedupe.")
    parser.add_argument("--sample", type=int, default=0, help="Random sample N from top pool (0 = keep all top-k).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=eval_dir() / "coref_candidates.jsonl",
    )
    return parser.parse_args()


def default_sources() -> list[Path]:
    raw = repo_root() / "src" / "kirana" / "library" / "raw"
    return sorted(
        [
            raw / "ya_i_moi_letuchii_mish.fb2",
            raw / "Loginov_Svyatoslav_Mnogorukiy_bog_dalayna.txt",
            raw / "pushkin_pik_dama.fb2",
            raw / "story_trial_lighthouse.fb2",
        ],
    )


def main() -> None:
    args = parse_args()
    sources = args.source or default_sources()
    rel_root = repo_root()
    all_candidates: list[CandidateWindow] = []
    for source in sources:
        if not source.exists():
            print(f"skip missing source: {source}")
            continue
        mined = mine_document(
            path=source,
            window_sentences=args.window_sentences,
            stride=args.stride,
            rel_root=rel_root,
        )
        print(f"{source.name}: mined {len(mined)} raw windows")
        all_candidates.extend(mined)

    deduped = dedupe_candidates(all_candidates)
    top = deduped[: args.top_k]
    if args.sample and args.sample < len(top):
        rng = random.Random(args.seed)
        top = rng.sample(top, args.sample)
        top.sort(key=lambda item: item.score, reverse=True)

    rows = [item.to_dict() for item in top]
    write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} candidates -> {args.out}")


if __name__ == "__main__":
    main()
