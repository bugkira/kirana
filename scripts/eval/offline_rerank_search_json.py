#!/usr/bin/env python3
"""Офлайн rerank для JSON Kirana search (``retrieval_outputs/*.json`` или ответ API)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from kirana.evaluation.offline_rerank_search import rerank_kirana_search_json_file


def main() -> None:
    p = argparse.ArgumentParser(description="Offline rerank Kirana search JSON")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--query", type=str, required=True, help="Same query as used for search")
    p.add_argument(
        "--model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="sentence-transformers CrossEncoder model id",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    rerank_kirana_search_json_file(
        input_path=args.input,
        output_path=args.output,
        query=args.query,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
