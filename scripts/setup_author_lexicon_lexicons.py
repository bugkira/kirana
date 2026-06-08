#!/usr/bin/env python3
# ruff: noqa: T201
"""Download Hunspell-ru and AOT morph_dict lexicons for cold glossary pipeline."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

HUNSPELL_AFF_URL = "https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/ru/index.aff"
HUNSPELL_DIC_URL = "https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/ru/index.dic"
AOT_WORD_DATA_URL = "https://raw.githubusercontent.com/sokirko74/morph_dict/master/data/Russian/WordData.txt"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download external lexicons for glossary cold OOV filtering",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("_external/lexicons"),
        help="Target directory for downloaded lexicons",
    )
    return parser.parse_args()


def _download(url: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response:  # noqa: S310
        data = response.read()
    target_path.write_bytes(data)


def main() -> int:
    args = _parse_args()
    out_dir = args.out_dir.expanduser().resolve()

    hunspell_dir = out_dir / "hunspell-ru"
    aot_dir = out_dir / "morph_dict"

    aff_path = hunspell_dir / "index.aff"
    dic_path = hunspell_dir / "index.dic"
    aot_word_data_path = aot_dir / "WordData.txt"

    _download(HUNSPELL_AFF_URL, aff_path)
    _download(HUNSPELL_DIC_URL, dic_path)
    _download(AOT_WORD_DATA_URL, aot_word_data_path)

    print(f"Hunspell aff: {aff_path}")
    print(f"Hunspell dic: {dic_path}")
    print(f"AOT WordData: {aot_word_data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
