#!/usr/bin/env python3
"""CLI: синтетический ``golden_cases`` фрагмент в JSON (см. kirana.evaluation)."""

from __future__ import annotations

import sys
from pathlib import Path

# Репозиторий: запуск из autonomous_eval или корня
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from dotenv import load_dotenv
from loguru import logger

from kirana.evaluation.settings import KiranaDatasetGenSettings
from kirana.evaluation.synthetic_dataset import SyntheticGoldenGenerator


def main() -> None:
    load_dotenv(_ROOT / ".env")
    load_dotenv(Path(__file__).resolve().parent / ".env")
    settings = KiranaDatasetGenSettings()
    gen = SyntheticGoldenGenerator(settings)
    out = gen.generate_and_write()
    logger.info("Done: {}", out)


if __name__ == "__main__":
    main()
