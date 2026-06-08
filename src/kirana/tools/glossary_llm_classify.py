#!/usr/bin/env python3
"""CLI: LLM-классификация кандидатов глоссария (делегирует в ``kirana.glossary.llm_batch``)."""

from __future__ import annotations

from kirana.glossary.llm_batch import main

if __name__ == "__main__":
    raise SystemExit(main())
