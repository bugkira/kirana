# src/kirana/fandom_wiki/draft_payload.py
"""Разбор payload черновика fandom_wiki (без зависимости от mediawiki_publish)."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from kirana.fandom_wiki.schemas import FandomCharacterArticleDraft


def parse_draft_from_payload(payload: dict[str, Any] | None) -> FandomCharacterArticleDraft | None:
    if not payload or not isinstance(payload, dict):
        return None
    raw = payload.get("draft")
    if not isinstance(raw, dict):
        return None
    try:
        return FandomCharacterArticleDraft.model_validate(raw)
    except ValidationError:
        return None
