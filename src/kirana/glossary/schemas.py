"""Структуры результата построения глоссария (пайплайн, без ORM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GLOSSARY_COLD_SCHEMA_VERSION = "glossary_cold_v1"


@dataclass
class GlossaryBuildResult:
    """Результат этапа в памяти до записи в PG."""

    cold_metrics: dict[str, Any]
    raw_candidates: list[dict[str, Any]]
    classified_items: list[dict[str, Any]] | None = None
    llm_model_id: str | None = None
    llm_schema: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
