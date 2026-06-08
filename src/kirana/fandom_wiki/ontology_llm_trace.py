# src/kirana/fandom_wiki/ontology_llm_trace.py
"""Сохранение промптов и ответов LLM для отладки O0/O1 (файлы на диск)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_trace_dir: Path | None = None
_counter = 0


def set_ontology_llm_trace_dir(path: str | Path | None) -> None:
    """Включает запись trace; None — выключено."""
    global _trace_dir, _counter  # noqa: PLW0603
    _counter = 0
    if path is None:
        _trace_dir = None
        return
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    _trace_dir = p
    logger.info("ontology LLM traces -> %s", p.resolve())


def save_ontology_llm_trace(
    *,
    stage: str,
    system: str,
    human: str,
    response: BaseModel | dict[str, Any] | str,
    extra: dict[str, Any] | None = None,
) -> Path | None:
    """Пишет один вызов в JSON; возвращает путь или None если trace выключен."""
    global _counter  # noqa: PLW0603
    if _trace_dir is None:
        return None
    _counter += 1
    if isinstance(response, BaseModel):
        resp_payload: Any = response.model_dump(mode="json")
    elif isinstance(response, dict):
        resp_payload = response
    else:
        resp_payload = {"raw_text": str(response)}
    body = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "stage": stage,
        "system": system,
        "human": human,
        "response": resp_payload,
        "extra": extra or {},
    }
    safe = stage.replace("/", "_").replace(" ", "_")
    path = _trace_dir / f"{_counter:03d}_{safe}.json"
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def default_trace_dir(processed_doc_id: UUID) -> Path:
    return Path("logs/ontology_traces") / str(processed_doc_id)
