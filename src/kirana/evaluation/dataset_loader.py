"""Загрузка датасета для ``run_kirana_deepeval`` (JSON)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_eval_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Читает JSON-массив объектов с полями ``question``, ``source_id`` (и опционально ``gold_chunk_id``)."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        msg = "Dataset must be a JSON array"
        raise ValueError(msg)
    out: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        q = row.get("question")
        if not isinstance(q, str) or not q.strip():
            continue
        sid = row.get("source_id")
        if sid is None and isinstance(row.get("source_metadata"), dict):
            sid = row["source_metadata"].get("source_id")
        if sid is None:
            continue
        item: dict[str, Any] = {
            "question": q.strip(),
            "source_id": str(sid).strip(),
        }
        if isinstance(row.get("expected_output"), str) and row["expected_output"].strip():
            item["expected_output"] = row["expected_output"].strip()
        g = row.get("gold_chunk_id")
        if g is not None and str(g).strip():
            item["gold_chunk_id"] = str(g).strip()
        out.append(item)
    return out
