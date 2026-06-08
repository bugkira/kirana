"""Офлайн rerank для JSON ответа Kirana ``/api/v1/search`` (поле ``results``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _as_metadata_dict(meta: Any) -> dict[str, Any]:
    return meta if isinstance(meta, dict) else {}


def rerank_kirana_search_results(
    *,
    query: str,
    results: list[dict[str, Any]],
    model_name: str,
    device: str | None = None,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Сортирует ``results`` по score cross-encoder (убывание); пишет ``rerank_score`` в ``metadata``."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        msg = "sentence-transformers required for offline rerank"
        raise RuntimeError(msg) from e

    pairs: list[list[str]] = []
    kept: list[dict[str, Any]] = []
    for r in results:
        if not isinstance(r, dict):
            continue
        txt = str(r.get("content") or "")
        pairs.append([query, txt])
        kept.append(r)

    if not pairs:
        return []

    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    ce = CrossEncoder(model_name, **kwargs)
    raw_scores = ce.predict(pairs, batch_size=batch_size)
    scores = [float(s) for s in list(raw_scores)]

    decorated: list[tuple[float, dict[str, Any]]] = []
    for sc, row in zip(scores, kept, strict=True):
        md = dict(_as_metadata_dict(row.get("metadata")))
        md["rerank_score"] = sc
        new_row = dict(row)
        new_row["metadata"] = md
        new_row["score"] = sc
        decorated.append((sc, new_row))

    decorated.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in decorated]


def rerank_kirana_search_json_file(
    *,
    input_path: Path,
    output_path: Path,
    query: str,
    model_name: str,
    device: str | None = None,
    batch_size: int = 16,
) -> None:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = "Expected JSON object with key results"
        raise ValueError(msg)
    results = data.get("results") or []
    if not isinstance(results, list):
        msg = "results must be a list"
        raise ValueError(msg)
    new_results = rerank_kirana_search_results(
        query=query,
        results=[x for x in results if isinstance(x, dict)],
        model_name=model_name,
        device=device,
        batch_size=batch_size,
    )
    out = dict(data)
    out["results"] = new_results
    out["rerank_model"] = model_name
    out["rerank_query"] = query
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
