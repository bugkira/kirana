"""Разбор тел ответов REST Qdrant (без I/O)."""

from collections.abc import Mapping
from typing import Any


def qdrant_count_points_response_total(data: Mapping[str, Any]) -> int:
    """Извлекает число точек из JSON ответа POST .../points/count.

    Qdrant возвращает ``{"result": {"count": N}, "status": "ok", ...}``.
    На всякий случай поддерживается корневой ключ ``count`` (fallback).
    """
    raw: Any = None
    result = data.get("result")
    if isinstance(result, dict):
        raw = result.get("count")
    if raw is None:
        raw = data.get("count")
    if raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0
