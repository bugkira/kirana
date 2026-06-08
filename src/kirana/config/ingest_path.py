"""Нормализация путей ingest для API/Celery (хост vs контейнер Docker)."""

from __future__ import annotations

from pathlib import Path


def normalize_ingest_filepath(
    filepath: str,
    *,
    host_prefix: str | None,
    container_prefix: str | None,
) -> str:
    """Если заданы оба префикса и путь начинается с host_prefix, заменяет его на container_prefix.

    Используется, когда Streamlit на хосте сохраняет файл в смонтированный том, а API/worker
    в Docker ожидают путь вида ``/app/src/kirana/...``.
    """
    if not host_prefix or not container_prefix:
        return filepath
    hp = host_prefix.replace("\\", "/").rstrip("/")
    fp = filepath.replace("\\", "/")
    if fp == hp or fp.startswith(hp + "/"):
        suffix = fp[len(hp) :].lstrip("/")
        ctr = container_prefix.replace("\\", "/").rstrip("/")
        return str(Path(ctr) / suffix) if suffix else ctr
    return filepath
