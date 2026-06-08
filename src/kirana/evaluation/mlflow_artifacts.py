"""Артефакт: SHA файла метрик для MLflow run."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mlflow
from loguru import logger

_METRICS_PY = Path(__file__).resolve().parent / "deepeval_metrics.py"


def log_metrics_py_for_mlflow(artifact_subpath: str | None = None) -> None:
    """Логирует ``deepeval_metrics.py`` как артефакт и параметр SHA-256."""
    if not _METRICS_PY.is_file():
        logger.warning("Metrics file not found: {}", _METRICS_PY)
        return
    digest = hashlib.sha256(_METRICS_PY.read_bytes()).hexdigest()
    mlflow.log_param("evaluation_metrics_py_sha256", digest)
    if artifact_subpath:
        mlflow.log_artifact(str(_METRICS_PY), artifact_path=artifact_subpath)
    else:
        mlflow.log_artifact(str(_METRICS_PY))
