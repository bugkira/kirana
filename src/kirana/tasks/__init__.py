# src/kirana/tasks/__init__.py
"""Пакет фоновых задач (Celery)."""

from kirana.tasks.app import celery_app

__all__ = ["celery_app"]
