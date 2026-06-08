"""Streamlit cache for health checks (TTL 5s, session version bump on refresh)."""

from __future__ import annotations

import streamlit as st

from kirana.app import health

HEALTH_CACHE_VERSION_KEY = "_health_cache_version"
HEALTH_CACHE_TTL = 5


def get_cache_version() -> int:
    return int(st.session_state.get(HEALTH_CACHE_VERSION_KEY, 0))


def invalidate_health_cache() -> None:
    """Force fresh health HTTP on next rerun (sidebar «Обновить статус»)."""
    st.session_state[HEALTH_CACHE_VERSION_KEY] = get_cache_version() + 1


@st.cache_data(ttl=HEALTH_CACHE_TTL)
def _cached_check_api_health(_version: int) -> bool:
    return health.check_api_health()


@st.cache_data(ttl=HEALTH_CACHE_TTL)
def _cached_get_readiness_checks(_version: int) -> dict[str, bool] | None:
    return health.get_readiness_checks()


@st.cache_data(ttl=HEALTH_CACHE_TTL)
def _cached_check_celery_worker_docker_fallback(_version: int) -> bool:
    return health.check_celery_worker_docker_fallback()


def check_api_health() -> bool:
    return _cached_check_api_health(get_cache_version())


def get_readiness_checks() -> dict[str, bool] | None:
    return _cached_get_readiness_checks(get_cache_version())


def get_celery_worker_status() -> bool:
    """Worker status: checks.celery from cached readiness, else docker fallback."""
    checks = get_readiness_checks()
    celery = health.celery_status_from_checks(checks)
    if celery is not None:
        return celery
    return _cached_check_celery_worker_docker_fallback(get_cache_version())
