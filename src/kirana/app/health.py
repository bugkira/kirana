"""Health checks for API, Celery worker, and arbitrary service URLs.

No Streamlit.
"""

import subprocess

import requests

from kirana.app import config

API_BASE_URL = config.API_BASE_URL
HTTP_STATUS_OK = config.HTTP_STATUS_OK
SUCCESS_STATUSES = (HTTP_STATUS_OK, 401, 302, 307, 403)
# /api/v1/health/ready отдаёт 503 с телом {"checks": {...}}, если не всё готово —
# по отдельным ключам (postgres, celery, …) всё равно нужно читать JSON.
READINESS_HTTP_STATUSES = (HTTP_STATUS_OK, 503)


def check_api_health() -> bool:
    """Проверяет доступность API."""
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/health/", timeout=5)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == HTTP_STATUS_OK


def get_readiness_checks() -> dict[str, bool] | None:
    """GET /api/v1/health/ready: checks.postgres, elasticsearch, qdrant, celery.

    Возвращает None, если ответ не разобрать (сеть, не-JSON).
    """
    try:
        response = requests.get(
            f"{API_BASE_URL}/api/v1/health/ready",
            timeout=10,
        )
        if response.status_code not in READINESS_HTTP_STATUSES:
            return None
        data = response.json()
        raw = data.get("checks")
        if not isinstance(raw, dict):
            return None
        return {str(k): bool(v) for k, v in raw.items()}
    except (requests.exceptions.RequestException, ValueError, TypeError):
        return None


def check_celery_worker_docker_fallback() -> bool:
    """Проверяет Celery через docker ps, если /health/ready недоступен."""
    try:
        result = subprocess.run(
            ["docker", "ps", "--filter", "name=kirana-celery-worker", "--format", "{{.Names}}"],  # noqa: S607
            capture_output=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def celery_status_from_checks(checks: dict[str, bool] | None) -> bool | None:
    """Значение checks.celery, если readiness уже получен; иначе None."""
    if checks is None:
        return None
    return bool(checks.get("celery"))


def check_celery_worker(*, readiness_checks: dict[str, bool] | None = None) -> bool:
    """Проверяет Celery: checks.celery из readiness, иначе docker ps.

    readiness_checks: уже загруженный dict из get_readiness_checks (без повторного GET).
    """
    if readiness_checks is not None:
        return bool(readiness_checks.get("celery"))
    checks = get_readiness_checks()
    if checks is not None:
        return bool(checks.get("celery"))
    return check_celery_worker_docker_fallback()


def _resolve_url_for_docker(url: str) -> str:
    """Подставляет api или host.docker.internal вместо localhost для доступа из
    контейнера."""
    if "localhost" not in url and "127.0.0.1" not in url:
        return url
    if "/api/v1" in url or "/health" in url:
        return url.replace("localhost", "api").replace("127.0.0.1", "api")
    return url.replace("localhost", "host.docker.internal").replace(
        "127.0.0.1",
        "host.docker.internal",
    )


def _fetch_url(url: str) -> requests.Response | None:
    """GET url, возвращает response или None при ошибке."""
    # /health/ready на API ждёт несколько зависимостей (Celery inspect и т.д.) — часто >2 с
    timeout_s = 10 if "/health/ready" in url.lower() else 2
    try:
        return requests.get(url, timeout=timeout_s, allow_redirects=False)
    except requests.exceptions.RequestException:
        return None


def _interpret_ready_response(
    response: requests.Response,
    original_url: str,
    ready_check_key: str | None,
) -> bool:
    """Разбирает ответ /health/ready: при 200 и JSON с checks возвращает
    значение ключа.

    ready_check_key: ключ в checks (например "postgres"); None — не проверять ключ, вернуть True.
    """
    result = True
    if (
        "/health/ready" in original_url.lower()
        and response.status_code in READINESS_HTTP_STATUSES
        and ready_check_key is not None
    ):
        try:
            data = response.json()
            if isinstance(data, dict) and "checks" in data:
                result = data.get("checks", {}).get(ready_check_key, False)
        except (ValueError, requests.exceptions.JSONDecodeError):
            pass
    return result


def check_service_health(service_url: str, check_key: str | None = None) -> bool:
    """Проверяет доступность сервиса по URL (localhost -> api /
    host.docker.internal)."""
    try:
        resolved = _resolve_url_for_docker(service_url)
        ready_url = "/health/ready" in service_url.lower()
        ok_statuses = READINESS_HTTP_STATUSES if ready_url else SUCCESS_STATUSES

        # Сначала пробуем разрешённый URL (для доступа из Docker)
        if resolved != service_url:
            response = _fetch_url(resolved)
            if response is not None and response.status_code in ok_statuses:
                return _interpret_ready_response(response, service_url, check_key)

        # Fallback: оригинальный URL
        response = _fetch_url(service_url)
        if response is None or response.status_code not in ok_statuses:
            return False
        return _interpret_ready_response(response, service_url, check_key)
    except requests.exceptions.RequestException:
        return False
