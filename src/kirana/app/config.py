"""Configuration and constants for the Streamlit UI.

No Streamlit or HTTP. Все значения — из kirana.config.settings.
"""

from pathlib import Path

from kirana.config.settings import settings


def _initial_streamlit_api_url() -> str:
    """URL API для Streamlit: поле Settings или fallback для старых образов без пересборки."""
    url = getattr(settings, "kirana_api_url", None)
    if isinstance(url, str) and url.strip():
        return url.strip()
    return f"http://localhost:{settings.api_port}"


# Resolve API URL: in Docker use service name, on host use host.docker.internal if needed
_api_url = _initial_streamlit_api_url()
_cgroup = Path("/proc/1/cgroup")
if ("localhost" in _api_url or "127.0.0.1" in _api_url) and _cgroup.exists():
    try:
        with _cgroup.open(encoding="utf-8") as f:
            if "docker" in f.read() or "containerd" in f.read():
                _api_url = _api_url.replace("localhost", "api").replace("127.0.0.1", "api")
            else:
                _api_url = _api_url.replace("localhost", "host.docker.internal").replace(
                    "127.0.0.1",
                    "host.docker.internal",
                )
    except OSError:
        _api_url = _api_url.replace("localhost", "host.docker.internal").replace(
            "127.0.0.1",
            "host.docker.internal",
        )

API_BASE_URL = _api_url
API_V1_URL = f"{API_BASE_URL}/api/v1"

HTTP_STATUS_OK = 200
MIN_PROMETHEUS_LINE_PARTS = 2
MAX_UPLOAD_FILE_SIZE_MB = settings.max_upload_file_size_mb
SHORT_SOURCE_ID_DISPLAY_LEN = 8
STATUS_POLL_MAX_CHECKS = settings.kirana_status_max_checks
STATUS_POLL_INTERVAL_SEC = settings.kirana_status_poll_interval_sec

PUBLIC_API_BASE_URL = f"http://localhost:{settings.public_api_port}"

_es_base = settings.elasticsearch_base_url()
_q_base = settings.qdrant_http_base_url()
def _mediawiki_public_url() -> str:
    """Базовый URL вики в браузере (compose MEDIAWIKI_PORT, по умолчанию 8080)."""
    api_url = str(settings.mediawiki_api_url).rstrip("/")
    if api_url.endswith("/api.php"):
        return api_url[: -len("/api.php")]
    return "http://localhost:8080"


def _lightrag_public_url() -> str:
    """Публичный URL LightRAG UI (compose LIGHTRAG_PORT, по умолчанию 18080)."""
    return getattr(settings, "lightrag_public_url", "http://localhost:18080")


SERVICES = {
    "qdrant": {"url": f"{_q_base}/dashboard", "name": "Qdrant UI", "icon": "🔍"},
    "rabbitmq": {
        "url": settings.rabbitmq_management_url,
        "name": "RabbitMQ",
        "icon": "🐰",
    },
    "flower": {"url": settings.flower_url, "name": "Flower (Celery)", "icon": "🌸"},
    "elasticsearch": {"url": _es_base, "name": "Elasticsearch", "icon": "🔎"},
    "wiki": {
        "url": _mediawiki_public_url(),
        "api_url": settings.mediawiki_api_url,
        "name": "Вики",
        "icon": "📖",
    },
    "lightrag": {
        "url": _lightrag_public_url(),
        "name": "LightRAG",
        "icon": "🕸️",
    },
}

# Library path for uploads: kirana/library/raw (app/config.py -> app/ -> kirana/)
_LIBRARY_RAW_DIR = Path(__file__).resolve().parent.parent / "library" / "raw"
LIBRARY_RAW_DIR = _LIBRARY_RAW_DIR
