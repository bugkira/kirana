"""HTTP client for Kirana API.

No Streamlit. Ошибки: ``process_document`` / ``list_documents`` / ``get_document_status``
и методы резюме/структуры возвращают словарь с ``_client_error``; остальные методы — по своей документации.
"""

from typing import Any, cast

import requests

from kirana.app import config

API_V1_URL = config.API_V1_URL
API_BASE_URL = config.API_BASE_URL
HTTP_STATUS_OK = config.HTTP_STATUS_OK
MIN_PROMETHEUS_LINE_PARTS = config.MIN_PROMETHEUS_LINE_PARTS


def _format_api_error_response(response: requests.Response) -> str:
    """Краткий текст ошибки API для UI (422 detail, 500 detail, и т.д.)."""
    try:
        data = response.json()
        detail = data.get("detail")
        if isinstance(detail, list):
            parts = []
            for item in detail:
                if isinstance(item, dict):
                    parts.append(str(item.get("msg", item)))
                else:
                    parts.append(str(item))
            return f"HTTP {response.status_code}: " + "; ".join(parts)
        if detail is not None:
            return f"HTTP {response.status_code}: {detail}"
        return f"HTTP {response.status_code}: {data!s}"
    except ValueError:
        body = (response.text or "")[:800]
        return f"HTTP {response.status_code}: {body or response.reason}"


def process_document(
    filepath: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    chunker_strategy: str = "recursive_character",
    embedding_model: str | None = None,
    qdrant_collection_name: str | None = None,
    process_only_chunks: bool | None = None,
) -> dict[str, Any]:
    """Отправляет документ на обработку.

    При ошибке HTTP или сети возвращает словарь с ключом ``_client_error`` (как ``rag_query``).
    """
    try:
        payload: dict[str, Any] = {
            "filepath": filepath,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunker_strategy": chunker_strategy,
            "embedding_model": embedding_model,
            "qdrant_collection_name": qdrant_collection_name,
        }
        if process_only_chunks is not None:
            payload["process_only_chunks"] = process_only_chunks
        response = requests.post(
            f"{API_V1_URL}/documents/process",
            json=payload,
            timeout=30,
        )
        if response.status_code >= 400:
            return {
                "_client_error": _format_api_error_response(response),
                "source_id": None,
            }
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {"_client_error": f"Сеть/API: {e!s}", "source_id": None}


def get_document_status(source_id: str) -> dict[str, Any] | None:
    """Получает статус обработки документа.

    При ошибке возвращает ``{\"_client_error\": ...}`` вместо None.
    """
    try:
        response = requests.get(
            f"{API_V1_URL}/documents/{source_id}/status",
            timeout=10,
        )
        if response.status_code >= 400:
            return {"_client_error": _format_api_error_response(response)}
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {"_client_error": f"Сеть/API: {e!s}"}


def list_documents(
    skip: int = 0,
    limit: int = 100,
    status_filter: str | None = None,
) -> dict[str, Any]:
    """Получает список документов.

    При ошибке — ``{\"documents\": [], \"total\": 0, \"_client_error\": ...}``.
    """
    try:
        params: dict[str, int | str] = {"skip": skip, "limit": limit}
        if status_filter:
            params["status"] = status_filter
        response = requests.get(
            f"{API_V1_URL}/documents",
            params=params,
            timeout=10,
        )
        if response.status_code >= 400:
            return {
                "documents": [],
                "total": 0,
                "_client_error": _format_api_error_response(response),
            }
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {
            "documents": [],
            "total": 0,
            "_client_error": f"Сеть/API: {e!s}",
        }


def get_document_stats() -> dict[str, Any]:
    """Агрегированная статистика документов (GET /documents/stats).

    При ошибке — ``{\"total\": 0, \"counts\": {}, \"_client_error\": ...}``.
    """
    try:
        response = requests.get(
            f"{API_V1_URL}/documents/stats",
            timeout=10,
        )
        if response.status_code >= 400:
            return {
                "total": 0,
                "counts": {},
                "_client_error": _format_api_error_response(response),
            }
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {
            "total": 0,
            "counts": {},
            "_client_error": f"Сеть/API: {e!s}",
        }

def search_documents(
    query: str,
    limit: int = 10,
    filter_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Выполняет поиск по документам."""
    try:
        response = requests.post(
            f"{API_V1_URL}/search",
            json={
                "query": query,
                "limit": limit,
                "filter_metadata": filter_metadata,
            },
            timeout=30,
        )
        response.raise_for_status()
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException:
        return None


def rag_query(
    query: str | None = None,
    *,
    messages: list[dict[str, str]] | None = None,
    top_k: int = 5,
    filter_metadata: dict[str, Any] | None = None,
    mode: str = "rag",
    deep_research_trace_level: str | None = None,
    deep_research_options: dict[str, Any] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any] | None:
    """Выполняет RAG запрос.

    Либо query (один вопрос), либо messages (диалог в формате OpenAI).

    ``timeout_sec``: по умолчанию 60 для rag, 180 для deep_research (несколько итераций + синтез).
    ``deep_research_options``: например ``{"synthesis": "mechanics_fundamentals"}``
    или ``{"synthesis": "geography_fundamentals"}``.
    """
    try:
        if messages is not None:
            payload: dict[str, Any] = {
                "messages": messages,
                "top_k": top_k,
                "filter_metadata": filter_metadata,
                "mode": mode,
                "deep_research_trace_level": deep_research_trace_level,
            }
        else:
            payload = {
                "query": query,
                "top_k": top_k,
                "filter_metadata": filter_metadata,
                "mode": mode,
                "deep_research_trace_level": deep_research_trace_level,
            }
        if deep_research_options:
            payload["deep_research_options"] = deep_research_options
        effective_timeout = timeout_sec
        if effective_timeout is None:
            effective_timeout = 180.0 if mode == "deep_research" else 60.0
        response = requests.post(
            f"{API_V1_URL}/rag/query",
            json=payload,
            timeout=effective_timeout,
        )
        if response.status_code >= 400:
            return {
                "_client_error": _format_api_error_response(response),
                "answer": "",
                "sources": [],
            }
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {
            "_client_error": f"Сеть/API: {e!s}",
            "answer": "",
            "sources": [],
        }


def _get_json_or_client_error(url: str, *, timeout: int = 10) -> dict[str, Any]:
    """GET JSON; при ошибке HTTP или сети — dict с ``_client_error``."""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code >= 400:
            return {"_client_error": _format_api_error_response(response)}
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException as e:
        return {"_client_error": f"Сеть/API: {e!s}"}


def get_chunk_summary(chunk_id: str) -> dict[str, Any]:
    """Получает резюме чанка. При ошибке — ``{\"_client_error\": ...}``."""
    return _get_json_or_client_error(f"{API_V1_URL}/chunks/{chunk_id}/summary")


def get_unit_summary(unit_id: str) -> dict[str, Any]:
    """Получает резюме структурной единицы. При ошибке — ``{\"_client_error\": ...}``."""
    return _get_json_or_client_error(f"{API_V1_URL}/units/{unit_id}/summary")


def get_document_summary(processed_doc_id: str) -> dict[str, Any]:
    """Получает резюме документа. При ошибке — ``{\"_client_error\": ...}``."""
    return _get_json_or_client_error(
        f"{API_V1_URL}/documents/{processed_doc_id}/summary",
    )


def get_document_structure(processed_doc_id: str) -> dict[str, Any]:
    """Получает структуру документа. При ошибке — ``{\"_client_error\": ...}``."""
    return _get_json_or_client_error(
        f"{API_V1_URL}/documents/{processed_doc_id}/structure",
    )


def search_entities(
    *,
    entity_text: str | None = None,
    entity_type: str | None = None,
    processed_doc_id: str | None = None,
    unit_id: str | None = None,
    limit: int = 50,
    skip: int = 0,
) -> dict[str, Any] | None:
    """Выполняет поиск сущностей."""
    try:
        payload: dict[str, Any] = {
            "limit": limit,
            "skip": skip,
        }
        if entity_text:
            payload["entity_text"] = entity_text
        if entity_type:
            payload["entity_type"] = entity_type
        if processed_doc_id:
            payload["processed_doc_id"] = processed_doc_id
        if unit_id:
            payload["unit_id"] = unit_id

        response = requests.post(
            f"{API_V1_URL}/entities/search",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException:
        return None


def get_entity_types() -> list[str] | None:
    """Получает список уникальных типов сущностей."""
    try:
        response = requests.get(
            f"{API_V1_URL}/entities/types",
            timeout=10,
        )
        response.raise_for_status()
        return cast("list[str]", response.json())
    except requests.exceptions.RequestException:
        return None


def get_system_metrics() -> dict[str, Any] | None:
    """Получает метрики системы из API."""
    try:
        response = requests.get(f"{API_BASE_URL}/metrics/", timeout=5)
    except requests.exceptions.RequestException:
        return None
    else:
        if response.status_code != HTTP_STATUS_OK:
            return None
        metrics = {}
        for line in response.text.split("\n"):
            if line and not line.startswith("#"):
                try:
                    parts = line.split()
                    if len(parts) >= MIN_PROMETHEUS_LINE_PARTS:
                        metric_name = parts[0].split("{")[0]
                        metric_value = float(parts[-1])
                        metrics[metric_name] = metric_value
                except (ValueError, IndexError):
                    continue
        return metrics


def get_ner_categories() -> list[dict[str, Any]] | None:
    """Получает список категорий NER."""
    try:
        response = requests.get(
            f"{API_V1_URL}/ner/categories",
            params={"active_only": False},
            timeout=10,
        )
        response.raise_for_status()
        return cast("list[dict[str, Any]]", response.json())
    except requests.exceptions.RequestException:
        return None


def create_ner_category(
    category_name: str,
    description: str | None = None,
    *,
    is_active: bool = True,
) -> dict[str, Any] | None:
    """Создает новую категорию NER."""
    try:
        response = requests.post(
            f"{API_V1_URL}/ner/categories",
            json={
                "category_name": category_name,
                "description": description,
                "is_active": is_active,
            },
            timeout=10,
        )
        response.raise_for_status()
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException:
        return None


def update_ner_category(
    category_id: str,
    category_name: str | None = None,
    description: str | None = None,
    *,
    is_active: bool | None = None,
) -> dict[str, Any] | None:
    """Обновляет категорию NER."""
    try:
        payload: dict[str, Any] = {}
        if category_name is not None:
            payload["category_name"] = category_name
        if description is not None:
            payload["description"] = description
        if is_active is not None:
            payload["is_active"] = is_active

        response = requests.put(
            f"{API_V1_URL}/ner/categories/{category_id}",
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        return cast("dict[str, Any]", response.json())
    except requests.exceptions.RequestException:
        return None


def delete_ner_category(category_id: str) -> bool:
    """Удаляет категорию NER."""
    try:
        response = requests.delete(
            f"{API_V1_URL}/ner/categories/{category_id}",
            timeout=10,
        )
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return False
    else:
        return True
