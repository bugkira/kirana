# src/kirana/fandom_wiki/llm/factory.py
"""Создание ChatOpenAI для слоя фандом-вики (совместимо с document_processing)."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseLanguageModel
from pydantic import SecretStr

from kirana.config import settings

FandomWikiPhase = Literal["a", "b", "c"]
OntologyPhase = Literal["o0", "o1"]


def resolve_fandom_wiki_model_id(phase: FandomWikiPhase) -> str:
    """Имя модели для фазы; fallback на общий llm_model_name / ollama_model."""
    override = {
        "a": settings.fandom_wiki_model_phase_a,
        "b": settings.fandom_wiki_model_phase_b,
        "c": settings.fandom_wiki_model_phase_c,
    }[phase]
    if override:
        return override
    if settings.llm_provider == "ollama":
        return settings.ollama_model
    return settings.llm_model_name


def resolve_ontology_model_id(phase: OntologyPhase, *, override: str | None = None) -> str:
    """Имя модели для O0/O1; override из CLI имеет приоритет."""
    if override:
        return override
    per_phase = {
        "o0": settings.document_ontology_model_o0,
        "o1": settings.document_ontology_model_o1,
    }[phase]
    if per_phase:
        return per_phase
    if settings.llm_provider == "ollama":
        return settings.ollama_model
    return settings.llm_model_name


def create_ontology_llm(
    *,
    phase: OntologyPhase,
    model_override: str | None = None,
) -> BaseLanguageModel[Any] | None:
    """LLM для компиляции онтологии (тот же шлюз, что фандом-вики)."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None

    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    model_name = resolve_ontology_model_id(phase, override=model_override)
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": settings.llm_temperature,
    }

    provider = settings.llm_provider
    if provider == "openai":
        api_key = settings.openai_api_key or settings.openai_api_key_placeholder_for_local
        if not api_key:
            return None
        llm_kwargs["api_key"] = SecretStr(api_key)
        if settings.openai_base_url:
            llm_kwargs["base_url"] = settings.openai_base_url
    elif provider == "ollama":
        llm_kwargs["base_url"] = f"{settings.ollama_base_url.rstrip('/')}/v1"
        llm_kwargs["api_key"] = SecretStr("not-needed")
        llm_kwargs["timeout"] = 120
    elif provider == "local":
        local_base = (settings.openai_base_url or "http://localhost:1234").rstrip("/")
        if not local_base.endswith("/v1"):
            local_base = f"{local_base}/v1"
        llm_kwargs["base_url"] = local_base
        llm_kwargs["api_key"] = SecretStr("not-needed")
        llm_kwargs["timeout"] = 120
    else:
        return None

    if settings.llm_max_tokens:
        llm_kwargs["model_kwargs"] = {"max_tokens": settings.llm_max_tokens}

    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai" if provider == "openai" else "ollama",
        model=model_name,
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client

    try:
        return ChatOpenAI(**llm_kwargs)
    except (ValueError, TypeError, AttributeError):
        return None


def create_fandom_wiki_llm(  # noqa: PLR0911, PLR0912
    *,
    phase: FandomWikiPhase,
) -> BaseLanguageModel[Any] | None:
    """Возвращает LLM для structured output или None при ошибке конфигурации."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None

    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    model_name = resolve_fandom_wiki_model_id(phase)
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": settings.llm_temperature,
    }

    provider = settings.llm_provider
    if provider == "openai":
        api_key = settings.openai_api_key or settings.openai_api_key_placeholder_for_local
        if not api_key:
            return None
        llm_kwargs["api_key"] = SecretStr(api_key)
        if settings.openai_base_url:
            llm_kwargs["base_url"] = settings.openai_base_url
    elif provider == "ollama":
        llm_kwargs["base_url"] = f"{settings.ollama_base_url.rstrip('/')}/v1"
        llm_kwargs["api_key"] = SecretStr("not-needed")
        llm_kwargs["timeout"] = 120
    elif provider == "local":
        local_base = (settings.openai_base_url or "http://localhost:1234").rstrip("/")
        if not local_base.endswith("/v1"):
            local_base = f"{local_base}/v1"
        llm_kwargs["base_url"] = local_base
        llm_kwargs["api_key"] = SecretStr("not-needed")
        llm_kwargs["timeout"] = 120
    else:
        return None

    if settings.llm_max_tokens:
        llm_kwargs["model_kwargs"] = {"max_tokens": settings.llm_max_tokens}

    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai" if provider == "openai" else "ollama",
        model=model_name,
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client

    try:
        return ChatOpenAI(**llm_kwargs)
    except (ValueError, TypeError, AttributeError):
        return None
