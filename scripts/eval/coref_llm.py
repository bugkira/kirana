"""LLM factory for coref evaluation scripts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEFAULT_COREF_MODEL = "Qwen/Qwen35-397B-A17B-FP8"


def resolve_coref_model_name(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_model = os.getenv("COREF_EVAL_MODEL_NAME", "").strip()
    if env_model:
        return env_model
    return DEFAULT_COREF_MODEL


def make_coref_llm(*, model_name: str | None = None, json_mode: bool = False):
    from langchain_openai import ChatOpenAI

    from kirana.config import settings
    from kirana.llm.http_client import make_openai_compatible_httpx_clients

    resolved = resolve_coref_model_name(model_name)
    llm_kwargs: dict[str, Any] = {
        "model": resolved,
        "temperature": 0,
        "api_key": SecretStr(settings.openai_api_key),
    }
    if json_mode:
        llm_kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    if settings.openai_base_url:
        llm_kwargs["base_url"] = settings.openai_base_url
    http_client, http_async_client = make_openai_compatible_httpx_clients(
        provider="openai",
        model=str(resolved),
    )
    if http_client is not None:
        llm_kwargs["http_client"] = http_client
    if http_async_client is not None:
        llm_kwargs["http_async_client"] = http_async_client
    return ChatOpenAI(**llm_kwargs), resolved
