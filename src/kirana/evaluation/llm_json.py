"""Вызов OpenAI-compatible Chat Completions с ``response_format`` JSON schema."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx


def chat_completions_json_schema(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    json_schema_name: str = "payload",
    strict: bool = True,
    temperature: float = 0.7,
    max_tokens: int = 8192,
    timeout_sec: float = 300.0,
    max_retries: int = 6,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 60.0,
) -> str:
    """Возвращает ``content`` первого choice (JSON-строка)."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": json_schema_name,
                "strict": strict,
                "schema": json_schema,
            },
        },
    }

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=15.0)) as client:
                r = client.post(url, headers=headers, json=body)
                if r.status_code == 429 and attempt < max_retries:
                    time.sleep(min(retry_max_delay, retry_base_delay * (2 ** (attempt - 1))))
                    continue
                r.raise_for_status()
                data = r.json()
            choices = data.get("choices") or []
            if not choices:
                msg = "No choices in chat completions response"
                raise ValueError(msg)
            content = choices[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                msg = "Empty message content"
                raise ValueError(msg)
            return content.strip()
        except (httpx.HTTPError, ValueError, json.JSONDecodeError, KeyError) as e:
            last_err = e
            if attempt >= max_retries:
                break
            time.sleep(min(retry_max_delay, retry_base_delay * (2 ** (attempt - 1))))
    if last_err:
        raise last_err
    raise RuntimeError("LLM request failed")
