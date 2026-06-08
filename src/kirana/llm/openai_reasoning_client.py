from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from kirana.config.settings import settings


@dataclass(frozen=True)
class OpenAIChatResult:
    content: str
    reasoning: str | None
    message_dict: dict[str, Any]
    usage: dict[str, Any] | None


_CLIENT: AsyncOpenAI | None = None
_CLIENT_LOCK = asyncio.Lock()


async def _get_client() -> AsyncOpenAI:
    global _CLIENT  # noqa: PLW0603
    if _CLIENT is not None:
        return _CLIENT
    async with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        base_url = (settings.openai_base_url or "").strip()
        api_key = (settings.openai_api_key or settings.openai_api_key_placeholder_for_local or "not-needed").strip()
        _CLIENT = AsyncOpenAI(base_url=base_url or None, api_key=api_key, max_retries=0)
        return _CLIENT


async def chat_completions_with_reasoning(
    *,
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float | None = None,
    timeout_s: float | None = None,
    extra_body: dict[str, Any] | None = None,
) -> OpenAIChatResult:
    """Call OpenAI-compatible chat.completions and keep extra message fields.

    Needed because some wrappers drop `message.reasoning` / `reasoning_content`.
    """
    client = await _get_client()
    effective_model = model or settings.llm_model_name
    resp = await client.chat.completions.create(
        model=effective_model,
        messages=messages,  # type: ignore[arg-type]
        temperature=temperature if temperature is not None else settings.llm_temperature,
        timeout=timeout_s,
        extra_body=extra_body,
    )
    choice = resp.choices[0]
    msg = choice.message
    # openai-python models implement model_dump()
    msg_dict: dict[str, Any] = msg.model_dump()
    usage_obj = getattr(resp, "usage", None)
    usage = usage_obj.model_dump() if usage_obj is not None else None
    content = (msg_dict.get("content") or "") if isinstance(msg_dict.get("content"), str) else ""
    reasoning = msg_dict.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        reasoning = msg_dict.get("reasoning_content") if isinstance(msg_dict.get("reasoning_content"), str) else None
    return OpenAIChatResult(content=content, reasoning=reasoning, message_dict=msg_dict, usage=usage)

