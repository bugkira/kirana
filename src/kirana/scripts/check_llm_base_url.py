"""Проверка, на какой URL уходит запрос к LLM (chat/completions).

Запуск: python scripts/check_llm_base_url.py

LM Studio и многие OpenAI-совместимые серверы ожидают путь
/v1/chat/completions. Если base_url задан без /v1 (например
http://localhost:1234),
  клиент шлёт POST /chat/completions, и сервер может ответить ошибкой
вида: "Unexpected endpoint or method. (POST /chat/completions).
Returning 200 anyway".

Запуск из корня репозитория или src/kirana: cd src/kirana && python
scripts/check_llm_base_url.py. С переменной: OPENAI_BASE_URL=
http://localhost:1234
python scripts/check_llm_base_url.py

Скрипт выводит нормализованный base_url и (при наличии langchain-openai/httpx)
реальный URL первого запроса.

Важно для Docker: после изменения кода API пересоберите образ, иначе контейнер
будет использовать старый код без нормализации /v1:
cd src/kirana/infra/docker && docker compose build api && docker compose up -d api
"""

from __future__ import annotations

import logging
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    import types

logger = logging.getLogger(__name__)

# Без установленных зависимостей показываем только нормализацию.

_httpx_module: "types.ModuleType | None" = None  # noqa: UP037 — types только в TYPE_CHECKING
with suppress(ImportError):
    import httpx as _httpx_import

    _httpx_module = _httpx_import

_ChatOpenAIClass: type[Any] | None = None
with suppress(ImportError):
    from langchain_openai import ChatOpenAI as _LC_ChatOpenAI

    _ChatOpenAIClass = _LC_ChatOpenAI

_SecretStr: type[Any] | None = None
with suppress(ImportError):
    from pydantic import SecretStr as _PydanticSecretStr

    _SecretStr = _PydanticSecretStr


def normalize_base_url_for_v1(raw: str) -> str:
    """Приводит base_url к виду .../v1/ для LM Studio и аналогов."""
    base = raw.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    if not base.endswith("/"):
        base = f"{base}/"
    return base


def main() -> None:
    _src = Path(__file__).resolve().parent.parent.parent
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    from kirana.config.settings import settings

    raw = (settings.openai_base_url or "").strip()
    if not raw:
        print("Укажите openai_base_url в .env (OPENAI_BASE_URL).", file=sys.stderr)
        sys.exit(2)
    normalized = normalize_base_url_for_v1(raw)

    if _ChatOpenAIClass is None or _httpx_module is None or _SecretStr is None:
        print(normalized)
        return
    assert _SecretStr is not None  # для type checker после раннего выхода

    # Перехватываем URL первого запроса
    requested_urls: list[str] = []
    original_send = _httpx_module.Client.send

    def capture_send(self: Any, request: Any, **kwargs: Any) -> Any:
        requested_urls.append(str(request.url))
        return original_send(self, request, **kwargs)

    _httpx_module.Client.send = capture_send

    # langchain_openai принимает SecretStr для api_key; стабы могут ожидать str
    api_key_val = settings.openai_api_key or settings.openai_api_key_placeholder_for_local
    llm = _ChatOpenAIClass(
        model=settings.llm_model_name,
        base_url=normalized,
        api_key=_SecretStr(api_key_val),
        temperature=0,
    )
    try:
        llm.invoke([{"role": "user", "content": "hi"}])
    except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        # Нас интересует только URL; ошибка соединения/таймаут при вызове LLM ожидаема.
        logger.debug("Ожидаемая ошибка при вызове LLM (проверяем только URL): %s", e)
    finally:
        _httpx_module.Client.send = original_send

    if requested_urls:
        url = requested_urls[0]
        path = urlparse(url).path
        has_v1 = "/v1" in path
        if not has_v1:
            sys.exit(1)
    else:
        pass


if __name__ == "__main__":
    main()
