# src/kirana/core/cache.py

import hashlib
import json
import logging
from collections.abc import Callable
from functools import wraps
from typing import Any

from redis.asyncio import Redis

from kirana.config import settings

logger = logging.getLogger(__name__)


class _CacheState:
    client: Redis | None = None


state = _CacheState()


def _client() -> Redis:
    client = state.client
    if client is None:
        msg = "Redis кэш не инициализирован. Вызовите 'init_cache()' перед использованием."
        raise RuntimeError(msg)
    return client


async def init_cache() -> None:
    """Инициализирует Redis клиент для кэширования."""
    state.client = Redis.from_url(
        settings.redis_url,
        decode_responses=False,  # Получаем bytes для JSON
    )
    client = _client()
    await client.ping()
    logger.info("Redis кэш инициализирован: %s", settings.redis_url)


async def close_cache() -> None:
    """Закрывает соединение с Redis."""
    if state.client is not None:
        await state.client.close()
        logger.info("Redis кэш закрыт")
        state.client = None


def generate_cache_key(prefix: str, *args: Any, **kwargs: Any) -> str:
    """Генерирует ключ кэша на основе префикса и аргументов функции.

    Args:
    -----
        prefix: Префикс для ключа (например, "search", "vector")
        \\*args: Позиционные аргументы
        \\*\\*kwargs: Именованные аргументы

    Returns:
    --------
        Строковый ключ для кэша
    """
    # Создаем словарь из аргументов
    key_data = {
        "args": args,
        "kwargs": kwargs,
    }
    # Сериализуем в JSON и создаем хэш
    key_json = json.dumps(key_data, sort_keys=True, default=str)
    key_hash = hashlib.sha256(key_json.encode()).hexdigest()
    return f"kirana:{prefix}:{key_hash}"


async def get_from_cache(key: str) -> Any | None:
    """Получает значение из кэша.

    Args:
    -----
        key: Ключ кэша

    Returns:
    --------
        Десериализованное значение или None, если не найдено
    """
    client = _client()
    cached_data = await client.get(key)
    if cached_data:
        return json.loads(cached_data)
    return None


async def set_to_cache(key: str, value: Any, ttl: int | None = None) -> bool:
    """Сохраняет значение в кэш.

    Args:
    -----
        key: Ключ кэша
        value: Значение для сохранения
        ttl: Время жизни в секундах (если None, используется дефолт из settings)

    Returns:
    --------
        True если успешно, False в противном случае
    """
    ttl = ttl or settings.redis_cache_ttl
    serialized_value = json.dumps(value, default=str)
    client = _client()
    await client.setex(key, ttl, serialized_value)
    return True


async def delete_from_cache(key: str) -> bool:
    """Удаляет значение из кэша.

    Args:
    -----
        key: Ключ кэша

    Returns:
    --------
        True если успешно, False в противном случае
    """
    client = _client()
    await client.delete(key)
    return True


async def clear_cache_pattern(pattern: str) -> int:
    """Удаляет все ключи, соответствующие паттерну.

    Args:
    -----
        pattern: Паттерн для поиска (например, "kirana:search:\\*")

    Returns:
    --------
        Количество удаленных ключей
    """
    deleted_count = 0
    client = _client()
    async for key in client.scan_iter(match=pattern):
        await client.delete(key)
        deleted_count += 1
    return deleted_count


def cached(
    prefix: str,
    ttl: int | None = None,
    key_func: Callable[..., str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Декоратор для кэширования результатов async функций.

    Args:
    -----
        prefix: Префикс для ключа кэша
        ttl: Время жизни кэша в секундах (если None, используется дефолт)
        key_func: Опциональная функция для генерации ключа

    Example::

        @cached(prefix="search", ttl=3600)
        async def search_documents(query: str):
            pass
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Генерируем ключ кэша
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = generate_cache_key(prefix, *args, **kwargs)

            # Пытаемся получить из кэша
            cached_result = await get_from_cache(cache_key)
            if cached_result is not None:
                logger.debug("Кэш попадание для ключа: %s", cache_key)
                return cached_result

            # Выполняем функцию
            logger.debug("Кэш промах для ключа: %s, выполняем функцию", cache_key)
            result = await func(*args, **kwargs)

            # Сохраняем результат в кэш
            await set_to_cache(cache_key, result, ttl=ttl)

            return result

        return wrapper

    return decorator
