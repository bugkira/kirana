"""Distributed RPM limiter for LLM calls.

Used to protect Gemini/OpenAI-compatible endpoints from 429 by enforcing a
global requests-per-minute cap across API + celery-worker.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from redis.asyncio import Redis

from kirana.config import settings

logger = logging.getLogger(__name__)


_LUA_FIXED_WINDOW_INCR = r"""
-- KEYS[1] = counter key
-- ARGV[1] = window seconds (e.g. 60)
-- ARGV[2] = limit (RPM)
local window_sec = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

local current = redis.call("INCR", KEYS[1])
if current == 1 then
  redis.call("EXPIRE", KEYS[1], window_sec)
end

local ttl_ms = redis.call("PTTL", KEYS[1])
if ttl_ms < 0 then
  ttl_ms = window_sec * 1000
end

local allowed = 1
if limit ~= nil and limit > 0 and current > limit then
  allowed = 0
end

return {allowed, current, ttl_ms}
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    current: int
    ttl_ms: int


class RedisRateLimiter:
    def __init__(self, redis: Redis, *, window_sec: int = 60):
        self._redis = redis
        self._window_sec = window_sec

    async def acquire(self, key: str, rpm: int) -> None:
        """Blocks until the caller is allowed to proceed."""
        if rpm <= 0:
            return

        while True:
            # redis-py asyncio: eval(script, numkeys, *keys_and_args)
            res = await self._redis.eval(
                _LUA_FIXED_WINDOW_INCR,
                1,
                key,
                str(self._window_sec),
                str(rpm),
            )
            allowed, current, ttl_ms = res
            decision = RateLimitDecision(
                allowed=bool(int(allowed)),
                current=int(current),
                ttl_ms=max(0, int(ttl_ms)),
            )
            if decision.allowed:
                return

            sleep_s = (decision.ttl_ms / 1000.0) + 0.05
            logger.info(
                "LLM RPM limit hit: key=%s current=%d rpm=%d sleep=%.2fs",
                key,
                decision.current,
                rpm,
                sleep_s,
            )
            await asyncio.sleep(sleep_s)


_state_lock = asyncio.Lock()
_state_client: Redis | None = None
_state_limiter: RedisRateLimiter | None = None


async def get_llm_rate_limiter() -> RedisRateLimiter | None:
    """Lazy init. Returns None if limiting is disabled."""
    rpm = settings.llm_rpm or 0
    if rpm <= 0:
        return None

    global _state_client, _state_limiter
    if _state_limiter is not None:
        return _state_limiter

    async with _state_lock:
        if _state_limiter is not None:
            return _state_limiter

        redis_url = settings.llm_rate_limit_redis_url or settings.redis_url
        client = Redis.from_url(redis_url, decode_responses=False)
        _state_client = client
        _state_limiter = RedisRateLimiter(client, window_sec=60)
        logger.info("LLM RPM limiter enabled: rpm=%d redis=%s", rpm, redis_url)
        return _state_limiter


def llm_rpm_key(*, provider: str, model: str) -> str:
    provider_norm = (provider or "unknown").strip().lower()
    model_norm = (model or "unknown").strip().lower()
    return f"kirana:llm_rpm:{provider_norm}:{model_norm}"

