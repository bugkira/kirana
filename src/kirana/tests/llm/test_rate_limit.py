import asyncio

import pytest

from kirana.llm.rate_limit import RedisRateLimiter


class _FakeRedis:
    def __init__(self):
        self._n = 0
        self._reset_next = False

    async def eval(self, _script: str, numkeys: int, *argv: str) -> list[int]:
        # Simulate fixed window counter with TTL always 1000ms once over limit.
        assert numkeys == 1
        assert len(argv) >= 3  # key + window + rpm
        rpm = int(argv[-1])
        if self._reset_next:
            # Simulate new window after sleeping.
            self._n = 0
            self._reset_next = False
        self._n += 1
        allowed = 1 if self._n <= rpm else 0
        ttl_ms = 0 if allowed else 1
        if not allowed:
            self._reset_next = True
        return [allowed, self._n, ttl_ms]


@pytest.mark.asyncio
async def test_acquire_blocks_when_over_rpm(monkeypatch) -> None:
    redis = _FakeRedis()
    limiter = RedisRateLimiter(redis)  # type: ignore[arg-type]

    slept: list[float] = []

    async def _sleep(s: float) -> None:
        slept.append(s)

    monkeypatch.setattr(asyncio, "sleep", _sleep)

    # First 2 allowed, 3rd must sleep at least once.
    await limiter.acquire("k", 2)
    await limiter.acquire("k", 2)
    await limiter.acquire("k", 2)

    assert len(slept) >= 1

