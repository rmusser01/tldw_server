"""Regression tests for the shared standalone gateway preview window."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import mcp_unified.gateway.fastapi as gateway
import pytest
from hypothesis import given
from hypothesis import strategies as st

pytestmark = pytest.mark.unit


class _Meter(dict[str, Any]):
    """Count bucket visits, including work hidden inside mapping iteration."""

    visits = 0

    def __getitem__(self, key: str) -> Any:
        self.visits += 1
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self.visits += 1
        return super().get(key, default)

    def items(self) -> Any:
        self.visits += len(self)
        return super().items()

    def values(self) -> Any:
        self.visits += len(self)
        return super().values()

    def __iter__(self) -> Any:
        self.visits += len(self)
        return super().__iter__()


@pytest.mark.asyncio
async def test_hot_bucket_does_not_scan_other_current_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: 0.0))
    limiter = gateway._GatewayAdminRouteRateLimiter(max_requests=3, window_seconds=60)
    for i in range(2048):
        assert await limiter.allow(str(i))
    meter = _Meter(limiter._hits_by_key)
    limiter._hits_by_key = meter
    for expected in (True, True, False, False):
        meter.visits = 0
        assert await limiter.allow("101") is expected
        assert meter.visits <= 3
    meter.visits = 0
    assert await limiter.allow("new")
    assert meter.visits <= 3
    assert "0" not in meter and len(meter) == 2048


@pytest.mark.asyncio
async def test_denials_do_not_extend_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: now))
    limiter = gateway._GatewayAdminRouteRateLimiter(max_requests=2, window_seconds=10)
    assert await limiter.allow("a")
    now = 4.0
    assert await limiter.allow("a")
    now = 9.999
    assert not await limiter.allow("a")
    now = 10.0
    assert await limiter.allow("a")
    assert not await limiter.allow("a")
    now = 14.0
    assert await limiter.allow("a")


@pytest.mark.asyncio
async def test_evicts_oldest_surviving_hit_even_when_recently_active(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: now))
    limiter = gateway._GatewayAdminRouteRateLimiter(max_requests=3, window_seconds=10, max_keys=2)
    for timestamp, key in [(0, "a"), (1, "b"), (2, "a"), (3, "b"), (10, "c")]:
        now = timestamp
        assert await limiter.allow(key)
    assert set(limiter._hits_by_key) == {"a", "c"}


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_window() -> None:
    limiter = gateway._GatewayAdminRouteRateLimiter(max_requests=4, window_seconds=60)
    results = await asyncio.gather(*(limiter.allow("a") for _ in range(50)))
    assert sum(results) == 4


@given(st.lists(st.tuples(st.integers(0, 5), st.sampled_from("abcde")), min_size=1, max_size=80))
def test_window_matches_eager_expiry_and_eviction(events: list[tuple[int, str]]) -> None:
    """Compare observable admissions with a small eager sliding-window model."""

    async def replay() -> None:
        limiter = gateway._GatewayAdminRouteRateLimiter(max_requests=2, window_seconds=5, max_keys=3)
        live: dict[str, list[int]] = {}
        now = 0
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: now))
            for advance, key in events:
                now += advance
                live = {k: [t for t in hits if t > now - 5] for k, hits in live.items() if hits[-1] > now - 5}
                allowed = len(live.setdefault(key, [])) < 2
                if allowed:
                    live[key].append(now)
                if len(live) > 3:
                    del live[min(live, key=lambda k: live[k][0])]
                assert await limiter.allow(key) is allowed
                assert live == {
                    k: [t for t in hits if t > now - 5]
                    for k, (_, hits) in limiter._hits_by_key.items()
                    if hits[-1] > now - 5
                }
                assert len(limiter._oldest) == len(limiter._hits_by_key)
                assert len(limiter._hits_by_key) <= 3

    asyncio.run(replay())
