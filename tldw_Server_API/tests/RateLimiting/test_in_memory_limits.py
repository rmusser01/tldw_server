"""Expiry, concurrency and caller contracts for local API limits."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Request
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import config_info, sharing
from tldw_Server_API.app.api.v1.utils.in_memory_limits import SlidingWindowLimiter, TTLReceiptStore

pytestmark = pytest.mark.unit


def test_receipt_ttl_belongs_to_first_delivery_until_expiry() -> None:
    store = TTLReceiptStore()
    assert not store.seen_or_store("long", 60, now=0)
    assert not store.seen_or_store("short", 2, now=1)
    assert store.seen_or_store("short", 99, now=2)
    assert not store.seen_or_store("short", 5, now=3)
    assert store.seen_or_store("long", 2, now=3)
    store.clear()
    assert not store.seen_or_store("long", 100, now=5)
    assert store.seen_or_store("long", 10, now=60)
    assert not store.seen_or_store("long", 10, now=105)


def test_nonexpiring_receipts_do_not_rescan_live_deadlines() -> None:
    class CountingDeadlines(dict):
        visits = 0

        def items(self):
            for item in super().items():
                self.visits += 1
                yield item

    store = TTLReceiptStore()
    deadlines = CountingDeadlines()
    store._seen = deadlines
    for i in range(1_000):
        assert not store.seen_or_store(str(i), 60, now=0)
    assert len(deadlines) == 1_000
    assert deadlines.visits == 0


def test_receipts_and_windows_admit_atomically() -> None:
    store = TTLReceiptStore()
    limiter = SlidingWindowLimiter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        seen = list(pool.map(lambda _: store.seen_or_store("same", 2, now=5), range(100)))
        hits = list(pool.map(lambda _: limiter.allow("same", 3, now=5), range(100)))
    assert seen.count(False) == 1
    assert hits.count((True, 0)) == 3
    assert hits.count((False, 60)) == 97


def test_idle_windows_are_reclaimed_on_unrelated_traffic() -> None:
    limiter = SlidingWindowLimiter()
    for i in range(1_000):
        limiter.allow(str(i), 2, now=0)
    limiter.allow("active", 2, now=0)
    limiter.allow("active", 2, now=59)
    assert limiter.allow("new", 1, now=60) == (True, 0)
    assert set(limiter._windows) == {"new", "active"}
    assert limiter.allow("active", 2, now=60) == (True, 0)
    assert limiter.allow("active", 2, now=61.2) == (False, 57)
    assert limiter.allow("active", 2, now=118.9) == (False, 1)
    assert limiter.allow("active", 2, now=119) == (True, 0)
    limiter.clear()
    assert limiter.allow("active", 1, now=121) == (True, 0)
    assert limiter.allow("active", 1, now=179) == (False, 2)


def test_direct_windows_clear_does_not_raise_keyerror_on_expiry() -> None:
    limiter = SlidingWindowLimiter()
    assert limiter.allow("stale-key", 1, now=0) == (True, 0)
    limiter._windows.clear()
    assert limiter.allow("fresh-key", 1, now=120) == (True, 0)
    store = TTLReceiptStore()
    assert not store.seen_or_store("stale-receipt", 10, now=0)
    store._seen.clear()
    assert not store.seen_or_store("fresh-receipt", 10, now=120)


@given(st.lists(st.tuples(st.integers(0, 30), st.sampled_from("abc"), st.integers(1, 8)), max_size=80))
def test_window_matches_per_key_reference(events: list[tuple[int, str, int]]) -> None:
    hits: dict[str, list[int]] = {}
    limiter = SlidingWindowLimiter()
    now = 0
    for step, key, limit in events:
        now += step
        recent = [t for t in hits.get(key, []) if t > now - 60]
        if len(recent) < limit:
            expected = True, 0
            recent.append(now)
        else:
            expected = False, recent[0] + 60 - now
        hits[key] = recent
        assert limiter.allow(key, limit, now=now) == expected


@pytest.mark.parametrize(("public", "limit"), [(False, 5), (True, 10)])
def test_endpoint_windows_expire_idle_clients_without_releasing_recent_hits(monkeypatch, public, limit) -> None:
    module = sharing if public else config_info
    windows = sharing._public_rate_buckets if public else config_info._validate_call_log
    now = 0.0
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now))

    def visit(ip: str) -> None:
        if public:
            sharing._check_public_rate_limit(Request({"type": "http", "client": (ip, 1)}))
        else:
            config_info._check_validate_rate_limit(ip)

    windows.clear()
    try:
        for i in range(100):
            visit(f"idle-{i}")
        now = 10
        for _ in range(limit):
            visit("active")
        now = 60
        visit("other")
        with pytest.raises(HTTPException) as denied:
            visit("active")
        assert denied.value.status_code == 429
        assert denied.value.detail == (
            "Rate limit exceeded. Try again later."
            if public
            else "Rate limit exceeded: max 5 validation requests per 60s"
        )
        assert len(windows) == 2
        now = 70
        visit("active")
    finally:
        windows.clear()


def test_auth_bucket_keeps_burst_debt_until_full_and_isolates_namespaces(monkeypatch) -> None:
    now = 0.0
    monkeypatch.setattr(auth_deps, "time", SimpleNamespace(monotonic=lambda: now))
    windows = auth_deps._AUTH_DEPS_FALLBACK_RATE_WINDOWS

    def consume(name: str, window: float, burst: int = 1) -> tuple[bool, int]:
        return auth_deps._consume_auth_deps_fallback_rate_token(
            dependency=name, identifier="same", limit=1, burst=burst, window_seconds=window
        )

    windows.clear()
    try:
        assert consume("slow", 60, 3) == (True, 0)
        assert consume("slow", 60, 3) == (True, 0)
        assert consume("slow", 60, 3) == (True, 0)
        assert consume("fast", 5) == (True, 0)
        now = 2.2
        assert consume("fast", 5) == (False, 3)
        now = 61
        assert consume("other", 1) == (True, 0)
        assert set(windows) == {("slow", "same"), ("other", "same")}
        assert consume("slow", 60, 3) == (True, 0)
        assert consume("slow", 60, 3) == (False, 59)
        now = 240
        assert consume("fast", 5) == (True, 0)
        assert list(windows) == [("fast", "same")]
    finally:
        windows.clear()


def test_auth_bucket_admission_does_not_visit_every_other_bucket(monkeypatch) -> None:
    class CountingBuckets(dict):
        visits = 0

        def items(self):
            for pair in super().items():
                self.visits += 1
                yield pair

    buckets = CountingBuckets()
    monkeypatch.setattr(auth_deps, "time", SimpleNamespace(monotonic=lambda: 10))
    monkeypatch.setattr(auth_deps, "_AUTH_DEPS_FALLBACK_RATE_WINDOWS", buckets)
    for index in range(100):
        auth_deps._consume_auth_deps_fallback_rate_token(
            dependency="one", identifier=str(index), limit=1, window_seconds=60
        )
    assert len(buckets) == 100
    assert buckets.visits == 0
