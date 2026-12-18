"""Overlapping policy evaluations must never change process-wide socket defaults."""

import asyncio
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Security import egress

pytestmark = pytest.mark.unit


def _policy(host: str, **options) -> egress.URLPolicyResult:
    """Use controlled names and the normal policy path without external DNS."""
    return egress.evaluate_url_policy(
        f"https://{host}/",
        allowlist=[host],
        denylist=[],
        block_private_override=True,
        **options,
    )


@pytest.mark.asyncio
async def test_cancelled_caller_and_failed_lookup_leave_socket_defaults_intact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finish the first lookup before the second would restore a stale timeout."""
    before = socket.getdefaulttimeout()
    hosts = ("first.invalid", "second.invalid")
    entered = {host: threading.Event() for host in hosts}
    release = {host: threading.Event() for host in hosts}

    def lookup(host, *_args, **_kwargs):
        entered[host].set()
        if not release[host].wait(5):
            raise TimeoutError("test resolver was not released")
        if host == hosts[1]:
            raise socket.gaierror("lookup failed")
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(egress, "_DNS_RESOLVER_SLOTS", threading.BoundedSemaphore(2), raising=False)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(_policy, hosts[0])
            assert await asyncio.to_thread(entered[hosts[0]].wait, 2)
            second = pool.submit(_policy, hosts[1])
            assert await asyncio.to_thread(entered[hosts[1]].wait, 2)
            assert socket.getdefaulttimeout() == before
            waiter = asyncio.wrap_future(first)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            release[hosts[0]].set()
            completed = await asyncio.wrap_future(first)
            assert completed.allowed and completed.resolved_ips == ("93.184.216.34",)
            with socket.socket() as unrelated:
                assert unrelated.gettimeout() == before
            release[hosts[1]].set()
            failed = await asyncio.wrap_future(second)
            assert not failed.allowed and not failed.resolved_ips
        finally:
            for event in release.values():
                event.set()
    assert socket.getdefaulttimeout() == before


def test_slow_lookup_denies_before_resolver_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller's deadline must expire even while getaddrinfo is still blocked."""
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_lookup(*_args, **_kwargs):
        entered.set()
        try:
            release.wait(5)
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]
        finally:
            finished.set()

    before = socket.getdefaulttimeout()
    monkeypatch.setattr(socket, "getaddrinfo", slow_lookup)
    try:
        start = time.monotonic()
        result = _policy("slow.invalid", deadline=start + 0.15)
        assert time.monotonic() - start < 1.5
        assert entered.is_set() and not finished.is_set()
        assert not result.allowed and result.reason_code == "dns_unresolved"
        assert socket.getdefaulttimeout() == before
    finally:
        release.set()
    assert finished.wait(2)
    assert socket.getdefaulttimeout() == before
