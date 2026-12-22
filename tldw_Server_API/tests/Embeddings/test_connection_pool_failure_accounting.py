import asyncio

import pytest

from tldw_Server_API.app.core.Embeddings import connection_pool as pool_mod
from tldw_Server_API.app.core.Embeddings.connection_pool import ConnectionPool
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError


class _DummyResponse:
    def __init__(self, status_code: int, text: str = "", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        return {"ok": True}

    async def aclose(self):
        return None


@pytest.mark.asyncio
async def test_connection_pool_propagates_sensitive_observability(monkeypatch):
    pool = ConnectionPool(provider="test-provider", retry_attempts=1)
    captured = []

    async def _fake_afetch(**kwargs):
        captured.append(kwargs)
        return _DummyResponse(status_code=200)

    monkeypatch.setattr(pool_mod, "afetch", _fake_afetch)

    assert await pool.request(
        "POST",
        "https://runtime.private/secret/embeddings",
        sensitive_observability=True,
    ) == {"ok": True}
    assert captured[0]["sensitive_observability"] is True


@pytest.mark.asyncio
async def test_connection_pool_http_error_counts_single_failure(monkeypatch):
    pool = ConnectionPool(provider="test-provider", retry_attempts=1)

    async def _fake_afetch(**_kwargs):
        return _DummyResponse(status_code=503, text="service unavailable")

    monkeypatch.setattr(pool_mod, "afetch", _fake_afetch)

    with pytest.raises(NetworkError):
        await pool.request("POST", "https://example.invalid/embeddings")

    stats = pool.get_stats()
    assert stats["total_requests"] == 1
    assert stats["failed_requests"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        NetworkError("connection reset"),
        RetryExhaustedError("retries exhausted"),
    ],
)
async def test_connection_pool_transport_errors_count_single_failure(monkeypatch, exc):
    pool = ConnectionPool(provider="test-provider", retry_attempts=1)

    async def _fake_afetch(**_kwargs):
        raise exc

    monkeypatch.setattr(pool_mod, "afetch", _fake_afetch)

    with pytest.raises(type(exc)):
        await pool.request("POST", "https://example.invalid/embeddings")

    stats = pool.get_stats()
    assert stats["failed_requests"] == 1
    assert stats["total_requests"] == 1
    assert stats["success_rate"] == 0
    assert stats["average_response_time"] > 0


@pytest.mark.asyncio
async def test_credential_scoped_failures_do_not_open_shared_breaker(monkeypatch):
    pool = ConnectionPool(provider="openai", retry_attempts=1)
    calls = []

    async def _fake_afetch(**kwargs):
        authorization = (kwargs.get("headers") or {}).get("Authorization")
        calls.append(authorization)
        if authorization == "Bearer invalid-key":
            return _DummyResponse(status_code=401, text="invalid credential")
        return _DummyResponse(status_code=200)

    monkeypatch.setattr(pool_mod, "afetch", _fake_afetch)

    for _ in range(5):
        with pytest.raises(NetworkError):
            await pool.request(
                "POST",
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": "Bearer invalid-key"},
                bypass_circuit_breaker=True,
            )

    result = await pool.request(
        "POST",
        "https://api.openai.com/v1/embeddings",
        headers={"Authorization": "Bearer valid-key"},
        bypass_circuit_breaker=True,
    )

    assert result == {"ok": True}
    assert calls == ["Bearer invalid-key"] * 5 + ["Bearer valid-key"]


@pytest.mark.asyncio
async def test_concurrent_pool_attempts_settle_together_after_stats_reset(monkeypatch):
    pool = ConnectionPool(provider="test-provider", retry_attempts=1)
    ready = asyncio.Event()
    release = asyncio.Event()
    attempts = 0

    async def fetch(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            ready.set()
        await release.wait()
        if kwargs["url"].endswith("timeout"):
            raise TimeoutError("timed out")
        return _DummyResponse(503 if kwargs["url"].endswith("error") else 200)

    monkeypatch.setattr(pool_mod, "afetch", fetch)
    pending = [
        asyncio.create_task(pool.request("POST", "https://example.invalid/" + name))
        for name in ("timeout", "error", "success")
    ]
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
        pool.reset_stats()
        assert pool.get_stats()["active_connections"] == 3
    finally:
        release.set()
        results = await asyncio.gather(*pending, return_exceptions=True)
    assert isinstance(results[0], TimeoutError)
    assert isinstance(results[1], NetworkError)
    assert results[2] == {"ok": True}
    stats = pool.get_stats()
    assert (stats["total_requests"], stats["failed_requests"], stats["active_connections"]) == (3, 2, 0)
    assert stats["success_rate"] == pytest.approx(100 / 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [asyncio.CancelledError(), ValueError("decode failed"), RuntimeError("close failed")]
)
async def test_failed_response_processing_is_counted_once(monkeypatch, failure):
    pool = ConnectionPool(provider="test-provider", retry_attempts=1)

    class Response(_DummyResponse):
        def json(self):
            if isinstance(failure, ValueError):
                raise failure
            return {"ok": True}

        async def aclose(self):
            if isinstance(failure, RuntimeError):
                raise failure

    async def fetch(**kwargs):
        if isinstance(failure, asyncio.CancelledError):
            raise failure
        return Response(200)

    monkeypatch.setattr(pool_mod, "afetch", fetch)
    with pytest.raises(type(failure)):
        await pool.request("POST", "https://example.invalid/embeddings")
    stats = pool.get_stats()
    assert (stats["total_requests"], stats["failed_requests"], stats["active_connections"]) == (1, 1, 0)
