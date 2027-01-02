"""Exercise tier expiry in the stored entitlement and admission on the unified router."""

import asyncio
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Evaluations import rate_limit_config_models as models
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service
from tldw_Server_API.app.core.Evaluations import user_rate_limiter as admission
from tldw_Server_API.app.core.Evaluations.user_rate_limiter import RateLimitConfig, UserRateLimiter, UserTier


@pytest.fixture
def limiter(tmp_path, monkeypatch):
    """Use an isolated SQLite entitlement and the same limiter the mounted routes consult."""
    instance = UserRateLimiter(str(tmp_path / "limits.db"))
    monkeypatch.setattr(admission, "get_user_rate_limiter_for_user", lambda user_id: instance)

    async def quota(user_id, key):
        return {"limits.evaluations_per_day": 2, "limits.evaluation_tokens_per_day": 900}[key]

    monkeypatch.setattr(admission, "user_quota", quota)
    return instance


@pytest.fixture
def transport():
    """Mount the production evaluation handlers with a known authenticated identity."""
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.verify_api_key] = lambda: "7"
    app.dependency_overrides[routes.get_eval_request_user] = lambda: User(id=7, username="seven", is_active=True)
    return httpx.ASGITransport(app=app)


@pytest.mark.parametrize("offset_hours", [None, -5])
async def test_expiration_boundary_persists_configured_free_entitlement(limiter, transport, monkeypatch, offset_hours):
    start = datetime.now(timezone.utc)
    clock = Mock(wraps=time)
    clock.time.return_value = start.timestamp()
    monkeypatch.setattr(admission, "time", clock)
    free = RateLimitConfig(UserTier.FREE, 3, 4, 5, 6, 7)
    configured = models.get_rate_limit_config
    monkeypatch.setattr(models, "get_rate_limit_config", lambda tier: free if tier == "free" else configured(tier))
    expires_at = start + timedelta(days=1)
    stored_expiry = (
        expires_at.replace(tzinfo=None)
        if offset_hours is None
        else expires_at.astimezone(timezone(timedelta(hours=offset_hours)))
    )
    custom = RateLimitConfig(UserTier.CUSTOM, 31, 32, 33, 34, 35)
    values = asdict(custom)
    del values["tier"]
    assert await limiter.upgrade_user_tier("7", UserTier.CUSTOM, expires_at=stored_expiry, custom_limits=values)
    assert await limiter.upgrade_user_tier("8", UserTier.CUSTOM, custom_limits=values)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for when, expected in ((start, custom), (expires_at, free), (expires_at + timedelta(seconds=61), free)):
            if when == expires_at:
                stored = models.encode_config(custom, stored_expiry)
                assert stored.active(start.timestamp())
                assert not stored.active(when.timestamp())
                # The worker has its own clock. Persist an expired grant there too.
                assert await limiter.upgrade_user_tier(
                    "7", UserTier.CUSTOM, expires_at=start - timedelta(days=1), custom_limits=values
                )
            clock.time.return_value = when.timestamp()
            summary = await limiter.get_usage_summary("7")
            assert summary["tier"] == expected.tier.value
            assert summary["limits"]["daily"] == {"evaluations": 2, "tokens": 900}
            assert await limiter._get_user_config("7") == expected
            response = await client.get("/api/v1/evaluations/rate-limits")
            assert response.status_code == 200, response.text
            assert response.json()["limits"]["evaluations_per_minute"] == expected.evaluations_per_minute

    restarted = UserRateLimiter(limiter.db_path)
    assert await restarted._get_user_config("7") == free
    assert await restarted._get_user_config("8") == custom
    with closing(sqlite3.connect(limiter.db_path)) as conn:
        assert conn.execute("SELECT expires_at FROM user_rate_limits WHERE user_id = '7'").fetchone() == (None,)


async def test_expiry_reader_respects_concurrent_renewal(limiter, monkeypatch):
    past = datetime.now(timezone.utc) - timedelta(days=1)
    assert await limiter.upgrade_user_tier("7", UserTier.CUSTOM, expires_at=past)
    writer_reached = threading.Event()
    ensure = limiter._gateway.ensure

    async def before_ensure(*args):
        writer_reached.set()
        return await ensure(*args)

    monkeypatch.setattr(limiter._gateway, "ensure", before_ensure)
    with closing(sqlite3.connect(limiter.db_path)) as renewing:
        renewing.execute(
            "UPDATE user_rate_limits SET expires_at = NULL, evaluations_per_minute = 73 WHERE user_id = '7'"
        )
        reading = asyncio.create_task(limiter.get_usage_summary("7"))
        try:
            assert await asyncio.to_thread(writer_reached.wait, 5)
        finally:
            renewing.commit()
        observed = await asyncio.wait_for(reading, 5)
    assert observed["tier"] == "custom"
    assert observed["limits"]["per_minute"]["evaluations"] == 73
    assert (await UserRateLimiter(limiter.db_path)._get_user_config("7")).evaluations_per_minute == 73


async def test_old_inflight_read_cannot_republish_after_upgrade(limiter, monkeypatch):
    assert (await limiter._get_user_config("7")).tier is UserTier.FREE
    read_finished = asyncio.Event()
    release_reader = asyncio.Event()
    run_db = limiter._gateway.read

    async def pause_first_read(work, **kwargs):
        result = await run_db(work, **kwargs)
        if not read_finished.is_set():
            read_finished.set()
            await release_reader.wait()
        return result

    monkeypatch.setattr(limiter._gateway, "read", pause_first_read)
    first = asyncio.create_task(limiter._get_user_config("7"))
    try:
        await asyncio.wait_for(read_finished.wait(), 5)
        # SQLite and legacy cache keys treat the numeric principal and its text ID alike.
        assert await limiter.upgrade_user_tier(7, UserTier.PREMIUM)
    finally:
        release_reader.set()
        snapshot = await first
    assert snapshot.tier is UserTier.FREE
    assert (await limiter.get_usage_summary("7"))["tier"] == "premium"


async def test_committed_renewal_invalidates_cache_when_caller_is_cancelled(limiter, monkeypatch):
    assert (await limiter._get_user_config("7")).tier is UserTier.FREE
    committed = asyncio.Event()
    run_db = limiter._gateway.write

    async def pause_after_commit(*args, **kwargs):
        result = await run_db(*args, **kwargs)
        committed.set()
        await asyncio.Event().wait()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(limiter._gateway, "write", pause_after_commit)
        renewal = asyncio.create_task(limiter.upgrade_user_tier("7", UserTier.PREMIUM))
        try:
            await asyncio.wait_for(committed.wait(), 5)
        finally:
            renewal.cancel()
            with pytest.raises(asyncio.CancelledError):
                await renewal
    assert (await limiter.get_usage_summary("7"))["tier"] == "premium"


@pytest.mark.parametrize(
    ("mode", "source", "reason"),
    [
        ("enabled", "resource_governor", None),
        ("unavailable", "legacy_local", "rg_decision_unavailable"),
        ("disabled", "legacy_local", None),
        ("custom", "legacy_local", None),
    ],
)
async def test_mounted_admission_reports_effective_source_and_honors_daily_cap(
    limiter, transport, monkeypatch, mode, source, reason
):
    monkeypatch.setenv("RG_ENABLED", "0" if mode == "disabled" else "1")
    monkeypatch.setenv("RG_EVALUATIONS_POLICY_ID", "private-test-policy")
    reserve = AsyncMock(return_value=(SimpleNamespace(allowed=True, details={}), None))
    if mode == "unavailable":
        reserve.side_effect = ConnectionError("private-test-backend")
    if mode == "custom":
        assert await limiter.upgrade_user_tier("7", UserTier.CUSTOM)
    monkeypatch.setattr(admission, "_rg_evals_governor", SimpleNamespace(reserve=reserve))

    # Keep the evaluation service out of the request's local quota database.
    service = AsyncMock()
    service.evaluate_propositions.return_value = {"evaluation_id": "score", "results": {}}
    monkeypatch.setattr(
        unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda uid: service
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        data = {"extracted": ["a test claim"], "reference": ["a test claim"], "method": "jaccard"}
        for _ in range(2):
            response = await client.post("/api/v1/evaluations/propositions", json=data)
            assert response.status_code == 200, response.text
            assert response.headers.get("X-RateLimit-Source") == source
            assert response.headers.get("X-RateLimit-Fallback-Reason") == reason
            assert "private-test" not in str(response.headers)
        refused = await client.post("/api/v1/evaluations/propositions", json=data)
    assert refused.status_code == 429, refused.text
    assert int(refused.headers["Retry-After"]) > 0
    assert service.evaluate_propositions.await_count == 2
    assert reserve.await_count == (3 if mode in {"enabled", "unavailable"} else 0)
    assert (await limiter.get_usage_summary("7"))["usage"]["today"]["evaluations"] == 2
