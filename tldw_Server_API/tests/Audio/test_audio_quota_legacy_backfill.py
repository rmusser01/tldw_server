from datetime import datetime, timezone

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_legacy_audio_usage_daily_backfilled_into_resource_daily_ledger(tmp_path, monkeypatch, restart_audio_ledger_caches):
    """
    Simulate an upgrade where audio_usage_daily already contains usage for
    today and verify that the first ResourceDailyLedger initialization
    backfills that usage so daily caps remain accurate.
    """
    db_path = tmp_path / "users_audio_legacy.db"
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
    from tldw_Server_API.app.core.Usage import audio_quota

    await reset_db_pool()
    pool = await get_db_pool()
    try:
        # Seed legacy audio_usage_daily with prior usage for today
        await pool.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_usage_daily (
                user_id INTEGER NOT NULL,
                day TEXT NOT NULL,
                minutes_used REAL NOT NULL DEFAULT 0,
                jobs_started INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, day)
            )
            """
        )
        await pool.execute(
            """
            INSERT INTO audio_usage_daily (user_id, day, minutes_used, jobs_started)
            VALUES (?, ?, ?, 0)
            """,
            7,
            datetime.now(timezone.utc).date().strftime("%Y-%m-%d"),
            2.5,
        )

        # Trigger ledger initialization + backfill
        ledger = await audio_quota._get_daily_ledger()
        assert ledger is not None

        # Verify ResourceDailyLedger now reflects the legacy usage
        check_ledger = ResourceDailyLedger(db_pool=pool)
        await check_ledger.initialize()
        today = datetime.now(timezone.utc).date().strftime("%Y-%m-%d")
        total_units = await check_ledger.total_for_day("user", "7", "minutes", day_utc=today)
        # 2.5 minutes ≈ 150 seconds
        assert 145 <= total_units <= 155, f"Expected ~150 seconds from backfill, got {total_units}"
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_period", ["daily", "monthly"])
async def test_reporting_first_backfills_legacy_audio_minutes(tmp_path, monkeypatch, first_period, restart_audio_ledger_caches, fresh_services):
    """A reporting-first upgrade includes legacy usage before any admission."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.Usage import audio_quota, quota_checks

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'reporting_first.db'}")
    await reset_db_pool()
    pool = await get_db_pool()
    restart_audio_ledger_caches()
    quota_checks.reset_ledger_cache()
    try:
        await audio_quota._ensure_tables(pool)
        await pool.execute(
            "INSERT INTO audio_usage_daily (user_id, day, minutes_used, jobs_started) VALUES (?, ?, ?, 0)",
            7,
            datetime.now(timezone.utc).date().isoformat(),
            2.5,
        )
        read = audio_quota.get_daily_minutes_used if first_period == "daily" else audio_quota.get_monthly_minutes_used
        assert await read(7) == 2.5  # nosec B101 - pytest regression assertion.
        assert await audio_quota.get_daily_minutes_used(7) == 2.5  # nosec B101 - pytest regression assertion.
        assert await audio_quota.get_monthly_minutes_used(7) == 2.5  # nosec B101 - pytest regression assertion.
        # A fresh process recognizes the committed migration operation.
        restart_audio_ledger_caches()
        assert await read(7) == 2.5  # nosec B101 - pytest regression assertion.
    finally:
        quota_checks.reset_ledger_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "cancel"])
async def test_incomplete_backfill_retries_only_unmigrated_rows(
    failure,
    tmp_path,
    monkeypatch,
    restart_audio_ledger_caches,
    fresh_services,
):
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
    from tldw_Server_API.app.core.exceptions import AudioQuotaStoreUnavailable
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'retry.db'}")
    await reset_db_pool()
    pool = await get_db_pool()
    restart_audio_ledger_caches()
    await audio_quota._ensure_tables(pool)
    day = datetime.now(timezone.utc).date().isoformat()
    for user in (7, 8, 9):
        await pool.execute(
            "INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (?, ?, ?)", user, day, 2.5
        )

    monkeypatch.setattr(audio_quota, "_LEGACY_BATCH_SIZE", 1)
    original_add = ResourceDailyLedger.add
    attempts = []

    async def interrupted_add(self, entry):
        attempts.append(entry.entity_value)
        if len(attempts) == 2:
            if failure == "cancel":
                raise asyncio.CancelledError
            raise RuntimeError("temporary write failure")
        return await original_add(self, entry)

    async def limits(_uid):
        return {"daily_minutes": 3.0}

    monkeypatch.setattr(ResourceDailyLedger, "add", interrupted_add)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", limits)
    expected = asyncio.CancelledError if failure == "cancel" else AudioQuotaStoreUnavailable
    with pytest.raises(expected):
        await audio_quota.consume_daily_minutes(8, 1)
    for user in (7, 8, 9):
        assert await audio_quota.check_daily_minutes_allow(user, 1) == (False, 0.5)
    restart_audio_ledger_caches()
    assert await audio_quota.get_daily_minutes_used(8) == 2.5
    assert attempts == ["7", "8", "8", "9"]


@pytest.mark.asyncio
async def test_concurrent_audio_schema_retries_then_stays_warm(tmp_path, monkeypatch, fresh_services):
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'warm.db'}")
    await reset_db_pool()
    pool = await get_db_pool()
    original_execute = pool.execute
    ddl = []

    async def execute(query, *args):
        if "CREATE TABLE" in query:
            ddl.append(query)
            await asyncio.sleep(0)
            if len(ddl) == 1:
                raise RuntimeError("first install interrupted")
        return await original_execute(query, *args)

    monkeypatch.setattr(pool, "execute", execute)
    await asyncio.gather(*(audio_quota._ensure_tables(pool) for _ in range(4)))
    assert len(ddl) == 3
    await audio_quota.increment_jobs_started(7)
    await audio_quota.set_user_tier(7, "premium")
    assert await audio_quota.get_user_tier(7) == "premium"
    assert len(ddl) == 3


@pytest.mark.asyncio
async def test_charge_and_reports_follow_replaced_database(
    tmp_path, monkeypatch, restart_audio_ledger_caches, fresh_services
):
    """A new AuthNZ database gets its own ledger, including when quotas are unlimited."""
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.Usage import audio_quota

    restart_audio_ledger_caches()
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    for name, minutes in (("first", 7.0), ("second", 1.5)):
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / name}")
        await reset_db_pool()
        assert await audio_quota.consume_daily_minutes(7, minutes) == (True, None)
        assert await audio_quota.get_daily_minutes_used(7) == minutes
        assert await audio_quota.get_monthly_minutes_used(7) == minutes


@pytest.mark.asyncio
async def test_rollover_migrates_new_day_before_concurrent_charges(
    tmp_path, monkeypatch, restart_audio_ledger_caches, fresh_services
):
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.DB_Management import Resource_Daily_Ledger
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'rollover.db'}")
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    await reset_db_pool()
    pool = await get_db_pool()
    await audio_quota._ensure_tables(pool)
    now = datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)
    clock = SimpleNamespace(now=lambda tz: now)
    monkeypatch.setattr(audio_quota, "datetime", clock)
    monkeypatch.setattr(Resource_Daily_Ledger, "datetime", clock)
    for day, minutes in (("2026-11-30", 7), ("2026-12-01", 2)):
        await pool.execute("INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (7, ?, ?)", day, minutes)
    assert await audio_quota.get_daily_minutes_used(7) == 7
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    await asyncio.gather(audio_quota.consume_daily_minutes(7, 0.5), audio_quota.consume_daily_minutes(7, 1))
    assert await audio_quota.get_daily_minutes_used(7) == 3.5
    assert await audio_quota.get_monthly_minutes_used(7) == 3.5


@pytest.mark.asyncio
async def test_sqlite_charge_visible_in_audio_and_profile(tmp_path, monkeypatch, fresh_services):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
        get_auth_principal,
        get_request_user,
        get_session_manager_dep,
    )
    from tldw_Server_API.app.api.v1.endpoints import users
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'http.db'}")
    await reset_db_pool()
    repo = await AuthnzUsersRepo.from_pool()
    await repo.ensure_single_user_admin_user(user_id=7)
    app = FastAPI()
    app.include_router(users.router, prefix="/api/v1")
    app.include_router(audio_streaming.router, prefix="/api/v1/audio")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=7)
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7)
    app.dependency_overrides[get_session_manager_dep] = lambda: None
    monkeypatch.setattr(users.UserProfileService, "build_security", AsyncMock(return_value={}))
    monkeypatch.setattr(audio_quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 30}))

    assert await audio_quota.consume_daily_minutes(7, 1.5) == (True, 28.5)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        stream = await client.get("/api/v1/audio/stream/limits")
        profile = await client.get("/api/v1/users/me/profile", params={"sections": "quotas"})
    assert stream.status_code == 200
    assert profile.status_code == 200
    assert (stream.json()["used_today_minutes"], stream.json()["remaining_minutes"]) == (1.5, 28.5)
    audio = profile.json()["quotas"]["audio"]
    assert (audio["daily_minutes_used"], audio["daily_minutes_remaining"]) == (1.5, 28.5)


@pytest.mark.asyncio
async def test_first_admission_crossing_midnight_waits_for_new_days_backfill(
    tmp_path,
    monkeypatch,
    fresh_services,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.DB_Management import Resource_Daily_Ledger
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'midnight.db'}")
    await reset_db_pool()
    pool = await get_db_pool()
    await audio_quota._ensure_tables(pool)
    for day in ("2026-11-30", "2026-12-01"):
        await pool.execute("INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (7, ?, 3)", day)
    before = datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)
    midnight = datetime(2026, 12, 1, tzinfo=timezone.utc)
    now = before
    clock = SimpleNamespace(now=lambda tz: now)
    monkeypatch.setattr(audio_quota, "datetime", clock)
    monkeypatch.setattr(Resource_Daily_Ledger, "datetime", clock)
    original = Resource_Daily_Ledger.ResourceDailyLedger.add

    async def cross_midnight(self, entry):
        nonlocal now
        now = midnight
        return await original(self, entry)

    monkeypatch.setattr(Resource_Daily_Ledger.ResourceDailyLedger, "add", cross_midnight)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 3}))
    assert await audio_quota.consume_daily_minutes(7, 1) == (False, 0.0)
