from datetime import datetime, timezone

import pytest
import pytest_asyncio

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def sqlite_audio_pool(tmp_path, monkeypatch, restart_audio_ledger_caches, fresh_services):
    """Provision an isolated SQLite AuthNZ pool with audio quota tables ready."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'audio_quota.db'}")
    await reset_db_pool()
    pool = await get_db_pool()
    restart_audio_ledger_caches()
    await audio_quota._ensure_tables(pool)
    return pool


@pytest.fixture
def frozen_utc_clock(monkeypatch):
    """Freeze UTC time across audio_quota and Resource_Daily_Ledger."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management import Resource_Daily_Ledger
    from tldw_Server_API.app.core.Usage import audio_quota

    current = [datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)]
    clock = SimpleNamespace(now=lambda tz: current[0])
    monkeypatch.setattr(audio_quota, "datetime", clock)
    monkeypatch.setattr(Resource_Daily_Ledger, "datetime", clock)

    def set_now(dt: datetime) -> None:
        current[0] = dt

    return set_now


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
    sqlite_audio_pool,
    monkeypatch,
    restart_audio_ledger_caches,
):
    import asyncio

    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
    from tldw_Server_API.app.core.exceptions import AudioQuotaStoreUnavailable
    from tldw_Server_API.app.core.Usage import audio_quota

    pool = sqlite_audio_pool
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
    sqlite_audio_pool, frozen_utc_clock, monkeypatch
):
    import asyncio

    from tldw_Server_API.app.core.Usage import audio_quota

    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    pool = sqlite_audio_pool
    for day, minutes in (("2026-11-30", 7), ("2026-12-01", 2)):
        await pool.execute("INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (7, ?, ?)", day, minutes)
    assert await audio_quota.get_daily_minutes_used(7) == 7
    frozen_utc_clock(datetime(2026, 12, 1, tzinfo=timezone.utc))
    await asyncio.gather(audio_quota.consume_daily_minutes(7, 0.5), audio_quota.consume_daily_minutes(7, 1))
    assert await audio_quota.get_daily_minutes_used(7) == 3.5
    assert await audio_quota.get_monthly_minutes_used(7) == 3.5


@pytest.mark.asyncio
async def test_sqlite_charge_visible_in_audio_and_profile(sqlite_audio_pool, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
        get_auth_principal,
        get_request_user,
        get_session_manager_dep,
    )
    from tldw_Server_API.app.api.v1.endpoints import users
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.Usage import audio_quota
    from tldw_Server_API.app.core.UserProfiles.service import UserProfileService

    repo = AuthnzUsersRepo(sqlite_audio_pool)
    await repo.ensure_single_user_admin_user(user_id=7)
    app = FastAPI()
    app.include_router(users.router, prefix="/api/v1")
    app.include_router(audio_streaming.router, prefix="/api/v1/audio")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=7)
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7)
    app.dependency_overrides[get_session_manager_dep] = lambda: None

    async def _empty_security(self, **_kwargs):
        return {}

    async def _daily_limit(_uid):
        return {"daily_minutes": 30}

    monkeypatch.setattr(UserProfileService, "build_security", _empty_security)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", _daily_limit)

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
    sqlite_audio_pool,
    frozen_utc_clock,
    monkeypatch,
):
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
    from tldw_Server_API.app.core.Usage import audio_quota

    pool = sqlite_audio_pool
    for day in ("2026-11-30", "2026-12-01"):
        await pool.execute("INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (7, ?, 3)", day)
    midnight = datetime(2026, 12, 1, tzinfo=timezone.utc)
    original = ResourceDailyLedger.add

    async def cross_midnight(self, entry):
        frozen_utc_clock(midnight)
        return await original(self, entry)

    async def _daily_limit(_uid):
        return {"daily_minutes": 3}

    monkeypatch.setattr(ResourceDailyLedger, "add", cross_midnight)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", _daily_limit)
    assert await audio_quota.consume_daily_minutes(7, 1) == (False, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2.0, None])
async def test_minute_reservation_release_and_retry_across_midnight(
    sqlite_audio_pool, frozen_utc_clock, monkeypatch, limit
):
    """Refund only the original insertion, even after UTC midnight or a replay."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Usage import audio_quota as quota

    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": limit}))
    await sqlite_audio_pool.execute(
        "INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (?, ?, ?)", 7, "2026-11-30", 0.5
    )
    allowed, first = await quota.reserve_daily_minutes(7, 1.5, operation_id="request")
    assert allowed and first is not None  # nosec B101
    assert await quota.get_daily_minutes_used(7) == 2.0  # nosec B101
    await first.release()
    allowed, retry = await quota.reserve_daily_minutes(7, 1.5, operation_id="request")
    assert allowed and retry is not None  # nosec B101
    await first.release()
    allowed, replay = await quota.reserve_daily_minutes(7, 1.5, operation_id="request")
    assert allowed and replay is None  # nosec B101
    assert await quota.get_daily_minutes_used(7) == 2.0  # nosec B101
    frozen_utc_clock(datetime(2026, 12, 1, tzinfo=timezone.utc))
    allowed, today = await quota.reserve_daily_minutes(7, 1.5, operation_id="request")
    assert allowed and today is not None  # nosec B101
    today.settle()
    today.settle()
    await today.release()
    await retry.release()
    ledger = await quota._require_daily_ledger()
    assert await ledger.total_for_day("user", "7", "minutes", "2026-11-30") == 30  # nosec B101
    assert await quota.get_daily_minutes_used(7) == 1.5  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["upload", "stream", "unlimited_stream"])
async def test_minute_reservation_cancel_after_commit(sqlite_audio_pool, monkeypatch, source):
    """A cancelled waiter can still release an insertion committed by the DB."""
    import asyncio
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Usage import audio_quota as quota

    ledger = await quota._require_daily_ledger()
    unlimited = source == "unlimited_stream"
    # Uncapped accounts insert without scanning the day's previous frames.
    method = "add_with_id" if unlimited else "consume_if_within_cap"
    original = getattr(ledger, method)
    committed, publish = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        result = await original(*args, **kwargs)
        committed.set()
        await publish.wait()
        return result

    monkeypatch.setattr(ledger, method, delayed)
    limit = None if unlimited else 1
    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": limit}))
    task: asyncio.Task[object]
    if source != "upload":
        task = asyncio.create_task(quota.StreamMinuteMeter(7).consume(60))
    else:
        task = asyncio.create_task(quota.reserve_daily_minutes(7, 1, operation_id="cancel"))
    await asyncio.wait_for(committed.wait(), timeout=3)
    task.cancel()
    publish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await quota.get_daily_minutes_used(7) == 0  # nosec B101
    # An interrupted admission leaves the full minute available on reconnect.
    balance = await quota.StreamMinuteMeter(7).consume(60)
    assert balance == (True, None if unlimited else 0.0)  # nosec B101 - pytest assertion.
    assert await quota.get_daily_minutes_used(7) == 1  # nosec B101 - pytest assertion.


@pytest.mark.asyncio
async def test_stream_minute_meter_counts_equal_chunks_and_fractional_frames(
    sqlite_audio_pool, frozen_utc_clock, monkeypatch
):
    """Meter whole seconds across frames and start a fresh allowance at UTC midnight."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Usage import audio_quota as quota

    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 1}))
    stream = quota.StreamMinuteMeter(7)
    for _ in range(10):
        assert (await stream.consume(0.1))[0]  # nosec B101
    assert await quota.get_daily_minutes_used(7) == pytest.approx(1 / 60)  # nosec B101
    assert (await stream.consume(29))[0]  # nosec B101
    assert (await stream.consume(29))[0]  # nosec B101
    assert (await quota.StreamMinuteMeter(7).consume(0.01))[0]  # nosec B101
    assert not (await stream.consume(0.1))[0]  # nosec B101
    frozen_utc_clock(datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert (await stream.consume(0.1))[0]  # nosec B101
    assert await quota.get_daily_minutes_used(7) == pytest.approx(1 / 60)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "provider_error", "cancel"])
async def test_http_minute_reservation_lifetime(sqlite_audio_pool, monkeypatch, tmp_path, bypass_api_limits, outcome):
    """Exercise a real HTTP upload against the same SQLite ledger as a streaming connection."""
    import asyncio
    from unittest.mock import AsyncMock

    import httpx

    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
    from tldw_Server_API.app.core.Usage import audio_quota as quota
    from tldw_Server_API.tests.Audio.test_audio_transcription_retention_and_redaction import (
        _make_wav_bytes,
        _setup_stubbed_audio_app,
    )

    consume = quota.consume_daily_minutes
    app = _setup_stubbed_audio_app(
        monkeypatch,
        transcript_text="[error] provider failed" if outcome == "provider_error" else "hello",
        temp_outputs_dir=tmp_path,
    )
    monkeypatch.setattr(quota, "consume_daily_minutes", consume)
    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 1 / 60}))
    if outcome == "cancel":

        async def cancel_after_inference(*args, **kwargs):
            assert not (await quota.StreamMinuteMeter(1).consume(1))[0]  # nosec B101
            raise asyncio.CancelledError

        monkeypatch.setattr(stt_policy, "apply_transcript_payload_policy_async", cancel_after_inference)

    with bypass_api_limits(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            request = client.post(
                "/api/v1/audio/transcriptions",
                headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY},
                files={"file": ("sample.wav", _make_wav_bytes(0.1 if outcome == "success" else 1.0), "audio/wav")},
                data={"model": "external:stub", "response_format": "json"},
            )
            if outcome == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                response = await request
                assert response.status_code == (200 if outcome == "success" else 500), response.text  # nosec B101
    assert await quota.get_daily_minutes_used(1) == (1 / 60 if outcome == "success" else 0)  # nosec B101


@pytest.mark.asyncio
async def test_stream_minute_meter_replay_at_monthly_cap(sqlite_audio_pool, monkeypatch):
    """Retrying the same frame never consumes the same second twice, even at the cap."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Usage import audio_quota as quota

    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"monthly_minutes": 3}))
    charge = AsyncMock(wraps=quota.consume_daily_minutes)
    monkeypatch.setattr(quota, "consume_daily_minutes", charge)
    meter = quota.StreamMinuteMeter(7)
    assert (await meter.consume(90))[0]  # nosec B101
    assert (await meter.consume(90))[0]  # nosec B101
    calls = list(charge.await_args_list)
    assert len({call.kwargs["operation_id"] for call in calls}) == 2  # nosec B101
    for call in calls:
        assert (await charge(*call.args, **call.kwargs))[0]  # nosec B101
    assert not (await meter.consume(1))[0]  # nosec B101
    assert await quota.get_daily_minutes_used(7) == 3  # nosec B101


@pytest.mark.asyncio
async def test_minute_reservation_race_across_sqlite_pools(sqlite_audio_pool, monkeypatch):
    """Independent ledger clients share one daily allowance, including legacy usage."""
    import asyncio
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
    from tldw_Server_API.app.core.Usage import audio_quota as quota

    day = datetime.now(timezone.utc).date().isoformat()
    await sqlite_audio_pool.execute(
        "INSERT INTO audio_usage_daily (user_id, day, minutes_used) VALUES (?, ?, ?)", 7, day, 0.5
    )
    first = await quota._require_daily_ledger()
    other_pool = DatabasePool(settings=sqlite_audio_pool.settings)
    try:
        second = ResourceDailyLedger(db_pool=other_pool)
        await second.initialize()
        monkeypatch.setattr(quota, "_get_daily_ledger", AsyncMock(side_effect=[first, second]))
        monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 2}))
        results = await asyncio.gather(
            quota.reserve_daily_minutes(7, 1.5, operation_id="upload-a"),
            quota.reserve_daily_minutes(7, 1.5, operation_id="upload-b"),
        )
        assert sum(allowed for allowed, _ in results) == 1  # nosec B101
        assert await second.total_for_day("user", "7", "minutes", day) == 120  # nosec B101
        winner = next(handle for _, handle in results if handle is not None)
        await winner.release()
        assert await first.total_for_day("user", "7", "minutes", day) == 30  # nosec B101
    finally:
        await other_pool.close()


@pytest.mark.asyncio
async def test_sub_half_second_monthly_denial_classified_as_monthly(sqlite_audio_pool, monkeypatch):
    """A sub-0.5s upload or stream frame hitting monthly_minutes must report monthly exhaustion."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
    from tldw_Server_API.app.core.Usage import audio_quota as quota

    monkeypatch.setattr(quota, "get_limits_for_user", AsyncMock(return_value={"daily_minutes": 10, "monthly_minutes": 1}))
    allowed, _ = await quota.reserve_daily_minutes(7, 1.0, operation_id="fill-month")
    assert allowed  # nosec B101
    # 0.1s upload / stream chunk rounds to 0s under round(), but charges 1 started second.
    sub_half_second_minutes = 0.1 / 60.0
    denied, _ = await quota.reserve_daily_minutes(7, sub_half_second_minutes, operation_id="tiny-upload")
    assert not denied  # nosec B101
    assert await quota.monthly_minutes_exhausted(7, sub_half_second_minutes) is True  # nosec B101
    assert await audio_streaming._minutes_quota_name(7, sub_half_second_minutes) == "monthly_minutes"  # nosec B101
