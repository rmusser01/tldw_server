"""Check dependency history across the production admin router and AuthNZ backends."""

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import admin_acp_sessions_service as acp
from tldw_Server_API.app.services import admin_uptime_history_service as history

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
BASE = "/api/v1/admin/dependencies"
NOW = datetime(2026, 5, 20, 12, tzinfo=timezone.utc)


@pytest.fixture(params=["sqlite", "postgres"])
async def pool(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[database.DatabasePool]:
    """Initialize the actual AuthNZ schema and bind live probes and history to it."""
    postgres = request.param == "postgres"
    url = request.getfixturevalue("pg_temp_db")["dsn"] if postgres else f"sqlite:///{tmp_path / 'auth.db'}"
    db = database.DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=url))
    try:
        await db.initialize()
        assert (db.pool is not None) == postgres
        monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=db))
        monkeypatch.setattr(history, "get_db_pool", AsyncMock(return_value=db))
        yield db
    finally:
        await db.close()


@pytest.fixture
async def client(pool: database.DatabasePool) -> AsyncIterator[httpx.AsyncClient]:
    """Mount the normal admin dependencies routes with an administrator principal."""
    app = FastAPI()
    app.include_router(admin.router, prefix="/api/v1")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=1, roles=["admin"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as session:
        yield session


async def test_completed_checks_sample_once_per_dependency(
    client: httpx.AsyncClient, pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise both successful and failed live probes and both history shapes."""
    store = AsyncMock()
    store.list_sessions.side_effect = [([], 3), RuntimeError("failure detail")]
    monkeypatch.setattr(acp, "get_acp_session_store", AsyncMock(return_value=store))
    assert (await client.get(f"{BASE}/uptime-history")).json() == {"range_days": 30, "services": {}}
    reports = []
    for expected in ("healthy", "degraded"):
        response = await client.get(f"{BASE}/health")
        assert response.status_code == 200
        assert response.json()["status"] == expected
        reports.append(response.json())

    services = (await client.get(f"{BASE}/uptime-history")).json()["services"]
    assert set(services) == {"Database", "ACP Sessions"}
    for name, percent in (("Database", 100.0), ("ACP Sessions", 50.0)):
        filtered = await client.get(f"{BASE}/uptime-history", params={"service": name})
        assert filtered.json() == {"range_days": 30, "service": name, "history": services[name]}
        # Two real requests can fall on opposite sides of UTC midnight.
        buckets = services[name]
        assert sum(bucket["probes"] for bucket in buckets) == 2
        assert sum(bucket["probes"] * bucket["uptime_pct"] for bucket in buckets) == 2 * percent
        assert len(buckets) == len({report["checked_at"][:10] for report in reports})
    rows = await pool.fetchall("SELECT latency_ms, error_message FROM admin_dependency_health_history")
    assert len(rows) == 4
    assert all(row["latency_ms"] >= 0 and row["error_message"] is None for row in rows)


async def test_failed_history_write_keeps_live_result(
    client: httpx.AsyncClient, pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed insert is reported without exposing the raw exception or dropping later observations."""
    store = AsyncMock()
    store.list_sessions.return_value = ([], 0)
    monkeypatch.setattr(acp, "get_acp_session_store", AsyncMock(return_value=store))
    execute = AsyncMock(side_effect=[RuntimeError("private text"), None])
    monkeypatch.setattr(pool, "execute", execute)
    logs: list[str] = []
    sink = logger.add(logs.append, level="WARNING")
    try:
        response = await client.get(f"{BASE}/health")
    finally:
        logger.remove(sink)
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert execute.await_count == 2
    assert any("history" in message.lower() and "Database" in message for message in logs)
    assert all("private text" not in message for message in logs)


async def test_utc_boundary_grouping_and_retention(
    pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Include the exact cutoff, exclude just before it, and delete only the latter."""
    monkeypatch.setattr(history, "datetime", Mock(now=lambda tz: NOW))
    service = history.AdminUptimeHistoryService(pool)
    cutoff = NOW - timedelta(days=1)
    for name, stamp, status in (
        ("gone", cutoff - timedelta(seconds=1), "healthy"),
        ("active", cutoff - timedelta(microseconds=1), "down"),
        ("active", cutoff, "healthy"),
        ("active", NOW.replace(hour=0) - timedelta(microseconds=1), "down"),
        ("active", NOW, "down"),
    ):
        await pool.execute(
            "INSERT INTO admin_dependency_health_history(service_name, checked_at, status) VALUES (?, ?, ?)",
            name,
            stamp if pool.pool is not None else stamp.isoformat(),
            status,
        )
    grouped = await service.get_all_services_uptime(range_days=1)
    assert set(grouped) == {"active"}
    assert grouped["active"] == await service.get_uptime_history("active", range_days=1)
    assert [b["bucket"] for b in grouped["active"]] == ["2026-05-19 00:00:00", "2026-05-20 00:00:00"]
    assert [(b["probes"], b["uptime_pct"]) for b in grouped["active"]] == [(2, 50.0), (1, 0.0)]
    assert await service.cleanup_old_probes(keep_days=1) == 2
    assert await service.cleanup_old_probes(keep_days=1) == 0
    assert await service.get_all_services_uptime(range_days=2) == grouped
    assert await service.get_uptime_history("gone", range_days=2) == []


async def test_query_count_independent_of_service_count(
    pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One grouped read must cover both a single service and a large installation."""
    service = history.AdminUptimeHistoryService(pool)
    fetch = AsyncMock(wraps=pool.fetchall)
    monkeypatch.setattr(pool, "fetchall", fetch)
    for start, size in ((0, 1), (1, 100)):
        for index in range(start, size):
            await service.record_probe(service_name=f"svc-{index}", status="healthy")
        fetch.reset_mock()
        assert len(await service.get_all_services_uptime()) == size
        fetch.assert_awaited_once()


async def test_postgres_bootstrap_upgrades_existing_authnz(
    pg_temp_db: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writable restart installs missing history for an existing users database."""
    settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"])
    original = database.DatabasePool(settings)
    try:
        # Bootstrap once with the previous schema, then restart with current DDL.
        split = database.split_sql_statements
        with monkeypatch.context() as previous:
            previous.setattr(
                database,
                "split_sql_statements",
                lambda sql: [stmt for stmt in split(sql) if "admin_dependency_health_history" not in stmt],
            )
            await original.initialize()
        assert original.pool is not None
        assert await original.fetchval("SELECT to_regclass('public.admin_dependency_health_history') IS NULL")
        assert await original.fetchval("SELECT to_regclass('public.users') IS NOT NULL")
    finally:
        await original.close()

    restarted = database.DatabasePool(settings)
    try:
        await restarted.initialize()
        service = history.AdminUptimeHistoryService(restarted)
        await service.record_probe(service_name="Database", status="healthy")
        assert (await service.get_uptime_history("Database"))[0]["probes"] == 1
        assert await restarted.fetchval("SELECT to_regclass('public.idx_admin_dep_health_service_checked') IS NOT NULL")
    finally:
        await restarted.close()


async def test_large_read_window_and_invalid_retention(client: httpx.AsyncClient, pool: database.DatabasePool) -> None:
    """Excessively long lookbacks cover all dates and invalid retention cannot erase current data."""
    service = history.AdminUptimeHistoryService(pool)
    await service.record_probe(service_name="Database", status="healthy")
    with pytest.raises(ValueError, match="non-negative"):
        await service.cleanup_old_probes(keep_days=-1)
    assert (await client.get(f"{BASE}/uptime-history", params={"range_days": -1})).status_code == 422
    response = await client.get(f"{BASE}/uptime-history", params={"range_days": 10**12})
    assert response.json()["services"]["Database"][0]["probes"] == 1
    assert await service.cleanup_old_probes(keep_days=10**12) == 0


async def test_fractional_cutoff_matches_utc_text_precision(
    pool: database.DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equivalent UTC instants must survive reads and cleanup regardless of fractional precision."""
    now = NOW.replace(microsecond=100000)
    monkeypatch.setattr(history, "datetime", Mock(now=lambda tz: now))
    service = history.AdminUptimeHistoryService(pool)
    boundary = now - timedelta(days=1)
    for stamp, status in (
        (boundary.isoformat(timespec="milliseconds"), "healthy"),
        (boundary.isoformat(), "healthy"),
        (boundary.replace(microsecond=0).isoformat().replace("+00:00", "Z"), "down"),
        (boundary.replace(microsecond=99000).isoformat(timespec="milliseconds").replace("+00:00", "Z"), "down"),
    ):
        await pool.execute(
            "INSERT INTO admin_dependency_health_history(service_name, checked_at, status) VALUES (?, ?, ?)",
            "Database",
            datetime.fromisoformat(stamp) if pool.pool is not None else stamp,
            status,
        )

    expected = [{"bucket": "2026-05-19 00:00:00", "uptime_pct": 100.0, "probes": 2}]
    assert await service.get_all_services_uptime(range_days=1) == {"Database": expected}
    assert await service.cleanup_old_probes(keep_days=1) == 2
    assert await service.get_uptime_history("Database", range_days=2) == expected


async def test_probe_timestamp_inputs_share_utc_day(pool: database.DatabasePool) -> None:
    """A naive UTC timestamp and its offset-aware equivalent fall in the same daily bucket."""
    service = history.AdminUptimeHistoryService(pool)
    for stamp in (datetime(2026, 5, 19, 23, 30), datetime.fromisoformat("2026-05-20T00:30:00+01:00")):
        await service.record_probe(service_name="Database", status="healthy", checked_at=stamp)
    assert await service.get_uptime_history("Database", range_days=10**12) == [
        {"bucket": "2026-05-19 00:00:00", "uptime_pct": 100.0, "probes": 2},
    ]


async def test_buckets_straddling_epoch_are_ordered(pool: database.DatabasePool) -> None:
    """SQLite integer truncation must not merge the last second of 1969 with 1970."""
    service = history.AdminUptimeHistoryService(pool)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    for stamp in (epoch, epoch - timedelta(microseconds=1)):
        await service.record_probe(service_name="Database", status="healthy", checked_at=stamp)
    result = await service.get_uptime_history("Database", range_days=10**12, bucket_hours=6)
    assert [row["bucket"] for row in result] == ["1969-12-31 18:00:00", "1970-01-01 00:00:00"]


@pytest.mark.parametrize("hours", [0, -1])
async def test_history_requires_a_positive_bucket(pool: database.DatabasePool, hours: int) -> None:
    """Invalid buckets must fail consistently even when the service has no samples."""
    service = history.AdminUptimeHistoryService(pool)
    with pytest.raises(ValueError, match="positive"):
        await service.get_uptime_history("empty", bucket_hours=hours)
