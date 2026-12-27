"""Exercise scheduled key rate monitoring with both AuthNZ storage engines."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_api_keys_tables_pg, ensure_usage_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import authnz_scheduler
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.asyncio
END = datetime(2031, 2, 1, 0, 3, tzinfo=timezone.utc)


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return (END + timedelta(seconds=27)).astimezone(tz)


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def monitor(request, tmp_path, monkeypatch):
    """Capture only scheduler output from an isolated, fully initialized pool."""
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if request.param == "postgres"
        else f"sqlite:///{tmp_path / 'monitor.db'}"
    )
    settings = Settings(_env_file=None, AUTH_MODE="single_user", DATABASE_URL=url)
    pool = DatabasePool(settings)
    try:
        await pool.initialize()
        if request.param == "postgres":
            assert await ensure_api_keys_tables_pg(pool)
            assert await ensure_usage_tables_pg(pool)
        uid = await ensure_test_user(pool, "key_usage")
        repo = AuthnzApiKeysRepo(pool)
        ids = [
            await repo.create_api_key_row(
                user_id=uid,
                key_hash=f"synthetic-{i}",
                key_identifier=f"key-{i}",
                key_prefix="test",
                name=f"private-label-{i}",
                description=None,
                scope="read",
                expires_at=None,
                rate_limit=60 if i == 0 else 5,
                allowed_ips=None,
                metadata=None,
            )
            for i in range(13)
        ]
        monkeypatch.setattr(authnz_scheduler, "get_db_pool", AsyncMock(return_value=pool))
        monkeypatch.setattr(authnz_scheduler, "datetime", _Clock)
        records = []
        sink = logger.add(lambda msg: records.append(msg.record["message"]), filter=authnz_scheduler.__name__)
        try:
            yield pool, ids, records
        finally:
            logger.remove(sink)
    finally:
        await pool.close()


async def test_monitor_counts_one_observation_stream_and_reports_all_keys(monitor):
    """Neither an hourly total, a boundary event, nor a lifecycle action is a burst."""
    pool, ids, records = monitor
    scheduler = authnz_scheduler.AuthNZScheduler()
    start = END - timedelta(hours=1)
    observations = [(ids[0], start + timedelta(minutes=n)) for n in range(60)]
    observations += [(key, start + timedelta(seconds=n)) for key in ids[1:12] for n in range(5)]
    observations += [(ids[12], start)] * 4  # Exactly 80%.
    observations += [(ids[12], END), (ids[12], start - timedelta(seconds=1))]
    for key, instant in observations:
        stamp = instant.replace(tzinfo=None) if pool.pool else instant.isoformat()
        await pool.execute("INSERT INTO usage_log (key_id, ts) VALUES (?, ?)", (key, stamp))
        await pool.execute(
            "INSERT INTO api_key_audit_log (api_key_id, action, created_at) VALUES (?, 'used', ?)",
            (key, stamp),
        )
    for action in ("created", "rotated", "revoked"):
        await pool.execute(
            "INSERT INTO api_key_audit_log (api_key_id, action, created_at) VALUES (?, ?, ?)",
            (ids[12], action, start.replace(tzinfo=None) if pool.pool else str(start)),
        )

    for usage, audit, source in (
        (True, True, "usage_log"),
        (True, False, "usage_log"),
        (False, True, "api_key_audit_log"),
    ):
        scheduler.settings = pool.settings.model_copy(
            update={
                "USAGE_LOG_ENABLED": usage,
                "API_KEY_AUDIT_LOG_USAGE": audit,
            }
        )
        records.clear()
        await scheduler._monitor_api_usage()
        alerts = [msg for msg in records if "approaching rate limit" in msg]
        assert len(alerts) == 10
        assert all("5/5 requests/minute" in msg and "private-label" not in msg for msg in alerts)
        assert any(
            f"119 observations from {source}" in msg and "13 active keys" in msg and "10 of 11" in msg
            for msg in records
        )


async def test_monitor_distinguishes_missing_observations_from_disabled_logging(monitor):
    pool, ids, records = monitor
    scheduler = authnz_scheduler.AuthNZScheduler()
    scheduler.settings = pool.settings.model_copy(
        update={
            "USAGE_LOG_ENABLED": False,
            "API_KEY_AUDIT_LOG_USAGE": False,
        }
    )
    await scheduler._monitor_api_usage()
    assert any("observation sources disabled" in msg for msg in records)
    scheduler.settings = scheduler.settings.model_copy(update={"API_KEY_AUDIT_LOG_USAGE": True})
    records.clear()
    await scheduler._monitor_api_usage()
    assert any("0 observations from api_key_audit_log" in msg for msg in records)

    manager = APIKeyManager(pool)
    manager.settings = scheduler.settings
    await manager.record_key_usage(ids[0])
    await pool.execute(
        "UPDATE api_key_audit_log SET created_at = ? WHERE api_key_id = ? AND action = 'used'",
        ((END - timedelta(seconds=1)).replace(tzinfo=None) if pool.pool else "2031-02-01 00:02:59", ids[0]),
    )
    records.clear()
    await scheduler._monitor_api_usage()
    assert any("1 observation from api_key_audit_log" in msg for msg in records)
