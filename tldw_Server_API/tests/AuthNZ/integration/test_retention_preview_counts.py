"""Compare admin retention projections to the real AuthNZ cleanup on both databases."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env


class FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        instant = datetime(2026, 2, 15, 12, tzinfo=timezone.utc)
        return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)


@pytest.mark.asyncio
async def test_daily_cutoffs_use_one_utc_clock_read():
    from tldw_Server_API.app.services import admin_data_ops_service as service

    instant = datetime(2026, 2, 15, 23, 59, 59, tzinfo=timezone.utc)
    with (
        patch.object(service, "datetime") as clock,
        patch.object(service, "_current_retention_days", AsyncMock(return_value=60)),
        patch.object(service, "count_retention_window", AsyncMock(return_value=2)) as count,
    ):
        clock.now.return_value = instant
        await service.preview_retention_policy(policy_key="usage_daily", current_days=60, days=30)
        clock.now.assert_called_once_with(timezone.utc)
        count.assert_awaited_once_with(
            table="usage_daily",
            column="day",
            older_than=(instant - timedelta(days=30)).date(),
            not_older_than=(instant - timedelta(days=60)).date(),
            is_date_column=True,
        )


async def daily_case(pool, settings):
    """Preview both ends of the date window and spend the resulting signature through the API."""
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_data_ops
    from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler

    app = FastAPI()
    app.include_router(admin_data_ops.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: SimpleNamespace(principal_id="retention-admin")
    user = settings.SINGLE_USER_FIXED_ID
    for days in (61, 60, 31, 30, 29):
        timestamp = FrozenClock.now(timezone.utc) - timedelta(days=days)
        day = timestamp.date()
        bound = day if pool.pool else day.isoformat()
        await pool.execute(
            "INSERT INTO usage_log (user_id, ts) VALUES (?, ?)",
            user,
            timestamp.replace(tzinfo=None) if pool.pool else timestamp.isoformat(),
        )
        await pool.execute("INSERT INTO usage_daily (user_id, day) VALUES (?, ?)", user, bound)
        await pool.execute(
            "INSERT INTO llm_usage_daily (user_id, day, operation, provider, model) VALUES (?, ?, ?, ?, ?)",
            user,
            bound,
            "chat",
            "test",
            "test",
        )
    results = {}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        with patch.object(admin_data_ops, "_emit_admin_audit_event", new_callable=AsyncMock):
            for key in ("usage_daily", "llm_usage_daily", "usage_logs"):
                path = f"/admin/retention-policies/{key}"
                results[key] = []
                for days in (60, 61, 30):
                    preview = await client.post(path + "/preview", json={"current_days": 60, "days": days})
                    if preview.status_code != 200:
                        results[key].append(preview.status_code)
                        continue
                    payload = preview.json()
                    results[key].append(payload["counts"]["job_records"])
                    if days == 30:
                        changed = await client.put(
                            path, json={"days": days, "preview_signature": payload["preview_signature"]}
                        )
                        results[key].append(changed.status_code)
                        if changed.is_success:
                            assert (changed.json()["key"], changed.json()["days"]) == (key, days)
    scheduler = AuthNZScheduler()
    await scheduler._prune_usage_daily()
    await scheduler._prune_llm_usage_daily()
    for key, query in (
        ("usage_daily", "SELECT day FROM usage_daily WHERE user_id = ? ORDER BY day"),
        ("llm_usage_daily", "SELECT day FROM llm_usage_daily WHERE user_id = ? ORDER BY day"),
    ):
        results[key].append([str(row["day"]) for row in await pool.fetchall(query, user)])
    return results


async def snapshot_case(pool, settings):
    """Measure actual survivor sets under each policy using the same frozen input."""
    from tldw_Server_API.app.services.admin_data_ops_service import preview_retention_policy
    from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler

    if pool.pool:
        from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_privilege_snapshots_table_pg

        assert await ensure_privilege_snapshots_table_pg(pool)

    last_year = datetime(2025, 12, 30, 12, tzinfo=timezone.utc)
    now = FrozenClock.now(timezone.utc)
    rows = [
        ("global-first", last_year, None, None),
        ("org-first", last_year, "org", None),
        ("team-first", last_year, "org", "team"),
        ("previous-week", last_year - timedelta(days=3), "org", "team"),
        ("older-first", now - timedelta(days=72), None, None),
        ("already-expired", now - timedelta(days=101), None, None),
        ("fresh", now, "org", "team"),
    ]
    duplicates = [
        ("global-second", last_year + timedelta(days=3), None, None),
        ("org-second", last_year + timedelta(days=3), "org", None),
        ("team-second", last_year + timedelta(days=3), "org", "team"),
        ("older-second", now - timedelta(days=72, hours=-2), None, None),
    ]
    cutoff = now - timedelta(days=75)
    straddles_weekly_cutoff = [
        ("previous-representative", cutoff - timedelta(hours=1), None, None),
        ("replacement", cutoff, None, None),
        ("still-duplicate", cutoff + timedelta(hours=1), None, None),
    ]
    weekly_below_primary = [
        ("previously-expired", now - timedelta(days=61), None, None),
        ("newly-expired", now - timedelta(days=50), None, None),
        ("within-week", now - timedelta(days=40), None, None),
        ("within-week-copy", now - timedelta(days=40) + timedelta(hours=1), None, None),
        ("recent", now - timedelta(days=10), None, None),
    ]
    tied_global_bucket = [
        ("tied-z", last_year, None, None),
        ("tied-a", last_year, "__global__", "__none__"),
    ]
    extends_weekly_window = [
        ("rescued", datetime(2025, 12, 15, 12, tzinfo=timezone.utc), None, None),
        ("previously-expired", datetime(2025, 12, 16, 12, tzinfo=timezone.utc), None, None),
        ("displaced", datetime(2025, 12, 18, 12, tzinfo=timezone.utc), None, None),
    ]

    async def seed(records):
        await pool.execute("DELETE FROM privilege_snapshots")
        for snapshot_id, timestamp, org, team in records:
            await pool.execute(
                "INSERT INTO privilege_snapshots (snapshot_id, generated_at, generated_by, org_id, team_id, catalog_version) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                snapshot_id,
                timestamp if pool.pool else timestamp.isoformat(),
                "test",
                org,
                team,
                "1",
            )

    async def survivors(primary, weekly):
        settings.PRIVILEGE_SNAPSHOT_RETENTION_DAYS = primary
        settings.PRIVILEGE_SNAPSHOT_WEEKLY_RETENTION_DAYS = weekly
        await AuthNZScheduler()._prune_privilege_snapshots()
        return {row["snapshot_id"] for row in await pool.fetchall("SELECT snapshot_id FROM privilege_snapshots")}

    results = []
    for key, days, primary_days, weekly_days, records in [
        ("privilege_snapshots", 30, 60, 100, rows),
        ("privilege_snapshots", 30, 60, 100, rows + duplicates),
        ("privilege_snapshots_weekly", 30, 60, 100, rows + duplicates),
        ("privilege_snapshots_weekly", 75, 60, 100, straddles_weekly_cutoff),
        ("privilege_snapshots", 30, 60, 45, weekly_below_primary),
        ("privilege_snapshots_weekly", 70, 30, 60, extends_weekly_window),
        ("privilege_snapshots", 30, 60, 100, tied_global_bucket),
    ]:
        await seed(records)
        old = await survivors(primary_days, weekly_days)
        await seed(records)
        preview = await preview_retention_policy(
            policy_key=key, current_days=primary_days if key == "privilege_snapshots" else weekly_days, days=days
        )
        effective = preview["new_days"]
        new = (
            await survivors(effective, weekly_days)
            if key == "privilege_snapshots"
            else await survivors(primary_days, effective)
        )
        results.append([effective, preview["counts"]["job_records"], sorted(old - new), sorted(new - old)])
    return results


async def run_case(name):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.services import admin_data_ops_service, authnz_scheduler

    try:
        await setup_database()
        await bootstrap_single_user_profile()
        with (
            patch.object(admin_data_ops_service, "datetime", FrozenClock),
            patch.object(authnz_scheduler, "datetime", FrozenClock),
        ):
            return await {"daily": daily_case, "snapshot": snapshot_case}[name](await get_db_pool(), get_settings())
    finally:
        await reset_db_pool()


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("case", ["daily", "snapshot"])
def test_retention_preview_matches_cleanup(case, backend, request, tmp_path):
    url = (
        str(request.getfixturevalue("pg_temp_db")["dsn"])
        if backend == "postgresql"
        else f"sqlite:///{tmp_path}/users.db"
    )
    env = _runtime_env(tmp_path, url, backend=backend)
    env.update(
        SINGLE_USER_FIXED_ID="1055",
        USAGE_DAILY_RETENTION_DAYS="60",
        LLM_USAGE_DAILY_RETENTION_DAYS="60",
        USAGE_LOG_RETENTION_DAYS="60",
    )
    result = _run_runtime(
        tmp_path,
        env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_retention_preview_counts import run_case\n"
        f"print('RUNTIME_RESULT=' + json.dumps(asyncio.run(run_case({case!r}))))",
    )
    if case == "daily":
        kept_days = ["2026-01-16", "2026-01-17"]
        assert result == {
            "usage_daily": [0, 0, 2, 200, kept_days],
            "llm_usage_daily": [0, 0, 2, 200, kept_days],
            "usage_logs": [0, 0, 2, 200],
        }
    else:
        assert result == [
            [30, 0, [], []],
            [30, 3, ["global-second", "org-second", "team-second"], []],
            [60, 1, ["older-first"], []],
            [75, 1, ["previous-representative"], ["replacement"]],
            [30, 2, ["newly-expired", "within-week-copy"], []],
            [70, 1, ["displaced"], ["rescued"]],
            [30, 1, ["tied-a"], []],
        ]
