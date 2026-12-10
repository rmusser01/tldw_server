"""Exercise the periodic API and LLM workers through native AuthNZ startup and restart."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env


async def run_phase(phase):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.services import llm_usage_aggregator, usage_aggregator

    await setup_database()
    await bootstrap_single_user_profile()
    pool = await get_db_pool()
    user = get_settings().SINGLE_USER_FIXED_ID
    start = datetime(2026, 4, 1, tzinfo=timezone.utc)

    async def event(instant, amount, owner=user):
        stamp = instant.astimezone(timezone.utc).replace(tzinfo=None) if pool.pool else instant.isoformat()
        await pool.execute(
            "INSERT INTO usage_log (ts, user_id, status, bytes) VALUES (?, ?, 200, ?)", stamp, owner, amount
        )
        await pool.execute(
            "INSERT INTO llm_usage_log (ts, user_id, status, total_tokens) VALUES (?, ?, 200, ?)", stamp, owner, amount
        )

    async def totals():
        api = await pool.fetchall("SELECT day, requests, bytes_total AS amount FROM usage_daily ORDER BY day, user_id")
        llm = await pool.fetchall("SELECT day, requests, total_tokens AS amount FROM llm_usage_daily ORDER BY day, user_id")
        return [[[str(r["day"]), r["requests"], r["amount"]] for r in rows] for rows in (api, llm)]

    async def tick(module, instant):
        async def stop_after_tick():
            stopped.set()
            return True

        stopped = asyncio.Event()
        with patch.object(stopped, "wait", stop_after_tick), patch.object(module, "datetime") as clock:
            clock.now.return_value = instant
            await module._aggregator_loop(stopped)

    async def both(instant):
        await tick(usage_aggregator, instant)
        await tick(llm_usage_aggregator, instant)

    try:
        if phase == "timezone":
            from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

            repo = AuthnzUsageRepo(pool)
            await repo.insert_usage_log(
                user_id=user, key_id=None, endpoint="GET:/clock", status=200, latency_ms=1,
                bytes_out=7, bytes_in=3, meta="{}", request_id="zone-http",
            )
            await repo.insert_llm_usage_log(
                user_id=user, key_id=None, endpoint="/clock", operation="chat", provider="test", model="test",
                status=200, latency_ms=1, prompt_tokens=3, completion_tokens=4, total_tokens=7,
                prompt_cost_usd=0, completion_cost_usd=0, total_cost_usd=0, request_id="zone-llm",
            )
            now = await pool.fetchval("SELECT CURRENT_TIMESTAMP AT TIME ZONE 'UTC'")
            api = await pool.fetchval("SELECT ts FROM usage_log WHERE request_id = 'zone-http'")
            llm = await pool.fetchval("SELECT ts FROM llm_usage_log WHERE request_id = 'zone-llm'")
            await both(now.replace(tzinfo=timezone.utc))
            rows = await totals()
            key = await pool.fetchval(
                "INSERT INTO api_keys (user_id, key_hash, key_prefix, scope, status) "
                "VALUES (?, 'rollup-zone-hash', 'zone', 'read', 'active') RETURNING id", user,
            )
            await pool.execute(
                "INSERT INTO llm_usage_log (ts, user_id, key_id, total_tokens, total_cost_usd) "
                "VALUES (?, ?, ?, 13, 1.25)", start.replace(tzinfo=None) + timedelta(hours=23), user, key,
            )
            return [
                abs((now - api).total_seconds()) < 60, abs((now - llm).total_seconds()) < 60,
                rows, now.date().isoformat(),
                await repo.summarize_key_day(key_id=key, day=start.date()),
                await repo.summarize_user_day(user_id=user, day=start.date()),
            ]

        if phase == "midnight":
            await event(start + timedelta(hours=23), 3)
            stopped = asyncio.Event()
            ready, advance = asyncio.Barrier(3), asyncio.Barrier(3)

            async def after_tick():
                await ready.wait()
                await advance.wait()

            async with asyncio.TaskGroup() as workers:
                with (
                    patch.object(stopped, "wait", after_tick),
                    patch.object(usage_aggregator, "datetime") as api_clock,
                    patch.object(llm_usage_aggregator, "datetime") as llm_clock,
                ):
                    api_clock.now.return_value = llm_clock.now.return_value = start + timedelta(hours=23, minutes=30)
                    workers.create_task(usage_aggregator._aggregator_loop(stopped))
                    workers.create_task(llm_usage_aggregator._aggregator_loop(stopped))
                    await ready.wait()
                    before = await totals()
                    late = start + timedelta(hours=23, minutes=55)
                    await event(late.astimezone(timezone(timedelta(hours=2))), 11)
                    await event(start + timedelta(days=1, minutes=15), 5)
                    api_clock.now.return_value = llm_clock.now.return_value = start + timedelta(days=1, minutes=30)
                    await advance.wait()
                    await ready.wait()
                    after = await totals()
                    await advance.wait()
                    await ready.wait()
                    repeated = await totals()
                    stopped.set()
                    await advance.wait()
            return [before, after, repeated]

        if phase == "retention":
            from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

            other = await UsersDB(pool).create_user(
                username="rollup-other", email="rollup@example.test", password_hash=uuid4().hex
            )
            await event(start, 2)
            await event(start + timedelta(hours=1), 7)
            await both(start + timedelta(hours=2))
            # One group now has only partial raw history. Another is entirely missing.
            await pool.execute("DELETE FROM usage_log WHERE bytes = 7")
            await pool.execute("DELETE FROM llm_usage_log WHERE total_tokens = 7")
            await event(start + timedelta(hours=3), 4, owner=other["id"])
            await event(start - timedelta(days=30), 99)
            await event(start + timedelta(days=5), 99)
            await both(start + timedelta(days=1))
            return await totals()

        today = start + timedelta(days=12, hours=1)
        if phase == "outage":
            # Legacy partial summaries and a fully missing set of closed dates.
            await event(start, 2)
            await both(start + timedelta(hours=23))
            await event(start + timedelta(hours=23, minutes=55), 9)
            for offset in range(1, 13):
                await event(start + timedelta(days=offset), offset)
        await both(today)
        return await totals()
    finally:
        await reset_db_pool()


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("case", ["midnight", "outage", "retention"])
def test_usage_workers_recover_closed_days(case, backend, request, tmp_path):
    url = str(request.getfixturevalue("pg_temp_db")["dsn"]) if backend == "postgresql" else f"sqlite:///{tmp_path}/users.db"
    env = _runtime_env(tmp_path, url, backend=backend)
    env.update(
        USAGE_LOG_ENABLED="true", LLM_USAGE_AGGREGATOR_ENABLED="true", SINGLE_USER_FIXED_ID="1055",
        USAGE_DAILY_RETENTION_DAYS="14", LLM_USAGE_DAILY_RETENTION_DAYS="14",
    )

    def run(phase):
        return _run_runtime(
            tmp_path, env,
            "import asyncio, json\n"
            "from tldw_Server_API.tests.AuthNZ.integration.test_usage_rollup_recovery import run_phase\n"
            f"print('RUNTIME_RESULT=' + json.dumps(asyncio.run(run_phase({phase!r}))))",
        )

    if case == "midnight":
        before = [["2026-04-01", 1, 3]]
        complete = [["2026-04-01", 2, 14], ["2026-04-02", 1, 5]]
        assert run(case) == [[before, before], [complete, complete], [complete, complete]]
    elif case == "retention":
        expected = [["2026-04-01", 1, 4], ["2026-04-01", 2, 9]]
        assert [sorted(rows) for rows in run(case)] == [expected, expected]
    else:
        first = run(case)
        assert first[0] == first[1]
        assert first[0][0] == ["2026-04-01", 2, 11]
        assert first[0][-1] == ["2026-04-13", 1, 12]
        assert len(first[0]) == 8  # Seven closed days and the current day.
        complete = [["2026-04-01", 2, 11]] + [[f"2026-04-{i + 1:02}", 1, i] for i in range(1, 13)]
        assert run("restart") == [complete, complete]
        assert run("restart") == [complete, complete]


@pytest.mark.parametrize("stream", ["usage", "llm_usage"])
async def test_failed_tick_retries_from_last_finished_scan(stream, monkeypatch):
    from importlib import import_module

    worker = import_module(f"tldw_Server_API.app.services.{stream}_aggregator")
    repo = AsyncMock()
    tomorrow = datetime(2026, 4, 2).date()
    repo.refresh_daily_rollups.side_effect = [tomorrow, OSError("offline"), tomorrow]
    monkeypatch.setattr(worker, "get_db_pool", AsyncMock())
    monkeypatch.setattr(worker, "AuthnzUsageRepo", lambda pool: repo)
    settings = worker.get_settings().model_copy(update={"USAGE_LOG_ENABLED": True, "LLM_USAGE_AGGREGATOR_ENABLED": True})
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    stopped = asyncio.Event()

    async def after_tick():
        if repo.refresh_daily_rollups.await_count == 3:
            stopped.set()

    monkeypatch.setattr(stopped, "wait", after_tick)
    await worker._aggregator_loop(stopped)
    assert [call.kwargs["scan_from"] for call in repo.refresh_daily_rollups.await_args_list] == [None, tomorrow, tomorrow]

@pytest.mark.postgres
def test_usage_writers_store_utc_with_non_utc_postgres_session(pg_temp_db, tmp_path):
    import psycopg
    from psycopg import sql

    url = str(pg_temp_db["dsn"])
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(sql.SQL("ALTER DATABASE {} SET timezone = 'Pacific/Kiritimati'").format(
            sql.Identifier(pg_temp_db["database"])
        ))
    env = _runtime_env(tmp_path, url, backend="postgresql")
    env.update(USAGE_LOG_ENABLED="true", LLM_USAGE_AGGREGATOR_ENABLED="true")
    api_in_utc, llm_in_utc, rows, today, key, user = _run_runtime(
        tmp_path, env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_usage_rollup_recovery import run_phase\n"
        "print('RUNTIME_RESULT=' + json.dumps(asyncio.run(run_phase('timezone'))))",
    )
    assert (api_in_utc, llm_in_utc, rows) == (True, True, [[[today, 1, 7]], [[today, 1, 7]]])
    assert key == user == {"tokens": 13, "usd": 1.25}
