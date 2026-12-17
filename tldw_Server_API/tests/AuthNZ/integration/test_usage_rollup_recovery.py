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

        if phase == "legacy_sqlite_text_cutoff":
            # The old SQLite pruner compared an ISO UTC cutoff directly to raw
            # local text. It could remove an Apr 2 source even while retaining
            # a timestamp that falls on Apr 1 after conversion to UTC.
            day = "2026-04-02"
            await pool.execute(
                "INSERT INTO usage_daily (day, user_id, requests, bytes_total) VALUES (?, ?, 1, 1000)", day, user,
            )
            await pool.execute(
                "INSERT INTO llm_usage_daily (day, user_id, operation, provider, model, requests, total_tokens) "
                "VALUES (?, ?, '', '', '', 1, 1000)", day, user,
            )
            await event(start + timedelta(days=1, hours=1), 1000)
            await event((start + timedelta(hours=23)).astimezone(timezone(timedelta(hours=5))), 3)
            await event(start + timedelta(days=1, hours=23), 1)
            await event(start + timedelta(days=1, hours=23, minutes=1), 1)
            cutoff = (start + timedelta(days=1, hours=3, minutes=15)).isoformat()
            await pool.execute("DELETE FROM usage_log WHERE ts < ?", cutoff)
            await pool.execute("DELETE FROM llm_usage_log WHERE ts < ?", cutoff)
            await both(start + timedelta(days=2))
            return await totals()

        if phase == "postgres_prune_snapshot":
            from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

            repo = AuthnzUsageRepo(pool)
            await event(start, 5)
            cutoff = start + timedelta(hours=3)
            original = repo._write_usage_rollups

            async def concurrent_append(*args, **kwargs):
                await original(*args, **kwargs)
                # A separate PostgreSQL connection commits a historical import
                # and a current write after the cleanup snapshot was taken.
                await pool.execute(
                    "INSERT INTO usage_log (ts, user_id, bytes) VALUES (?, ?, 99)",
                    start.replace(tzinfo=None), user,
                )
                await repo.insert_usage_log(
                    user_id=user, key_id=None, endpoint="GET:/snapshot", status=200, latency_ms=1,
                    bytes_out=7, bytes_in=0, meta="{}", request_id="snapshot-writer",
                )

            with patch.object(repo, "_write_usage_rollups", concurrent_append):
                deleted = await repo.prune_usage_log_before(cutoff, today=(start + timedelta(days=1)).date())
            retained = await pool.fetchall("SELECT bytes FROM usage_log ORDER BY bytes")
            return [deleted, [row["bytes"] for row in retained], (await totals())[0]]

        if phase == "cutoff_precision":
            from tldw_Server_API.app.core.DB_Management.admin_retention_preview_counts import count_retention_window
            from tldw_Server_API.app.services import authnz_scheduler

            cutoff = start + timedelta(hours=3, minutes=15, microseconds=123456)
            for offset, amount in ((-1, 1), (0, 2), (1, 4)):
                instant = cutoff + timedelta(microseconds=offset)
                await event(instant.astimezone(timezone(timedelta(hours=-8))) if offset < 0 else instant, amount)
            if not pool.pool:
                await pool.execute("UPDATE usage_log SET ts = replace(ts, '+00:00', 'Z') WHERE bytes = 2")
                await pool.execute("UPDATE llm_usage_log SET ts = replace(ts, '+00:00', 'Z') WHERE total_tokens = 2")
                await pool.execute("UPDATE usage_log SET ts = replace(ts, 'T', ' ') WHERE bytes = 4")
                await pool.execute("UPDATE llm_usage_log SET ts = replace(ts, 'T', ' ') WHERE total_tokens = 4")
            await event(start - timedelta(days=30), 99)
            predicted = [
                await count_retention_window(
                    table=table, column="ts", older_than=cutoff.astimezone(timezone(timedelta(hours=2))),
                    not_older_than=start,
                )
                for table in ("usage_log", "llm_usage_log")
            ]
            with patch.object(authnz_scheduler, "datetime") as clock:
                clock.now.return_value = cutoff + timedelta(days=1)
                scheduler = authnz_scheduler.AuthNZScheduler()
                await scheduler._prune_usage_logs()
                await scheduler._prune_llm_usage_logs()
            kept = [
                [r["amount"] for r in await pool.fetchall(query)]
                for query in (
                    "SELECT bytes AS amount FROM usage_log ORDER BY bytes",
                    "SELECT total_tokens AS amount FROM llm_usage_log ORDER BY total_tokens",
                )
            ]
            return [predicted, kept, await totals()]

        if phase == "legacy_partial":
            from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

            # Build an upgraded store with raw rows and summaries written by the
            # previous version. No new worker has observed the earlier sources.
            if pool.pool:
                import psycopg

                with psycopg.connect(get_settings().DATABASE_URL, autocommit=True) as owner:
                    owner.execute("DROP TABLE usage_rollup_retention")
            else:
                import sqlite3

                with sqlite3.connect(pool.db_path) as owner:
                    owner.execute("DROP TABLE usage_rollup_retention")
            for offset, amount in ((0, 1000), (1, 5)):
                day = (start + timedelta(days=offset)).date()
                bound = day if pool.pool else day.isoformat()
                await pool.execute(
                    "INSERT INTO usage_daily (day, user_id, requests, bytes_total) VALUES (?, ?, 1, ?)", bound, user, amount,
                )
                await pool.execute(
                    "INSERT INTO llm_usage_daily (day, user_id, operation, provider, model, requests, total_tokens) "
                    "VALUES (?, ?, '', '', '', 1, ?)", bound, user, amount,
                )
            # Lexical local-time order differs from UTC order across offsets.
            await event((start + timedelta(hours=22, minutes=30)).astimezone(timezone(timedelta(hours=2))), 1)
            await event((start + timedelta(hours=22, minutes=31)).astimezone(timezone(timedelta(hours=2))), 1)
            await event((start + timedelta(days=1, hours=1, minutes=30)).astimezone(timezone(timedelta(hours=-2))), 5)
            await event(start + timedelta(days=1, minutes=1), 6)
            if not pool.pool:
                # A surviving space-separated Apr 1 value sorts before every legacy
                # UTC "Apr 1T..." cutoff. Apr 2 is wholly recoverable in this case.
                await pool.execute("UPDATE usage_log SET ts = replace(ts, 'T', ' ') WHERE bytes = 5")
                await pool.execute("UPDATE llm_usage_log SET ts = replace(ts, 'T', ' ') WHERE total_tokens = 5")
            await setup_database()
            await both(start + timedelta(days=2))
            first = await totals()
            await setup_database()
            repo = AuthnzUsageRepo(pool)
            await repo.aggregate_usage_daily_for_day(day=start.date())
            await repo.aggregate_llm_usage_daily_for_day(day=start.date())
            await both(start + timedelta(days=2))
            return [first, await totals()]

        if phase == "rolling_retention":
            from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo

            repo = AuthnzUsageRepo(pool)
            await event(start + timedelta(hours=1), 1000)
            await both(start + timedelta(hours=23, minutes=30))
            await event(start + timedelta(hours=23, minutes=55), 1)
            await event(start + timedelta(hours=23, minutes=56), 1)
            if not pool.pool:
                # Native SQLite writers use space-separated UTC timestamps.
                await pool.execute("UPDATE usage_log SET ts = replace(ts, 'T', ' ') WHERE bytes = 1")
                await pool.execute("UPDATE llm_usage_log SET ts = replace(ts, 'T', ' ') WHERE total_tokens = 1")
            cutoff = start + timedelta(hours=3, minutes=15)
            async def prune():
                today = (cutoff + timedelta(days=1)).date()
                return [await repo.prune_usage_log_before(cutoff, today=today), await repo.prune_llm_usage_log_before(cutoff, today=today)]

            # A failure after the SQL aggregate must leave both the old report
            # and the raw event intact for a later cleanup to retry.
            from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError

            original = repo._write_usage_rollups

            async def fail_after_aggregate(*args, **kwargs):
                await original(*args, **kwargs)
                raise OSError("injected retention failure")

            with patch.object(repo, "_write_usage_rollups", fail_after_aggregate):
                for cleanup in (repo.prune_usage_log_before, repo.prune_llm_usage_log_before):
                    with pytest.raises((DatabaseError, OSError)):
                        await cleanup(cutoff, today=(cutoff + timedelta(days=1)).date())
            assert await totals() == [[["2026-04-01", 1, 1000]]] * 2

            removed = await prune()
            await both(cutoff + timedelta(days=1))
            first = await totals()
            retried = await prune()
            # A longer retention window proposes an earlier cutoff. Reapplying
            # it and explicitly rebuilding must preserve the sealed day's report.
            await repo.prune_usage_log_before(cutoff - timedelta(days=1), today=(cutoff + timedelta(days=1)).date())
            await repo.prune_llm_usage_log_before(cutoff - timedelta(days=1), today=(cutoff + timedelta(days=1)).date())
            await repo.aggregate_usage_daily_for_day(day=start.date())
            await repo.aggregate_llm_usage_daily_for_day(day=start.date())
            await both(cutoff + timedelta(days=1))
            return [removed, first, retried, await totals()]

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
@pytest.mark.parametrize("case", ["midnight", "outage", "retention", "rolling_retention", "legacy_partial", "cutoff_precision"])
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
    elif case == "cutoff_precision":
        env.update(USAGE_LOG_RETENTION_DAYS="1", LLM_USAGE_LOG_RETENTION_DAYS="1")
        assert run(case) == [[1, 1], [[2, 4], [2, 4]], [[["2026-04-01", 3, 7]]] * 2]
    elif case == "legacy_partial":
        expected = [[["2026-04-01", 1, 1000], ["2026-04-02", 2, 11]]] * 2
        assert run(case) == [expected, expected]
    elif case == "rolling_retention":
        env.update(USAGE_LOG_RETENTION_DAYS="1", LLM_USAGE_LOG_RETENTION_DAYS="1")
        expected = [[["2026-04-01", 3, 1002]]] * 2
        assert run(case) == [[1, 1], expected, [0, 0], expected]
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


def test_sqlite_legacy_text_cutoff_preserves_neighboring_utc_day(tmp_path):
    env = _runtime_env(tmp_path, f"sqlite:///{tmp_path}/users.db", backend="sqlite")
    env.update(USAGE_LOG_ENABLED="true", LLM_USAGE_AGGREGATOR_ENABLED="true")
    result = _run_runtime(
        tmp_path, env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_usage_rollup_recovery import run_phase\n"
        "print('RUNTIME_RESULT=' + json.dumps(asyncio.run(run_phase('legacy_sqlite_text_cutoff'))))",
    )
    assert result == [[["2026-04-01", 1, 3], ["2026-04-02", 1, 1000]]] * 2


@pytest.mark.postgres
def test_prune_snapshot_preserves_concurrent_writes(pg_temp_db, tmp_path):
    env = _runtime_env(tmp_path, str(pg_temp_db["dsn"]), backend="postgresql")
    result = _run_runtime(
        tmp_path, env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_usage_rollup_recovery import run_phase\n"
        "print('RUNTIME_RESULT=' + json.dumps(asyncio.run(run_phase('postgres_prune_snapshot'))))",
    )
    assert result == [1, [7, 99], [["2026-04-01", 1, 5]]]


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
