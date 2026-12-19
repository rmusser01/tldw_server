"""Exercise HTTP latency reporting through both native rollup stores."""

from datetime import date, datetime

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env


async def reported_means():
    """Return only observed aggregates from a fresh application database."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.services.admin_usage_service import fetch_usage_top

    await setup_database()
    await bootstrap_single_user_profile()
    pool = await get_db_pool()
    repo = AuthnzUsageRepo(pool)
    owner = get_settings().SINGLE_USER_FIXED_ID

    async def top(start=None, end=None):
        async with pool.transaction() as conn:
            rows = await fetch_usage_top(conn, start=start, end=end, limit=1, metric="requests", org_ids=None)
        return [int(rows[0]["requests"]), rows[0]["latency_avg_ms"]]

    async def add(day, timings):
        stamp = datetime(2026, 4, day, 12)
        for ms in timings:
            await pool.execute(
                "INSERT INTO usage_log (ts, user_id, status, bytes, latency_ms) VALUES (?, ?, 200, 1, ?)",
                stamp if pool.pool else stamp.isoformat(),
                owner,
                ms,
            )
        await repo.aggregate_usage_daily_for_day(day=stamp.date(), today=date(2026, 4, 10))

    async def refresh():
        await repo.refresh_daily_rollups(today=date(2026, 4, 10), scan_from=None, retention_days=30, llm=False)

    async def sample_counts():
        rows = await pool.fetchall("SELECT latency_samples FROM usage_daily ORDER BY day")
        return [row["latency_samples"] for row in rows]

    try:
        await add(1, [100])
        await add(2, [0] * 99)
        results = [await top()]
        await add(1, [None, None])
        await add(3, [None])
        results.extend([await top(), await top("2026-04-01", "2026-04-01"), await top("2026-04-03")])

        # A pre-upgrade summary may have every request but no observation count.
        # A regular worker refresh can recover the count while the logs are intact.
        await pool.execute("UPDATE usage_daily SET latency_samples = NULL")
        await refresh()
        repaired_mean = await top()
        repaired_counts = await sample_counts()

        # A partial day and a snapshot larger than the retained source must stay untouched.
        await pool.execute("UPDATE usage_daily SET latency_samples = NULL")
        await pool.execute("UPDATE usage_daily SET requests = 100 WHERE latency_avg_ms = 0")
        await pool.execute("UPDATE usage_rollup_retention SET partial_through = '2026-04-01'")
        await refresh()
        protected_counts = await sample_counts()
        await pool.execute("UPDATE usage_daily SET requests = 99 WHERE latency_avg_ms = 0")

        # An upgraded historical row has a mean but no retained sample count.
        await pool.execute("UPDATE usage_daily SET latency_samples = NULL, requests = 1 WHERE latency_avg_ms = 100")
        results.append(await top())
        await pool.execute("ALTER TABLE usage_daily DROP COLUMN latency_samples")
        results.append(await top())
        await pool.execute("ALTER TABLE usage_daily DROP COLUMN bytes_in_total")
        results.append(await top())
        await add(4, [1, 2])
        await refresh()
        results.append(await top("2026-04-04"))
        await pool.execute("UPDATE usage_daily SET requests = 0")
        results.append(await top())
        return results, repaired_mean, repaired_counts, protected_counts
    finally:
        await reset_db_pool()


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def test_latency_uses_only_observed_samples_across_days(backend, request, tmp_path):
    url = (
        str(request.getfixturevalue("pg_temp_db")["dsn"])
        if backend == "postgresql"
        else f"sqlite:///{tmp_path}/users.db"
    )
    env = _runtime_env(tmp_path, url, backend=backend)
    env.update(USAGE_LOG_ENABLED="true", SINGLE_USER_FIXED_ID="1055")
    values, repaired_mean, repaired_counts, protected_counts = _run_runtime(
        tmp_path,
        env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_admin_usage_latency import reported_means\n"
        "print('RUNTIME_RESULT=' + json.dumps(asyncio.run(reported_means())))",
    )
    assert values == [[100, 1], [103, 1], [3, 100], [1, None], [101, 1], [101, 1], [101, 1], [2, 1.5], [0, None]]
    assert repaired_mean == [103, 1]
    assert repaired_counts == [1, 99, 0]
    assert protected_counts == [None, None, 0]
