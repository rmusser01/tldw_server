import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import (
    LedgerEntry,
    ResourceDailyLedger,
)


@pytest.mark.asyncio
async def test_resource_daily_ledger_postgres_peek_range(test_db_pool):
    ledger = ResourceDailyLedger(db_pool=test_db_pool)
    await ledger.initialize()

    now = datetime.now(timezone.utc)
    yday = now - timedelta(days=1)

    # Insert entries across two days
    e1 = LedgerEntry(
        entity_scope="user",
        entity_value="u_pg",
        category="minutes",
        units=7,
        op_id="pg-op-1",
        occurred_at=now,
    )
    e2 = LedgerEntry(
        entity_scope="user",
        entity_value="u_pg",
        category="minutes",
        units=5,
        op_id="pg-op-2",
        occurred_at=yday,
    )

    await ledger.add(e1)
    await ledger.add(e2)

    start_day = yday.strftime("%Y-%m-%d")
    end_day = now.strftime("%Y-%m-%d")
    peek = await ledger.peek_range("user", "u_pg", "minutes", start_day, end_day)

    assert isinstance(peek, dict)
    assert peek.get("total") == 12
    days = {d["day_utc"]: d["units"] for d in peek.get("days", [])}
    assert days.get(start_day) == 5
    assert days.get(end_day) == 7


@pytest.mark.asyncio
async def test_postgres_evaluation_snapshot_preserves_newer_actuals_and_other_producers(test_db_pool):
    ledger = ResourceDailyLedger(test_db_pool)
    now = datetime.now(timezone.utc)
    day = now.date().isoformat()
    user = "eval-usage-test"
    await ledger.add(LedgerEntry("user", user, "tokens", 7, "chat:sample", now))
    await ledger.add(LedgerEntry("user", user, "tokens", 10, f"evals-legacy-tokens:{user}:{day}", now))
    await ledger.publish_evaluation_totals(user, day, 2, 1, 15)
    await ledger.publish_evaluation_totals(user, day, 1, 1, 100)
    await ledger.publish_evaluation_totals(user, day, 2, 1, 15)
    assert await ledger.total_for_day("user", user, "evaluations", day) == 1  # nosec B101
    assert await ledger.total_for_day("user", user, "tokens", day) == 22  # nosec B101


@pytest.mark.asyncio
async def test_postgres_draining_worker_serializes_with_snapshot_cutover(test_db_pool):
    """An uncommitted old insert and a delayed post-cutover insert both converge."""
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_resource_daily_ledger_pg

    await ensure_resource_daily_ledger_pg(test_db_pool)
    ledger = ResourceDailyLedger(test_db_pool)
    await ledger.initialize()
    now = datetime.now(timezone.utc)
    day = now.date().isoformat()
    owner = "eval-rolling-fixture"
    pending = None
    try:
        async with test_db_pool.transaction() as old:
            await old.execute(
                """INSERT INTO resource_daily_ledger (day_utc, entity_scope, entity_value, category, units, op_id)
                   VALUES ($1, 'user', $2, 'tokens', 50, $3)""",
                now.date(), owner, f"evals:{owner}:first:tokens",
            )
            old_pid = await old.fetchval("SELECT pg_backend_pid()")
            pending = asyncio.create_task(ledger.publish_evaluation_totals(owner, day, 2, 2, 70))
            # Wait until the real publisher is blocked by the still-open old
            # transaction, so the test exercises overlapping commits.
            async with asyncio.timeout(10):
                while not await old.fetchval(
                    """SELECT EXISTS (
                        SELECT 1 FROM pg_locks held JOIN pg_locks waiting
                          USING (locktype, database, classid, objid, objsubid)
                        WHERE held.pid = $1 AND held.locktype = 'advisory' AND held.granted AND NOT waiting.granted
                    )""", old_pid
                ):
                    if pending.done():
                        await pending
                        pytest.fail("snapshot published before the old transaction committed")
                    await asyncio.sleep(0.01)
    finally:
        if pending:
            await asyncio.wait_for(pending, timeout=10)
    entry = LedgerEntry("user", owner, "tokens", 10, f"evals:{owner}:late:tokens", now)
    assert not await ledger.add(entry)  # nosec B101
    assert await ledger.total_for_day("user", owner, "tokens", day) == 70  # nosec B101


@pytest.mark.asyncio
async def test_postgres_legacy_token_charge_survives_concurrent_replay(test_db_pool, monkeypatch) -> None:
    """Real PostgreSQL summaries and idempotency use the same UTC day."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Usage import usage_tracker
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    user = await ensure_test_user(test_db_pool, "pg-legacy-tokens")
    ledger = ResourceDailyLedger(test_db_pool)
    await ledger.initialize()
    monkeypatch.setattr(usage_tracker, "_tokens_daily_ledger", ledger)
    monkeypatch.setattr(usage_tracker, "get_db_pool", AsyncMock(return_value=test_db_pool))
    await test_db_pool.execute(
        """INSERT INTO llm_usage_log (ts, user_id, endpoint, operation, provider, model, status, latency_ms, total_tokens)
           VALUES ($1, $2, '/chat', 'chat', 'test', 'test', 200, 10, 12)""",
        datetime(2024, 2, 29, 23, 59, 59),
        user,
    )
    args = {"entity_scope": "user", "entity_value": str(user), "day_utc": "2024-02-29"}
    await asyncio.gather(*(usage_tracker.backfill_legacy_tokens_to_ledger(**args) for _ in range(4)))
    assert await ledger.total_for_day("user", str(user), "tokens", "2024-02-29") == 12
    assert await ledger.total_for_day("user", str(user), "tokens", "2024-03-01") == 0
