import asyncio
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import LedgerEntry, ResourceDailyLedger


@pytest.mark.asyncio
async def test_daily_ledger_insert_and_idempotency(tmp_path, monkeypatch):
    # Point AuthNZ DB to a temporary SQLite file
    db_path = tmp_path / "users_test.db"
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    await reset_db_pool()
    pool = await get_db_pool()

    ledger = ResourceDailyLedger(db_pool=pool)
    await ledger.initialize()

    now = datetime.now(timezone.utc)
    e = LedgerEntry(
        entity_scope="user",
        entity_value="u123",
        category="minutes",
        units=5,
        op_id="op-1",
        occurred_at=now,
    )
    inserted = await ledger.add(e)
    assert inserted is True

    # Idempotent on same op_id
    inserted2 = await ledger.add(e)
    assert inserted2 is False

    # Sum for the day matches units
    total = await ledger.total_for_day("user", "u123", "minutes")
    assert total == 5

    # Different op_id accumulates
    e2 = LedgerEntry(
        entity_scope="user",
        entity_value="u123",
        category="minutes",
        units=7,
        op_id="op-2",
        occurred_at=now,
    )
    await ledger.add(e2)
    total2 = await ledger.total_for_day("user", "u123", "minutes")
    assert total2 == 12

    # Remaining helper
    remaining0 = await ledger.remaining_for_day("user", "u123", "minutes", daily_cap=10)
    assert remaining0 == 0
    remaining8 = await ledger.remaining_for_day("user", "u123", "minutes", daily_cap=20)
    assert remaining8 == 8

    # Peek range across two days
    # Add an entry for yesterday
    from datetime import timedelta
    yday = now - timedelta(days=1)
    e3 = LedgerEntry(
        entity_scope="user",
        entity_value="u123",
        category="minutes",
        units=3,
        op_id="op-3",
        occurred_at=yday,
    )
    await ledger.add(e3)
    start_day = yday.astimezone(timezone.utc).strftime("%Y-%m-%d")
    end_day = now.astimezone(timezone.utc).strftime("%Y-%m-%d")
    peek = await ledger.peek_range("user", "u123", "minutes", start_day, end_day)
    assert isinstance(peek, dict)
    assert peek.get("total") == 15  # 3 (yday) + 12 (today)
    days = {d["day_utc"]: d["units"] for d in peek.get("days", [])}
    assert days.get(start_day) == 3
    assert days.get(end_day) == 12


@pytest.mark.asyncio
async def test_sqlite_daily_ledger_retries_the_same_charge_across_two_clients(tmp_path, monkeypatch):
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'ledger.db'}"})
    first_pool, retry_pool = DatabasePool(settings), DatabasePool(settings)
    first, retry = ResourceDailyLedger(first_pool), ResourceDailyLedger(retry_pool)
    entry = LedgerEntry("user", "42", "minutes", 5, "same-op", datetime.now(timezone.utc))
    both_ready = asyncio.Barrier(2)
    first_committed = asyncio.Event()
    execute = DatabasePool.execute

    async def ordered_insert(pool, query, *args):
        if not query.lstrip().startswith("INSERT INTO resource_daily_ledger"):
            return await execute(pool, query, *args)
        await both_ready.wait()
        if pool is retry_pool:
            await first_committed.wait()
        try:
            return await execute(pool, query, *args)
        finally:
            if pool is first_pool:
                first_committed.set()

    try:
        await first.initialize()
        await retry.initialize()
        with monkeypatch.context() as patch:
            patch.setattr(DatabasePool, "execute", ordered_insert)
            outcomes = await asyncio.wait_for(
                asyncio.gather(first.add(entry), retry.add(replace(entry, units=50))),
                timeout=10,
            )
        assert outcomes == [True, False]
        assert await first_pool.fetchval("SELECT COUNT(*) FROM resource_daily_ledger") == 1
        assert await retry.add(replace(entry, op_id="another-op", units=7))
        assert await first.total_for_day("user", "42", "minutes", day_utc=entry.occurred_at.date().isoformat()) == 12

        await first_pool.execute("CREATE UNIQUE INDEX independently_unique_units ON resource_daily_ledger(units)")
        with pytest.raises(sqlite3.IntegrityError, match="resource_daily_ledger.units"):
            await retry.add(replace(entry, op_id="different-op"))
    finally:
        await first_pool.close()
        await retry_pool.close()


@pytest.mark.asyncio
async def test_daily_ledger_consume_if_within_cap_serializes_concurrent_writers(tmp_path, monkeypatch):
    db_path = tmp_path / "users_daily_cap_atomic.db"
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    await reset_db_pool()
    pool = await get_db_pool()

    ledger = ResourceDailyLedger(db_pool=pool)
    await ledger.initialize()
    now = datetime.now(timezone.utc)

    async def consume(op_id: str):
        return await ledger.consume_if_within_cap(
            LedgerEntry(
                entity_scope="user",
                entity_value="u-atomic",
                category="tokens",
                units=1,
                op_id=op_id,
                occurred_at=now,
            ),
            daily_cap=1,
        )

    first, second = await asyncio.gather(consume("atomic-1"), consume("atomic-2"))

    assert [first.allowed, second.allowed].count(True) == 1
    assert [first.allowed, second.allowed].count(False) == 1
    assert await ledger.total_for_day("user", "u-atomic", "tokens") == 1
