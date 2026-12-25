"""Daily migration must preserve the legacy token charge through retries and cutover."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import LedgerEntry, ResourceDailyLedger
from tldw_Server_API.app.core.Usage import usage_tracker as tracker

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
START = datetime(2026, 10, 3, 23, 59, 59, tzinfo=timezone.utc)


class _Clock(datetime):
    """Advance the request clock without changing ledger timestamp conversion."""

    instant = START

    @classmethod
    def now(cls, tz=None) -> datetime:
        return cls.instant.astimezone(tz)


@pytest_asyncio.fixture
async def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ResourceDailyLedger]:
    """Seed nine legacy tokens and a partial charge for the same user."""
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'auth.db'}"})
    pool = DatabasePool(settings)
    store = ResourceDailyLedger(pool)
    monkeypatch.setattr(tracker, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(tracker, "_tokens_daily_ledger", store)
    monkeypatch.setattr(tracker, "datetime", _Clock)
    monkeypatch.setattr(_Clock, "instant", START)
    monkeypatch.setattr(tracker, "_token_backfills", tracker._TokenBackfillCache())
    try:
        await store.initialize()
        for ts, amount in [(START, 9), (START + timedelta(seconds=1), 4)]:
            await pool.execute(
                "INSERT INTO llm_usage_log (ts, user_id, key_id, total_tokens) VALUES (?, 7, 12, ?)",
                ts.isoformat(),
                amount,
            )
        await store.add(LedgerEntry("user", "7", "tokens", 2, "existing", START))
        yield store
    finally:
        await pool.close()


async def _backfill(day: str | None = None) -> None:
    await tracker.backfill_legacy_tokens_to_ledger(entity_scope="user", entity_value="7", day_utc=day)


async def _assert_recovered_cap(ledger: ResourceDailyLedger) -> None:
    """Check the partial charge, then the durable balance and real admission decision."""
    day = START.date().isoformat()
    assert not tracker._token_backfills.completed
    assert await ledger.total_for_day("user", "7", "tokens", day) == 2
    await _backfill()
    await _backfill()
    assert await ledger.total_for_day("user", "7", "tokens", day) == 9
    denied = await ledger.consume_if_within_cap(LedgerEntry("user", "7", "tokens", 2, "new", START), daily_cap=10)
    assert not denied.allowed and denied.used == 9


@pytest.mark.parametrize("source", ["summary", "total"])
async def test_retry_restores_actual_cap_headroom(ledger: ResourceDailyLedger, source: str) -> None:
    """Force an actual SQLite SUM overflow in only the selected reader."""
    maximum = 2**63 - 1
    if source == "summary":
        await ledger.db_pool.execute(
            "INSERT INTO llm_usage_log (ts, user_id, total_tokens) VALUES (?, 7, ?)", START.isoformat(), maximum
        )
        restore = "DELETE FROM llm_usage_log WHERE user_id = 7 AND total_tokens = ?"
    else:
        await ledger.add(LedgerEntry("user", "7", "tokens", maximum, "overflow", START))
        restore = "DELETE FROM resource_daily_ledger WHERE op_id = 'overflow' AND units = ?"
    try:
        await _backfill()
    finally:
        await ledger.db_pool.execute(restore, maximum)
    await _assert_recovered_cap(ledger)


async def test_retry_after_failed_write(ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lose the write only after both real daily totals have been read."""
    with monkeypatch.context() as patch:
        patch.setattr(ledger.db_pool, "execute", AsyncMock(side_effect=OSError("failed commit")))
        await _backfill()
    await _assert_recovered_cap(ledger)


async def test_retry_after_unavailable_ledger(ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """An absent optional ledger cannot mark migration complete."""
    with monkeypatch.context() as patch:
        patch.setattr(tracker, "_get_tokens_daily_ledger", AsyncMock(return_value=None))
        await _backfill()
    await _assert_recovered_cap(ledger)


async def test_retry_after_authnz_transaction_error(
    ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The AuthNZ failure type must also leave admission retryable."""
    with monkeypatch.context() as patch:
        patch.setattr(ledger, "total_for_day", AsyncMock(side_effect=TransactionError("read")))
        await _backfill()
    await _assert_recovered_cap(ledger)


async def test_retry_after_cancelled_charge(ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancel the actual request task before the charge reaches storage."""
    entered = asyncio.Event()
    release = asyncio.Event()
    add = ledger.add

    async def blocked_charge(entry: LedgerEntry) -> bool:
        entered.set()
        await release.wait()
        return await add(entry)

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "add", blocked_charge)
        request = asyncio.create_task(_backfill())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        finally:
            release.set()
            await asyncio.gather(request, return_exceptions=True)
    await _assert_recovered_cap(ledger)


async def test_concurrent_historical_backfill_and_eviction(ledger: ResourceDailyLedger) -> None:
    """The stable operation identity protects the charge even after local eviction."""
    day = START.date().isoformat()
    _Clock.instant = START + timedelta(days=30)
    await asyncio.gather(*(_backfill(day) for _ in range(6)))
    assert await ledger.total_for_day("user", "7", "tokens", day) == 9
    tracker._token_backfills.completed.clear()
    # Simulate later log growth without a shadow charge. Replaying the original
    # migration must never create a second seed operation for this day.
    await ledger.db_pool.execute("UPDATE llm_usage_log SET total_tokens = 99 WHERE user_id = 7")
    await _backfill(day)
    assert await ledger.total_for_day("user", "7", "tokens", day) == 9
    assert await ledger.total_for_day("user", "7", "tokens", _Clock.instant.date().isoformat()) == 0


async def test_utc_rollover_during_migration(ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """A live request crossing midnight needs the new day's usage before admission."""
    add = ledger.add

    async def midnight(entry: LedgerEntry) -> bool:
        _Clock.instant = START + timedelta(seconds=1)
        return await add(entry)

    monkeypatch.setattr(ledger, "add", midnight)
    await tracker.backfill_legacy_tokens_to_ledger(entity_scope="api_key", entity_value="12")
    assert await ledger.total_for_day("api_key", "12", "tokens", "2026-10-03") == 9
    assert await ledger.total_for_day("api_key", "12", "tokens", "2026-10-04") == 4
    assert len(tracker._token_backfills.completed) == 1


async def test_invalid_date_cannot_charge_today(ledger: ResourceDailyLedger) -> None:
    await _backfill("not-a-date")
    assert await ledger.total_for_day("user", "7", "tokens", START.date().isoformat()) == 2


async def test_success_cache_is_bounded_and_keeps_hot_entries(
    ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracker, "_token_backfills", tracker._TokenBackfillCache(limit=2))
    read = AsyncMock(wraps=ledger.total_for_day)
    monkeypatch.setattr(ledger, "total_for_day", read)
    for value in ["1", "2", "1", "3", "1"]:
        await tracker.backfill_legacy_tokens_to_ledger(entity_scope="user", entity_value=value)
    assert read.await_count == 3
    assert len(tracker._token_backfills.completed) <= 2


async def test_commit_acknowledgement_failure_rechecks_durable_charge(
    ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A connection failure after commit must neither poison the cache nor charge twice."""
    add = ledger.add

    async def committed(entry: LedgerEntry) -> bool:
        await add(entry)
        raise TransactionError("connection cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(ledger, "add", committed)
        await _backfill()
    assert not tracker._token_backfills.completed
    await _backfill()
    assert len(tracker._token_backfills.completed) == 1
    assert await ledger.total_for_day("user", "7", "tokens", START.date().isoformat()) == 9


async def test_rollover_retry_is_bounded(ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unstable system clock cannot keep an admission retrying indefinitely."""
    await ledger.db_pool.execute(
        "INSERT INTO llm_usage_log (ts, user_id, total_tokens) VALUES (?, 7, 6)",
        (START + timedelta(days=2)).isoformat(),
    )
    total = ledger.total_for_day
    days = []

    async def advance(**kwargs):
        days.append(kwargs["day_utc"])
        if len(days) <= 2:
            _Clock.instant += timedelta(days=1)
        return await total(**kwargs)

    monkeypatch.setattr(ledger, "total_for_day", advance)
    await _backfill()
    assert days == ["2026-10-03", "2026-10-04"]
    assert await total("user", "7", "tokens", "2026-10-03") == 9
    assert await total("user", "7", "tokens", "2026-10-04") == 4
    assert await total("user", "7", "tokens", "2026-10-05") == 0
    await _backfill()
    assert await total("user", "7", "tokens", "2026-10-05") == 6
