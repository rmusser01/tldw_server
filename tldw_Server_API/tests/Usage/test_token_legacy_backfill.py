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


@pytest.mark.parametrize("failure", ["unavailable", "total", "summary", "write", "cancel"])
async def test_retry_restores_actual_cap_headroom(
    ledger: ResourceDailyLedger, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Failed attempts cannot cache a partial ledger as migrated."""
    day = START.date().isoformat()
    with monkeypatch.context() as patch:
        if failure == "unavailable":
            patch.setattr(tracker, "_get_tokens_daily_ledger", AsyncMock(return_value=None))
        elif failure == "total":
            patch.setattr(ledger, "total_for_day", AsyncMock(side_effect=TransactionError("read")))
        elif failure == "summary":
            fetch = ledger.db_pool.fetchval

            async def unavailable(query, *args):
                if "llm_usage_log" in query:
                    raise OSError("temporary failure")
                return await fetch(query, *args)

            patch.setattr(ledger.db_pool, "fetchval", unavailable)
        else:
            error = asyncio.CancelledError() if failure == "cancel" else OSError("failed commit")
            patch.setattr(ledger, "add", AsyncMock(side_effect=error))
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await _backfill()
        else:
            await _backfill()
    assert await ledger.total_for_day("user", "7", "tokens", day) == 2
    await _backfill()
    await _backfill()
    assert await ledger.total_for_day("user", "7", "tokens", day) == 9
    denied = await ledger.consume_if_within_cap(LedgerEntry("user", "7", "tokens", 2, "new", START), daily_cap=10)
    assert not denied.allowed and denied.used == 9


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
