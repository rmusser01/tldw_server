"""Exercise flush ownership, rollback and fallback replay against pooled SQLite writers."""

import asyncio
import sqlite3
import threading
from contextlib import closing

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType, AuditShutdownError, UnifiedAuditService
from tldw_Server_API.app.core.AuthNZ.audit_integrity import verify_audit_chain


@pytest_asyncio.fixture
async def audit(tmp_path):
    service = UnifiedAuditService(
        db_path=str(tmp_path / "audit.db"),
        storage_mode="per_user",
        buffer_size=5,
        enable_pii_detection=False,
        enable_risk_scoring=False,
        inline_io=False,
    )
    await service.initialize(start_background_tasks=False)
    try:
        yield service
    finally:
        await service.stop()


async def submit(service, count):
    return [await service.log_event(AuditEventType.DATA_READ, action="read") for _ in range(count)]


def assert_committed(service, event_ids):
    with closing(sqlite3.connect(service.db_path)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT event_id, action, context_user_id AS user_id, timestamp, event_type AS detail, chain_hash "
            "FROM audit_events ORDER BY rowid"
        ).fetchall()
        assert sorted(row["event_id"] for row in rows) == sorted(event_ids)
        assert db.execute("SELECT SUM(total_events) FROM audit_daily_stats").fetchone()[0] == len(event_ids)
        assert verify_audit_chain([dict(row) for row in rows])["valid"]


@pytest.mark.asyncio
async def test_burst_has_one_owned_flush_and_stop_waits_for_it(audit, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    update = audit._update_daily_stats

    async def blocked(db, events):
        entered.set()
        await release.wait()
        await update(db, events)

    with monkeypatch.context() as patch:
        patch.setattr(audit, "_update_daily_stats", blocked)
        prior = asyncio.all_tasks()
        event_ids = await submit(audit, 100)
        workers = asyncio.all_tasks() - prior
        stopping = asyncio.create_task(audit.stop())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert len(workers) == 1
            assert not stopping.done()
            event_ids += await submit(audit, 7)
        finally:
            release.set()
            await asyncio.wait_for(stopping, 10)
    assert_committed(audit, event_ids)


@pytest.mark.asyncio
async def test_stop_commits_events_accepted_during_its_final_flush(audit, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    update = audit._update_daily_stats

    async def blocked(db, events):
        entered.set()
        await release.wait()
        await update(db, events)

    event_ids = await submit(audit, 1)
    with monkeypatch.context() as patch:
        patch.setattr(audit, "_update_daily_stats", blocked)
        stopping = asyncio.create_task(audit.stop())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            event_ids += await submit(audit, 1)
        finally:
            release.set()
            await asyncio.wait_for(stopping, 10)
    assert_committed(audit, event_ids)
    with pytest.raises(AuditShutdownError):
        await submit(audit, 1)
    await audit.initialize(start_background_tasks=False)
    event_ids += await submit(audit, 1)
    await audit.stop()
    assert_committed(audit, event_ids)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cancel", "spill_unavailable"])
async def test_interrupted_flush_keeps_all_accepted_ids(audit, monkeypatch, outcome):
    entered, release = asyncio.Event(), asyncio.Event()
    writer = None

    async def blocked(db, events):
        nonlocal writer
        writer = asyncio.current_task()
        entered.set()
        await release.wait()
        raise OSError("injected statistics failure")

    def unavailable(*args):
        raise OSError("injected fallback outage")

    prior = asyncio.all_tasks()
    with monkeypatch.context() as patch:
        patch.setattr(audit, "_update_daily_stats", blocked)
        patch.setattr(audit, "_append_events_to_fallback", unavailable)
        event_ids = await submit(audit, 5)
        await asyncio.wait_for(entered.wait(), 5)
        try:
            event_ids += await submit(audit, 18)
            if outcome == "cancel":
                writer.cancel()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - prior), return_exceptions=True), 10)

    # A different SQLite connection can immediately acquire the writer lock.
    with closing(sqlite3.connect(audit.db_path, timeout=0)) as reader:
        reader.execute("BEGIN IMMEDIATE")
        assert reader.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 0
    await audit.stop()
    assert_committed(audit, event_ids)


@pytest.mark.asyncio
async def test_cancel_while_begin_is_queued_releases_the_pooled_transaction(audit):
    event_ids = await submit(audit, 1)
    pool = await audit._ensure_db_pool()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    def observe(sql):
        if sql == "BEGIN IMMEDIATE":
            loop.call_soon_threadsafe(entered.set)

    await pool.set_trace_callback(observe)
    with closing(sqlite3.connect(audit.db_path)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        write = asyncio.create_task(audit.flush())
        try:
            await asyncio.wait_for(entered.wait(), 5)
            write.cancel()
            # Deliver cancellation before SQLite's queued BEGIN can acquire the lock.
            await asyncio.sleep(0)
        finally:
            blocker.rollback()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(write, 5)
    await pool.set_trace_callback(None)
    await audit.stop()
    assert_committed(audit, event_ids)


@pytest.mark.asyncio
async def test_cancel_during_overflow_append_keeps_its_lock_until_write_finishes(audit, monkeypatch):
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    append = audit._append_events_to_fallback

    async def fail_stats(*args):
        raise OSError("injected statistics failure")

    def held_append(path, events):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("test did not release fallback write")
        append(path, events)

    prior = asyncio.all_tasks()
    with monkeypatch.context() as patch:
        patch.setattr(audit, "_update_daily_stats", fail_stats)
        patch.setattr(audit, "_append_events_to_fallback", held_append)
        event_ids = await submit(audit, 20)
        worker, = asyncio.all_tasks() - prior
        try:
            await asyncio.wait_for(entered.wait(), 5)
            worker.cancel()
            # A cancelled flush must continue owning its in-progress filesystem write.
            done, _ = await asyncio.wait([worker], timeout=0.1)
            assert not done
        finally:
            release.set()
            await asyncio.gather(worker, return_exceptions=True)
    await audit.replay_fallback_queue()
    await audit.stop()
    assert_committed(audit, event_ids)


@pytest.mark.asyncio
async def test_independent_writer_retries_replay_without_double_counting(audit, monkeypatch):
    second = UnifiedAuditService(db_path=str(audit.db_path), storage_mode="per_user", inline_io=False)
    await second.initialize(start_background_tasks=False)
    try:
        event_ids = await submit(audit, 1)
        event_ids += await submit(second, 1)
        await second._spill_events_to_fallback(list(second.event_buffer))
        await audit.flush(raise_on_failure=True)

        async def fail_stats(*args):
            raise OSError("injected replay stats failure")

        with monkeypatch.context() as patch:
            patch.setattr(second, "_update_daily_stats", fail_stats)
            assert await second.replay_fallback_queue() == 0
        with closing(sqlite3.connect(audit.db_path, timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            assert db.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 1

        await asyncio.gather(second.replay_fallback_queue(), second.flush(raise_on_failure=True))
        assert await second.replay_fallback_queue() == 0
        event_ids += await submit(audit, 1)
        await audit.stop()
    finally:
        await second.stop()
    assert_committed(audit, event_ids)
