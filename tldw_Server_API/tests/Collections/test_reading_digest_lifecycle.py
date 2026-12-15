"""Reading digest resource lifetimes, including workers still active at stop."""

import asyncio
from collections import Counter
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.services import reading_digest_scheduler as digests


@pytest.fixture
def owners(tmp_path, monkeypatch):
    """Track actual per-owner SQLite leases without replacing backend behavior."""
    directory = tmp_path / "owners"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(directory))
    monkeypatch.setitem(digests.core_settings, "USER_DB_BASE_DIR", str(directory))
    monkeypatch.setitem(digests.core_settings, "SINGLE_USER_FIXED_ID", 1)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("READING_DIGEST_SCHEDULER_RESCAN_SEC", "3600")
    for owner in (1, 22):
        with CollectionsDatabase.for_user(owner) as db:
            db.create_reading_digest_schedule(
                id=f"d-{owner}",
                tenant_id="work",
                name="Digest",
                cron="0 0 1 1 *",
                timezone="UTC",
                enabled=True,
                require_online=False,
                filters={},
                template_id=None,
                template_name=None,
                format="md",
                retention_days=7,
            )
    opened = []
    closed = Counter()
    open_store = CollectionsDatabase.for_user
    close_store = CollectionsDatabase.close

    def observe_open(user_id):
        db = open_store(user_id)
        opened.append(db)
        return db

    def observe_close(db):
        closed[db] += 1
        close_store(db)

    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(observe_open))
    monkeypatch.setattr(CollectionsDatabase, "close", observe_close)
    try:
        yield digests._ReadingDigestScheduler(), opened, closed
    finally:
        for db in opened:
            close_store(db)


@pytest.mark.asyncio
async def test_restart_releases_each_owner_once_after_run_and_delete(owners):
    scheduler, opened, closed = owners
    await scheduler.start()
    try:
        assert {db.user_id for db in opened} == {"1", "22"}
        await scheduler._run_schedule("d-1", 1)
        assert scheduler.delete("d-1", user_id=1)
    finally:
        await scheduler.stop()
        await scheduler.stop()
    assert closed == Counter(opened)
    assert not any(db._owns_backend for db in opened)
    assert ("1", "d-1") not in digests._READING_DIGEST_RUN_LOCKS
    previous = set(opened)
    await scheduler.start()
    try:
        assert set(opened) - previous
        assert {job.args[0] for job in scheduler._aps.get_jobs()} == {"d-22"}
    finally:
        await scheduler.stop()
    assert closed == Counter(opened)


@pytest.mark.asyncio
async def test_stopping_during_read_releases_other_owners_then_the_reader(owners, monkeypatch):
    scheduler, opened, closed = owners
    monkeypatch.setenv("READING_DIGEST_SCHEDULER_RESCAN_SEC", "0")
    await scheduler.start()
    db = next(db for db in opened if db.user_id == "22")
    entered, release, finished = Event(), Event(), Event()
    original = db.list_enabled_reading_digest_schedules_page
    close = db.close

    def blocked(**kwargs):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("storage read timed out")
        return original(**kwargs)

    def notify():
        close()
        finished.set()

    monkeypatch.setattr(db, "list_enabled_reading_digest_schedules_page", blocked)
    monkeypatch.setattr(db, "close", notify)
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        await asyncio.wait_for(scheduler.stop(), 1)
        assert db._owns_backend and db not in closed
        assert {store.user_id for store in closed} == {"1"}
    finally:
        release.set()
        await scheduler.stop()
    assert await asyncio.to_thread(finished.wait, 5)
    assert closed == Counter(opened)


@pytest.mark.asyncio
async def test_waiters_keep_one_lock_across_cancellation_and_handoff(owners, monkeypatch):
    scheduler, _, _ = owners
    other = digests._ReadingDigestScheduler()
    entered = asyncio.Queue()
    resume = asyncio.Event()

    async def gated(schedule_id, user_id):
        entered.put_nowait(asyncio.current_task())
        await resume.wait()

    monkeypatch.setattr(scheduler, "_run_schedule_locked", gated)
    monkeypatch.setattr(other, "_run_schedule_locked", gated)
    first = asyncio.create_task(scheduler._run_schedule("queued", 22))
    assert await asyncio.wait_for(entered.get(), 2) is first
    second = asyncio.create_task(other._run_schedule("queued", 22))
    cancelled = asyncio.create_task(scheduler._run_schedule("queued", 22))
    await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    last = asyncio.create_task(scheduler._run_schedule("queued", 22))
    await asyncio.sleep(0)
    try:
        assert entered.empty()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await asyncio.wait_for(entered.get(), 2) is second
        assert entered.empty()
    finally:
        resume.set()
        await asyncio.gather(second, last)
    assert entered.get_nowait() is last
    assert ("22", "queued") not in digests._READING_DIGEST_RUN_LOCKS


@pytest.mark.asyncio
async def test_disabled_scheduler_routes_do_not_depend_on_a_lifespan_stop(owners):
    scheduler, opened, closed = owners
    assert scheduler.get("d-1", user_id=1).user_id == "1"
    assert scheduler.list(tenant_id="work", user_id="22")[0].id == "d-22"
    assert closed == Counter(opened)


@pytest.mark.asyncio
async def test_cancelled_start_does_not_publish_a_late_open_into_restart(owners, monkeypatch):
    scheduler, opened, closed = owners
    original = CollectionsDatabase.for_user
    entered, release, finished = Event(), Event(), Event()

    def held_open(user_id):
        db = original(user_id)
        if user_id == 22 and not entered.is_set():
            close = db.close

            def notify():
                close()
                finished.set()

            monkeypatch.setattr(db, "close", notify)
            entered.set()
            if not release.wait(10):
                raise TimeoutError("database open timed out")
        return db

    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(held_open))
    start = asyncio.create_task(scheduler.start())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        previous = set(opened)
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(start, 1)
        assert {db.user_id for db in closed} == {"1"}
        await scheduler.start()
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        assert set(closed) == previous
        assert scheduler.get("d-22", user_id=22).user_id == "22"
    finally:
        release.set()
        await scheduler.stop()
    assert closed == Counter(opened)


@pytest.mark.asyncio
async def test_idle_storage_teardown_is_off_the_event_loop(owners, monkeypatch):
    from threading import get_ident

    scheduler, opened, _ = owners
    await scheduler.start()
    loop_thread = get_ident()
    close_threads = []
    close = CollectionsDatabase.close

    def record(db):
        close_threads.append(get_ident())
        close(db)

    monkeypatch.setattr(CollectionsDatabase, "close", record)
    await scheduler.stop()
    assert len(close_threads) == len(opened) and loop_thread not in close_threads


@pytest.mark.asyncio
async def test_stop_releases_leases_if_timers_already_stopped(owners):
    scheduler, opened, closed = owners
    await scheduler.start()
    scheduler._aps.shutdown(wait=False)
    await asyncio.sleep(0)
    await scheduler.stop()
    assert closed == Counter(opened)
