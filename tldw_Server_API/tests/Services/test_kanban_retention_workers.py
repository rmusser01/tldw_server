"""Exercise lifecycle-owned retention against real per-user Kanban stores."""

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.config import config_without_storage_initialization, settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.services import kanban_activity_cleanup_service as cleanup
from tldw_Server_API.app.services import kanban_purge_service as purge
from tldw_Server_API.app.services.startup_maintenance_schedulers import provide_maintenance_scheduler_worker_specs

pytestmark = pytest.mark.asyncio


@pytest.fixture(params=["cleanup", "purge"])
def worker(request, tmp_path, monkeypatch):
    base = tmp_path / "owners"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    # setitem first reads the lazy mapping. It must not provision the root
    # before the worker under test gets a chance to discover it.
    with config_without_storage_initialization():
        monkeypatch.setitem(settings, "USER_DB_BASE_DIR", str(base))
        monkeypatch.setitem(settings, "SINGLE_USER_FIXED_ID", 21)
    is_cleanup = request.param == "cleanup"
    flag = "KANBAN_ACTIVITY_CLEANUP" if is_cleanup else "KANBAN_PURGE"
    monkeypatch.setenv(flag + "_ENABLED", "true")
    monkeypatch.setenv(flag + "_INTERVAL_SEC", "60")
    monkeypatch.setenv("KANBAN_PURGE_GRACE_DAYS", "15")
    service = cleanup if is_cleanup else purge
    name = "kanban_activity_cleanup_scheduler" if is_cleanup else "kanban_purge_scheduler"
    spec = next(s for s in provide_maintenance_scheduler_worker_specs() if s.name == name)
    ticks, waiting = asyncio.Queue(), asyncio.Queue()

    async def controlled_sleep(seconds):
        waiting.put_nowait(seconds)
        await ticks.get()

    monkeypatch.setattr(service, "asyncio", SimpleNamespace(sleep=controlled_sleep, create_task=asyncio.create_task))
    return SimpleNamespace(base=base, service=service, spec=spec, ticks=ticks, waiting=waiting,
                           method="cleanup_old_activities" if is_cleanup else "purge_deleted_items", cleanup=is_cleanup)


def seed(owner):
    path = DatabasePaths.get_kanban_db_path(owner)
    db = KanbanDB(str(path), str(owner))
    try:
        old = db.create_board(name="old", client_id="fixture-old", activity_retention_days=7)
        keep = db.create_board(name="keep", client_id="fixture-keep", activity_retention_days=60)
        for board in [old, keep]:
            db.log_activity(board_id=board["id"], action_type="update", entity_type="card", entity_id=1)
            db.delete_board(board["id"])
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("UPDATE kanban_activities SET created_at=datetime('now','-10 days')")
            conn.execute("UPDATE kanban_boards SET deleted_at=datetime('now','-16 days') WHERE id=?", (old["id"],))
            conn.commit()
    finally:
        db.close()
    return path


def counts(path, is_cleanup):
    with closing(sqlite3.connect(path)) as conn:
        if is_cleanup:
            return [
                conn.execute("SELECT COUNT(*) FROM kanban_activities a JOIN kanban_boards b ON b.id=a.board_id "
                             "WHERE b.name=? AND a.action_type='update'", (name,)).fetchone()[0]
                for name in ("old", "keep")
            ]
        return [conn.execute("SELECT COUNT(*) FROM kanban_boards WHERE name=?", (name,)).fetchone()[0]
                for name in ("old", "keep")]


async def test_retain_only_existing_stores_and_retry_a_damaged_owner(worker, monkeypatch):
    loop_thread = threading.get_ident()
    opening, schema_calls = [], []
    connect = KanbanDB._connect
    ensure = KanbanDB._ensure_schema

    def ensure_schema(db):
        schema_calls.append(db.db_path)
        return ensure(db)

    def record(db):
        opening.append((db.db_path, threading.get_ident()))
        return connect(db)

    healthy = seed(23)
    corrupt = DatabasePaths.get_kanban_db_path(21)
    corrupt.write_bytes(b"fixture: temporarily unavailable store")
    unused = worker.base / "22"
    unused.mkdir()
    discovery_threads = []
    resolve = DatabasePaths.resolve_user_db_base_dir

    def observe(**kwargs):
        discovery_threads.append(threading.get_ident())
        return resolve(**kwargs)

    monkeypatch.setattr(DatabasePaths, "resolve_user_db_base_dir", observe)
    monkeypatch.setattr(KanbanDB, "_connect", record)
    monkeypatch.setattr(KanbanDB, "_ensure_schema", ensure_schema)
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(worker.waiting.get(), 2)
        assert counts(healthy, worker.cleanup) == [0, 1]  # nosec B101
        assert list(unused.iterdir()) == []  # nosec B101
        assert not schema_calls  # nosec B101
        assert discovery_threads and loop_thread not in discovery_threads  # nosec B101
        assert all(t != loop_thread for _, t in opening)  # nosec B101
        corrupt.unlink()
        recovered = seed(21)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(worker.waiting.get(), 2)
        assert counts(recovered, worker.cleanup) == [0, 1]  # nosec B101
    finally:
        stop.set()
        await asyncio.wait_for(owner, 3)


async def test_missing_root_stays_absent(worker):
    assert not worker.base.exists()  # nosec B101 -- pytest fixture precondition.
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(worker.waiting.get(), 2)
        assert not worker.base.exists()  # nosec B101
    finally:
        stop.set()
        await asyncio.wait_for(owner, 3)


async def test_store_removed_after_discovery_is_not_recreated(worker, monkeypatch):
    path = seed(21)
    original = KanbanDB._connect
    called = False

    def delete_before_open(db):
        nonlocal called
        if not called:
            called = True
            path.unlink()
        return original(db)

    monkeypatch.setattr(KanbanDB, "_connect", delete_before_open)
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(worker.waiting.get(), 2)
        assert called and not path.exists()  # nosec B101
    finally:
        stop.set()
        await asyncio.wait_for(owner, 3)


async def test_stop_joins_active_retention_before_visiting_another_owner(worker, monkeypatch):
    first, later = seed(21), seed(22)
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    original = getattr(KanbanDB, worker.method)
    visits = []

    def hold(db, *args, **kwargs):
        visits.append(db.db_path)
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(1):
            raise RuntimeError("release deadline elapsed")
        return original(db, *args, **kwargs)

    monkeypatch.setattr(KanbanDB, worker.method, hold)
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(entered.wait(), 3)
        stop.set()
        done, _ = await asyncio.wait([owner], timeout=0.03)
        assert not done and visits == [str(first)]  # nosec B101
        # The lifecycle engine also cancels its outer task when the graceful
        # timeout expires. The inner SQLite writer must still be joined.
        owner.cancel()
        done, _ = await asyncio.wait([owner], timeout=0.03)
        assert not done  # nosec B101
    finally:
        stop.set()
        release.set()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(owner, 3)
    assert counts(first, worker.cleanup) == [0, 1]  # nosec B101
    assert counts(later, worker.cleanup) == [1, 1]  # nosec B101


async def test_stop_during_discovery_never_starts_a_store_write(worker, monkeypatch):
    path = seed(21)
    original = worker.service._enumerate_user_ids
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    visits = []

    def held_inventory():
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(3):
            raise RuntimeError("release deadline elapsed")
        return original()

    def unexpected_work(*args, **kwargs):
        visits.append(True)
        raise AssertionError("owner started after shutdown")

    monkeypatch.setattr(worker.service, "_enumerate_user_ids", held_inventory)
    monkeypatch.setattr(KanbanDB, worker.method, unexpected_work)
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(entered.wait(), 2)
        stop.set()
        done, _ = await asyncio.wait([owner], timeout=0.03)
        assert not done  # nosec B101
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(owner, 3)
    assert not visits and counts(path, worker.cleanup) == [1, 1]  # nosec B101


async def test_stop_cancels_queued_sweep_behind_unrelated_work(worker, monkeypatch):
    loop = asyncio.get_running_loop()
    submit = loop.run_in_executor
    submitted, release = asyncio.Event(), threading.Event()
    discovered = []
    monkeypatch.setattr(worker.service, "_enumerate_user_ids", lambda: discovered.append(True) or [])
    with ThreadPoolExecutor(max_workers=1) as executor:
        blocker = submit(executor, release.wait, 3)

        def submit_sweep(pool, callback, *args):
            future = submit(executor, callback, *args)
            submitted.set()
            return future

        monkeypatch.setattr(loop, "run_in_executor", submit_sweep)
        stop = asyncio.Event()
        owner = asyncio.create_task(worker.spec.factory(None, stop))
        try:
            await asyncio.wait_for(worker.waiting.get(), 2)
            worker.ticks.put_nowait(True)
            await asyncio.wait_for(submitted.wait(), 2)
            stop.set()
            finished, _ = await asyncio.wait([owner], timeout=0.2)
            assert finished and not blocker.done()  # nosec B101
        finally:
            release.set()
            stop.set()
            await blocker
            await asyncio.wait_for(owner, 2)
    assert not discovered  # nosec B101


@pytest.mark.parametrize("worker", ["cleanup"], indirect=True)
async def test_long_board_retention_preserves_activity_while_eligible_boards_are_pruned(worker):
    first = seed(21)
    later = seed(22)
    with KanbanDB(str(first), "21") as db:
        archive = db.create_board(name="archive", client_id="archive", activity_retention_days=1_000_000)
        db.log_activity(board_id=archive["id"], action_type="update", entity_type="card", entity_id=2)
    stop = asyncio.Event()
    owner = asyncio.create_task(worker.spec.factory(None, stop))
    try:
        await asyncio.wait_for(worker.waiting.get(), 2)
        worker.ticks.put_nowait(True)
        await asyncio.wait_for(worker.waiting.get(), 2)
        assert counts(first, True) == counts(later, True) == [0, 1]  # nosec B101
    finally:
        stop.set()
        await asyncio.wait_for(owner, 3)
    with KanbanDB(str(first), "21") as db:
        assert db.cleanup_old_activities(board_id=archive["id"]) == 0  # nosec B101
    with closing(sqlite3.connect(first)) as conn:
        row = conn.execute("SELECT COUNT(*) FROM kanban_activities WHERE board_id=? AND action_type='update'",
                           (archive["id"],)).fetchone()
        assert row[0] == 1  # nosec B101


@pytest.mark.parametrize("worker", ["purge"], indirect=True)
async def test_long_purge_grace_preserves_soft_deleted_items(worker):
    path = seed(21)
    with KanbanDB(str(path), "21") as db:
        assert db.purge_deleted_items(1_000_000) == {"boards": 0, "lists": 0, "cards": 0}  # nosec B101
    assert counts(path, False) == [1, 1]  # nosec B101
