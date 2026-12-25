"""Shared ChaChaNotes work must outlive an individual request deadline."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as deps
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.DB_Management.chacha.default_character_state import DefaultCharacterState
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Utils.app_services import app_services


@pytest_asyncio.fixture
async def runtime(monkeypatch, tmp_path):
    """Isolate the real executor, task tracking and cache."""
    manager = ChaChaRuntimeManager()
    monkeypatch.setattr(app_services(), "chacha_runtime", manager)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    yield manager
    await manager.aclose()


class _SlowDatabase:
    """A deterministic factory that remains in its worker until released."""

    def __init__(self):
        self.default_character_state = DefaultCharacterState()
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed = 0
        self.calls = 0

    def open(self, *args):
        self.calls += 1
        self.started.set()
        if not self.release.wait(5):
            raise TimeoutError("The test never released the database worker")
        return self

    def close_all_connections(self):
        self.closed += 1


async def _seed_slot_freed(db):
    """The worker frees its slot just after its future settles."""
    async with asyncio.timeout(5):
        while db.default_character_state._worker is not None:
            await asyncio.sleep(0.001)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_caller_exit_never_abandons_factory(runtime, monkeypatch, cancel):
    """A retry joins the owner's original worker after timeout or caller cancellation."""
    db = _SlowDatabase()
    monkeypatch.setattr(provider, "create_and_prepare_chacha_db", db.open)
    monkeypatch.setattr(runtime, "_init_timeout", lambda: 2 if cancel else 0.05)
    first = asyncio.create_task(deps._get_or_init_db_instance(11, "11"))
    try:
        assert await asyncio.to_thread(db.started.wait, 1)
        if cancel:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            with pytest.raises(HTTPException) as caught:
                await first
            assert caught.value.status_code == 503
        monkeypatch.setattr(runtime, "_init_timeout", lambda: 2)
        retry = asyncio.create_task(deps._get_or_init_db_instance(11, "11"))
        await asyncio.sleep(0)
    finally:
        db.release.set()
    assert await retry is db
    assert db.calls == 1
    assert runtime.cached_instances() == (db,)
    assert runtime.health_snapshot()["status"] == "healthy"
    await runtime.aclose()
    assert db.closed == 1


@pytest.mark.asyncio
async def test_waiters_use_no_threads_and_abort_before_late_disposal(runtime, monkeypatch):
    """Concurrent waiters are notified by shutdown even when the worker is still busy."""
    db = _SlowDatabase()
    monkeypatch.setattr(provider, "create_and_prepare_chacha_db", db.open)
    first = asyncio.create_task(deps._get_or_init_db_instance(11, "11"))
    try:
        assert await asyncio.to_thread(db.started.wait, 1)

        def reject_thread(*args, **kwargs):
            raise AssertionError("A waiter cannot park an executor thread")

        with monkeypatch.context() as scoped:
            scoped.setattr(asyncio, "to_thread", reject_thread)
            waiters = [asyncio.create_task(deps._get_or_init_db_instance(11, "11")) for _ in range(8)]
            await asyncio.sleep(0)
        runtime.close_all()
        errors = await asyncio.gather(*waiters, return_exceptions=True)
        assert all(isinstance(e, HTTPException) and e.status_code == 503 for e in errors)
    finally:
        db.release.set()
        (result,) = await asyncio.gather(first, return_exceptions=True)
    assert isinstance(result, HTTPException) and result.status_code == 503
    await runtime.aclose()
    assert db.calls == db.closed == 1
    assert not runtime.cached_instances()


@pytest.mark.asyncio
async def test_default_rechecks_after_rename_without_loading_portraits(runtime, tmp_path: Path):
    """A supported rename invalidates the old ID and a subsequent access seeds a replacement."""
    db = CharactersRAGDB(tmp_path / "assistant.db", client_id="11")
    try:
        old_id = db.add_character_card({"name": provider.DEFAULT_CHARACTER_NAME, "image": b"portrait"})
        reads = []
        original = db.execute_query

        def observe(sql, *args, **kwargs):
            if "FROM character_cards WHERE name" in sql:
                reads.append(sql)
            return original(sql, *args, **kwargs)

        db.execute_query = observe
        for _ in range(5):
            provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        assert len(reads) == 1 and reads[0].startswith("SELECT id ")
        assert db.update_character_card(old_id, {"name": "Personal"}, expected_version=1)
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        replacement = db.get_character_card_by_name(provider.DEFAULT_CHARACTER_NAME)
        assert replacement["id"] != old_id
        assert db.get_character_card_by_id(old_id)["image"] == b"portrait"
        assert runtime.health_snapshot()["default_char_ensures"] == 2
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_seed_timeout_does_not_overlap_retry(runtime, monkeypatch):
    """A timed-out default worker stays the only writer until completion."""
    db = _SlowDatabase()

    def seed(_db):
        db.open()
        return 9

    original_wait_for = asyncio.wait_for

    async def short_deadline(awaitable, timeout):
        return await original_wait_for(awaitable, 0.05)

    monkeypatch.setattr(provider, "_ensure_default_character_owned", seed)
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(asyncio, "wait_for", short_deadline)
            provider._schedule_default_character_ensure(db, 11)
            await runtime._drain_tasks()
            assert runtime.health_snapshot()["default_char_failures"] == 1
            provider._schedule_default_character_ensure(db, 11)
            await runtime._drain_tasks()
    finally:
        db.release.set()
        await runtime._drain_futures()
    await _seed_slot_freed(db)
    assert db.calls == 1
    provider._schedule_default_character_ensure(db, 11)
    await runtime._drain_tasks()
    assert db.calls == 2
    assert runtime.health_snapshot()["default_char_ensures"] == 1


def test_warm_sqlite_probe_preserves_connection_tuning(tmp_path):
    """Check the actual pragma trace on a reused SQLite connection."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

    conn = sqlite3.connect(tmp_path / "probe.db", timeout=7)
    try:
        statements = []
        conn.set_trace_callback(statements.append)
        db = SimpleNamespace(get_connection=lambda: conn, backend_type=BackendType.SQLITE)
        assert ChaChaRuntimeManager()._probe(db)
        assert statements == ["SELECT 1"]
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 7000
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_cancel_before_observer_starts_releases_seed_after_worker(runtime, monkeypatch):
    """A cancelled observer may never enter its coroutine or execute its finally clause."""
    db = _SlowDatabase()
    monkeypatch.setattr(provider, "_ensure_default_character_owned", db.open)
    provider._schedule_default_character_ensure(db, 11)
    (observer,) = runtime._tasks
    observer.cancel()
    try:
        assert await asyncio.to_thread(db.started.wait, 1)
        await asyncio.gather(observer, return_exceptions=True)
        provider._schedule_default_character_ensure(db, 11)
    finally:
        db.release.set()
        await asyncio.to_thread(runtime.shutdown_executor, wait=True)
    assert db.calls == 1
    monkeypatch.setattr(provider, "_ensure_default_character_owned", lambda _db: 15)
    provider._schedule_default_character_ensure(db, 11)
    await runtime._drain_tasks()
    assert runtime.health_snapshot()["default_char_ensures"] == 1


@pytest.mark.asyncio
async def test_late_seed_exception_observed_and_next_attempt_recovers(runtime, monkeypatch):
    """A late error is retrieved once, and cannot turn a timed-out attempt into a success."""
    db = _SlowDatabase()

    original_finish = db.default_character_state.finish
    allow_cleanup = threading.Event()
    cleaned = threading.Event()

    def delayed_finish(worker, character_id):
        if worker.done() and character_id is None:
            # asyncio can observe completion before the worker releases the seed slot.
            allow_cleanup.wait(5)
            original_finish(worker, character_id)
            cleaned.set()
        else:
            original_finish(worker, character_id)

    monkeypatch.setattr(db.default_character_state, "finish", delayed_finish)

    def fail_after_gate(_db):
        db.open()
        raise RuntimeError("late seed failure")

    loop = asyncio.get_running_loop()
    reported = []
    handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))
    monkeypatch.setattr(provider, "_ensure_default_character_owned", fail_after_gate)
    original_wait_for = asyncio.wait_for

    async def short_deadline(awaitable, timeout):
        return await original_wait_for(awaitable, 0.05)

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(asyncio, "wait_for", short_deadline)
            provider._schedule_default_character_ensure(db, 11)
            await runtime._drain_tasks()
        db.release.set()
        await runtime._drain_futures()
        assert db.default_character_state.character_id is None
        assert not cleaned.is_set()
        allow_cleanup.set()
        assert await asyncio.to_thread(cleaned.wait, 1)
        monkeypatch.setattr(provider, "_ensure_default_character_owned", lambda _db: 13)
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        assert runtime.health_snapshot()["default_char_failures"] == 1
        assert runtime.health_snapshot()["default_char_ensures"] == 1
        assert db.default_character_state.character_id == 13
        assert not reported
    finally:
        allow_cleanup.set()
        db.release.set()
        loop.set_exception_handler(handler)


@pytest.mark.asyncio
async def test_default_retries_after_tombstone_then_explicit_restore(runtime, tmp_path):
    """Keep user tombstones reserved; retry when the name becomes available again."""
    db = CharactersRAGDB(tmp_path / "deletion.db", client_id="11")
    try:
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        card = db.get_character_card_by_name(provider.DEFAULT_CHARACTER_NAME)
        assert db.soft_delete_character_card(card["id"], expected_version=card["version"])
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        assert db.get_character_card_by_name(provider.DEFAULT_CHARACTER_NAME) is None
        assert runtime.health_snapshot()["default_char_failures"] == 1
        assert db.restore_character_card(card["id"], expected_version=card["version"] + 1)
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        assert runtime.health_snapshot()["default_char_ensures"] == 2
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_periodic_probe_detects_replaced_character_table(runtime, tmp_path):
    """A stale success must not mask table loss after an external file replacement."""
    db = CharactersRAGDB(tmp_path / "replaced.db", client_id="11")
    try:
        provider._schedule_default_character_ensure(db, 11)
        await runtime._drain_tasks()
        assert runtime.health_snapshot()["default_char_ensures"] == 1
        db.execute_query("DROP TABLE character_cards", commit=True)
        assert not runtime._probe(db)
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_schedule_default_character_handles_executor_shutdown_and_create_task_errors(
    runtime, monkeypatch
):
    """Executor shutdown does not crash callers; failed create_task releases the seed slot."""
    db = _SlowDatabase()
    try:
        # 1. Executor shutdown RuntimeError is counted and swallowed.
        class _ShutdownExecutor:
            def submit(self, *_args, **_kwargs):
                raise RuntimeError("cannot schedule new futures after shutdown")

        with monkeypatch.context() as scoped:
            scoped.setattr(runtime, "executor", lambda: _ShutdownExecutor())
            provider._schedule_default_character_ensure(db, 11)
            assert runtime.health_snapshot()["default_char_failures"] == 1
            assert db.default_character_state._worker is None
    finally:
        db.release.set()

    # 2. Failed asyncio.create_task releases state._worker after the worker settles so a retry can proceed.
    db2 = _SlowDatabase()
    try:
        def fail_create_task(coro):
            coro.close()
            raise RuntimeError("loop closing")

        with monkeypatch.context() as scoped:
            scoped.setattr(provider, "_ensure_default_character_owned", lambda target: target.open())
            scoped.setattr(provider.asyncio, "create_task", fail_create_task)
            with pytest.raises(RuntimeError, match="loop closing"):
                provider._schedule_default_character_ensure(db2, 11)
            worker = db2.default_character_state._worker
            assert worker is not None
        db2.release.set()
        await asyncio.to_thread(worker.result, 5)
        await runtime._drain_futures()
        await _seed_slot_freed(db2)

        monkeypatch.setattr(provider, "_ensure_default_character_owned", lambda _db: 42)
        provider._schedule_default_character_ensure(db2, 11)
        await runtime._drain_tasks()
        assert runtime.health_snapshot()["default_char_ensures"] == 1
    finally:
        db2.release.set()
        await runtime._drain_futures()
