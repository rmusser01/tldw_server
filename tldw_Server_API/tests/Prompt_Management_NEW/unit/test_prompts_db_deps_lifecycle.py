"""
Lifecycle regression tests for Prompts DB dependency wiring.
"""

import asyncio
import os
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase


@pytest.mark.unit
def test_prompts_db_deps_import_has_no_unawaited_coroutine_warning() -> None:
    script = "import gc\nimport tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps\ngc.collect()\n"
    env = os.environ.copy()
    env["PYTHONWARNINGS"] = "always"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, combined
    assert "was never awaited" not in combined
    assert "_process_pending_closes" not in combined


@pytest.mark.asyncio
@pytest.mark.unit
async def test_prompts_pending_close_worker_start_stop_cycle() -> None:
    started = Prompts_DB_Deps.start_prompts_pending_close_worker()
    assert started is True
    assert Prompts_DB_Deps._pending_close_task is not None
    await Prompts_DB_Deps.stop_prompts_pending_close_worker()
    assert Prompts_DB_Deps._pending_close_task is None


@pytest.mark.unit
def test_cached_instance_creation_releases_initialization_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creating a cached database must not pin a handle to its setup worker."""
    connections: list[sqlite3.Connection] = []

    def create_database(db_path: str, client_id: str) -> PromptsDatabase:
        """Record the real constructor's initial SQLite handle."""
        database = PromptsDatabase(db_path, client_id)
        connections.append(database.get_connection())
        return database

    def database_path(user_id: int, salt: str | None) -> Path:
        """Keep database setup isolated to the test directory."""
        return tmp_path / f"{user_id}-{salt}.sqlite"

    monkeypatch.setattr(Prompts_DB_Deps, "PromptsDatabase", create_database)
    monkeypatch.setattr(Prompts_DB_Deps, "_get_prompts_db_path_for_user", database_path)
    with ThreadPoolExecutor(max_workers=1) as worker:
        database, _ = worker.submit(Prompts_DB_Deps._create_prompts_db_instance, 1, None, "setup-test").result()
        try:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connections[0].execute("SELECT 1")
            # Releasing setup state must not make the cached instance unusable.
            connection = worker.submit(database.get_connection).result()
            assert connection.execute("SELECT 1").fetchone()[0] == 1
        finally:
            worker.submit(database.close_connection).result()


@pytest.fixture
async def prompt_cache(tmp_path, monkeypatch):
    """Exercise production eviction with an isolated one-entry cache."""
    deps = Prompts_DB_Deps
    monkeypatch.setattr(deps, "is_test_mode", lambda: False)
    monkeypatch.setattr(deps, "_get_prompts_db_path_for_user", lambda uid, salt: tmp_path / f"{uid}.sqlite")
    monkeypatch.setattr(
        deps, "_user_db_instances", deps._EvictingLRUCache(maxsize=1, on_evict=deps._on_prompts_db_eviction)
    )
    try:
        yield deps
    finally:
        await deps.close_all_cached_prompts_db_instances()
        await deps.stop_prompts_pending_close_worker()


async def _database(uid: int, request=None) -> PromptsDatabase:
    return await Prompts_DB_Deps.get_prompts_db_for_user(
        request or SimpleNamespace(), User(id=uid, username=f"reader-{uid}")
    )


@pytest.mark.unit
@pytest.mark.parametrize("evict", [False, True])
async def test_retirement_closes_every_thread_handle_once(prompt_cache, monkeypatch, evict):
    db = await _database(1)
    closes = Counter()

    class TrackedConnection(sqlite3.Connection):
        def close(self):
            closes[self] += 1
            super().close()

    original_connect = sqlite3.connect

    def connect(*args, **kwargs):
        return original_connect(*args, factory=TrackedConnection, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    barrier = threading.Barrier(2, timeout=5)

    def reader():
        connection = db.get_connection()
        barrier.wait()
        return connection

    with ThreadPoolExecutor(max_workers=2) as workers:
        reads = [workers.submit(reader) for _ in range(2)]
        handles = [db.get_connection(), *(read.result(timeout=10) for read in reads)]
        assert len(set(handles)) == 3
        if evict:
            await _database(2)
            await prompt_cache._pending_close_queue.join()
        await prompt_cache.close_all_cached_prompts_db_instances()
        await prompt_cache.stop_prompts_pending_close_worker()
        for handle in handles:
            assert closes[handle] == 1
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                handle.execute("SELECT 1")


@pytest.mark.unit
async def test_warm_hit_does_not_open_worker_probe(prompt_cache, monkeypatch):
    db = await _database(1)
    local = db.get_connection()
    opens = []
    original_connect = sqlite3.connect

    def connect(*args, **kwargs):
        opens.append(threading.get_ident())
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    assert await _database(1) is db
    assert opens == []
    local.close()
    assert db.get_connection().execute("SELECT 1").fetchone()[0] == 1


@pytest.mark.integration
async def test_eviction_waits_for_last_active_request(prompt_cache):
    app = FastAPI()
    handles = []
    ready = asyncio.Event()
    release = [asyncio.Event(), asyncio.Event()]

    @app.get("/{index}")
    async def read(index: int, request: Request):
        db = await _database(1, request)
        handle = db.get_connection()
        handles.append(handle)
        if len(handles) == 2:
            ready.set()
        await release[index].wait()
        return handle.execute("SELECT 1").fetchone()[0]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        readers = [asyncio.create_task(client.get(f"/{index}")) for index in range(2)]
        try:
            await asyncio.wait_for(ready.wait(), timeout=10)
            await _database(2)
            release[0].set()
            assert (await readers[0]).json() == 1
            assert handles[0] is handles[1]
            assert handles[0].execute("SELECT 1").fetchone()[0] == 1
        finally:
            for event in release:
                event.set()
            results = await asyncio.gather(*readers)
    assert results[1].json() == 1
    await prompt_cache._pending_close_queue.join()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        handles[0].execute("SELECT 1")


@pytest.mark.unit
@pytest.mark.parametrize("slow", [False, True])
async def test_stop_drains_accepted_closes_across_restarts(prompt_cache, slow):
    deps = prompt_cache

    async def cycle() -> None:
        closed = []
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def close(uid: int) -> None:
            if slow and not closed:
                loop.call_soon_threadsafe(started.set)
                if not release.wait(10):
                    raise TimeoutError
            closed.append(uid)

        assert deps.start_prompts_pending_close_worker()
        for uid in range(4):
            deps._enqueue_prompts_db_close(
                (uid, ""), SimpleNamespace(close_connection=partial(close, uid)), reason="evicted"
            )
        if slow:
            await asyncio.wait_for(started.wait(), timeout=5)
            loop.call_soon(release.set)
        await deps.stop_prompts_pending_close_worker()
        assert closed == [0, 1, 2, 3]
        assert deps._pending_close_task is deps._pending_close_loop is deps._pending_close_queue is None

    await cycle()
    await cycle()


@pytest.mark.unit
@pytest.mark.parametrize("cancel", [False, True])
async def test_initialization_survives_cache_pressure_and_waiter_cancellation(prompt_cache, monkeypatch, cancel):
    deps = prompt_cache
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original_create = deps._create_prompts_db_instance
    constructed = []

    def create(uid, salt, client_id):
        if uid == 1:
            constructed.append(uid)
            loop.call_soon_threadsafe(started.set)
            if not release.wait(10):
                raise TimeoutError
        return original_create(uid, salt, client_id)

    monkeypatch.setattr(deps, "_create_prompts_db_instance", create)
    first = asyncio.create_task(_database(1))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await _database(2)
        if cancel:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        second = asyncio.create_task(_database(1))
        await asyncio.sleep(0)
    finally:
        release.set()
    shared = await asyncio.wait_for(second, timeout=10)
    if not cancel:
        assert await first is shared
    assert await _database(1) is shared
    assert constructed == [1]
    assert shared.get_connection().execute("SELECT 1").fetchone()[0] == 1


@pytest.mark.unit
async def test_cancelled_stop_still_drains_and_releases_worker(prompt_cache):
    deps = prompt_cache
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    closed = []

    def close() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(10):
            raise TimeoutError
        closed.append(True)

    deps._enqueue_prompts_db_close((1, ""), SimpleNamespace(close_connection=close), reason="evicted")
    worker = deps._pending_close_task
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        stop = asyncio.create_task(deps.stop_prompts_pending_close_worker())
        await asyncio.sleep(0)
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop
    finally:
        release.set()
    await asyncio.wait_for(worker, timeout=5)
    assert closed == [True]
    assert deps.start_prompts_pending_close_worker()
    assert deps._pending_close_task is not worker


@pytest.mark.unit
def test_failed_connection_setup_never_publishes_a_handle(tmp_path, monkeypatch):
    """A failed setup closes the connection without exposing a partially configured handle."""
    from tldw_Server_API.app.core.DB_Management import Prompts_DB

    database = PromptsDatabase(str(tmp_path / "setup.db"), "client")
    database.close_connection()
    observed = []

    def fail_setup(conn, **kwargs):
        observed.append((conn, getattr(database._local, "conn", None)))
        raise sqlite3.OperationalError("setup failed")

    monkeypatch.setattr(Prompts_DB, "configure_sqlite_connection", fail_setup)
    with pytest.raises(Prompts_DB.DatabaseError, match="setup failed"):
        database.get_connection()
    ((connection, published),) = observed
    assert published is None
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


@pytest.mark.unit
def test_exited_worker_thread_closes_and_untracks_connection(tmp_path) -> None:
    """Exiting worker threads must release their SQLite handles instead of pinning FDs (#5254 C1)."""
    import gc

    database = PromptsDatabase(str(tmp_path / "thread-exit.db"), "client")
    database.close_connection()
    handles: list[sqlite3.Connection] = []

    def worker() -> None:
        conn = database.get_connection()
        assert conn.execute("SELECT 1").fetchone()[0] == 1
        handles.append(conn)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    gc.collect()
    assert len(database._open_connections) == 0
    for handle in handles:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            handle.execute("SELECT 1")


@pytest.mark.integration
async def test_eviction_does_not_head_of_line_block_behind_long_lived_request(prompt_cache) -> None:
    """An evicted DB with zero borrowers must close even while another evicted DB has an active request (#5254 C2)."""
    app = FastAPI()
    u1_ready = asyncio.Event()
    u1_release = asyncio.Event()
    u1_handles: list[sqlite3.Connection] = []

    @app.get("/hold-u1")
    async def hold_u1(request: Request):
        db1 = await _database(1, request)
        handle = db1.get_connection()
        u1_handles.append(handle)
        u1_ready.set()
        await u1_release.wait()
        return handle.execute("SELECT 1").fetchone()[0]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        holder = asyncio.create_task(client.get("/hold-u1"))
        try:
            await asyncio.wait_for(u1_ready.wait(), timeout=10)
            # Evict user 1 (still borrowed by /hold-u1), then evict user 2 (no active readers).
            db2 = await _database(2)
            u2_handle = db2.get_connection()
            await _database(3)

            # User 2 must close promptly without waiting on /hold-u1.
            await asyncio.wait_for(prompt_cache._pending_close_queue.join(), timeout=5)
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                u2_handle.execute("SELECT 1")
            # Meanwhile user 1's active request handle is still alive.
            assert u1_handles[0].execute("SELECT 1").fetchone()[0] == 1
        finally:
            u1_release.set()
            resp = await holder

    assert resp.json() == 1
    await asyncio.wait_for(prompt_cache._pending_close_queue.join(), timeout=5)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        u1_handles[0].execute("SELECT 1")


@pytest.mark.unit
async def test_concurrent_close_all_and_in_flight_init_during_shutdown(prompt_cache, monkeypatch) -> None:
    """Concurrent shutdowns must not KeyError and in-flight inits must not publish after closing starts (#5254 I4/I5)."""
    deps = prompt_cache
    db1 = await _database(1)
    h1 = db1.get_connection()
    await asyncio.gather(
        deps.close_all_cached_prompts_db_instances(),
        deps.close_all_cached_prompts_db_instances(),
    )
    assert deps._user_db_instances.closing is False
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        h1.execute("SELECT 1")

    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    created: list[PromptsDatabase] = []
    orig_create = deps._create_prompts_db_instance

    def gated_create(uid: int, salt: str | None, client_id: str):
        db, path = orig_create(uid, salt, client_id)
        db.get_connection()
        created.append(db)
        loop.call_soon_threadsafe(started.set)
        release.wait(10)
        return db, path

    monkeypatch.setattr(deps, "_create_prompts_db_instance", gated_create)
    init_task = asyncio.create_task(deps._initialize_database((99, "")))
    await asyncio.wait_for(started.wait(), timeout=5)
    deps._user_db_instances.closing = True
    try:
        from fastapi import HTTPException

        release.set()
        with pytest.raises(HTTPException) as exc_info:
            await init_task
        assert exc_info.value.status_code == 503
    finally:
        deps._user_db_instances.closing = False
    assert (99, "") not in deps._user_db_instances
    assert len(created) == 1
    assert len(created[0]._open_connections) == 0


@pytest.mark.unit
async def test_queue_full_fallback_closes_off_loop_and_drains_on_stop(prompt_cache, monkeypatch) -> None:
    """When put_nowait raises QueueFull on an active loop, DB still closes off-loop and stop drains it."""
    deps = prompt_cache
    closed: list[bool] = []
    db = SimpleNamespace(close_connection=lambda: closed.append(True))

    class _FullQueue:
        def put_nowait(self, _item) -> None:
            raise asyncio.QueueFull("full")

    monkeypatch.setattr(deps, "_ensure_pending_close_worker", lambda: True)
    monkeypatch.setattr(deps, "_pending_close_queue", _FullQueue())
    deps._enqueue_prompts_db_close((77, ""), db, reason="evicted")
    assert closed == []
    await deps.stop_prompts_pending_close_worker()
    assert closed == [True]


@pytest.mark.unit
def test_close_all_connections_racing_thread_exit_does_not_double_close(tmp_path) -> None:
    """Concurrent close_all_connections and exiting worker threads close each handle at most once."""
    database = PromptsDatabase(str(tmp_path / "race.db"), "client")
    database.close_connection()
    errors: list[BaseException] = []

    for _ in range(10):
        barrier = threading.Barrier(5)

        def churn(ready: threading.Barrier = barrier) -> None:
            try:
                conn = database.get_connection()
                conn.execute("SELECT 1")
                ready.wait(timeout=5)
            except (sqlite3.Error, RuntimeError):
                pass
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=churn) for _ in range(4)]
        for t in threads:
            t.start()
        barrier.wait(timeout=5)
        database.close_all_connections()
        for t in threads:
            t.join(timeout=5)
    assert errors == []
    assert len(database._open_connections) == 0
