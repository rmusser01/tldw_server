"""Native, end-to-end coverage of bounded Jobs SLO percentile publication."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from datetime import UTC, datetime, timedelta

import pytest

from tldw_Server_API.app.core.Jobs import metrics as jobs_metrics
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.services import jobs_metrics_service as service

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request, tmp_path):
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")


class RecordingRegistry:
    def __init__(self):
        self.samples = {}

    def set_gauge(self, name, value, labels):
        key = tuple(labels[key] for key in ("domain", "queue", "job_type", "owner_user_id"))
        self.samples.setdefault(key, {})[name] = value


def setup_loop(monkeypatch, manager, *, cap):
    registry = RecordingRegistry()
    monkeypatch.setenv("JOBS_SLO_ENABLE", "true")
    monkeypatch.setenv("JOBS_SLO_MAX_GROUPS", str(cap))
    monkeypatch.setenv("JOBS_SLO_WINDOW_HOURS", "24")
    monkeypatch.setattr(service, "JobManager", lambda **kwargs: manager)
    monkeypatch.setattr(jobs_metrics, "ensure_jobs_metrics_registered", lambda: None)
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: registry)
    return registry


def insert_completions(manager, rows, scope=("chatbooks", "default", "export")):
    sql = """INSERT INTO jobs (domain, queue, job_type, owner_user_id, status,
                               created_at, acquired_at, started_at, completed_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"""
    with contextlib.closing(manager._connect()) as conn, contextlib.closing(conn.cursor()) as cur:
        if manager.backend == "postgres":
            sql = sql.replace("?", "%s")
        cur.executemany(sql, [(*scope, *row) for row in rows])
        conn.commit()


async def record_ticks(monkeypatch, registry, count):
    ticks = []
    stop = asyncio.Event()

    async def end_tick(event, _interval):
        ticks.append(dict(registry.samples))
        registry.samples.clear()
        if len(ticks) == count:
            event.set()

    monkeypatch.setattr(service, "_wait_for_stop_or_timeout", end_tick)
    await service.run_jobs_metrics_gauges(stop)
    return ticks


def trace_fetches(monkeypatch, manager):
    """Count records actually fetched from the driver by the running service."""
    fetched = []

    class Cursor:
        def __init__(self, cur):
            self.inner = cur

        def execute(self, *args):
            self.inner.execute(*args)
            return self

        def fetchall(self):
            rows = self.inner.fetchall()
            fetched.append(len(rows))
            return rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.inner.close()

    if manager.backend == "postgres":
        pg_cursor = manager._pg_cursor
        monkeypatch.setattr(manager, "_pg_cursor", lambda conn: Cursor(pg_cursor(conn)))
    else:
        connect = manager._connect

        class Connection:
            def __init__(self):
                self.inner = connect()

            def execute(self, *args):
                return Cursor(self.inner.execute(*args))

            def close(self):
                self.inner.close()

        monkeypatch.setattr(manager, "_connect", Connection)
    return fetched


@pytest.mark.asyncio
async def test_bounded_driver_results_and_fair_slo_pages(manager, monkeypatch):
    registry = setup_loop(monkeypatch, manager, cap=2)
    now = datetime.now(UTC).replace(microsecond=0)
    # More than one thousand completed jobs. Insertion order differs from group order.
    owners = ["g5", "g4", "g3", "g2", "g1", "", None]
    insert_completions(manager, [
        (owner, "completed", now.isoformat(), now.isoformat(), None, now.isoformat())
        for owner in owners for _ in range(160)
    ])
    scopes = [("media", "default", "export"), ("chatbooks", "low", "export"), ("chatbooks", "default", "import")]
    for scope in scopes:
        insert_completions(manager, [(None, "completed", now.isoformat(), now.isoformat(), None, now.isoformat())], scope)
    with contextlib.closing(manager._connect()) as conn:
        if manager.backend == "postgres":
            installed = conn.execute("SELECT to_regclass('idx_jobs_completed_slo_groups')").fetchone()[0]
        else:
            installed = conn.execute(
                "SELECT name FROM sqlite_master WHERE name='idx_jobs_completed_slo_groups' AND type='index'"
            ).fetchone()
        assert installed

    fetched = trace_fetches(monkeypatch, manager)
    expected = sorted(
        {("chatbooks", "default", "export", owner or "") for owner in owners}
        | {(*scope, "") for scope in scopes}
    )
    pages = [expected[i:i + 2] for i in range(0, len(expected), 2)]
    ticks = await record_ticks(monkeypatch, registry, len(pages) + 1)
    assert max(fetched) <= 2, fetched
    assert [list(tick) for tick in ticks] == [*pages, pages[0]]


@pytest.mark.asyncio
async def test_exact_slo_seconds_and_independent_empty_samples(manager, monkeypatch):
    registry = setup_loop(monkeypatch, manager, cap=10)
    base = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
    rows = []
    for seconds in [*range(100), 1000]:
        acquired = base + timedelta(seconds=seconds, milliseconds=250)
        completed = acquired + timedelta(seconds=2000 - seconds, milliseconds=500)
        rows.append(("both", "completed", base.isoformat(), acquired.isoformat(), None, completed.isoformat()))
    ended = base + timedelta(seconds=17)
    rows.extend([
        ("duration-only", "completed", None, None, base.isoformat(), ended.isoformat()),
        ("duration-only", "completed", base.isoformat(), None, None, ended.isoformat()),
        ("empty", "completed", base.isoformat(), None, None, ended.isoformat()),
        ("failed", "failed", base.isoformat(), base.isoformat(), None, ended.isoformat()),
        ("old", "completed", None, None, None, (base - timedelta(days=2)).isoformat()),
        ("historic", "completed", None, None, None, "1999-01-02T02:03:04+00:00"),
    ])
    insert_completions(manager, rows)
    [tick] = await record_ticks(monkeypatch, registry, 1)
    observed = {group[-1]: gauges for group, gauges in tick.items()}
    assert set(observed) == {"both", "duration-only", "empty"}
    for percentile, queue, duration in [(50, 50, 1950), (90, 90, 1990), (99, 99, 1999)]:
        fraction = 0 if manager.backend == "sqlite" else 1
        queue_name = f"jobs.queue_latency_p{percentile}_seconds"
        duration_name = f"jobs.duration_p{percentile}_seconds"
        assert observed["both"][queue_name] == queue + 0.25 * fraction
        assert observed["both"][duration_name] == duration + 0.5 * fraction
        assert observed["empty"][queue_name] == observed["empty"][duration_name] == 0
        assert observed["duration-only"][queue_name] == 0
        assert observed["duration-only"][duration_name] == 17


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["stop", "cancel"])
async def test_stopped_slo_read_releases_loop_and_never_publishes(manager, monkeypatch, cancel):
    registry = setup_loop(monkeypatch, manager, cap=1)
    now = datetime.now(UTC).isoformat()
    insert_completions(manager, [("owner", "completed", now, now, None, now)])
    loop = asyncio.get_running_loop()
    owner_thread = threading.get_ident()
    started = asyncio.Event()
    released = asyncio.Event()
    gate = threading.Event()
    connect = manager._connect
    read_threads = []

    class WatchedConnection:
        def __init__(self):
            self.inner = connect()

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def close(self):
            try:
                self.inner.close()
            finally:
                loop.call_soon_threadsafe(released.set)

    def gated_connect():
        read_threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        gate.wait(timeout=1)
        return WatchedConnection()

    monkeypatch.setattr(manager, "_connect", gated_connect)
    stop = asyncio.Event()
    task = asyncio.create_task(service.run_jobs_metrics_gauges(stop))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        assert len(read_threads) == 1
        assert read_threads[0] != owner_thread
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            stop.set()
            await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
        assert not released.is_set()
    finally:
        gate.set()
        stop.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.wait_for(released.wait(), timeout=3)
    assert registry.samples == {}


@pytest.mark.asyncio
async def test_stop_during_schema_initialization_does_not_start_a_read(monkeypatch):
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    started = asyncio.Event()
    closed = asyncio.Event()
    gate = threading.Event()
    attempts = []
    registry = setup_loop(monkeypatch, None, cap=1)

    class Manager:
        backend = "sqlite"

        def __init__(self, **kwargs):
            loop.call_soon_threadsafe(started.set)
            gate.wait(timeout=2)
            loop.call_soon_threadsafe(closed.set)

        def _connect(self):
            attempts.append("read")
            raise RuntimeError("unexpected read after stop")

    monkeypatch.setattr(service, "JobManager", Manager)
    poller = asyncio.create_task(service.run_jobs_metrics_gauges(stop))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        stop.set()
        await asyncio.wait_for(asyncio.shield(poller), timeout=0.5)
        assert not closed.is_set()
    finally:
        gate.set()
        await asyncio.gather(poller, return_exceptions=True)
        # Join the actual worker, including any follow-up that ran after initialization.
        await loop.shutdown_default_executor()
    assert attempts == []
    assert registry.samples == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [0, -1])
async def test_nonpositive_slo_cap_performs_no_database_work(monkeypatch, cap):
    registry = setup_loop(monkeypatch, None, cap=cap)
    opened = []
    monkeypatch.setattr(service, "JobManager", lambda **kwargs: opened.append(kwargs))
    await asyncio.wait_for(service.run_jobs_metrics_gauges(asyncio.Event()), timeout=1)
    assert not opened
    assert not registry.samples
