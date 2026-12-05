"""Efficiency tests for the Jobs acquire tick (TASK-13517, Batch 5 Stage 1).

1. An empty poll tick uses a bounded number of connections (was 5+).
2. Dependency reconciliation runs at most once per tick unless recovery
   actually requeued something.
3. The core worker's empty-poll backoff grows to its cap, resets on work,
   clamps invalid env values, and wakes immediately on stop_event.
4. PostgreSQL acquire_next_job uses conn.transaction() (never `with conn:`),
   keeps tick_conn open and IDLE across phases, commits recovery, and
   survives _quota_get or PG quota query failures without UnboundLocalError.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Jobs import manager as jobs_manager_mod
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import core_jobs_worker
from tldw_Server_API.tests.perf.query_counting import count_connections

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_empty_tick_single_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    manager = JobManager(db_path=str(tmp_path / "tick.db"))
    try:
        with count_connections() as counter:
            job = manager.acquire_next_job(domain="tick-test", queue="default", lease_seconds=30, worker_id="w")
        assert job is None
        # flags+reconcile+quota+recover share one tick connection; the claim
        # acquire keeps its own for transaction isolation. Constant bound.
        assert counter.count <= 2, counter.count
    finally:
        with contextlib.suppress(Exception):
            manager.close()


def test_reconcile_runs_once_per_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    manager = JobManager(db_path=str(tmp_path / "reconcile.db"))
    try:
        calls: list[dict[str, Any]] = []
        original = manager._reconcile_terminal_dependents

        def counting_reconcile(**kwargs: Any) -> int:
            calls.append(kwargs)
            return original(**{k: v for k, v in kwargs.items() if k != "conn"})

        monkeypatch.setattr(manager, "_reconcile_terminal_dependents", counting_reconcile)
        manager.acquire_next_job(domain="reconcile-once", queue="default", lease_seconds=30, worker_id="w")
        # Empty tick: no recovery happened -> exactly one reconcile pass.
        assert len(calls) == 1, calls
    finally:
        with contextlib.suppress(Exception):
            manager.close()


def test_backoff_grows_and_resets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive run_chatbooks_core_jobs_worker and verify backoff growth, reset on job, and clamp."""
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "1.0")
    monkeypatch.setenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "5.0")
    manager = JobManager(db_path=tmp_path / "backoff.db", backend="sqlite")

    stop_event = asyncio.Event()
    waits: list[float] = []
    failed_jobs: list[tuple[int, str]] = []
    admitted: dict[str, Any] = {}
    claims: list[dict[str, Any]] = []
    acquire = manager.acquire_next_job
    fail = manager.fail_job

    def record_claim(**kwargs: Any) -> dict[str, Any] | None:
        job = acquire(**kwargs)
        if job is not None:
            claims.append(job)
        return job

    def record_failure(job_id: int, *, error: str, **kwargs: Any) -> bool:
        failed_jobs.append((job_id, error))
        return fail(job_id, error=error, **kwargs)

    async def fake_wait_for(coro: Any, *, timeout: float) -> Any:
        waits.append(timeout)
        # The database is genuinely empty for four polls; admission is the arrival.
        if len(waits) == 4:
            admitted.update(
                manager.create_job(
                    domain="chatbooks",
                    queue="default",
                    job_type="export",
                    payload={},
                    owner_user_id=None,
                )
            )
        if len(waits) == 6:
            stop_event.set()
            return await coro
        coro.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(core_jobs_worker, "JobManager", lambda: manager)
    monkeypatch.setattr(manager, "acquire_next_job", record_claim)
    monkeypatch.setattr(manager, "fail_job", record_failure)
    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)

    asyncio.run(core_jobs_worker.run_chatbooks_core_jobs_worker(stop_event=stop_event))
    assert failed_jobs == [(admitted["id"], "missing owner_user_id")]
    assert waits == [1.0, 2.0, 4.0, 5.0, 1.0, 2.0], waits
    assert len(claims) == 1
    assert claims[0]["id"] == admitted["id"]
    assert claims[0]["lease_id"]
    stored = manager.get_job(admitted["id"])
    assert stored["status"] == "failed"
    assert stored["error_message"] == "missing owner_user_id"
    assert stored["owner_user_id"] is None
    assert stored["lease_id"] is None
    assert stored["worker_id"] is None
    assert stored["id"] == admitted["id"]
    assert stored["uuid"] == admitted["uuid"]


def test_core_worker_env_clamping_and_immediate_stop_wakeup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid/non-positive env vars clamp safely and stop_event wakes immediately."""
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "not-a-number")
    poll_sleep, max_backoff = core_jobs_worker._poll_backoff_bounds()
    assert poll_sleep == 0.05
    assert max_backoff == 5.0

    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "bad")
    monkeypatch.setenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "-3")
    poll_sleep, max_backoff = core_jobs_worker._poll_backoff_bounds()
    assert poll_sleep == 1.0
    assert max_backoff == 1.0

    # Immediate stop wakeup even when backoff sleep is huge (10s).
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "10.0")
    monkeypatch.setenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "30.0")

    async def _run() -> float:
        stop_event = asyncio.Event()
        polled = asyncio.Event()

        class _IdleJobManager:
            def acquire_next_job(self, **_kwargs: Any) -> None:
                polled.set()
                return None

        monkeypatch.setattr(core_jobs_worker, "JobManager", _IdleJobManager)
        task = asyncio.create_task(core_jobs_worker.run_chatbooks_core_jobs_worker(stop_event=stop_event))
        await asyncio.wait_for(polled.wait(), timeout=2.0)
        # Let worker enter stop_event.wait(timeout=10.0)
        await asyncio.sleep(0.02)
        t0 = time.monotonic()
        stop_event.set()
        await asyncio.wait_for(task, timeout=1.0)
        return time.monotonic() - t0

    elapsed = asyncio.run(_run())
    assert elapsed < 0.5, f"worker took {elapsed:.3f}s to wake on stop_event"


def test_postgres_acquire_tick_transactions_and_quota_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """PG acquire_next_job uses conn.transaction() (never `with conn:`), commits
    recovery from IDLE, keeps tick_conn open across all phases, and survives
    _quota_get and PG quota query failures without UnboundLocalError."""

    class _FakePGCursor:
        def __init__(self, conn: _FakePGConnection) -> None:
            self.conn = conn
            self.rowcount = 0
            self._rows: list[dict[str, Any]] = []

        def __enter__(self) -> _FakePGCursor:
            if self.conn.closed:
                raise RuntimeError("cursor opened on closed connection")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            if self.conn.closed:
                raise RuntimeError("execute on closed connection")
            if self.conn.tx_state == "INERROR":
                raise RuntimeError("current transaction is aborted")
            if self.conn.tx_state == "IDLE":
                # psycopg3 implicit transaction if caller forgot conn.transaction()
                self.conn.tx_state = "INTRANS_IMPLICIT"
            self.conn.executed.append(sql)
            if "FROM job_queue_controls" in sql:
                self._rows = [{"paused": False, "drain": False}]
            elif "FROM job_dependencies" in sql:
                self._rows = []
            elif "SELECT COUNT(*) AS c FROM jobs" in sql:
                if self.conn.fail_quota_query:
                    self.conn.tx_state = "INERROR"
                    raise RuntimeError("simulated quota query failure")
                self._rows = [{"c": 0}]
            elif "FOR UPDATE SKIP LOCKED" in sql:
                if self.conn.expired_rows:
                    self._rows = list(self.conn.expired_rows)
                    self.conn.expired_rows.clear()
                else:
                    self._rows = []
            else:
                self.rowcount = 1
                self._rows = []

        def fetchone(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self._rows)

    class _FakePGConnection:
        def __init__(self, *, fail_quota_query: bool = False, expired_rows: list[dict[str, Any]] | None = None) -> None:
            self.closed = False
            self.tx_state = "IDLE"
            self.transactions_started = 0
            self.transactions_committed = 0
            self.transactions_rolled_back = 0
            self.nested_savepoints = 0
            self.executed: list[str] = []
            self.fail_quota_query = fail_quota_query
            self.expired_rows = list(expired_rows or [])

        def __enter__(self) -> _FakePGConnection:
            raise AssertionError("shared tick_conn must use conn.transaction(), never `with conn:`")

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            self.closed = True

        @contextlib.contextmanager
        def transaction(self):
            if self.closed:
                raise RuntimeError("transaction on closed connection")
            if self.tx_state != "IDLE":
                self.nested_savepoints += 1
                raise AssertionError(f"expected IDLE before conn.transaction(), got {self.tx_state}")
            self.transactions_started += 1
            self.tx_state = "INTRANS"
            try:
                yield
            except Exception:
                self.transactions_rolled_back += 1
                self.tx_state = "IDLE"
                raise
            else:
                self.transactions_committed += 1
                self.tx_state = "IDLE"

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
            # Used by workflow_enrollment_projection -> _columns(connection, "jobs")
            if self.closed:
                raise RuntimeError("execute on closed connection")
            if self.tx_state == "IDLE":
                self.tx_state = "INTRANS_IMPLICIT"
            self.executed.append(sql)
            return []

        def close(self) -> None:
            self.closed = True

    @contextlib.contextmanager
    def fake_pg_cursor(conn: _FakePGConnection):
        with _FakePGCursor(conn) as cur:
            yield cur

    @contextlib.contextmanager
    def fake_resource_pg_cursor(conn: _FakePGConnection, **kwargs: Any):
        with _FakePGCursor(conn) as cur:
            mutation = type("_Mut", (), {"where": kwargs["where"], "params": kwargs["params"]})()
            yield cur, mutation

    captured_commands: list[Any] = []

    def fake_pg_acquire(conn: Any, _pg_cursor: Any, *, command: Any, **_kwargs: Any) -> Any:
        captured_commands.append(command)
        return type("_Res", (), {"outcome": None, "row": None})()

    monkeypatch.setattr(jobs_manager_mod, "_postgres_acquire_job", fake_pg_acquire)
    from tldw_Server_API.app.core.AuthNZ import blocked_owners

    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ())

    # Case 1: _quota_get raises a non-critical error -> max_inflight defaults to 0 (no UnboundLocalError),
    # and recovery commits cleanly inside conn.transaction().
    expired = [
        {
            "id": 99,
            "uuid": "u-99",
            "domain": "d",
            "queue": "default",
            "job_type": "t",
            "owner_user_id": "owner-1",
            "request_id": None,
            "trace_id": None,
            "workflow_capability_version": None,
            "effective_retry_count": 0,
            "effective_max_retries": 3,
            "effective_expired_lease_policy": "consume_retry",
        }
    ]
    tick_conn_1 = _FakePGConnection(expired_rows=expired)
    claim_conn_1 = _FakePGConnection()
    conns_1 = [tick_conn_1, claim_conn_1]

    manager = JobManager.__new__(JobManager)
    manager.backend = "postgres"
    manager.db_url = "postgresql://stub"
    manager.db_path = None
    manager._clock = type("_Clock", (), {"now_utc": staticmethod(lambda: datetime.now(timezone.utc))})()
    monkeypatch.setattr(manager, "_connect", lambda: conns_1.pop(0))
    monkeypatch.setattr(manager, "_pg_cursor", fake_pg_cursor)
    monkeypatch.setattr(manager, "_resource_pg_cursor", fake_resource_pg_cursor)
    monkeypatch.setattr(manager, "_quota_get", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("quota down")))
    monkeypatch.setattr(manager, "_update_gauges", lambda **_kw: None)
    monkeypatch.setattr(
        manager,
        "_transition_expired_legacy_job_postgres",
        lambda cur, _row: (setattr(cur, "rowcount", 1) or "job.requeued", {"origin": "recovery"}, True),
    )

    result = manager.acquire_next_job(
        domain="d", queue="default", lease_seconds=30, worker_id="w1", owner_user_id="owner-1"
    )
    assert result is None
    assert tick_conn_1.closed is True
    assert tick_conn_1.tx_state == "IDLE"
    assert tick_conn_1.nested_savepoints == 0
    # 1: flags, 2: reconcile, 3: recovery (requeued 1 row), 4: second reconcile
    assert tick_conn_1.transactions_started == 4
    assert tick_conn_1.transactions_committed == 4
    assert captured_commands[-1].max_inflight_quota == 0

    # Case 2: PG quota query raises inside tick_conn.transaction() -> rolls back cleanly to IDLE
    # so recovery still succeeds on the same tick_conn without INERROR poisoning.
    tick_conn_2 = _FakePGConnection(fail_quota_query=True)
    claim_conn_2 = _FakePGConnection()
    conns_2 = [tick_conn_2, claim_conn_2]
    monkeypatch.setattr(manager, "_connect", lambda: conns_2.pop(0))
    monkeypatch.setattr(manager, "_quota_get", lambda *_a, **_kw: 5)

    result2 = manager.acquire_next_job(
        domain="d", queue="default", lease_seconds=30, worker_id="w1", owner_user_id="owner-1"
    )
    assert result2 is None
    assert tick_conn_2.closed is True
    assert tick_conn_2.tx_state == "IDLE"
    assert tick_conn_2.transactions_rolled_back == 1
    assert tick_conn_2.transactions_committed == 3  # flags, reconcile, recovery
    assert captured_commands[-1].max_inflight_quota == 5
