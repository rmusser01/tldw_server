"""Durable Sandbox queue recovery across independent store connections."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Sandbox import orchestrator
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RunStatus, RuntimeType
from tldw_Server_API.app.core.Sandbox.orchestrator import SandboxOrchestrator
from tldw_Server_API.app.core.Sandbox.service import SandboxService
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, PostgresStore, SQLiteStore

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
pytestmark = pytest.mark.integration
Store = SQLiteStore | PostgresStore
ENV_MARKER = "sample-do-not-persist"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], Store]:
    """Reconnect to a single isolated database, including after simulated process loss."""
    if request.param == "sqlite":
        factory = partial(SQLiteStore, str(tmp_path / "queue.db"))
    else:
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        factory = partial(PostgresStore, dsn)
    monkeypatch.setattr(orchestrator, "get_store", factory)
    monkeypatch.setenv("SANDBOX_QUEUE_TTL_SEC", "120")
    return factory


def _enqueue(orch: SandboxOrchestrator, key: str = "first") -> RunStatus:
    env = {"API_TOKEN": ENV_MARKER}
    spec = RunSpec(None, RuntimeType.docker, "python", ["echo", "demo"], env=env)
    return orch.enqueue_run("alice", spec, "1.0", key, {"env": env})


def _age_queue(store: Store) -> None:
    with store._conn() as con:
        con.execute("UPDATE run_queue SET enqueued_at='2001-01-01 00:00:00'")


def test_restart_expires_abandoned_run_without_replay(
    stores: Callable[[], Store], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "1")
    run = _enqueue(SandboxOrchestrator())
    reader = stores()
    with reader._conn() as con:
        row = dict(con.execute("SELECT * FROM run_queue").fetchone())
    assert row["run_id"] == run.id
    assert ENV_MARKER not in str(row)

    _age_queue(reader)
    replacement = SandboxOrchestrator()
    recovered = reader.get_run(run.id)
    assert recovered.phase == RunPhase.failed
    assert recovered.message == "queue_ttl_expired"
    assert recovered.finished_at is not None and recovered.started_at is None
    assert not reader.remove_from_queue(run.id)
    # A delayed request finishing with its stale snapshot cannot resurrect the run.
    reader.update_run(run)
    assert _enqueue(replacement).phase == RunPhase.failed
    assert _enqueue(replacement, "new").phase == RunPhase.queued


def test_expiry_after_restart_precedes_idempotency_and_capacity(stores: Callable[[], Store]) -> None:
    run = _enqueue(SandboxOrchestrator())
    replacement = SandboxOrchestrator()
    assert replacement.get_run(run.id).phase == RunPhase.queued
    _age_queue(stores())
    assert _enqueue(replacement).phase == RunPhase.failed
    assert replacement.count_runs(phase="queued") == 0


def test_expiry_respects_live_claims_and_admitted_runs(stores: Callable[[], Store]) -> None:
    orch = SandboxOrchestrator()
    held, active, lost = [_enqueue(orch, key) for key in ("held", "active", "lost")]
    other = stores()
    for run in (held, active, lost):
        other.try_claim_run(run.id, worker_id="worker")
    other.try_admit_run_start(active.id, worker_id="worker", max_active_runs=1)
    stale_claim = other.get_run(lost.id)
    stale_claim.claim_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    other.update_run(stale_claim)
    _age_queue(other)

    _enqueue(orch, "next")

    assert other.get_run(held.id).claim_owner == "worker"
    assert other.get_run(active.id).phase == RunPhase.starting
    expired = other.get_run(lost.id)
    assert expired.phase == RunPhase.failed
    assert expired.claim_owner is None and expired.claim_expires_at is None
    assert orch.get_enqueue_time(lost.id) is None


def test_failed_queue_insert_rolls_back_status(stores: Callable[[], Store]) -> None:
    orch = SandboxOrchestrator()
    reader = stores()
    _enqueue(orch)
    with reader._conn() as con:
        con.execute("CREATE UNIQUE INDEX one_per_owner ON run_queue(user_id)")
    if isinstance(reader, SQLiteStore):
        error = sqlite3.IntegrityError
    else:
        from psycopg import IntegrityError

        error = IntegrityError
    with pytest.raises(error):
        _enqueue(orch, "second")
    assert reader.count_runs(phase="queued") == 1


def test_dequeue_priority_and_fifo_even_on_timestamp_ties(stores: Callable[[], Store]) -> None:
    store = stores()
    store.enqueue_run("low", "alice", priority=0)
    store.enqueue_run("z", "alice", priority=9)
    store.enqueue_run("a", "alice", priority=9)
    _age_queue(store)
    assert [store.dequeue_run("worker")["run_id"] for _ in range(3)] == ["z", "a", "low"]


def test_decode_failure_does_not_acknowledge(stores: Callable[[], Store]) -> None:
    store = stores()
    store.enqueue_run("bad", "alice")
    with store._conn() as con:
        con.execute("UPDATE run_queue SET priority=NULL")
    assert store.dequeue_run("worker") is None
    assert stores().remove_from_queue("bad")


def test_worker_loss_leaves_recoverable_exclusive_claim(stores: Callable[[], Store]) -> None:
    run = _enqueue(SandboxOrchestrator())
    workers = [stores(), stores()]
    barrier = Barrier(2)

    def dequeue(worker: int) -> dict | None:
        barrier.wait(timeout=10)
        return workers[worker].dequeue_run(str(worker))

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(dequeue, [0, 1]))
    assert [claim["run_id"] for claim in claims if claim] == [run.id]
    reader = stores()
    claimed = reader.get_run(run.id)
    assert claimed.claim_owner == ("0" if claims[0] else "1")
    assert reader.dequeue_run("other") is None
    claimed.claim_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    reader.update_run(claimed)
    assert reader.dequeue_run("other")["run_id"] == run.id
    assert reader.get_run(run.id).claim_owner == "other"


@pytest.mark.postgres
def test_upgrade_keeps_existing_queue_entry(pg_temp_db: dict) -> None:
    import psycopg

    dsn = pg_temp_db["dsn"]
    with psycopg.connect(dsn) as con:
        con.execute(
            "CREATE TABLE run_queue (run_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, "
            "priority INTEGER DEFAULT 0, enqueued_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
        )
        con.execute("INSERT INTO run_queue (run_id, user_id) VALUES ('legacy', 'alice')")
    store = PostgresStore(dsn)
    store.enqueue_run("second", "alice")
    _age_queue(store)
    assert store.dequeue_run("worker")["run_id"] == "legacy"


def test_status_poll_expires_abandoned_run_without_background_tasks(
    stores: Callable[[], Store], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SANDBOX_SNAPSHOT_PATH", str(tmp_path / "snapshots"))
    run = _enqueue(SandboxOrchestrator())
    service = SandboxService(enable_background_tasks=False)
    try:
        _age_queue(stores())
        assert service.get_run(run.id).phase == RunPhase.failed
    finally:
        service.shutdown()


def test_memory_queue_uses_same_expiry_and_claim_rules() -> None:
    store = InMemoryStore()
    run = RunStatus(id="one", phase=RunPhase.queued)
    store.put_run("alice", run, enqueue=True)
    assert store.dequeue_run("worker")["run_id"] == "one"
    assert store.dequeue_run("other") is None
    now = datetime.now(timezone.utc) + timedelta(seconds=1)
    assert store.expire_queued_runs(now, now) == []
    assert store.release_run_claim("one", worker_id="worker")
    assert store.expire_queued_runs(now, now) == [("one", None)]
    store.update_run(run)
    assert store.get_run("one").phase == RunPhase.failed


def test_transient_db_error_during_queue_prune_does_not_fail_get_run_or_kill_janitor(
    stores: Callable[[], Store], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sqlite3

    monkeypatch.setenv("SANDBOX_SNAPSHOT_PATH", str(tmp_path / "snapshots"))
    run = _enqueue(SandboxOrchestrator())
    service = SandboxService(enable_background_tasks=False)
    try:
        def _boom() -> int:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(service._orch, "prune_queue_ttl", _boom)
        status = service.get_run(run.id)
        assert status is not None
        assert status.phase == RunPhase.queued

        maintenance_calls = 0

        def _fake_maintenance(*, trigger: str = "manual") -> dict[str, int]:
            nonlocal maintenance_calls
            maintenance_calls += 1
            service._maintenance_stop.set()
            return {}

        monkeypatch.setattr(service, "run_artifact_maintenance_once", _fake_maintenance)
        service._maintenance_stop.clear()
        service._artifact_maintenance_loop()
        assert maintenance_calls == 1
    finally:
        service.shutdown()
