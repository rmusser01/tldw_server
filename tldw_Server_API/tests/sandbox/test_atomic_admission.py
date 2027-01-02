"""Concurrent admission and rollback through independent Sandbox orchestrators."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Sandbox import orchestrator
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType, SessionSpec
from tldw_Server_API.app.core.Sandbox.orchestrator import IdempotencyConflict, QueueFull, SandboxOrchestrator
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, PostgresStore, SQLiteStore

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def pair(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Share only the database, or the explicit memory store, between callers."""
    if request.param == "memory":
        store = InMemoryStore()
        stores = iter([store, store])
    elif request.param == "sqlite":
        stores = iter(SQLiteStore(str(tmp_path / "sandbox.db")) for _ in range(2))
    else:
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
        stores = iter(PostgresStore(dsn) for _ in range(2))
    monkeypatch.setattr(orchestrator, "get_store", lambda: next(stores))
    monkeypatch.setattr(SandboxOrchestrator, "_workspace_root", lambda self: tmp_path)
    monkeypatch.setenv("SANDBOX_QUEUE_TTL_SEC", "60")
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "10")
    for scope in ("USER", "PERSONA", "WORKSPACE", "WORKSPACE_GROUP"):
        monkeypatch.setenv(f"SANDBOX_QUEUE_MAX_PER_{scope}", "0")
    return SandboxOrchestrator(), SandboxOrchestrator()


def submit(orch: SandboxOrchestrator, endpoint: str, key: str | None, value: str = "one", owner: str = "user") -> Any:
    body = {"base_image": value}
    if endpoint == "sessions":
        return orch.create_session(owner, SessionSpec(base_image=value), "1.0", key, body)
    spec = RunSpec(None, RuntimeType.docker, value, ["true"], persona_id="p", workspace_id="w", workspace_group_id="g")
    return orch.enqueue_run(owner, spec, "1.0", key, body)


def race(pair, endpoint: str, key: str | None, second: str = "one"):
    barrier = threading.Barrier(2)

    def attempt(orch, value):
        barrier.wait(timeout=5)
        try:
            return submit(orch, endpoint, key, value)
        except (IdempotencyConflict, QueueFull) as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(attempt, pair, ["one", second]))


def counts(orch: SandboxOrchestrator) -> tuple[int, int, int, int]:
    """Read durable totals without consulting either caller's local caches."""
    store = orch._store
    if isinstance(store, InMemoryStore):
        return len(store._runs), len(store._sessions), len(store._run_queue), len(store._idem)
    with store._conn() as con:
        row = con.execute(
            "SELECT (SELECT COUNT(*) FROM sandbox_runs) AS runs,"
            " (SELECT COUNT(*) FROM sandbox_sessions) AS sessions,"
            " (SELECT COUNT(*) FROM run_queue) AS queued,"
            " (SELECT COUNT(*) FROM sandbox_idempotency) AS mappings"
        ).fetchone()
        return row["runs"], row["sessions"], row["queued"], row["mappings"]


@pytest.mark.parametrize("endpoint", ["runs", "sessions"])
def test_equivalent_retries_and_conflicting_requests(pair, endpoint, monkeypatch, tmp_path):
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "1")
    first, second = race(pair, endpoint, "same")
    assert first.id == second.id
    assert counts(pair[0]) == ((1, 0, 1, 1) if endpoint == "runs" else (0, 1, 0, 1))
    if endpoint == "runs":
        assert sum(len(orch._queue) for orch in pair) == 1
    else:
        assert [p.parent.name for p in tmp_path.rglob("workspace")] == [first.id]
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "2")
    outcomes = race(pair, endpoint, "different", "two")
    error = next(result for result in outcomes if isinstance(result, IdempotencyConflict))
    winner = next(result for result in outcomes if not isinstance(result, IdempotencyConflict))
    assert error.original_id == winner.id
    assert error.key == "different"
    assert datetime.fromisoformat(error.prior_created_at).utcoffset() == timedelta(0)
    assert counts(pair[1]) == ((2, 0, 2, 2) if endpoint == "runs" else (0, 2, 0, 2))


@pytest.mark.parametrize("scope", ["global", "user_id", "persona_id", "workspace_id", "workspace_group_id"])
def test_only_one_unkeyed_request_obtains_last_slot(pair, scope, monkeypatch):
    name = scope.removesuffix("_id")
    setting = "LENGTH" if scope == "global" else "PER_" + name.upper()
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_" + setting, "1")
    outcomes = race(pair, "runs", None)
    errors = [result for result in outcomes if isinstance(result, QueueFull)]
    assert len(errors) == 1
    error = errors[0]
    assert (error.quota_scope, error.limit, error.retry_after) == (scope, 1, 60)
    assert error.reason == ("queue_capacity_exceeded" if scope == "global" else f"{name}_queue_quota_exceeded")
    assert counts(pair[0]) == (1, 0, 1, 0)


@pytest.mark.parametrize(
    "endpoint,table,operation",
    [
        ("sessions", "sandbox_sessions", "put_session"),
        ("sessions", "sandbox_idempotency", "store_idempotency"),
        ("runs", "sandbox_runs", "put_run"),
        ("runs", "run_queue", "enqueue_run"),
        ("runs", "sandbox_idempotency", "store_idempotency"),
    ],
)
def test_failed_insert_rolls_back_every_write_and_cache(pair, endpoint, table, operation, monkeypatch, tmp_path):
    first, second = pair
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "1")
    store = first._store
    if isinstance(store, InMemoryStore):
        expected_error = RuntimeError
        write = getattr(store, operation)

        def fail(*args, **kwargs):
            write(*args, **kwargs)
            raise RuntimeError("injected")

        monkeypatch.setattr(store, operation, fail)
    else:
        if isinstance(store, SQLiteStore):
            expected_error = sqlite3.IntegrityError
            inject = f"CREATE TRIGGER reject_insert AFTER INSERT ON {table} BEGIN SELECT RAISE(ABORT, 'injected'); END"
            recover = "DROP TRIGGER reject_insert"
        else:
            from psycopg.errors import CheckViolation

            expected_error = CheckViolation
            inject = f"ALTER TABLE {table} ADD CONSTRAINT injected CHECK (FALSE)"
            recover = f"ALTER TABLE {table} DROP CONSTRAINT injected"
        with store._conn() as con:
            con.execute(inject)

    with pytest.raises(expected_error, match="injected"):
        submit(first, endpoint, "retry")
    assert counts(second) == (0, 0, 0, 0)
    assert not first._queue and not first._enqueue_index and not first._queue_meta
    assert not first._sessions and not first._session_roots
    assert not list(tmp_path.rglob("workspace"))
    if isinstance(store, InMemoryStore):
        monkeypatch.setattr(store, operation, write)
    else:
        with store._conn() as con:
            con.execute(recover)
    admitted = submit(second, endpoint, "retry")
    assert submit(first, endpoint, "retry").id == admitted.id
    assert counts(first) == ((1, 0, 1, 1) if endpoint == "runs" else (0, 1, 0, 1))


def test_replay_is_scoped_and_does_not_reenqueue_after_cancellation(pair):
    first, second = pair
    original = submit(first, "runs", "key")
    assert first.cancel_queued_run(original.id)
    replay = submit(second, "runs", "key")
    assert (replay.id, replay.phase) == (original.id, RunPhase.killed)
    assert submit(second, "sessions", "key").id != original.id
    assert submit(second, "runs", "key", owner="other").id != original.id
    assert counts(first) == (2, 1, 1, 3)


def test_expired_receipt_and_durable_queue_slot_are_reusable(pair, monkeypatch):
    first, second = pair
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "1")
    original = submit(first, "runs", "key")
    store = first._store
    if isinstance(store, InMemoryStore):
        store._run_queue[0]["enqueued_at"] = 0
        idx = ("runs", "user", "key")
        store._idem[idx] = (0, *store._idem[idx][1:])
    else:
        with store._conn() as con:
            con.execute("UPDATE run_queue SET enqueued_at = '2000-01-01 00:00:00'")
            con.execute("UPDATE sandbox_idempotency SET created_at = 0")
    replacement = submit(second, "runs", "key", "two")
    assert replacement.id != original.id
    expired = first.get_run(original.id)
    assert (expired.phase, expired.message) == (RunPhase.failed, "queue_ttl_expired")
    assert counts(first) == (2, 0, 1, 1)


def test_equivalent_runs_are_dequeued_once(pair):
    first, second = pair
    original = submit(first, "runs", "key")
    assert submit(second, "runs", "key").id == original.id
    assert second._store.dequeue_run("worker")["run_id"] == original.id
    assert first._store.dequeue_run("peer") is None


def test_queue_ttl_cannot_expire_a_live_claim(pair, monkeypatch):
    first, second = pair
    monkeypatch.setenv("SANDBOX_QUEUE_MAX_LENGTH", "1")
    original = submit(first, "runs", "key")
    store = first._store
    assert store.try_claim_run(original.id, worker_id="worker", lease_seconds=300)
    if isinstance(store, InMemoryStore):
        store._run_queue[0]["enqueued_at"] = 0
    else:
        with store._conn() as con:
            con.execute("UPDATE run_queue SET enqueued_at = '2000-01-01 00:00:00'")
    with pytest.raises(QueueFull):
        submit(second, "runs", "other")
    claimed = second.get_run(original.id)
    assert claimed.claim_owner == "worker"
    assert claimed.claim_expires_at > datetime.now(timezone.utc)
    assert counts(first) == (1, 0, 1, 1)


@pytest.mark.parametrize(
    "endpoint,table",
    [
        ("sessions", "sandbox_sessions"),
        ("runs", "sandbox_runs"),
        ("runs", "run_queue"),
        ("runs", "sandbox_idempotency"),
    ],
)
def test_silently_ignored_insert_cannot_publish_success(endpoint, table, tmp_path, monkeypatch):
    store = SQLiteStore(str(tmp_path / "sandbox.db"))
    monkeypatch.setattr(orchestrator, "get_store", lambda: store)
    monkeypatch.setattr(SandboxOrchestrator, "_workspace_root", lambda self: tmp_path)
    orch = SandboxOrchestrator()
    with store._conn() as con:
        con.execute(f"CREATE TRIGGER omit BEFORE INSERT ON {table} BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(RuntimeError, match="missing admission write"):
        submit(orch, endpoint, "ignored")
    assert counts(orch) == (0, 0, 0, 0)
