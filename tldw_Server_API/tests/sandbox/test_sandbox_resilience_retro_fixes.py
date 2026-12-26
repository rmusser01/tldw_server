"""Regression tests for Sandbox resilience retroactive review fixes (TASK-17895 / #4764, #4761, #4754, #4750, #4749)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from tldw_Server_API.app.api.v1.endpoints import sandbox as sandbox_ep
from tldw_Server_API.app.core.Sandbox import default_service, limits, policy, snapshots, store, streams
from tldw_Server_API.app.core.Sandbox.models import RunSpec, RuntimeType, SessionSpec

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# #4761: Lima image admission runs AFTER select_runtime (503 vs 422 precedence)
# ---------------------------------------------------------------------------


def test_lima_runtime_unavailable_precedes_image_validation_and_preserves_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4761: select_runtime raises RuntimeUnavailable (503) before _admit_lima_image mutates or raises 422."""
    monkeypatch.delenv("TLDW_SANDBOX_LIMA_FAKE_EXEC", raising=False)
    pol = policy.SandboxPolicy(policy.SandboxPolicyConfig(default_runtime=RuntimeType.docker))

    run_spec = RunSpec(session_id=None, runtime=RuntimeType.lima, base_image="alpine:3", command=["echo", "ok"])
    with pytest.raises(policy.SandboxPolicy.RuntimeUnavailable):
        pol.apply_to_run(run_spec, firecracker_available=False, lima_available=False)
    assert run_spec.base_image == "alpine:3"

    sess_spec = SessionSpec(runtime=RuntimeType.lima, base_image="alpine:3")
    with pytest.raises(policy.SandboxPolicy.RuntimeUnavailable):
        pol.apply_to_session(sess_spec, firecracker_available=False, lima_available=False)
    assert sess_spec.base_image == "alpine:3"


# ---------------------------------------------------------------------------
# #4754: Streams _publish gates on _redis_ready & pubsub probes idle sockets
# ---------------------------------------------------------------------------


def test_streams_publish_skips_redis_when_listener_not_ready() -> None:
    """#4754: _publish does not call client.publish when _redis_ready is cleared."""
    hub = streams.RunStreamHub()
    calls: list[tuple[str, bytes]] = []

    class _FakeRedis:
        def publish(self, channel: str, data: bytes) -> int:
            calls.append((channel, data))
            return 1

    hub._redis_client = _FakeRedis()
    hub._redis_ready.clear()

    q = hub.subscribe("run-not-ready")
    hub.publish_event("run-not-ready", "start", {"ok": True})
    hub.drain_buffer("run-not-ready", q)
    assert calls == []

    hub._redis_ready.set()
    hub.publish_event("run-not-ready", "end", {})
    assert len(calls) == 1


def test_streams_pubsub_idle_ping_timeout_drops_half_open_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4754: _listen_to_subscription pings idle pubsub and raises ConnectionError if no pong arrives."""
    hub = streams.RunStreamHub()
    monkeypatch.setattr(hub, "_PUBSUB_PING_INTERVAL_SEC", 0.02)
    monkeypatch.setattr(hub, "_PUBSUB_PONG_TIMEOUT_SEC", 0.03)

    ping_calls = 0

    class _SilentPubSub:
        def subscribe(self, _channel: str) -> None:
            return None

        def get_message(self, timeout: float = 0.25) -> dict[str, Any] | None:
            if not getattr(self, "_acked", False):
                self._acked = True
                return {"type": "subscribe", "channel": hub._redis_channel}
            time.sleep(0.01)
            return None

        def ping(self) -> None:
            nonlocal ping_calls
            ping_calls += 1

        def close(self) -> None:
            return None

    class _Client:
        def pubsub(self, ignore_subscribe_messages: bool = False) -> _SilentPubSub:
            return _SilentPubSub()

    hub._redis_client = _Client()
    with pytest.raises(ConnectionError, match="ping timed out"):
        hub._listen_to_subscription()
    assert ping_calls >= 1
    assert not hub._redis_ready.is_set()


# ---------------------------------------------------------------------------
# #4750: Snapshot TOCTOU, per-directory error isolation, unlocked orphan guard
# ---------------------------------------------------------------------------


def test_snapshot_get_info_handles_stat_toctou_and_quota_isolates_bad_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4750: get_snapshot_info returns None on stat TOCTOU; _quota_groups isolates broken dirs."""
    mgr = snapshots.SnapshotManager(storage_path=str(tmp_path))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi", encoding="utf-8")
    snap = mgr.create_snapshot("sess-good", ws)
    snap_id = snap["snapshot_id"] if isinstance(snap, dict) else snap.snapshot_id

    # Simulate archive disappearing right at stat() inside get_snapshot_info.
    real_stat = Path.stat

    def racing_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self.name.endswith(".tar.gz"):
            raise FileNotFoundError("evicted concurrently")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", racing_stat)
    assert mgr.get_snapshot_info("sess-good", snap_id) is None
    monkeypatch.undo()

    # Inject a second hashed directory whose sidecar references a bad session_id causing _snapshot_dir to raise.
    bad_dir = tmp_path / ("session_id_" + "a" * 32)
    bad_dir.mkdir()
    bad_stem = "snapshot_id_" + "b" * 32
    (bad_dir / f"{bad_stem}.tar.gz").write_bytes(b"orphan")
    (bad_dir / f"{bad_stem}.meta.json").write_text(
        json.dumps({"snapshot_id": bad_stem, "session_id": "bad-sess", "created_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    real_snapshot_dir = mgr._snapshot_dir

    def guarded_snapshot_dir(session_id: str) -> Path:
        if session_id == "bad-sess":
            raise ValueError("symlink escape")
        return real_snapshot_dir(session_id)

    monkeypatch.setattr(mgr, "_snapshot_dir", guarded_snapshot_dir)
    groups = mgr._quota_groups(tmp_path)
    # Good session must still be discovered despite bad-sess raising.
    assert any(raw_id == "sess-good" for raw_id, _ in groups)


def test_enforce_quota_all_sessions_does_not_evict_valid_or_rmdir_unlocked_hashed_dir(
    tmp_path: Path,
) -> None:
    """#4750: When lock_session is provided and raw_session_id is unknown, never rmdir or evict valid pairs."""
    mgr = snapshots.SnapshotManager(storage_path=str(tmp_path))
    hashed_dir = tmp_path / ("session_id_" + "c" * 32)
    hashed_dir.mkdir()
    orphan_stem = "snapshot_id_" + "d" * 32
    (hashed_dir / f"{orphan_stem}.tar.gz").write_bytes(b"orphan-bytes")

    # Also place a valid snapshot pair whose session_id cannot be mapped to this hashed dir
    # so raw_session_id stays None; unlocked maintenance must evict ONLY the orphan, never the valid pair.
    valid_id = "snap-valid-unlocked"
    valid_stem = snapshots.SnapshotManager._safe_storage_component(valid_id, label="snapshot_id")
    (hashed_dir / f"{valid_stem}.tar.gz").write_bytes(b"valid-bytes")
    (hashed_dir / f"{valid_stem}.meta.json").write_text(
        json.dumps({"snapshot_id": valid_id, "session_id": "other-session", "created_at": "2026-01-01T00:00:00Z"}),
        encoding="utf-8",
    )

    locked_ids: list[str] = []

    @contextlib.contextmanager
    def lock_session(sid: str) -> Iterator[None]:
        locked_ids.append(sid)
        yield

    summary = mgr.enforce_quota_all_sessions(max_snapshots=0, max_size_mb=0, lock_session=lock_session)
    assert summary["deleted_snapshots"] == 1
    assert not (hashed_dir / f"{orphan_stem}.tar.gz").exists()
    # Valid pair and directory MUST remain intact without holding the session lock.
    assert (hashed_dir / f"{valid_stem}.tar.gz").exists()
    assert (hashed_dir / f"{valid_stem}.meta.json").exists()
    assert hashed_dir.exists()
    assert locked_ids == []


# ---------------------------------------------------------------------------
# #4749: Artifact collection non-dir root check & safe O_DIRECTORY|O_NOFOLLOW walk
# ---------------------------------------------------------------------------


def test_collect_limited_artifacts_rejects_non_dir_workspace_and_does_not_follow_symlink_subdirs(
    tmp_path: Path,
) -> None:
    """#4749: Non-directory workspace increments nonregular skip; symlinked subdirs are never traversed."""
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hello", encoding="utf-8")
    res_file = limits.collect_limited_artifacts(
        regular_file,
        capture_patterns=["*.txt"],
        max_file_bytes=1024,
        max_total_bytes=4096,
    )
    assert res_file.artifacts == {}
    assert res_file.counters["artifact_skip_invalid"] == 1
    assert res_file.counters["artifact_files_skipped"] == 1

    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "root.fifo"
        os.mkfifo(fifo_path)
        res_fifo = limits.collect_limited_artifacts(
            fifo_path,
            capture_patterns=["*.txt"],
            max_file_bytes=1024,
            max_total_bytes=4096,
        )
        assert res_fifo.artifacts == {}
        assert res_fifo.counters["artifact_skip_nonregular"] == 1
        assert res_fifo.counters["artifact_files_skipped"] == 1

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "ok.txt").write_text("safe", encoding="utf-8")
    (ws / "escape").symlink_to(outside, target_is_directory=True)

    res_ws = limits.collect_limited_artifacts(
        ws,
        capture_patterns=["*.txt", "**/*.txt"],
        max_file_bytes=1024,
        max_total_bytes=4096,
    )
    assert res_ws.artifacts == {"ok.txt": b"safe"}
    assert "escape/secret.txt" not in res_ws.artifacts


# ---------------------------------------------------------------------------
# #4764: Store health AttributeError guard, single-flight coalescing, idempotent DDL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sandbox_store_health_guards_missing_store_and_coalesces_concurrent_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4764: _sandbox_store_health handles broken service handles safely and coalesces concurrent probes."""
    monkeypatch.setattr(default_service, "sandbox_service", SimpleNamespace(_orch=None))
    info, _timings = await sandbox_ep._sandbox_store_health()
    assert info == {"mode": "unknown", "healthy": False, "code": "internal_error"}

    monkeypatch.setattr(default_service, "sandbox_service", SimpleNamespace(_orch=SimpleNamespace(_store=None)))
    info_none, _ = await sandbox_ep._sandbox_store_health()
    assert info_none == {"mode": "unknown", "healthy": False, "code": "internal_error"}

    # Non-finite TTL must be rejected cleanly.
    monkeypatch.setenv("SANDBOX_PUBLIC_HEALTH_CACHE_TTL_SEC", "inf")
    assert sandbox_ep._public_health_cache_ttl_sec() == 0.0
    monkeypatch.delenv("SANDBOX_PUBLIC_HEALTH_CACHE_TTL_SEC", raising=False)

    entered = threading.Event()
    release = threading.Event()
    probe_calls = 0

    def slow_probe() -> None:
        nonlocal probe_calls
        probe_calls += 1
        entered.set()
        release.wait(timeout=5.0)

    store_stub = SimpleNamespace(mode="cluster", check_health=slow_probe)
    monkeypatch.setattr(
        default_service,
        "sandbox_service",
        SimpleNamespace(_orch=SimpleNamespace(_store=store_stub)),
    )
    t1 = asyncio.create_task(sandbox_ep._sandbox_store_health(use_public_cache=True))
    await asyncio.to_thread(entered.wait, 2.0)
    t2 = asyncio.create_task(sandbox_ep._sandbox_store_health(use_public_cache=True))
    t3 = asyncio.create_task(sandbox_ep._sandbox_store_health(use_public_cache=True))
    await asyncio.sleep(0.02)
    # Cancelling the initiator (t1) must NOT abort coalesced waiters (t2, t3).
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    release.set()
    results = await asyncio.gather(t2, t3)
    assert all(item[0]["healthy"] is True for item in results)
    assert probe_calls == 1

    # Public TTL cache serves subsequent calls within TTL without re-probing, then refreshes after expiry.
    monkeypatch.setattr(sandbox_ep, "_SANDBOX_HEALTH_PUBLIC_CACHE", None)
    monkeypatch.setenv("SANDBOX_PUBLIC_HEALTH_CACHE_TTL_SEC", "0.05")
    fast_calls = 0

    def fast_probe() -> None:
        nonlocal fast_calls
        fast_calls += 1

    monkeypatch.setattr(
        default_service,
        "sandbox_service",
        SimpleNamespace(_orch=SimpleNamespace(_store=SimpleNamespace(mode="cluster", check_health=fast_probe))),
    )
    first_info, _ = await sandbox_ep._sandbox_store_health(use_public_cache=True)
    second_info, _ = await sandbox_ep._sandbox_store_health(use_public_cache=True)
    assert first_info["healthy"] is True and second_info["healthy"] is True
    assert fast_calls == 1
    await asyncio.sleep(0.06)
    await sandbox_ep._sandbox_store_health(use_public_cache=True)
    assert fast_calls == 2


def test_sqlite_store_reinit_does_not_drop_existing_workspace_idempotency_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4764: Re-initializing SQLiteStore does not execute unconditional DROP INDEX DDL."""
    db_path = tmp_path / "sandbox.db"
    first = store.SQLiteStore(str(db_path))
    assert first.mode == "sqlite"

    ddl_statements: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        con = real_connect(*args, **kwargs)
        con.set_trace_callback(ddl_statements.append)
        return con

    monkeypatch.setattr(sqlite3, "connect", tracing_connect)
    store.SQLiteStore(str(db_path))
    assert not any("DROP INDEX" in sql.upper() for sql in ddl_statements)

    # Legacy index missing user_id MUST be dropped and upgraded.
    monkeypatch.undo()
    with sqlite3.connect(str(db_path)) as con:
        con.execute("DROP INDEX idx_workspace_volumes_idempotency")
        con.execute(
            "CREATE UNIQUE INDEX idx_workspace_volumes_idempotency ON workspace_volumes(workspace_id, idempotency_key)"
        )
    upgrade_ddl: list[str] = []

    def tracing_upgrade(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        con = real_connect(*args, **kwargs)
        con.set_trace_callback(upgrade_ddl.append)
        return con

    monkeypatch.setattr(sqlite3, "connect", tracing_upgrade)
    store.SQLiteStore(str(db_path))
    assert any("DROP INDEX IF EXISTS IDX_WORKSPACE_VOLUMES_IDEMPOTENCY" in sql.upper() for sql in upgrade_ddl)


def test_postgres_store_init_uses_advisory_lock_and_conditional_index_ddl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4764: PostgresStore._init_db acquires pg_advisory_lock, checks pg_indexes, and uses ADD COLUMN IF NOT EXISTS."""
    executed: list[str] = []

    class _FakeCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def __enter__(self) -> _FakeCursor:
            return self

        def __exit__(self, *_a: object) -> Literal[False]:
            return False

        def execute(self, sql: str, _params: Any = None) -> None:
            self._last_sql = sql
            executed.append(sql)

        def fetchone(self) -> dict[str, Any] | None:
            if "FROM pg_indexes" in self._last_sql:
                return {
                    "indexdef": (
                        "CREATE UNIQUE INDEX idx_workspace_volumes_idempotency ON public.workspace_volumes "
                        "USING btree (workspace_id, user_id, idempotency_key) WHERE (idempotency_key IS NOT NULL)"
                    )
                }
            if "information_schema.columns" in self._last_sql:
                return None
            return None

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *_a: object) -> Literal[False]:
            return False

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    pg = object.__new__(store.PostgresStore)
    monkeypatch.setattr(pg, "_conn", lambda: _FakeConn())
    pg._init_db()

    assert any("pg_advisory_lock" in sql for sql in executed)
    assert any("pg_advisory_unlock" in sql for sql in executed)
    assert not any("DROP INDEX" in sql.upper() for sql in executed)
    assert any("ADD COLUMN IF NOT EXISTS" in sql for sql in executed)
    assert all(
        "table_schema = current_schema()" in sql
        for sql in executed
        if "information_schema.columns" in sql
    )

    # Legacy Postgres index missing WHERE clause MUST be dropped and recreated.
    legacy_executed: list[str] = []

    class _LegacyCursor(_FakeCursor):
        def execute(self, sql: str, _params: Any = None) -> None:
            self._last_sql = sql
            legacy_executed.append(sql)

        def fetchone(self) -> dict[str, Any] | None:
            if "FROM pg_indexes" in self._last_sql:
                return {
                    "indexdef": (
                        "CREATE UNIQUE INDEX idx_workspace_volumes_idempotency "
                        "ON public.workspace_volumes USING btree (workspace_id, idempotency_key)"
                    )
                }
            return None

    class _LegacyConn(_FakeConn):
        def cursor(self) -> _FakeCursor:
            return _LegacyCursor()

    monkeypatch.setattr(pg, "_conn", lambda: _LegacyConn())
    pg._init_db()
    assert any("DROP INDEX IF EXISTS idx_workspace_volumes_idempotency" in sql for sql in legacy_executed)
