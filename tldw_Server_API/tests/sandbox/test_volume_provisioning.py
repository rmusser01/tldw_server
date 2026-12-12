"""Scoped Sandbox volume upgrades and competing Workspace root requests."""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from tldw_Server_API.app.core.Sandbox import store as sandbox_store
from tldw_Server_API.app.core.Sandbox import workspace_volumes
from tldw_Server_API.app.core.Sandbox.models import WorkspaceVolume, WorkspaceVolumeState
from tldw_Server_API.app.core.Sandbox.store import (
    InMemoryStore,
    PostgresStore,
    SandboxStore,
    SQLiteStore,
)
from tldw_Server_API.app.core.Sandbox.workspace_volumes import SandboxWorkspaceVolumeService

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = pytest.mark.integration


def _request(
    store: SandboxStore, key: str, name: str, user: str = "user", workspace: str = "project"
) -> WorkspaceVolume:
    return SandboxWorkspaceVolumeService(store=store).provision_workspace_volume(
        workspace_id=workspace, user_id=user, display_name=name, idempotency_key=key
    )


def _race(
    stores: list[SandboxStore], key: str, other_name: str
) -> list[WorkspaceVolume | sandbox_store.IdempotencyConflict]:
    """Pause both candidates at ID allocation, after any speculative lookup."""
    barrier = threading.Barrier(2, timeout=5)

    def allocate() -> uuid.UUID:
        barrier.wait()
        return uuid.uuid4()

    def submit(store: SandboxStore, name: str) -> WorkspaceVolume | sandbox_store.IdempotencyConflict:
        try:
            return _request(store, key, name)
        except sandbox_store.IdempotencyConflict as exc:
            return exc

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workspace_volumes, "uuid", SimpleNamespace(uuid4=allocate))
        with ThreadPoolExecutor(max_workers=2) as workers:
            return list(workers.map(submit, stores, ["first", other_name]))


def _exercise_replays(stores: list[SandboxStore]) -> None:
    first, second = _race(stores, "same", "first")
    assert isinstance(first, WorkspaceVolume) and isinstance(second, WorkspaceVolume)
    assert first.id == second.id
    stores[0].update_workspace_volume_state(first.id, state=WorkspaceVolumeState.ready, mount_path="/workspace/one")
    replay = _request(stores[1], "same", "first")
    assert (replay.id, replay.state, replay.mount_path) == (first.id, WorkspaceVolumeState.ready, "/workspace/one")
    assert _request(stores[0], "same", "first", user="other").id != first.id
    assert _request(stores[1], "same", "first", workspace="other").id != first.id
    results = _race(stores, "different", "second")
    (saved,) = [row for row in results if isinstance(row, WorkspaceVolume)]
    (error,) = [row for row in results if isinstance(row, sandbox_store.IdempotencyConflict)]
    assert (error.original_id, error.key) == (saved.id, "different")
    rows = stores[0].list_workspace_volumes_for_workspace("project")
    assert {row.id for row in rows if row.user_id == "user"} == {first.id, saved.id}


def _seed_legacy(connection: Any, *, old_index: str) -> None:
    connection.execute(
        "CREATE TABLE workspace_volumes(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, "
        "user_id TEXT NOT NULL, state TEXT NOT NULL, created_at TEXT, updated_at TEXT)"
    )
    connection.execute("INSERT INTO workspace_volumes VALUES ('old', 'project', 'legacy', 'ready', NULL, NULL)")
    if old_index != "absent":
        connection.execute("ALTER TABLE workspace_volumes ADD COLUMN idempotency_key TEXT")
        scope = "workspace_id, " if old_index == "current" else ""
        connection.execute(
            "CREATE UNIQUE INDEX idx_workspace_volumes_idempotency "
            f"ON workspace_volumes({scope}user_id, idempotency_key) WHERE idempotency_key IS NOT NULL"
        )


def _concurrent_start(factory: Any) -> list[SandboxStore]:
    barrier = threading.Barrier(2, timeout=5)

    def start() -> SandboxStore:
        barrier.wait()
        return factory()

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(start) for _ in range(2)]
        return [future.result(timeout=20) for future in futures]


def test_memory_volume_replays() -> None:
    store = InMemoryStore()
    _exercise_replays([store, store])


@pytest.mark.parametrize("old_index", ["absent", "obsolete", "current"])
def test_sqlite_volume_upgrade_and_replay(tmp_path: Path, old_index: str, monkeypatch: pytest.MonkeyPatch) -> None:
    db = str(tmp_path / "sandbox.db")
    with sqlite3.connect(db) as conn:
        _seed_legacy(conn, old_index=old_index)
    statements: list[str] = []
    original = SQLiteStore._conn

    def traced(store: SQLiteStore) -> sqlite3.Connection:
        connection = original(store)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(SQLiteStore, "_conn", traced)
    stores = _concurrent_start(lambda: SQLiteStore(db))
    if old_index == "current":
        assert not any("DROP INDEX" in sql.upper() for sql in statements)
    assert stores[0].get_workspace_volume("old").state == WorkspaceVolumeState.ready
    _exercise_replays(stores)
    with sqlite3.connect(db) as conn:
        before = conn.execute("PRAGMA schema_version").fetchone()[0]
        SQLiteStore(db)
        assert conn.execute("PRAGMA schema_version").fetchone()[0] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("old_index", ["absent", "obsolete", "current"])
async def test_postgres_volume_upgrade_and_replay(isolated_test_environment: Any, old_index: str) -> None:
    import psycopg

    _, db_name = isolated_test_environment
    dsn = os.environ["TEST_DATABASE_URL"]
    assert urlsplit(dsn).path == f"/{db_name}"
    with psycopg.connect(dsn) as conn:
        _seed_legacy(conn, old_index=old_index)
        query = "SELECT 'idx_workspace_volumes_idempotency'::regclass::oid"
        original = conn.execute(query).fetchone()[0] if old_index == "current" else None
    stores = _concurrent_start(lambda: PostgresStore(dsn))
    assert stores[0].get_workspace_volume("old").state == WorkspaceVolumeState.ready
    _exercise_replays(stores)
    with psycopg.connect(dsn, autocommit=True) as conn:
        before = conn.execute(query).fetchone()[0]
        if original is not None:
            assert before == original
        PostgresStore(dsn)
        assert conn.execute(query).fetchone()[0] == before


def test_sqlite_duplicate_legacy_keys_roll_back_upgrade(tmp_path: Path) -> None:
    db = str(tmp_path / "duplicates.db")
    with sqlite3.connect(db) as conn:
        _seed_legacy(conn, old_index="absent")
        conn.execute("ALTER TABLE workspace_volumes ADD COLUMN idempotency_key TEXT")
        conn.execute("UPDATE workspace_volumes SET idempotency_key='key'")
        conn.execute("INSERT INTO workspace_volumes VALUES ('second', 'project', 'legacy', 'ready', NULL, NULL, 'key')")
        before = conn.execute("PRAGMA schema_version").fetchone()[0]
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        SQLiteStore(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA schema_version").fetchone()[0] == before
        assert conn.execute("SELECT id FROM workspace_volumes ORDER BY id").fetchall() == [("old",), ("second",)]
