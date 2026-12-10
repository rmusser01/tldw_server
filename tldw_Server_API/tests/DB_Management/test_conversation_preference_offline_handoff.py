"""A native, single-consumer offline restore rehearsal for a disposable ChaCha file."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.DB_Backups import backup_sqlite_database_file, restore_sqlite_database_file
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.Persona.policy_evaluator import WorkspaceToolDecision
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import (
    ConversationToolDisableRead,
    capture_conversation_tool_disables,
)
from tldw_Server_API.app.core.Workspaces.conversation_tool_preference_reader import read_conversation_tool_disables
from tldw_Server_API.tests.DB_Management.test_conversation_tool_preferences import _Target
from tldw_Server_API.tests.DB_Management.test_conversation_tool_preferences import target as target

pytestmark = pytest.mark.integration

_TOOL = "notes.search"
_DEFINITIONS = {_TOOL: WorkspaceToolDefinitionRevision("2" * 32, "a" * 64)}
_DECISIONS = {_TOOL: WorkspaceToolDecision("ask", 2, True)}


@dataclass(frozen=True, slots=True)
class _Store:
    path: Path
    owner_id: str
    conversation_id: str

    @property
    def lock_path(self) -> Path:
        return self.path.with_suffix(".handoff.lock")

    @property
    def ready(self) -> Path:
        return self.path.with_suffix(".handoff.ready")

    def observe(self, *, during_read: Callable[[], None] | None = None) -> ConversationToolDisableRead | None:
        with scoped_context(user_id=int(self.owner_id)):
            db = CharactersRAGDB(
                self.path, client_id=self.owner_id, require_existing_sqlite=True,
                backend=DatabaseBackendFactory.create_backend(
                    DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(self.path)),
                ),
            )
            try:
                scope = db.conversation_store.get_scope_revision(self.conversation_id, owner_id=self.owner_id)
                if during_read is not None:
                    during_read()
                return read_conversation_tool_disables(db, scope=scope) if scope is not None else None
            finally:
                db.close_all_connections()


def _consume(store: _Store, channel: Connection) -> None:
    with channel:
        lock = FileLock(store.lock_path, timeout=0)
        if not lock.acquire():
            channel.send(("locked", ()))
            return
        try:
            if not store.ready.is_file():
                channel.send(("not-ready", ()))
                return
            observed = store.observe()
            assert observed is not None
            frozen = capture_conversation_tool_disables(
                scope=observed.scope, observed=observed, current=observed,
                observed_definitions=_DEFINITIONS, current_definitions=_DEFINITIONS,
            )
            assert frozen is not None
            # No SQLite handle remains open, but this worker can still project the frozen turn.
            command = "ready"
            while command != "stop":
                assert command in ("ready", "project")
                result = frozen.project(scope=observed.scope, definitions=_DEFINITIONS, decisions=_DECISIONS)
                assert result is not None and all(_DECISIONS[name] == decision for name, decision in result.items())
                channel.send((command, tuple(result)))
                command = channel.recv()
        finally:
            lock.release()


@contextmanager
def _worker(store: _Store) -> Iterator[tuple[BaseProcess, Connection]]:
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_consume, args=(store, child), daemon=True)
    try:
        process.start()
        child.close()
        yield process, parent
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(15)
            if process.is_alive():
                process.kill()
                process.join(5)
            assert not process.is_alive(), "test-owned consumer did not exit"
        process.close()


def _reply(channel: Connection) -> tuple[str, tuple[str, ...]]:
    assert channel.poll(45), "test-owned consumer did not report its handoff phase"
    return channel.recv()


def _joined(process: BaseProcess) -> None:
    process.join(15)
    assert process.exitcode == 0 and not process.is_alive()


def _assert_start_excluded(store: _Store) -> None:
    with _worker(store) as (contender, channel):
        assert _reply(channel) == ("locked", ())
        _joined(contender)


def _database_bytes(path: Path) -> dict[str, bytes]:
    files = (path, *(Path(f"{path}{suffix}") for suffix in ("-wal", "-shm", "-journal")))
    return {file.name: file.read_bytes() for file in files if file.is_file()}


@pytest.mark.parametrize("target", ["sqlite"], indirect=True)
@pytest.mark.parametrize("snapshot_kind", ["valid", "missing-slot", "corrupt"])
def test_local_handoff_reopens_only_after_worker_exit_and_verified_restore(
    target: _Target, tmp_path: Path, snapshot_kind: str,
) -> None:
    """Exercise the interlock without treating it as a production supervisor."""
    path = target.db.db_path
    assert path == tmp_path / "preference.db" and path.is_file() and not path.is_symlink()
    backup = tmp_path / "handoff-snapshot.db"
    target.install()
    if snapshot_kind == "missing-slot":
        assert target.read() is None
        backup_sqlite_database_file(path, backup)
    target.seed('["notes.search"]')
    expected = target.read()
    assert expected is not None and expected.disabled_names == frozenset({_TOOL})
    if snapshot_kind == "valid":
        backup_sqlite_database_file(path, backup)
    elif snapshot_kind == "corrupt":
        backup.write_bytes(b"not a SQLite snapshot")
    target.change(None)
    live = target.read()
    assert live is not None and live.disabled_names == frozenset()
    target.db.close_all_connections()
    store = _Store(path, target.scope.owner_id, target.scope.conversation_id)
    store.ready.touch(exist_ok=False)

    def restore() -> None:
        with FileLock(store.lock_path, timeout=0):
            store.ready.unlink()
            restore_sqlite_database_file(source_db_path=str(backup), target_db_path=str(store.path))
            if store.observe(during_read=lambda: _assert_start_excluded(store)) == expected:
                store.ready.touch(exist_ok=False)

    with _worker(store) as (old_worker, channel):
        assert _reply(channel) == ("ready", (_TOOL,))
        assert old_worker.is_alive() and old_worker.pid != os.getpid()
        _assert_start_excluded(store)
        with closing(sqlite3.connect(path, timeout=0)) as connection:
            connection.execute("BEGIN EXCLUSIVE")
            connection.rollback()
        before = _database_bytes(path)
        with pytest.raises(LockAcquisitionError):
            restore()
        assert _database_bytes(path) == before
        assert store.ready.is_file() and store.observe() == live
        channel.send("project")
        assert _reply(channel) == ("project", (_TOOL,))
        channel.send("stop")
        _joined(old_worker)

    if snapshot_kind == "corrupt":
        with pytest.raises(sqlite3.DatabaseError, match="file is not a database"):
            restore()
    else:
        restore()

    assert store.ready.is_file() is (snapshot_kind == "valid")
    if snapshot_kind == "missing-slot":
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as connection:
            slot = connection.execute(
                "SELECT conversation_id FROM conversation_tool_preferences WHERE conversation_id = ?",
                (store.conversation_id,),
            ).fetchone()
            assert slot is None
        assert store.observe() is None
    with _worker(store) as (new_worker, channel):
        if snapshot_kind == "valid":
            assert _reply(channel) == ("ready", ())
            channel.send("stop")
        else:
            assert _reply(channel) == ("not-ready", ())
        _joined(new_worker)
