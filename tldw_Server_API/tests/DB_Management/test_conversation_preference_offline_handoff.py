"""Native offline restore rehearsals for a disposable ChaCha file."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.DB_Backups import backup_sqlite_database_file
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.Persona.policy_evaluator import WorkspaceToolDecision
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import (
    ConversationToolDisableRead,
    capture_conversation_tool_disables,
)
from tldw_Server_API.app.core.Workspaces.conversation_tool_preference_reader import read_conversation_tool_disables
from tldw_Server_API.tests.DB_Management.test_conversation_tool_preferences import (
    _copy_unfenced_fixture_snapshot,
    _Target,
)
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
    def startup_lock(self) -> Path:
        return self.path.with_suffix(".handoff-startup.lock")

    def slot_lock(self, slot: int) -> Path:
        return self.lock_path if slot == 0 else self.path.with_suffix(f".handoff-{slot}.lock")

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


def _consume(store: _Store, channel: Connection, slot: int) -> None:
    with channel, ExitStack() as lifetime:
        try:
            with FileLock(store.startup_lock, timeout=0):
                lock = FileLock(store.slot_lock(slot), timeout=0)
                if not lock.acquire():
                    channel.send(("locked", ()))
                    return
                lifetime.callback(lock.release)
                if not store.ready.is_file():
                    channel.send(("not-ready", ()))
                    return
        except LockAcquisitionError:
            channel.send(("locked", ()))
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


@contextmanager
def _worker(store: _Store, *, slot: int = 0) -> Iterator[tuple[BaseProcess, Connection]]:
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_consume, args=(store, child, slot), daemon=True)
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


def _assert_start_excluded(store: _Store, *, slot: int = 0) -> None:
    with _worker(store, slot=slot) as (contender, channel):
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
            _copy_unfenced_fixture_snapshot(backup, store.path)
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


def _restore_after_drain(
    store: _Store,
    backup: Path,
    expected: ConversationToolDisableRead,
    workers: tuple[BaseProcess, BaseProcess],
    *,
    during_read: Callable[[], None] | None = None,
) -> None:
    with FileLock(store.startup_lock, timeout=0):
        if store.ready.exists():
            raise LockAcquisitionError("fixture admission is still open")
        if any(worker.exitcode is None for worker in workers):
            raise LockAcquisitionError("original consumer is still running")
        _copy_unfenced_fixture_snapshot(backup, store.path)
        if store.observe(during_read=during_read) == expected:
            store.ready.touch(exist_ok=False)


@pytest.mark.parametrize("target", ["sqlite"], indirect=True)
@pytest.mark.parametrize(
    ("first_slot_to_exit", "verification"),
    [(0, "exact"), (1, "interrupted"), (0, "different-revision")],
    ids=["verified", "verification-interrupted", "different-revision"],
)
def test_two_consumer_handoff_refuses_reconnect_and_requires_both_exits(
    target: _Target, tmp_path: Path, first_slot_to_exit: int, verification: str,
) -> None:
    path = target.db.db_path
    assert path == tmp_path / "preference.db" and path.is_file() and not path.is_symlink()
    store = _Store(path, target.scope.owner_id, target.scope.conversation_id)
    backup = tmp_path / "group-handoff-snapshot.db"
    target.install()
    target.seed('["notes.search"]')
    expected = target.read()
    assert expected is not None and expected.disabled_names == frozenset({_TOOL})
    copied = expected
    if verification == "different-revision":
        target.change('["notes.search"]')
        copied = target.read()
        assert copied is not None
        assert copied.scope == expected.scope and copied.disabled_names == expected.disabled_names
        assert copied.revision != expected.revision
    backup_sqlite_database_file(path, backup)
    target.change(None)
    live = target.read()
    assert live is not None and live.disabled_names == frozenset()
    target.db.close_all_connections()
    store.ready.touch(exist_ok=False)

    def verify_while_startup_is_closed() -> None:
        _assert_start_excluded(store)
        if verification == "interrupted":
            raise RuntimeError("fixture verification was interrupted")

    with ExitStack() as consumers:
        first, first_channel = consumers.enter_context(_worker(store))
        assert _reply(first_channel) == ("ready", (_TOOL,))
        second, second_channel = consumers.enter_context(_worker(store, slot=1))
        assert _reply(second_channel) == ("ready", (_TOOL,))
        assert first.pid != second.pid and first.is_alive() and second.is_alive()
        if verification == "exact":
            _assert_start_excluded(store, slot=1)
        workers = ((first, first_channel), (second, second_channel))
        departing, departing_channel = workers[first_slot_to_exit]
        remaining, remaining_channel = workers[1 - first_slot_to_exit]
        with FileLock(store.startup_lock, timeout=0):
            store.ready.unlink()
        departing_channel.send("stop")
        _joined(departing)

        # This slot is empty, so only the closed admission can refuse a replacement.
        with _worker(store, slot=first_slot_to_exit) as (reconnect, channel):
            assert _reply(channel) == ("not-ready", ())
            _joined(reconnect)
        assert remaining.is_alive()
        remaining_channel.send("project")
        assert _reply(remaining_channel) == ("project", (_TOOL,))
        with closing(sqlite3.connect(path, timeout=0)) as connection:
            connection.execute("BEGIN EXCLUSIVE")
            connection.rollback()
        before = _database_bytes(path)
        with pytest.raises(LockAcquisitionError, match="original consumer is still running"):
            _restore_after_drain(store, backup, expected, (first, second))
        assert _database_bytes(path) == before
        assert not store.ready.exists() and store.observe() == live

        remaining_channel.send("stop")
        _joined(remaining)
        if verification == "interrupted":
            with pytest.raises(RuntimeError, match="fixture verification was interrupted"):
                _restore_after_drain(store, backup, expected, (first, second), during_read=verify_while_startup_is_closed)
        else:
            _restore_after_drain(store, backup, expected, (first, second), during_read=verify_while_startup_is_closed)

    assert store.observe() == copied
    assert store.ready.is_file() is (verification == "exact")
    for slot in (0, 1):
        with _worker(store, slot=slot) as (process, channel):
            if verification != "exact":
                assert _reply(channel) == ("not-ready", ())
            else:
                assert _reply(channel) == ("ready", ())
                channel.send("stop")
            _joined(process)
