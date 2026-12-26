"""Actual Workspace closure and replay contention against receipt-bound writers."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.native_fork_schemas import NativeScopeV1
from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_store import WorkspaceStartupError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    TransactionContextManager,
)
from tldw_Server_API.app.core.Workspaces import chat_startup
from tldw_Server_API.tests.DB_Management.test_conversation_assistant_startup import db_factory as db_factory
from tldw_Server_API.tests.DB_Management.test_workspace_assistant_creation_atomic import creation_db as creation_db
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_acceptance import _start
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_concurrency import _assert_pg_blocker, _warm_worker
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_lifecycle import _receipt, _resurrect

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("writer", ["restore", "sync"])
@pytest.mark.parametrize("hard", [False, True])
def test_receipt_admission_committing_before_closure_is_cascaded(
    creation_db: CharactersRAGDB, db_factory: Callable[[], CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch, writer: str, hard: bool,
) -> None:
    """Real admission locks delay closure; enumeration then includes the committed chat."""
    first = _start(creation_db)
    cid = first.conversation["id"]
    creation_db.soft_delete_conversation(cid, 1)
    closer, observer = db_factory(), db_factory()
    _warm_worker(observer)
    postgres = creation_db.backend_type.value == "postgresql"
    ready = [Event(), Event()]
    start = [Event(), Event()]
    admitted, closing, release = Event(), Event(), Event()
    pids: list[int | None] = [None, None]
    recheck = creation_db.conversation_store._recheck_receipt_admission

    def pause_admitted(*args: Any, **kwargs: Any) -> None:
        """Keep actual Workspace/chat locks until the closure contender is observed."""
        recheck(*args, **kwargs)
        admitted.set()
        assert release.wait(20), "admission was not released"

    if not postgres:
        enter = TransactionContextManager.__enter__

        def observe_begin(manager: TransactionContextManager) -> Any:
            """Observe the closure contender's immediate transaction without a driver callback."""
            if manager.db is closer and start[1].is_set():
                closing.set()
            return enter(manager)

        monkeypatch.setattr(TransactionContextManager, "__enter__", observe_begin)

    def run(index: int) -> None:
        """Initialize both thread-local connections before entering the critical interval."""
        db = creation_db if index == 0 else closer
        pids[index] = _warm_worker(db)
        ready[index].set()
        try:
            assert start[index].wait(20)
            if index == 0:
                _resurrect(db, cid, writer, 2)
            elif hard:
                db.workspace_store.hard_delete_workspace("ws")
            else:
                assert db.workspace_store.delete_workspace("ws", expected_version=2)
        finally:
            db.close_connection()

    monkeypatch.setattr(creation_db.conversation_store, "_recheck_receipt_admission", pause_admitted)
    with ThreadPoolExecutor(max_workers=2) as executor:
        accepting, deleting = executor.submit(run, 0), executor.submit(run, 1)
        try:
            assert all(event.wait(20) for event in ready)
            start[0].set()
            assert admitted.wait(20)
            start[1].set()
            if postgres:
                with observer.transaction() as conn:
                    _assert_pg_blocker(conn, pids[1], pids[0], deleting, owner_lock=True)
            else:
                assert closing.wait(20)
                conn = observer.get_connection()
                conn.execute("PRAGMA busy_timeout = 0")
                with pytest.raises(sqlite3.OperationalError) as blocked:
                    conn.execute("BEGIN IMMEDIATE")
                assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
                assert not deleting.done()
        finally:
            release.set()
            for event in start:
                event.set()
        accepting.result(timeout=20)
        deleting.result(timeout=20)
    with observer.transaction():
        row = observer.get_conversation_by_id(cid, include_deleted=True)
        assert row is None if hard else bool(row["deleted"])
    receipt = _receipt(observer)
    assert receipt["conversation_id"] == (None if hard else cid)
    assert receipt["workspace_id"] == "ws"
    with observer.transaction() as conn:
        assert observer.workspace_chat_startups.count_receipts("user-1", conn=conn) == 1
    with pytest.raises(WorkspaceStartupError) as gone:
        _start(observer)
    assert gone.value.status_code == 404


@pytest.mark.parametrize("writer", ["restore", "sync"])
def test_committed_workspace_closure_blocks_receipt_resurrection_before_insert(
    creation_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, writer: str,
) -> None:
    """H2's real durable closure rejects admission before Sync can lock via INSERT."""
    first = _start(creation_db)
    cid = first.conversation["id"]
    creation_db.soft_delete_conversation(cid, 1)
    assert creation_db.workspace_store._begin_native_workspace_delete("ws", expected_version=2, hard=False)
    conn_type = type(creation_db.get_connection())
    inserted = False
    execute = conn_type.execute

    def observe_execute(conn: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        """Keep real execution; flag only attempts to insert the conversation."""
        nonlocal inserted
        if query.strip().startswith("INSERT INTO conversations"):
            inserted = True
        return execute(conn, query, *args, **kwargs)

    monkeypatch.setattr(conn_type, "execute", observe_execute)
    with pytest.raises(ConflictError, match="workspace_chat_admission_unavailable"):
        _resurrect(creation_db, cid, writer, 2)
    assert not inserted
    with creation_db.transaction():
        row = creation_db.get_conversation_by_id(cid, include_deleted=True)
        assert bool(row["deleted"]) and row["version"] == 2


def test_postgres_sync_transfer_back_to_origin_and_replay_do_not_deadlock(
    creation_db: CharactersRAGDB, db_factory: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay waits on Sync's admission before chat lock, then rejects the burned key."""
    if creation_db.backend_type.value != "postgresql":
        pytest.skip("PostgreSQL Workspace/FK row-lock compatibility")
    first = _start(creation_db)
    cid = first.conversation["id"]
    creation_db.upsert_conversation_from_sync(
        conversation_id=cid, title="Moved", sync_client_id="other-device", object_revision=2,
        object_hash="h", assistant_kind="persona", assistant_id="persona-a",
        persona_memory_mode="read_only", scope_type="global",
    )
    replay_db, observer = db_factory(), db_factory()
    _warm_worker(observer)
    ready = [Event(), Event()]
    start = [Event(), Event()]
    admitted, replaying, release = Event(), Event(), Event()
    pids: list[int | None] = [None, None]
    recheck = creation_db.conversation_store._recheck_receipt_admission
    lock_workspace = replay_db.workspace_chat_startups.lock_receipt_workspace

    def pause_sync(*args: Any, **kwargs: Any) -> None:
        """Hold real destination/chat locks before the FK-bearing update."""
        recheck(*args, **kwargs)
        admitted.set()
        assert release.wait(20)

    def observe_replay(*args: Any, **kwargs: Any) -> Any:
        """Observe replay's actual NO KEY UPDATE Workspace admission."""
        replaying.set()
        return lock_workspace(*args, **kwargs)

    def run(index: int) -> Any:
        """Warm before overlap and use the actual orchestrator/Sync writer."""
        db = creation_db if index == 0 else replay_db
        pids[index] = _warm_worker(db)
        ready[index].set()
        assert start[index].wait(20)
        if index == 0:
            return _resurrect(db, cid, "sync", 2)
        return _start(db)

    monkeypatch.setattr(creation_db.conversation_store, "_recheck_receipt_admission", pause_sync)
    monkeypatch.setattr(replay_db.workspace_chat_startups, "lock_receipt_workspace", observe_replay)
    with ThreadPoolExecutor(max_workers=2) as executor:
        syncing, replay = executor.submit(run, 0), executor.submit(run, 1)
        try:
            assert all(event.wait(20) for event in ready)
            start[0].set()
            assert admitted.wait(20)
            start[1].set()
            assert replaying.wait(20)
            with observer.transaction() as conn:
                _assert_pg_blocker(conn, pids[1], pids[0], replay)
        finally:
            release.set()
            for event in start:
                event.set()
        syncing.result(timeout=20)
        with pytest.raises(WorkspaceStartupError) as changed:
            replay.result(timeout=20)
    assert changed.value.code == "workspace_chat_startup_changed"
    with observer.transaction():
        assert observer.get_conversation_by_id(cid)["workspace_id"] == "ws"


@pytest.mark.parametrize("closed", [False, True])
def test_postgres_receipt_appearing_after_sync_preflight_requires_fresh_admission(
    creation_db: CharactersRAGDB, db_factory: Callable[[], CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch, closed: bool,
) -> None:
    """A real accepted receipt appearing before INSERT cannot bypass its new gate."""
    if creation_db.backend_type.value != "postgresql":
        pytest.skip("SQLite serializes writers before preflight")
    cid = "bdc16e67-8d63-4318-8958-4e8c22365f14"
    monkeypatch.setattr(chat_startup, "uuid4", lambda: cid)
    syncing = db_factory()
    ready, start, preflight, release = Event(), Event(), Event(), Event()
    admit = syncing.conversation_store._lock_receipt_admission
    attempts = 0

    def pause_unassociated(*args: Any, **kwargs: Any) -> bool:
        """Observe actual association, then let strict startup commit before INSERT."""
        nonlocal attempts
        attempts += 1
        associated = admit(*args, **kwargs)
        if attempts == 1:
            assert not associated
            preflight.set()
            assert release.wait(20)
        return associated

    def run_sync() -> None:
        """Warm this independent writer before allowing the preflight race."""
        _warm_worker(syncing)
        ready.set()
        assert start.wait(20)
        _resurrect(syncing, cid, "sync", 2)

    monkeypatch.setattr(syncing.conversation_store, "_lock_receipt_admission", pause_unassociated)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_sync)
        try:
            assert ready.wait(20)
            start.set()
            assert preflight.wait(20)
            first = _start(creation_db)
            assert first.conversation["id"] == cid
            if closed:
                # The real closure writer waits on Sync admission now. Seed this
                # late closure independently to exercise the gate on fresh retry.
                with creation_db.transaction() as conn:
                    conn.execute("UPDATE workspaces SET native_chat_admission_closed = TRUE WHERE id = ?", ("ws",))
        finally:
            release.set()
            start.set()
        if closed:
            with pytest.raises(ConflictError, match="workspace_chat_admission_unavailable"):
                future.result(timeout=20)
        else:
            future.result(timeout=20)
    assert attempts == 2
    with creation_db.transaction():
        row = creation_db.get_conversation_by_id(cid)
        assert (row["version"], row["title"]) == (
            (1, first.conversation["title"]) if closed else (3, "Resurrected")
        )
    assert _receipt(creation_db)["invalidated_at"] is None


@pytest.mark.parametrize("workspace_delete", [False, True], ids=["hard-chat", "soft-workspace"])
def test_postgres_delete_waits_for_native_operation_before_chat_lock(
    creation_db: CharactersRAGDB, db_factory: Callable[[], CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch, workspace_delete: bool,
) -> None:
    """Even native receipt traffic outside publication cannot invert operation/chat locks."""
    if creation_db.backend_type.value != "postgresql":
        pytest.skip("PostgreSQL row-lock ordering")
    scope = NativeScopeV1(kind="workspace", workspace_id="ws") if workspace_delete else NativeScopeV1(kind="global")
    cid = creation_db.add_conversation({
        "title": "Native child", "character_id": 1, "scope_type": scope.kind, "workspace_id": scope.workspace_id,
    })
    owner = AuthorizedNativeOwner("user-1", "native:user-1", scope)
    with creation_db.transaction() as conn:
        creation_db.native_forks.reserve_operation(
            owner, "native_fork_v1", "operation-1", "sha256:one", {"title": "Native child"}, conn=conn,
        )
        conn.execute(
            "UPDATE native_chat_operations SET state = 'committed', child_conversation_id = ?, result_json = '{}' "
            "WHERE client_id = ? AND operation_id = ?", (cid, "user-1", "operation-1"),
        )
        conn.execute(
            "UPDATE conversations SET native_creation_operation_kind = 'native_fork_v1', "
            "native_creation_operation_id = 'operation-1', required_projection_version = 'native-fork-v1' "
            "WHERE id = ?", (cid,),
        )
    native, closer, observer = db_factory(), db_factory(), db_factory()
    _warm_worker(observer)
    ready = [Event(), Event()]
    start = [Event(), Event()]
    receipt_locked, receipt_attempted, release = Event(), Event(), Event()
    pids: list[int | None] = [None, None]
    original = closer.native_forks.mark_child_gone

    def observe_receipt(*args: Any, **kwargs: Any) -> None:
        """Signal immediately before the real native operation FOR UPDATE."""
        receipt_attempted.set()
        original(*args, **kwargs)

    def run(index: int) -> None:
        """Hold the real receipt lock independently of the product guard."""
        db = native if index == 0 else closer
        try:
            pids[index] = _warm_worker(db)
            ready[index].set()
            assert start[index].wait(20)
            if index == 0:
                with db.transaction() as conn:
                    db.native_forks.mark_child_gone("user-1", cid, conn=conn)
                    receipt_locked.set()
                    assert release.wait(20)
            elif workspace_delete:
                assert db.workspace_store.delete_workspace("ws", expected_version=2)
            else:
                assert db.hard_delete_conversation(cid)
        finally:
            db.close_connection()

    monkeypatch.setattr(closer.native_forks, "mark_child_gone", observe_receipt)
    with ThreadPoolExecutor(max_workers=2) as executor:
        holding, deleting = executor.submit(run, 0), executor.submit(run, 1)
        try:
            assert all(event.wait(20) for event in ready)
            start[0].set()
            assert receipt_locked.wait(20)
            start[1].set()
            assert receipt_attempted.wait(20)
            with observer.transaction() as conn:
                _assert_pg_blocker(conn, pids[1], pids[0], deleting)
                assert conn.execute("SELECT id FROM conversations WHERE id = ? FOR UPDATE NOWAIT", (cid,)).fetchone()
        finally:
            release.set()
            for event in start:
                event.set()
        holding.result(timeout=20)
        deleting.result(timeout=20)
    row = observer.get_conversation_by_id(cid, include_deleted=True)
    assert bool(row["deleted"]) if workspace_delete else row is None
