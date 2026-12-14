"""Workspace deletion closes native admission before its staged cascade."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions
from tldw_Server_API.app.api.v1.schemas.native_fork_schemas import NativeScopeV1
from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, LockWaitTimeoutError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
    TransactionContextManager,
)
from tldw_Server_API.tests.DB_Management.test_workspace_chat_startup_concurrency import _assert_pg_blocker, _warm_worker

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(
        db_path=str(tmp_path / "workspace.sqlite"),
        client_id="alice",
        backend=backend,
    )
    database.workspace_store.upsert_workspace("workspace-one", "Workspace One")
    yield database
    database.close_all_connections()


@pytest.fixture
def observer(db: CharactersRAGDB) -> Iterator[CharactersRAGDB]:
    backend = db.backend if db.backend_type == BackendType.POSTGRESQL else None
    database = CharactersRAGDB(db_path=db.db_path_str, client_id=db.client_id, backend=backend)
    try:
        yield database
    finally:
        database.close_connection()


def _child_state(db: CharactersRAGDB, child: str) -> tuple[Any, ...]:
    messages = db.execute_query(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (child,), read_only=True,
    ).fetchall()
    images = db.execute_query(
        "SELECT i.* FROM message_images i JOIN messages m ON i.message_id = m.id "
        "WHERE m.conversation_id = ? ORDER BY i.message_id, i.position", (child,), read_only=True,
    ).fetchall()
    links = db.execute_query(
        "SELECT keyword_id FROM conversation_keywords WHERE conversation_id = ? ORDER BY keyword_id",
        (child,), read_only=True,
    ).fetchall()
    return db.get_conversation_by_id(child, include_deleted=True), [dict(row) for row in messages], [
        dict(row) for row in images
    ], [row["keyword_id"] for row in links]


def test_soft_final_transition_requires_version_and_rolls_back_caller_work(db: CharactersRAGDB) -> None:
    db.workspace_store._begin_native_workspace_delete("workspace-one", expected_version=1, hard=False)

    with pytest.raises(ConflictError, match="workspace_delete_incomplete") as exc_info:
        with db.transaction() as conn:
            conn.execute("UPDATE workspaces SET name = ? WHERE id = ?", ("Caller change", "workspace-one"))
            db.workspace_store._finish_native_workspace_delete(conn, "workspace-one", expected_version=None, hard=False)

    assert exc_info.value.entity == "workspaces"
    assert exc_info.value.entity_id == "workspace-one"
    workspace = db.workspace_store.get_workspace("workspace-one", include_deleted=True)
    assert workspace is not None
    assert workspace["name"] == "Workspace One"
    assert workspace["version"] == 1
    assert not workspace["deleted"]
    assert bool(workspace["native_chat_admission_closed"])


def test_soft_delete_closure_survives_cascade_failure_and_retry(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    store = db.conversation_store
    original = store._soft_delete_conversation

    def fail_once(*args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(store, "_soft_delete_conversation", original)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(store, "_soft_delete_conversation", fail_once)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    workspace = db.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and bool(workspace["native_chat_admission_closed"])
    assert workspace["version"] == 1
    updated = db.workspace_store.update_workspace("workspace-one", {"name": "Renamed before retry"}, expected_version=1)
    assert bool(updated["native_chat_admission_closed"])
    assert db.workspace_store.delete_workspace("workspace-one", expected_version=updated["version"])
    assert db.workspace_store.get_workspace("workspace-one") is None
    stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
    assert stored_conversation is not None
    assert stored_conversation["deleted"]


def test_soft_cascade_second_page_failure_restores_all_history_and_retries(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure after a full page of mutations preserves only the admission fence."""
    child = db.add_conversation({"character_id": 1, "title": "Paged child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
        for index in range(101):
            db.add_message({
                "conversation_id": child, "sender": "user", "content": f"Message {index}",
                "images": [{"data": b"saved-image", "mime": "image/png"}],
            }, conn=conn)
    before = _child_state(observer, child)
    original = db.get_messages_for_conversation
    pages = []

    def fail_second_page(*args: Any, **kwargs: Any) -> Any:
        page = original(*args, **kwargs)
        pages.append(page)
        if len(pages) == 2:
            monkeypatch.setattr(db, "get_messages_for_conversation", original)
            raise RuntimeError("injected second-page failure")
        return page

    monkeypatch.setattr(db, "get_messages_for_conversation", fail_second_page)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    if db.backend_type == BackendType.POSTGRESQL:
        assert db.get_connection()._connection.info.transaction_status.name == "IDLE"
    else:
        assert not db.get_connection().in_transaction
    assert [len(page) for page in pages] == [100, 1]
    assert all(message["images"][0]["image_data"] == b"saved-image" for page in pages for message in page)
    workspace = observer.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and not workspace["deleted"]
    assert bool(workspace["native_chat_admission_closed"]) and workspace["version"] == 1
    assert _child_state(observer, child) == before
    assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    workspace = observer.workspace_store.get_workspace("workspace-one", include_deleted=True)
    assert workspace is not None and workspace["deleted"] and workspace["version"] == 2
    conversation, messages, images, _ = _child_state(observer, child)
    assert conversation["deleted"] and conversation["version"] == before[0]["version"] + 1
    assert conversation["history_version"] == before[0]["history_version"] + 101
    assert len(messages) == 101
    assert all(row["deleted"] and row["version"] == old["version"] + 1 for row, old in zip(messages, before[1], strict=True))
    assert images == before[2]


@pytest.mark.parametrize("fault_at", ["after-child", "after-parent"])
def test_hard_workspace_delete_after_mutation_rolls_back(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, fault_at: str,
) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    keyword = db.add_keyword("Retained keyword")
    assert db.link_conversation_to_keyword(child, keyword)
    db.add_message({"conversation_id": child, "sender": "user", "content": "Retained history"})
    db.workspace_store.upsert_workspace_primary_root("workspace-one", {"root_id": "root-one", "backend": "host_local"})
    db.workspace_store.add_workspace_resource_membership(
        "workspace-one", {"resource_type": "media", "resource_id": "101", "role": "source"}, user_id="alice",
    )
    owner = AuthorizedNativeOwner("alice", "native:alice", NativeScopeV1(kind="workspace", workspace_id="workspace-one"))
    with db.transaction() as conn:
        db.native_forks.reserve_operation(owner, "native_fork_v1", "operation-1", "sha256:one", {}, conn=conn)
        conn.execute(
            "UPDATE native_chat_operations SET state = 'committed', child_conversation_id = ?, result_json = '{}' "
            "WHERE client_id = ? AND operation_id = ?", (child, "alice", "operation-1"),
        )
        db.workspace_chat_startups.insert_receipt("alice", "a" * 64, "b" * 64, "c" * 64, "workspace-one", child, conn=conn)

    def receipt_state(database: CharactersRAGDB) -> tuple[dict[str, Any], dict[str, Any]]:
        with database.transaction() as conn:
            native = conn.execute("SELECT * FROM native_chat_operations WHERE operation_id = ?", ("operation-1",)).fetchone()
            startup = database.workspace_chat_startups.get_receipt("alice", "a" * 64, conn=conn)
            return dict(native), startup

    def dependent_rows(database: CharactersRAGDB) -> list[dict[str, Any] | None]:
        rows = []
        for query in (
            "SELECT * FROM workspace_project_roots WHERE workspace_id = ?",
            "SELECT * FROM workspace_resource_memberships WHERE workspace_id = ?",
        ):
            row = database.execute_query(query, ("workspace-one",), read_only=True).fetchone()
            rows.append(dict(row) if row is not None else None)
        return rows

    before = _child_state(observer, child)
    before_workspace = observer.workspace_store.get_workspace("workspace-one", include_deleted=True)
    before_dependents = dependent_rows(observer)
    assert all(row is not None for row in before_dependents)
    before_receipts = receipt_state(observer)
    original = db.hard_delete_conversation
    connection_type = type(db.get_connection())
    execute = connection_type.execute
    fault_message = f"injected hard workspace cascade failure {fault_at}"

    def delete_then_fail(conversation_id: str) -> None:
        assert original(conversation_id)
        assert db.get_conversation_by_id(conversation_id, include_deleted=True) is None
        raise RuntimeError(fault_message)

    def fail_after_parent(conn: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        cursor = execute(conn, query, *args, **kwargs)
        if query == "DELETE FROM workspaces WHERE id = ? AND client_id = ?":
            assert cursor.rowcount == 1
            assert dependent_rows(db) == [None, None]
            assert db.workspace_store.get_workspace("workspace-one", include_deleted=True) is None
            raise RuntimeError(fault_message)
        return cursor

    with monkeypatch.context() as patch:
        if fault_at == "after-child":
            patch.setattr(db, "hard_delete_conversation", delete_then_fail)
        else:
            patch.setattr(connection_type, "execute", fail_after_parent)
        with pytest.raises(ConflictError, match="workspace_delete_incomplete") as caught:
            db.workspace_store.hard_delete_workspace("workspace-one")
    assert str(caught.value.__cause__) == fault_message
    workspace = observer.workspace_store.get_workspace("workspace-one", include_deleted=True)
    assert workspace == {**before_workspace, "native_chat_admission_closed": True}
    assert _child_state(observer, child) == before
    assert dependent_rows(observer) == before_dependents
    assert receipt_state(observer) == before_receipts

    db.workspace_store.hard_delete_workspace("workspace-one")
    assert observer.workspace_store.get_workspace("workspace-one", include_deleted=True) is None
    assert _child_state(observer, child) == (None, [], [], [])
    assert dependent_rows(observer) == [None, None]
    native, startup = receipt_state(observer)
    assert (native["state"], startup["conversation_id"]) == ("gone", None)


def test_soft_workspace_delete_does_not_ignore_missing_message_write(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    for content in ("First", "Second"):
        db.add_message({"conversation_id": child, "sender": "user", "content": content})
    before = _child_state(observer, child)
    delete_message = db.soft_delete_message
    attempts = 0

    def fail_second(*args: Any, **kwargs: Any) -> bool:
        nonlocal attempts
        attempts += 1
        return False if attempts == 2 else delete_message(*args, **kwargs)

    monkeypatch.setattr(db, "soft_delete_message", fail_second)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    assert attempts == 2
    assert _child_state(observer, child) == before
    workspace = observer.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and workspace["native_chat_admission_closed"]


def _mutate_local_conversation(db: CharactersRAGDB, child: str, action: str) -> bool:
    if action == "update":
        return db.update_conversation(child, {"title": "Updated"}, 1)
    if action == "restore":
        return db.restore_conversation(child, 2)
    if action == "soft-delete":
        return db.soft_delete_conversation(child, 1)
    return db.hard_delete_conversation(child)


@pytest.mark.parametrize("action", ["update", "soft-delete", "restore", "hard-delete"])
def test_local_conversation_lifecycle_refuses_ordinary_borrowed_work(
    db: CharactersRAGDB, observer: CharactersRAGDB, action: str,
) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child"})
    if action == "restore":
        assert db.soft_delete_conversation(child, 1)
    before = observer.get_conversation_by_id(child, include_deleted=True)

    with db.transaction() as conn:
        conn.execute("UPDATE workspaces SET name = 'Caller work' WHERE id = 'workspace-one'")
        with pytest.raises(InputError, match="Keyword publication requires a fresh"):
            _mutate_local_conversation(db, child, action)
        assert observer.workspace_store.get_workspace("workspace-one")["name"] == "Workspace One"

    assert observer.workspace_store.get_workspace("workspace-one")["name"] == "Caller work"
    assert observer.get_conversation_by_id(child, include_deleted=True) == before


@pytest.mark.parametrize("action", ["update", "soft-delete", "restore", "hard-delete"])
def test_local_conversation_lifecycle_joins_and_rolls_back_with_admitted_work(
    db: CharactersRAGDB, observer: CharactersRAGDB, action: str,
) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child"})
    if action == "restore":
        assert db.soft_delete_conversation(child, 1)
    before = observer.get_conversation_by_id(child, include_deleted=True)

    with pytest.raises(RuntimeError, match="rollback caller"):
        with db._keyword_publication():
            assert _mutate_local_conversation(db, child, action)
            assert db.get_conversation_by_id(child, include_deleted=True) != before
            assert observer.get_conversation_by_id(child, include_deleted=True) == before
            raise RuntimeError("rollback caller")
    assert observer.get_conversation_by_id(child, include_deleted=True) == before


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("kind", ["conversation", "note", "collection"])
def test_sqlite_new_keyword_link_requires_active_subject(db: CharactersRAGDB, kind: str) -> None:
    if kind == "conversation":
        subject, table = db.add_conversation({"character_id": 1, "title": "Child"}), "conversations"
    elif kind == "note":
        subject, table = db.add_note("Note", "Body"), "notes"
    else:
        subject, table = db.add_keyword_collection("Collection"), "keyword_collections"
    retained, new = db.add_keyword("Retained"), db.add_keyword("New")
    link = getattr(db, f"link_{kind}_to_keyword")
    unlink = getattr(db, f"unlink_{kind}_from_keyword")
    assert link(subject, retained)
    with db.transaction() as conn:
        conn.execute(f"UPDATE {table} SET deleted = 1 WHERE id = ?", (subject,))  # nosec B608 - fixed test tables.

    with pytest.raises(ConflictError, match="Referenced record not found"):
        link(subject, new)
    assert not link(subject, retained)
    assert unlink(subject, retained)
    with db.transaction() as conn:
        conn.execute(f"DELETE FROM {table} WHERE id = ?", (subject,))  # nosec B608 - fixed test tables.
    with pytest.raises(ConflictError, match="Referenced record not found"):
        link(subject, new)
    assert not unlink(subject, new)


@pytest.mark.parametrize("lifecycle", ["workspace-soft", "conversation-hard"])
@pytest.mark.parametrize("delete_first", [True, False], ids=["delete-first", "writer-first"])
@pytest.mark.parametrize("roll_back", [False, True], ids=["commit", "rollback"])
def test_lifecycle_and_real_keyword_writer_serialize(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
    lifecycle: str, delete_first: bool, roll_back: bool,
) -> None:
    workspace_delete = lifecycle == "workspace-soft"
    postgres = db.backend_type == BackendType.POSTGRESQL
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    keyword = db.add_keyword("Racing keyword")
    writer = CharactersRAGDB(
        db_path=db.db_path_str, client_id="alice" if postgres else "writer-device",
        backend=db.backend if postgres else None,
    )
    before = _child_state(observer, child)
    ready = [threading.Event(), threading.Event()]
    start = [threading.Event(), threading.Event()]
    held, release, sqlite_begin = threading.Event(), threading.Event(), threading.Event()
    pids = [None, None]
    first_db, second_db = (db, writer) if delete_first else (writer, db)

    class AbortFirst(RuntimeError):
        """Request rollback only after the first writer's real mutation."""

    def hold_first() -> None:
        held.set()
        assert release.wait(10), "first writer was not released"
        if roll_back:
            raise AbortFirst

    if workspace_delete and delete_first:
        finish = db.workspace_store._finish_native_workspace_delete

        def hold_finish(*args: Any, **kwargs: Any) -> None:
            finish(*args, **kwargs)
            hold_first()

        monkeypatch.setattr(db.workspace_store, "_finish_native_workspace_delete", hold_finish)

    if not postgres:
        enter = TransactionContextManager.__enter__

        def observe_begin(manager: TransactionContextManager) -> Any:
            if manager.db is second_db and start[1].is_set():
                sqlite_begin.set()
            return enter(manager)

        monkeypatch.setattr(TransactionContextManager, "__enter__", observe_begin)

    def run(index: int) -> bool:
        database = first_db if index == 0 else second_db
        try:
            pids[index] = _warm_worker(database)
            ready[index].set()
            assert start[index].wait(10)
            if database is writer:
                with writer._keyword_publication():
                    assert writer.link_conversation_to_keyword(child, keyword)
                    if index == 0:
                        hold_first()
            elif workspace_delete:
                assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)
            elif index == 0:
                with db._keyword_publication():
                    assert db.hard_delete_conversation(child)
                    hold_first()
            else:
                assert db.hard_delete_conversation(child)
            return True
        finally:
            database.close_connection()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = (pool.submit(run, index) for index in range(2))
            try:
                assert all(event.wait(10) for event in ready)
                start[0].set()
                assert held.wait(10)
                start[1].set()
                if postgres:
                    assert pids[0] != pids[1]
                    with observer.transaction() as conn:
                        _assert_pg_blocker(conn, pids[1], pids[0], second, owner_lock=True)
                else:
                    assert sqlite_begin.wait(10)
                    conn = observer.get_connection()
                    conn.execute("PRAGMA busy_timeout = 0")
                    with pytest.raises(sqlite3.OperationalError) as blocked:
                        conn.execute("BEGIN IMMEDIATE")
                    assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
                    assert not second.done()
                assert _child_state(observer, child) == before
                workspace = observer.workspace_store.get_workspace("workspace-one")
                assert bool(workspace["native_chat_admission_closed"]) == (workspace_delete and delete_first)
            finally:
                release.set()
                for event in start:
                    event.set()
            if roll_back:
                if delete_first and workspace_delete:
                    with pytest.raises(ConflictError, match="workspace_delete_incomplete") as fault:
                        first.result(timeout=10)
                    assert isinstance(fault.value.__cause__, AbortFirst)
                else:
                    with pytest.raises(AbortFirst):
                        first.result(timeout=10)
            else:
                assert first.result(timeout=10)
            if delete_first and not roll_back:
                with pytest.raises(ConflictError, match="Referenced record not found"):
                    second.result(timeout=10)
            else:
                assert second.result(timeout=10)
    finally:
        writer.close_connection()

    deletion_committed = not (delete_first and roll_back)
    link_committed = (delete_first and roll_back) or (not delete_first and not roll_back)
    conversation, _, _, links = _child_state(observer, child)
    if deletion_committed and not workspace_delete:
        assert conversation is None and not links
    else:
        assert conversation["workspace_id"] == "workspace-one"
        assert bool(conversation["deleted"]) == deletion_committed
        assert conversation["version"] == 1 + int(deletion_committed)
        assert links == ([keyword] if link_committed else [])
    workspace = observer.workspace_store.get_workspace("workspace-one", include_deleted=True)
    assert bool(workspace["deleted"]) == (workspace_delete and deletion_committed)
    assert bool(workspace["native_chat_admission_closed"]) == workspace_delete
    change = observer.execute_query(
        "SELECT operation FROM sync_log WHERE entity = 'conversation_keywords'", read_only=True,
    ).fetchall()
    assert [row["operation"] for row in change] == (["create"] if link_committed else [])


@pytest.mark.parametrize("hard", [False, True])
def test_admission_closure_commits_before_conversation_enumeration(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool,
) -> None:
    enumerating = threading.Event()
    allow_enumeration = threading.Event()
    original = db.execute_query
    results: dict[str, bool | Exception] = {}
    enumeration_prefix = (
        "SELECT id FROM conversations WHERE workspace_id"
        if hard else "SELECT id, version FROM conversations WHERE workspace_id"
    )

    def pause_at_enumeration(query: str, params: tuple[Any, ...] = (), **kwargs: Any) -> Any:
        if query.startswith(enumeration_prefix):
            enumerating.set()
            assert allow_enumeration.wait(timeout=10)
        return original(query, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", pause_at_enumeration)

    def delete() -> None:
        try:
            if hard:
                db.workspace_store.hard_delete_workspace("workspace-one")
            else:
                results["deleted"] = db.workspace_store.delete_workspace("workspace-one", expected_version=1)
            results["completed"] = True
        except Exception as exc:  # noqa: BLE001 - surfaced below
            results["error"] = exc
        finally:
            db.close_connection()

    thread = threading.Thread(target=delete)
    thread.start()
    try:
        assert enumerating.wait(timeout=10)
        workspace = observer.workspace_store.get_workspace("workspace-one")
        assert workspace is not None and bool(workspace["native_chat_admission_closed"])
        assert workspace["version"] == 1
        if db.backend_type == BackendType.POSTGRESQL:
            with pytest.raises(LockWaitTimeoutError), observer.transaction() as conn:
                conn.execute("SELECT id FROM workspaces WHERE id = ? FOR KEY SHARE NOWAIT", ("workspace-one",))
    finally:
        allow_enumeration.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    if "error" in results:
        raise results["error"]
    assert results["completed"] is True
    deleted_workspace = db.workspace_store.get_workspace("workspace-one", include_deleted=True)
    if hard:
        assert deleted_workspace is None
    else:
        assert results["deleted"] is True
        assert deleted_workspace is not None
        assert deleted_workspace["deleted"]


@pytest.mark.parametrize("hard", [False, True])
def test_workspace_staged_delete_rejects_enclosing_transaction_without_committing_caller(db: CharactersRAGDB, hard: bool) -> None:
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction() as conn:
            conn.execute("UPDATE workspaces SET name = 'Caller change' WHERE id = 'workspace-one'")
            with pytest.raises(ConflictError, match="outermost"):
                if hard:
                    db.workspace_store.hard_delete_workspace("workspace-one")
                else:
                    db.workspace_store.delete_workspace("workspace-one", expected_version=1)
            raise RuntimeError("caller rollback")
    workspace = db.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and workspace["name"] == "Workspace One"
    assert not bool(workspace["native_chat_admission_closed"])


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
def test_sqlite_workspace_delete_refuses_borrowed_work_without_probing_connection(
    db: CharactersRAGDB, observer: CharactersRAGDB,
) -> None:
    """A suspended caller callback must not run in a checkout health probe."""
    with db.transaction() as conn:
        conn.execute("UPDATE workspaces SET name = 'Caller rename' WHERE id = 'workspace-one'")
        conn.set_progress_handler(lambda: 1, 1)
        try:
            with pytest.raises(ConflictError, match="outermost"):
                db.workspace_store.delete_workspace("workspace-one", expected_version=1)
        finally:
            conn.set_progress_handler(None, 0)
        assert conn.in_transaction
        assert observer.workspace_store.get_workspace("workspace-one")["name"] == "Workspace One"
    workspace = observer.workspace_store.get_workspace("workspace-one")
    assert workspace["name"] == "Caller rename" and not workspace["native_chat_admission_closed"]


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
def test_sqlite_workspace_closure_requires_a_written_row(db: CharactersRAGDB, observer: CharactersRAGDB) -> None:
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER ignore_closure BEFORE UPDATE OF native_chat_admission_closed ON workspaces "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store._begin_native_workspace_delete("workspace-one", expected_version=1, hard=False)
    workspace = observer.workspace_store.get_workspace("workspace-one")
    assert workspace["version"] == 1 and not workspace["native_chat_admission_closed"]


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("committed_cleanup", [False, True], ids=["unknown", "committed-cleanup"])
def test_workspace_cascade_does_not_relabel_settlement_error(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
    hard: bool, committed_cleanup: bool,
) -> None:
    raw = db.get_connection()
    commit = raw._publication_owner_commit
    commits = 0

    def fail_refresh() -> None:
        raise RuntimeError("controlled cleanup failure")

    def settle(control: Any) -> None:
        nonlocal commits
        commits += 1
        if commits == 1:
            commit(control)
        elif committed_cleanup:
            commit(control)
            monkeypatch.setattr(raw, "_refresh_publication_authorizer", fail_refresh)
        else:
            with control.owner_control(raw, "commit"):
                sqlite3.Connection.commit(raw)
            raise RuntimeError("controlled ambiguous commit")

    monkeypatch.setattr(raw, "_publication_owner_commit", settle)
    if committed_cleanup:
        error, diagnostic = KeywordPublicationCommittedCleanupError, "committed but cleanup failed"
    else:
        error, diagnostic = CharactersRAGDBError, "settlement outcome is unknown"
    with pytest.raises(error, match=diagnostic):
        if hard:
            db.workspace_store.hard_delete_workspace("workspace-one")
        else:
            db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    assert commits == 2
    workspace = observer.workspace_store.get_workspace("workspace-one", include_deleted=True)
    if hard:
        assert workspace is None
    else:
        assert workspace["deleted"] and workspace["native_chat_admission_closed"] and workspace["version"] == 2


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("hard", [False, True])
def test_workspace_closure_only_commit_cleanup_failure_allows_retry(
    db: CharactersRAGDB, observer: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool,
) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    before = _child_state(observer, child)
    raw = db.get_connection()
    commit = raw._publication_owner_commit

    def fail_refresh() -> None:
        raise RuntimeError("controlled closure cleanup failure")

    def commit_closure(control: Any) -> None:
        commit(control)
        monkeypatch.setattr(raw, "_refresh_publication_authorizer", fail_refresh)

    def delete() -> None:
        if hard:
            db.workspace_store.hard_delete_workspace("workspace-one")
        else:
            assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)

    monkeypatch.setattr(raw, "_publication_owner_commit", commit_closure)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete") as fault:
        delete()
    assert isinstance(fault.value.__cause__, KeywordPublicationCommittedCleanupError)
    workspace = observer.workspace_store.get_workspace("workspace-one")
    assert workspace["native_chat_admission_closed"] and workspace["version"] == 1
    assert _child_state(observer, child) == before
    delete()
    assert observer.workspace_store.get_workspace("workspace-one") is None
    assert observer.get_conversation_by_id(child) is None


def test_hard_delete_closure_survives_cascade_failure_and_retry(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    original = db.hard_delete_conversation

    def fail_once(conversation_id: str) -> None:
        monkeypatch.setattr(db, "hard_delete_conversation", original)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(db, "hard_delete_conversation", fail_once)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.hard_delete_workspace("workspace-one")
    workspace = db.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and bool(workspace["native_chat_admission_closed"])
    db.workspace_store.hard_delete_workspace("workspace-one")
    assert db.workspace_store.get_workspace("workspace-one", include_deleted=True) is None


@pytest.mark.parametrize(("hard", "failure_at"), [(False, "messages"), (False, "conversation"), (True, "conversation")])
def test_failed_cascade_releases_owned_reads_before_immediate_retry(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool, failure_at: str,
) -> None:
    """A failed read or child deletion must not leave the next delete nested."""
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    if failure_at == "messages":
        target, method = db, "get_messages_for_conversation"
    elif hard:
        target, method = db, "hard_delete_conversation"
    else:
        target, method = db.conversation_store, "_soft_delete_conversation"
    original = getattr(target, method)

    def fail_once(*args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(target, method, original)
        if failure_at == "messages":
            original(*args, **kwargs)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(target, method, fail_once)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        if hard:
            db.workspace_store.hard_delete_workspace("workspace-one")
        else:
            db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    if db.backend_type == BackendType.POSTGRESQL:
        assert db.get_connection()._connection.info.transaction_status.name == "IDLE"
    else:
        assert not db.get_connection().in_transaction
    workspace = db.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and bool(workspace["native_chat_admission_closed"])
    assert workspace["version"] == 1
    if hard:
        db.workspace_store.hard_delete_workspace("workspace-one")
        assert db.get_conversation_by_id(child, include_deleted=True) is None
    else:
        assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)
        stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
        assert stored_conversation is not None
        assert stored_conversation["deleted"]
    assert db.workspace_store.get_workspace("workspace-one") is None


@pytest.mark.parametrize(("hard", "trashed"), [(False, False), (True, False), (True, True)])
def test_final_transition_preserves_workspace_when_protected_chat_was_missed(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool, trashed: bool) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    if trashed:
        db.soft_delete_conversation(child, expected_version=1)
    original = db.execute_query

    def miss_enumeration(query: str, params: tuple[Any, ...] = (), **kwargs: Any) -> Any:
        if query.startswith("SELECT id") and "FROM conversations WHERE workspace_id" in query:
            monkeypatch.setattr(db, "execute_query", original)
            return original("SELECT id FROM conversations WHERE 1 = 0", ())
        return original(query, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", miss_enumeration)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        if hard:
            db.workspace_store.hard_delete_workspace("workspace-one")
        else:
            db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    workspace = db.workspace_store.get_workspace("workspace-one", include_deleted=True)
    assert workspace is not None and bool(workspace["native_chat_admission_closed"])
    assert not workspace["deleted"]
    stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
    assert stored_conversation is not None
    assert stored_conversation["workspace_id"] == "workspace-one"


def test_stale_soft_delete_does_not_close_admission(db: CharactersRAGDB) -> None:
    with pytest.raises(ConflictError, match="version mismatch"):
        db.workspace_store.delete_workspace("workspace-one", expected_version=0)
    stored_workspace = db.workspace_store.get_workspace("workspace-one")
    assert stored_workspace is not None
    assert not bool(stored_workspace["native_chat_admission_closed"])


def test_other_owner_cannot_close_or_delete_workspace(db: CharactersRAGDB) -> None:
    other = CharactersRAGDB(db_path=db.db_path_str, client_id="bob", backend=db.backend)
    try:
        with pytest.raises(ConflictError, match="not found"):
            other.workspace_store.delete_workspace("workspace-one", expected_version=1)
        other.workspace_store.hard_delete_workspace("workspace-one")
        workspace = db.workspace_store.get_workspace("workspace-one")
        assert workspace is not None and not bool(workspace["native_chat_admission_closed"])
    finally:
        other.close_connection()


def test_hard_delete_missing_workspace_remains_idempotent(db: CharactersRAGDB) -> None:
    db.workspace_store.hard_delete_workspace("workspace-one")
    db.workspace_store.hard_delete_workspace("workspace-one")
    assert db.workspace_store.get_workspace("workspace-one", include_deleted=True) is None


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("typed_asset", [False, True])
def test_protected_restore_requires_open_workspace(db: CharactersRAGDB, closed: bool, typed_asset: bool) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        if typed_asset:
            conn.execute("UPDATE conversations SET native_bundle_json = '{}' WHERE id = ?", (child,))
        else:
            conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    db.soft_delete_conversation(child, expected_version=1)
    if closed:
        with db.transaction() as conn:
            conn.execute("UPDATE workspaces SET native_chat_admission_closed = ? WHERE id = ?", (True, "workspace-one"))
        with pytest.raises(ConflictError, match="workspace_native_unavailable"):
            db.restore_conversation(child, expected_version=2)
        stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
        assert stored_conversation is not None
        assert stored_conversation["deleted"]
    else:
        assert db.restore_conversation(child, expected_version=2)
        stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
        assert stored_conversation is not None
        assert not stored_conversation["deleted"]


def test_protected_restore_rejects_other_owner(db: CharactersRAGDB) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    db.soft_delete_conversation(child, expected_version=1)
    other = CharactersRAGDB(db_path=db.db_path_str, client_id="bob", backend=db.backend)
    try:
        with pytest.raises(ConflictError):
            other.restore_conversation(child, expected_version=2)
        stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
        assert stored_conversation is not None
        assert stored_conversation["deleted"]
    finally:
        other.close_connection()


def test_protected_restore_cannot_reopen_deleted_workspace(db: CharactersRAGDB) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    db.soft_delete_conversation(child, expected_version=1)
    assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    with pytest.raises(ConflictError, match="workspace_native_unavailable"):
        db.restore_conversation(child, expected_version=2)
    stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
    assert stored_conversation is not None
    assert stored_conversation["deleted"]


def test_resume_state_retains_snapshot_bound_assistant_identity(db: CharactersRAGDB) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Snapshot-bound child"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute(
            "UPDATE conversations SET character_id = NULL, assistant_kind = ?, assistant_id = ? WHERE id = ?",
            ("character", f"snapshot:{child}", child),
        )
    assert db.conversation_resume_store.get_roleplay_resume_state(child)["conversation"]["assistant_binding_mode"] is None
    with db.transaction() as conn:
        conn.execute(
            "UPDATE conversations SET required_projection_version = ?, "
            "native_creation_operation_kind = ?, native_creation_operation_id = ? WHERE id = ?",
            ("native-fork-v1", "native_fork_v1", "source-fork", child),
        )
    state = db.conversation_resume_store.get_roleplay_resume_state(child)
    assert state["conversation"]["assistant_binding_mode"] == "snapshot_v1"


@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("commit", [False, True])
def test_postgres_workspace_delete_rejects_caller_owned_driver_transaction(db: CharactersRAGDB, hard: bool, commit: bool) -> None:
    """Rejected deletion leaves driver-owned work for the caller to settle."""
    if db.backend_type != BackendType.POSTGRESQL:
        pytest.skip("PostgreSQL driver transaction behavior")
    db.execute_query(
        "UPDATE workspaces SET name = ? WHERE id = ?",
        ("Uncommitted rename", "workspace-one"),
        commit=False,
    )
    raw = db.get_connection()._connection
    assert raw.info.transaction_status.name == "INTRANS"
    try:
        with pytest.raises(ConflictError, match="outermost transaction"):
            if hard:
                db.workspace_store.hard_delete_workspace("workspace-one")
            else:
                db.workspace_store.delete_workspace("workspace-one", expected_version=1)
        assert raw.info.transaction_status.name == "INTRANS"
        workspace = db.workspace_store.get_workspace("workspace-one")
        assert workspace is not None
        assert workspace["name"] == "Uncommitted rename"
        assert not bool(workspace["native_chat_admission_closed"])
        if commit:
            raw.commit()
        else:
            raw.rollback()
    finally:
        raw.rollback()
    expected_name = "Uncommitted rename" if commit else "Workspace One"
    stored_workspace = db.workspace_store.get_workspace("workspace-one")
    assert stored_workspace is not None
    assert stored_workspace["name"] == expected_name


def test_workspace_delete_guard_reads_postgres_driver_transaction_status(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = SimpleNamespace(info=SimpleNamespace(transaction_status=SimpleNamespace(name="INTRANS")))
    backend = SimpleNamespace(_tx_depth=lambda _connection: 0)
    fake_db = CharactersRAGDB.__new__(CharactersRAGDB)
    fake_db._backend = PostgreSQLBackend.__new__(PostgreSQLBackend)
    fake_db._uses_shared_content_backend = False
    fake_db._local = threading.local()
    monkeypatch.setattr(fake_db, "get_connection", lambda: SimpleNamespace(_connection=raw, _backend=backend))
    monkeypatch.setattr(fake_db, "_connection_state", lambda: SimpleNamespace(tx_depth=0))
    with pytest.raises(ConflictError, match="outermost transaction"):
        WorkspaceStore(fake_db.ctx)._require_outermost_workspace_delete("workspace-one")


def test_active_only_restore_validation_never_reactivates_a_deleted_chat(db: CharactersRAGDB) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    db.soft_delete_conversation(child, expected_version=1)
    with pytest.raises(ConflictError, match="chat_restore_state_changed"):
        db.restore_conversation(child, expected_version=2, require_already_active=True)
    stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
    assert stored_conversation is not None
    assert stored_conversation["deleted"]


def test_active_restore_endpoint_rejects_delete_between_read_and_validation(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Racing child"})
    assert child is not None
    original_get = db.get_conversation_by_id

    def read_then_delete(conversation_id: str, include_deleted: bool = False) -> Any:
        snapshot = original_get(conversation_id, include_deleted=include_deleted)
        if include_deleted and snapshot and not snapshot["deleted"]:
            db.soft_delete_conversation(conversation_id, expected_version=snapshot["version"])
        return snapshot

    monkeypatch.setattr(db, "get_conversation_by_id", read_then_delete)
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(character_chat_sessions.restore_chat_session(
            chat_id=child,
            expected_version=2,
            scope_type=None,
            workspace_id=None,
            db=db,
            current_user=User(id="alice", username="alice"),
        ))
    assert exc_info.value.status_code == 409
    row = original_get(child, include_deleted=True)
    assert row is not None
    assert row["deleted"] and row["version"] == 2


@pytest.mark.parametrize("typed_asset", [False, True])
@pytest.mark.parametrize("trashed", [False, True])
def test_sync_upsert_cannot_reparent_or_revive_protected_chat(db: CharactersRAGDB, typed_asset: bool, trashed: bool) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        if typed_asset:
            conn.execute("UPDATE conversations SET native_bundle_json = '{}' WHERE id = ?", (child,))
        else:
            conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    if trashed:
        db.soft_delete_conversation(child, expected_version=1)
    before = db.get_conversation_by_id(child, include_deleted=True)
    with pytest.raises(ConflictError, match="native_conversation_sync_unsupported"):
        db.upsert_conversation_from_sync(
            conversation_id=child,
            title="Reparented",
            sync_client_id="sync-device",
            object_revision=20,
            object_hash="sha256:sync",
            scope_type="global",
        )
    assert db.get_conversation_by_id(child, include_deleted=True) == before


def test_sync_tombstone_cannot_bypass_protected_delete_adapter(db: CharactersRAGDB) -> None:
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    before = db.get_conversation_by_id(child, include_deleted=True)
    with pytest.raises(ConflictError, match="native_conversation_sync_unsupported"):
        db.tombstone_conversation_from_sync(
            conversation_id=child,
            sync_client_id="sync-device",
            object_revision=20,
            object_hash="sha256:sync-delete",
        )
    assert db.get_conversation_by_id(child, include_deleted=True) == before


@pytest.mark.parametrize("typed_asset", [False, True])
@pytest.mark.parametrize(
    ("identity_field", "new_value"),
    [
        ("assistant_kind", "character"),
        ("assistant_id", "persona-rebound"),
        ("character_id", "character-rebound"),
        ("persona_memory_mode", "none"),
    ],
)
def test_generic_identity_update_cannot_rebind_protected_chat(db: CharactersRAGDB, typed_asset: bool, identity_field: str, new_value: object) -> None:
    child = db.add_conversation({
        "assistant_kind": "persona", "assistant_id": "persona-original",
        "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one",
    })
    assert child is not None
    with db.transaction() as conn:
        if typed_asset:
            conn.execute("UPDATE conversations SET native_bundle_json = '{}' WHERE id = ?", (child,))
        else:
            conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    before = db.get_conversation_by_id(child)
    assert before is not None
    with pytest.raises(ConflictError, match="native_assistant_identity_locked"):
        db.update_conversation(child, {identity_field: new_value}, expected_version=before["version"])
    assert db.get_conversation_by_id(child) == before
    assert db.update_conversation(child, {"title": "Retitled"}, expected_version=before["version"])
    after = db.get_conversation_by_id(child)
    assert after is not None
    assert after["title"] == "Retitled" and after["assistant_id"] == "persona-original"
