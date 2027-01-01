"""Workspace deletion closes native admission before its staged cascade."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions, workspaces
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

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
    original = db.soft_delete_conversation

    def fail_once(conversation_id: str, expected_version: int) -> None:
        monkeypatch.setattr(db, "soft_delete_conversation", original)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(db, "soft_delete_conversation", fail_once)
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


def test_message_tombstone_failure_refuses_workspace_delete_until_retry(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mounted delete cannot finish with a live message hidden under a deleted chat."""
    workspace = "workspace-one"
    child = db.add_conversation({"character_id": 1, "title": "Child", "scope_type": "workspace", "workspace_id": workspace})
    message = db.add_message({"conversation_id": child, "sender": "user", "content": "blocked"})
    deck = db.flashcard_store.add_deck("Scoped deck", workspace_id=workspace)
    quiz = db.create_quiz(name="Scoped quiz", workspace_id=workspace)
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "CREATE FUNCTION reject_message_delete() RETURNS trigger AS $$ "
                "BEGIN RAISE EXCEPTION 'injected message error'; END; $$ LANGUAGE plpgsql"
            )
            conn.execute(
                "CREATE TRIGGER reject_message_delete BEFORE UPDATE OF deleted ON messages "
                "FOR EACH ROW EXECUTE FUNCTION reject_message_delete()"
            )
        else:
            conn.execute(
                "CREATE TRIGGER reject_message_delete BEFORE UPDATE OF deleted ON messages "
                "BEGIN SELECT RAISE(ABORT,'injected message error'); END"
            )

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[workspaces.get_request_user] = lambda: User(id=1, username="alice")
    app.dependency_overrides[workspaces.WORKSPACES_DELETE_RATE_LIMIT] = lambda: None

    async def request_db() -> AsyncIterator[CharactersRAGDB]:
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[workspaces.get_chacha_db_for_user] = request_db
    hook = AsyncMock()
    monkeypatch.setattr("tldw_Server_API.app.core.Sharing.workspace_deletion_hook.on_workspace_deleted", hook)
    with TestClient(app) as client:
        path = f"/api/v1/workspaces/{workspace}"
        assert client.delete(path).status_code == 409
        hook.assert_not_awaited()
        stored = db.workspace_store.get_workspace(workspace)
        assert stored and stored["native_chat_admission_closed"] and stored["version"] == 1
        assert db.get_conversation_by_id(child)["version"] == 1
        assert db.get_message_by_id(message)["version"] == 1
        assert db.flashcard_store.get_deck(deck)["workspace_id"] == workspace
        assert db.get_quiz(quiz)["workspace_id"] == workspace
        with db.transaction() as conn:
            if db.backend_type == BackendType.POSTGRESQL:
                conn.execute("DROP TRIGGER reject_message_delete ON messages")
            else:
                conn.execute("DROP TRIGGER reject_message_delete")
        assert client.delete(path).status_code == 204
        hook.assert_awaited_once_with(workspace, 1)

    assert db.workspace_store.get_workspace(workspace) is None
    assert db.get_conversation_by_id(child, include_deleted=True)["version"] == 2
    assert db.get_message_by_id(message) is None
    assert db.flashcard_store.get_deck(deck)["workspace_id"] is None
    assert db.get_quiz(quiz)["workspace_id"] is None


@pytest.mark.parametrize("failure", ["final_write", "stale_after_fence"])
def test_ordinary_workspace_children_and_sync_commit_with_parent(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    workspace = "workspace-one"
    store = db.workspace_store
    scoped = db.add_conversation({"character_id": 1, "title": "Ordinary", "scope_type": "workspace", "workspace_id": workspace})
    protected = db.add_conversation({"character_id": 1, "title": "Fork", "scope_type": "workspace", "workspace_id": workspace})
    outside = db.add_conversation({"character_id": 1, "title": "Outside"})
    other_message = db.add_message({"conversation_id": outside, "sender": "user", "content": "keep"})
    deck = db.flashcard_store.add_deck("Study", workspace_id=workspace)
    quiz = db.create_quiz(name="Quiz", workspace_id=workspace)
    now = db.ctx.utc_now_iso()
    with db.transaction() as conn:
        # Some historical children have only the durable operation receipt.
        conn.execute(
            "INSERT INTO native_chat_operations "
            "(client_id, operation_kind, operation_id, owner_key, scope_type, request_digest, "
            "projection_version, state, child_conversation_id, created_at, updated_at) "
            "VALUES ('alice', 'native_fork_v1', 'fork', 'native:alice', 'global', 'digest', "
            "'native-fork-v1', 'committed', ?, ?, ?)",
            (protected, now, now),
        )
        fork_message = db.add_message({"conversation_id": protected, "sender": "user", "content": "fork"}, conn=conn)
        messages = [
            db.add_message({"conversation_id": scoped, "sender": "user", "content": str(index)}, conn=conn)
            for index in range(102)
        ]

    def check_rows(finished: bool, fork_done: bool) -> None:
        with db.transaction() as conn:
            expected = {scoped: finished, protected: fork_done, outside: False}
            chats = conn.execute("SELECT id, version, deleted FROM conversations").fetchall()
            assert {r["id"]: (r["version"], bool(r["deleted"])) for r in chats} == {
                cid: (1 + int(deleted), deleted) for cid, deleted in expected.items()
            }
            message_states = conn.execute("SELECT id, version, deleted FROM messages").fetchall()
            expected_messages = {**dict.fromkeys(messages, finished), fork_message: fork_done, other_message: False}
            assert {r["id"]: (r["version"], bool(r["deleted"])) for r in message_states} == {
                mid: (1 + int(deleted), deleted) for mid, deleted in expected_messages.items()
            }
            logs = conn.execute(
                "SELECT entity, entity_id, version, payload FROM sync_log WHERE operation = 'delete'"
            ).fetchall()
            expected_events = {(entity, key, 2) for entity, flags in (
                ("messages", expected_messages), ("conversations", expected),
            ) for key, deleted in flags.items() if deleted}
            assert {(r["entity"], r["entity_id"], r["version"]) for r in logs} == expected_events
            assert len(logs) == len(expected_events)
            for row in logs:
                payload = json.loads(row["payload"]) if isinstance(row["payload"], str) else row["payload"]
                assert payload["id"] == row["entity_id"] and payload["deleted"] and payload["version"] == 2
            receipt = conn.execute("SELECT state FROM native_chat_operations WHERE operation_id = 'fork'").fetchone()
            assert receipt["state"] == ("gone" if fork_done else "committed")
            attached_workspace = None if finished else workspace
            for row in (db.flashcard_store.get_deck(deck), db.get_quiz(quiz)):
                assert row["workspace_id"] == attached_workspace and row["version"] == 1 + int(finished)
            deck_updates = conn.execute(
                "SELECT version, payload FROM sync_log WHERE entity='decks' AND operation='update' AND entity_id=?",
                (str(deck),),
            ).fetchall()
            assert [row["version"] for row in deck_updates] == ([2] if finished else [])

    with monkeypatch.context() as fault:
        if failure == "final_write":
            finish = store._finish_native_workspace_delete

            def fail_at_commit(conn: Any, *args: Any, **kwargs: Any) -> None:
                finish(conn, *args, **kwargs)
                conn.execute("UPDATE workspaces SET version = NULL WHERE id = ?", (workspace,))

            fault.setattr(store, "_finish_native_workspace_delete", fail_at_commit)
        else:
            cascade = store._cascade_and_finish_soft_workspace_delete

            def edit_after_fence(workspace_id: str, expected_version: int) -> bool:
                editor = CharactersRAGDB(db_path=db.db_path_str, client_id="alice", backend=db.backend)
                try:
                    editor.workspace_store.update_workspace(workspace_id, {"name": "new version"}, expected_version=expected_version)
                finally:
                    editor.close_connection()
                return cascade(workspace_id, expected_version)

            fault.setattr(store, "_cascade_and_finish_soft_workspace_delete", edit_after_fence)
        with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
            store.delete_workspace(workspace, expected_version=1)
    parent = store.get_workspace(workspace)
    assert parent and parent["native_chat_admission_closed"] and not parent["deleted"]
    assert parent["version"] == (2 if failure == "stale_after_fence" else 1)
    check_rows(finished=False, fork_done=True)
    assert store.delete_workspace(workspace, expected_version=parent["version"])
    assert store.get_workspace(workspace) is None
    check_rows(finished=True, fork_done=True)


@pytest.mark.parametrize("db", ["postgres"], indirect=True)
def test_workspace_cascade_writes_legacy_postgres_sync_id(db: CharactersRAGDB) -> None:
    """Older PostgreSQL installations call the sync log identity column entity_uuid."""
    workspace = "workspace-one"
    chat = db.add_conversation({"character_id": 1, "title": "Legacy", "scope_type": "workspace", "workspace_id": workspace})
    message = db.add_message({"conversation_id": chat, "sender": "user", "content": "study"})
    deck = db.flashcard_store.add_deck("Legacy deck", workspace_id=workspace)
    with db.transaction() as conn:
        conn.execute("ALTER TABLE sync_log RENAME COLUMN entity_id TO entity_uuid")
    assert db.workspace_store.delete_workspace(workspace, expected_version=1)
    with db.transaction() as conn:
        changes = conn.execute(
            "SELECT entity, entity_uuid, operation FROM sync_log "
            "WHERE entity IN ('messages','conversations','decks') AND version=2"
        ).fetchall()
    assert {(r["entity"], r["entity_uuid"], r["operation"]) for r in changes} == {
        ("messages", message, "delete"), ("conversations", chat, "delete"), ("decks", str(deck), "update"),
    }


def test_soft_cascade_second_page_failure_preserves_progress_and_retries(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page-read rollback preserves earlier message deletes and the admission fence."""
    child = db.add_conversation({"character_id": 1, "title": "Paged child", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
        for index in range(101):
            db.add_message({
                "conversation_id": child, "sender": "user", "content": f"Message {index}",
                "images": [{"data": b"saved-image", "mime": "image/png"}],
            }, conn=conn)
    store = db.workspace_store
    def forbid_content_read(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Workspace deletion tried to hydrate message content and images")

    monkeypatch.setattr(db, "get_messages_for_conversation", forbid_content_read)
    original = store._workspace_message_deletion_page
    pages = []

    def fail_second_page(*args: Any, **kwargs: Any) -> Any:
        page = original(*args, **kwargs)
        pages.append(page)
        if len(pages) == 2:
            monkeypatch.setattr(store, "_workspace_message_deletion_page", original)
            raise RuntimeError("injected second-page failure")
        return page

    monkeypatch.setattr(store, "_workspace_message_deletion_page", fail_second_page)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    if db.backend_type == BackendType.POSTGRESQL:
        assert db.get_connection()._connection.info.transaction_status.name == "IDLE"
    else:
        assert not db.get_connection().in_transaction
    assert [len(page) for page in pages] == [100, 1]
    assert all(set(message.keys()) == {"id", "version"} for page in pages for message in page)
    observer = CharactersRAGDB(db_path=db.db_path_str, client_id="alice", backend=db.backend)
    try:
        workspace = observer.workspace_store.get_workspace("workspace-one")
        assert workspace is not None and not workspace["deleted"]
        assert bool(workspace["native_chat_admission_closed"]) and workspace["version"] == 1
        counts = observer.execute_query(
            "SELECT deleted, COUNT(*) AS total FROM messages WHERE conversation_id = ? GROUP BY deleted",
            (child,), read_only=True,
        ).fetchall()
        assert {bool(row["deleted"]): row["total"] for row in counts} == {False: 1, True: 100}
    finally:
        observer.close_connection()
    assert db.workspace_store.delete_workspace("workspace-one", expected_version=1)
    assert db.workspace_store.get_workspace("workspace-one") is None
    stored_conversation = db.get_conversation_by_id(child, include_deleted=True)
    assert stored_conversation is not None
    assert stored_conversation["deleted"]
    assert db.execute_query(
        "SELECT COUNT(*) AS total FROM messages WHERE conversation_id = ? AND deleted = 0",
        (child,), read_only=True,
    ).fetchone()["total"] == 0


@pytest.mark.parametrize("hard", [False, True])
def test_admission_closure_commits_before_conversation_enumeration(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool) -> None:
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
    observer = CharactersRAGDB(db_path=db.db_path_str, client_id="alice", backend=db.backend)
    try:
        assert enumerating.wait(timeout=10)
        workspace = observer.workspace_store.get_workspace("workspace-one")
        assert workspace is not None and bool(workspace["native_chat_admission_closed"])
        assert workspace["version"] == 1
    finally:
        allow_enumeration.set()
        thread.join(timeout=10)
        observer.close_connection()
    assert not thread.is_alive()
    assert "error" not in results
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
    target = db.workspace_store if failure_at == "messages" else db
    method = "_workspace_message_deletion_page" if failure_at == "messages" else (
        "hard_delete_conversation" if hard else "soft_delete_conversation"
    )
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
