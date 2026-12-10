"""Workspace deletion closes native admission before its staged cascade."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException, Response

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.API_Deps.document_chat_scope import DocumentChatRequest
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions
from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import ChatSessionCreate
from tldw_Server_API.app.core.Character_Chat.character_rate_limiter import CharacterRateLimiter
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.workspace_store import WorkspaceStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.Workspaces import assistant_defaults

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
    results: dict[str, bool | Exception] = {}
    method = "_cascade_and_finish_hard_workspace_delete" if hard else "_cascade_and_finish_soft_workspace_delete"
    original = getattr(db.workspace_store, method)

    def pause_at_cascade(*args: Any, **kwargs: Any) -> Any:
        enumerating.set()
        assert allow_enumeration.wait(timeout=10)
        return original(*args, **kwargs)

    monkeypatch.setattr(db.workspace_store, method, pause_at_cascade)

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

    def fail_once(conversation_id: str, **_preconditions: Any) -> None:
        monkeypatch.setattr(db, "hard_delete_conversation", original)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(db, "hard_delete_conversation", fail_once)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.hard_delete_workspace("workspace-one")
    workspace = db.workspace_store.get_workspace("workspace-one")
    assert workspace is not None and bool(workspace["native_chat_admission_closed"])
    db.workspace_store.hard_delete_workspace("workspace-one")
    assert db.workspace_store.get_workspace("workspace-one", include_deleted=True) is None


def test_workspace_hard_delete_preserves_replacement_after_enumeration(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat_id = db.add_conversation(
        {"title": "Original Workspace chat", "scope_type": "workspace", "workspace_id": "workspace-one"},
    )
    with db.transaction():
        original_chat = db.get_conversation_by_id(chat_id)
    purge = db.hard_delete_conversation

    def replace_enumerated_chat(conversation_id: str, **kwargs: Any) -> bool:
        monkeypatch.setattr(db, "hard_delete_conversation", purge)
        assert purge(conversation_id)
        assert db.add_conversation({"id": conversation_id, "title": "Replacement global chat"}) == conversation_id
        return purge(conversation_id, **kwargs)

    monkeypatch.setattr(db, "hard_delete_conversation", replace_enumerated_chat)
    with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
        db.workspace_store.hard_delete_workspace("workspace-one")

    with db.transaction():
        replacement = db.get_conversation_by_id(chat_id)
        assert replacement["title"] == "Replacement global chat"
        assert replacement["source_incarnation_id"] != original_chat["source_incarnation_id"]
        workspace = db.workspace_store.get_workspace("workspace-one")
        assert workspace["native_chat_admission_closed"]
    db.workspace_store.hard_delete_workspace("workspace-one")
    assert db.get_conversation_by_id(chat_id) == replacement


@pytest.mark.parametrize("with_character", [False, True])
def test_workspace_chat_create_rechecks_admission_after_preflight(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, with_character: bool,
) -> None:
    """An ordinary request cannot create a chat after workspace admission closes."""
    workspace_id = "workspace-one"
    payload: dict[str, Any] = {"scope_type": "workspace", "workspace_id": workspace_id}
    if with_character:
        payload["character_id"] = db.add_character_card({"name": "Test character"})
    limiter = CharacterRateLimiter(enabled=False, max_chats_per_user=100)
    monkeypatch.setattr(character_chat_sessions, "get_character_rate_limiter", lambda: limiter)

    async def create_chat(title: str):
        with chacha_operation(independent=True):
            return await character_chat_sessions.create_chat_session(
                ChatSessionCreate(title=title, **payload), Response(), db,
                DocumentChatRequest(User(id="alice", username="alice"), None), None, False, "default", None,
            )

    created = asyncio.run(create_chat("Before closure"))
    assert db.get_conversation_by_id(created.id)["workspace_id"] == workspace_id
    preflight = assistant_defaults.require_workspace_for_chat_creation

    def close_after_read(store: CharactersRAGDB, target: str, *, conn: Any = None) -> Any:
        with chacha_operation(independent=True) if conn is None else nullcontext():
            workspace = preflight(store, target, conn=conn)
            if conn is None:
                assert workspace["id"] == workspace_id
                assert store.workspace_store._begin_native_workspace_delete(workspace_id, expected_version=None, hard=True)
            return workspace

    monkeypatch.setattr(assistant_defaults, "require_workspace_for_chat_creation", close_after_read)
    with pytest.raises(HTTPException) as error:
        asyncio.run(create_chat("After closure"))
    assert error.value.status_code == 409
    assert db.count_conversations_for_user(db.client_id, scope_type="workspace", workspace_id=workspace_id) == 1
    db.close_connection()
    db.workspace_store.hard_delete_workspace(workspace_id)
    assert db.get_conversation_by_id(created.id, include_deleted=True) is None


@pytest.mark.parametrize(("hard", "failure_at"), [(False, "messages"), (False, "conversation"), (True, "conversation")])
def test_failed_cascade_releases_owned_reads_before_immediate_retry(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, hard: bool, failure_at: str,
) -> None:
    """A failed read or child deletion must not leave the next delete nested."""
    child = db.add_conversation({"character_id": 1, "title": "Protected", "scope_type": "workspace", "workspace_id": "workspace-one"})
    assert child is not None
    with db.transaction() as conn:
        conn.execute("UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?", (child,))
    method = "get_messages_for_conversation" if failure_at == "messages" else (
        "hard_delete_conversation" if hard else "soft_delete_conversation"
    )
    original = getattr(db, method)

    def fail_once(*args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(db, method, original)
        if failure_at == "messages":
            original(*args, **kwargs)
        raise RuntimeError("injected cascade failure")

    monkeypatch.setattr(db, method, fail_once)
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


@pytest.mark.parametrize("trashed", [False, True])
def test_hard_workspace_finalization_preserves_an_ordinary_chat_when_cascade_missed_it(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, trashed: bool,
) -> None:
    workspace_id = "workspace-one"
    child = db.add_conversation({"title": "Ordinary", "scope_type": "workspace", "workspace_id": workspace_id})
    if trashed:
        db.soft_delete_conversation(child, expected_version=1)
    with monkeypatch.context() as missed_cascade:
        missed_cascade.setattr(db, "hard_delete_conversation", lambda *args, **kwargs: False)
        with pytest.raises(ConflictError, match="workspace_delete_incomplete"):
            db.workspace_store.hard_delete_workspace(workspace_id)
    assert db.get_conversation_by_id(child, include_deleted=True)["workspace_id"] == workspace_id
    assert db.workspace_store.get_workspace(workspace_id)["native_chat_admission_closed"]

    db.workspace_store.hard_delete_workspace(workspace_id)
    assert db.get_conversation_by_id(child, include_deleted=True) is None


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
