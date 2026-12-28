"""Real SQLite erasure boundaries, transaction recovery, and safe failure logs."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.semantic_erasure import SemanticErasureError
from tldw_Server_API.app.services import admin_data_subject_requests_service as service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

NOTE_ID = "11111111-1111-4111-8111-111111111111"
TARGET_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def user_databases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build the actual current notes schema for two isolated owners."""
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    databases = {owner: CharactersRAGDB(tmp_path / f"notes-{owner}.db", client_id=str(owner)) for owner in (7, 8)}
    monkeypatch.setattr(
        service.DatabasePaths,
        "get_chacha_db_path",
        lambda owner: databases[owner].db_path,
    )
    for db in databases.values():
        db.add_note("Target", "target body", note_id=TARGET_ID)
        db.add_note("Private note", f"[[id:{TARGET_ID}]]", note_id=NOTE_ID)
    yield databases
    for db in databases.values():
        db.close_all_connections()


def _rows(db: CharactersRAGDB, table: str) -> list:
    """Read only fixed test-owned tables through the repository connection."""
    queries = {
        "notes": "SELECT * FROM notes",
        "sync": "SELECT * FROM sync_log WHERE entity='notes' AND operation IN ('create','update')",
        "note_graph_note_state": "SELECT * FROM note_graph_note_state",
        "note_wikilink_edges": "SELECT * FROM note_wikilink_edges",
    }
    return db.execute_query(queries[table]).fetchall()


async def test_notes_erasure_cascades_projection_state_and_preserves_other_user(
    user_databases,
) -> None:
    own, other = user_databases[7], user_databases[8]
    other_before = _rows(other, "notes")
    other_sync = _rows(other, "sync")
    assert other_sync and _rows(own, "sync")
    assert _rows(own, "note_graph_note_state")

    await service._erase_notes(7)

    assert _rows(own, "notes") == []
    assert _rows(own, "note_graph_note_state") == []
    assert _rows(other, "notes") == other_before
    assert _rows(other, "sync") == other_sync
    assert not _rows(own, "sync")
    assert await service._erase_notes(7) == 0


async def test_notes_erasure_preserves_attachment_parent_on_restricted_delete(
    user_databases,
) -> None:
    db = user_databases[7]
    db.note_attachment_store.create(
        dataset_id="default",
        attachment_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        note_id=NOTE_ID,
        file_name="attachment.txt",
        original_file_name="attachment.txt",
        content_type="text/plain",
        size_bytes=42,
        blob_hash="sha256:" + "1" * 64,
        object_hash="sha256:" + "2" * 64,
        created_at="2026-09-10T12:00:00+00:00",
        last_modified="2026-09-10T12:00:00+00:00",
        created_by="7",
        source_kind="sync",
    )
    before = _rows(db, "notes")
    edges_before = _rows(db, "note_wikilink_edges")

    with pytest.raises(SemanticErasureError, match="^notes_semantic_erasure_cleanup_failed$"):
        await service._erase_notes(7)

    assert _rows(db, "notes") == before
    assert _rows(db, "note_wikilink_edges") == edges_before


async def test_notes_erasure_rolls_back_and_retry_succeeds(user_databases) -> None:
    db = user_databases[7]
    before = _rows(db, "notes")
    edges_before = _rows(db, "note_wikilink_edges")
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER reject_erasure BEFORE DELETE ON notes "
            "BEGIN SELECT RAISE(ABORT, 'temporary deletion failure'); END"
        )

    with pytest.raises(SemanticErasureError, match="^notes_semantic_erasure_cleanup_failed$"):
        await service._erase_notes(7)

    assert _rows(db, "notes") == before
    assert _rows(db, "note_wikilink_edges") == edges_before
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER reject_erasure")
    await service._erase_notes(7)
    assert _rows(db, "notes") == []


async def test_erasure_failure_logs_exclude_database_exception_content(
    user_databases,
) -> None:
    db = user_databases[7]
    private_marker = "private-subject-content"
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER reject_erasure BEFORE DELETE ON notes "
            "BEGIN SELECT RAISE(ABORT, 'private-subject-content'); END"
        )
    messages: list[str] = []
    repo = MagicMock()
    repo.erasure_guard.return_value = nullcontext()
    repo.update_request_status = AsyncMock(return_value={})
    sink = service.logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        result = await service.execute_dsr_erasure(
            request_id=1,
            user_id=7,
            selected_categories=["notes"],
            dsr_repo=repo,
        )
    finally:
        service.logger.remove(sink)

    assert result["status"] == "failed"
    assert "DSR erasure failed" in "\n".join(messages)
    assert private_marker not in "\n".join(messages)
    assert private_marker not in repr(result)


async def test_workspace_erasure_counts_and_removes_only_the_subjects_workspaces(user_databases, monkeypatch) -> None:
    """Shares live in another store, so each erased workspace also ends its shares there."""
    for db in user_databases.values():
        db.workspace_store.upsert_workspace("same-id", "Research")
    user_databases[7].workspace_store.upsert_workspace("second", "Research 2")
    # An older version labelled workspaces with the device. The file still belongs to one owner, who sees all three.
    user_databases[7].workspace_store.upsert_workspace("labelled", "Research 3")
    with user_databases[7].transaction() as conn:
        conn.execute("UPDATE workspaces SET client_id = 'old-laptop' WHERE id = 'labelled'")
    assert len(user_databases[7].workspace_store.list_workspaces()) == 3
    revoked = AsyncMock()
    monkeypatch.setattr(service, "on_workspace_deleted", revoked)
    monkeypatch.setattr(service, "_end_workspace_shares", AsyncMock())

    assert await service._count_workspaces(7) == 3
    assert await service._erase_workspaces(7) == 3

    assert await service._count_workspaces(7) == 0
    assert await service._count_workspaces(8) == 1
    assert sorted(call.args for call in revoked.await_args_list) == [("labelled", 7), ("same-id", 7), ("second", 7)]
    assert "workspaces" in service._SUPPORTED_CATEGORY_KEYS


async def test_workspace_preview_reads_a_library_from_before_workspaces(tmp_path, monkeypatch) -> None:
    """An account that has not signed in since then must not break every preview."""
    import sqlite3

    path = tmp_path / "old.db"
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _owner: path)
    monkeypatch.setattr(service, "_end_workspace_shares", AsyncMock())
    with pytest.raises(service.DataSubjectRequestCoverageUnavailableError):
        await service._count_workspaces(7)
    assert await service._erase_workspaces(7) == 0
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE notes (id TEXT)")
    assert await service._count_workspaces(7) == 0


async def test_notes_erasure_rejects_silent_partial_cleanup(user_databases):
    db = user_databases[7]
    before = _rows(db, "notes")
    with db.transaction() as conn:
        conn.execute("CREATE TRIGGER ignore_delete BEFORE DELETE ON notes BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(SemanticErasureError):
        await service._erase_notes(7)
    assert _rows(db, "notes") == before
    assert _rows(db, "note_wikilink_edges")


async def test_a_rated_chat_can_be_erased(user_databases) -> None:
    for db in user_databases.values():
        chat_id = db.add_conversation({"title": "Rated"})
        db.execute_query(
            "INSERT INTO conversation_feedback(id, conversation_id, user_notes) VALUES ('f', ?, 'Private note')",
            (chat_id,), commit=True,
        )
    assert await service._erase_chat_messages(7) == 1
    for owner, kept in ((7, 0), (8, 1)):
        rows = user_databases[owner].execute_query("SELECT id FROM conversation_feedback").fetchall()
        assert len(rows) == kept


@pytest.mark.parametrize("categories", [["workspaces", "chat_messages"], ["chat_messages", "workspaces"]])
async def test_a_failed_workspace_erasure_resumes_in_any_order(user_databases, monkeypatch, categories) -> None:
    db, saved = user_databases[7], {}
    for name in ("one", "two"):
        db.workspace_store.upsert_workspace(name, name)
        db.add_conversation({"title": "Private", "scope_type": "workspace", "workspace_id": name})
    db.add_conversation({"title": "Private"})

    async def checkpoint(_request_id, _status, *, completed=None, **_kwargs):
        saved.update(completed or {})
        return dict(saved)

    repo = MagicMock()
    repo.erasure_guard.side_effect = lambda _request_id: nullcontext()
    repo.update_request_status = checkpoint
    monkeypatch.setattr(service, "on_workspace_deleted", AsyncMock())
    monkeypatch.setattr(service, "_end_workspace_shares", AsyncMock())
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER fail_two BEFORE DELETE ON workspaces WHEN OLD.id = 'two' BEGIN SELECT RAISE(ABORT, 'x'); END"
        )
    run = {"request_id": 1, "user_id": 7, "selected_categories": categories, "dsr_repo": repo}

    assert (await service.execute_dsr_erasure(**run))["status"] == "failed"
    assert list(saved) == ["chat_messages"]
    assert db.workspace_store.owned_workspace_ids() == ["two"]
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER fail_two")
    assert (await service.execute_dsr_erasure(**run))["status"] == "completed"

    assert db.workspace_store.owned_workspace_ids() == []
    assert db.execute_query("SELECT id FROM conversations").fetchall() == []
    assert db.execute_query("SELECT payload FROM sync_log WHERE payload LIKE '%Private%'").fetchall() == [
        row for row in db.execute_query("SELECT payload FROM sync_log WHERE entity = 'notes'").fetchall()
        if "Private" in row["payload"]
    ]
