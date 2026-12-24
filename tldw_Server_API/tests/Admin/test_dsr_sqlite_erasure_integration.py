"""Real SQLite erasure boundaries, transaction recovery, and safe failure logs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.semantic_erasure import SemanticErasureError
from tldw_Server_API.app.services import admin_data_subject_requests_service as service
from tldw_Server_API.tests.Sharing.conftest import fake_pool, repo, sharing_db  # noqa: F401 - fixtures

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
        "note_graph_note_state": "SELECT * FROM note_graph_note_state",
        "note_wikilink_edges": "SELECT * FROM note_wikilink_edges",
    }
    return db.execute_query(queries[table]).fetchall()


async def test_notes_erasure_cascades_projection_state_and_preserves_other_user(
    user_databases,
) -> None:
    own, other = user_databases[7], user_databases[8]
    other_before = _rows(other, "notes")
    assert _rows(own, "note_graph_note_state")

    await service._erase_notes(7)

    assert _rows(own, "notes") == []
    assert _rows(own, "note_graph_note_state") == []
    assert _rows(other, "notes") == other_before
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
    sink = service.logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        result = await service.execute_dsr_erasure(
            request_id=1,
            user_id=7,
            selected_categories=["notes"],
            dsr_repo=AsyncMock(),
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
    assert service._ERASURE_HANDLERS["workspaces"] is service._erase_workspaces
    assert "workspaces" in service._SUPPORTED_CATEGORY_KEYS


async def test_workspace_erasure_ends_every_share_before_it_deletes_anything(
    user_databases, sharing_db, repo, monkeypatch
) -> None:
    """A retry cannot name a workspace that an earlier, failed run already deleted, so shares end by owner."""
    names = ("gone-in-an-earlier-run", "same-id")
    for owner in (7, 8):
        sharing_db.execute(
            "INSERT INTO users (id, username, email, password_hash) VALUES (?, ?, ?, 'hash')",
            (owner, f"user-{owner}", f"user-{owner}@test.com"),
        )
        for name in names:
            await repo.create_share(
                workspace_id=name, owner_user_id=owner, share_scope_type="team", share_scope_id=10, created_by=owner
            )
        for kind, name in (*(("workspace", name) for name in names), ("chatbook", "book")):
            await repo.create_token(
                token_hash=f"{owner}-{name}", token_prefix="p", resource_type=kind, resource_id=name, owner_user_id=owner
            )
    user_databases[7].workspace_store.upsert_workspace("same-id", "Research")
    connect = "tldw_Server_API.app.core.AuthNZ.database.get_db_pool"
    erase = Mock(side_effect=RuntimeError("disk"))
    monkeypatch.setattr(service, "_with_owner_workspaces", erase)

    # A share that cannot be ended fails the category, and nothing was deleted yet.
    monkeypatch.setattr(connect, AsyncMock(side_effect=RuntimeError("down")))
    with pytest.raises(RuntimeError, match="down"):
        await service._erase_workspaces(7)
    erase.assert_not_called()

    monkeypatch.setattr(connect, AsyncMock(return_value=repo.db_pool))
    with pytest.raises(RuntimeError, match="disk"):
        await service._erase_workspaces(7)

    async def live(owner):
        shares = [share["workspace_id"] for share in await repo.list_active_shares_for_owner(owner)]
        return sorted(shares), sorted(t["resource_id"] for t in await repo.list_tokens_for_user(owner) if not t["revoked_at"])

    assert await live(7) == ([], ["book"])
    assert await live(8) == (sorted(names), ["book", *names])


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
