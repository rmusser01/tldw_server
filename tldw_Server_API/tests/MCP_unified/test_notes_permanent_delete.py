"""MCP ``notes.delete`` with ``permanent=true`` goes through the Trash purge (NL-06, #3101).

A permanent delete must find the note in Trash at the expected version, removes
the rows that hang off it, and tells Sync v2 devices under the #3198 rule
instead of refusing while Sync is active.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

pytestmark = pytest.mark.unit

USER = "user-1"
ADMIN = SimpleNamespace(metadata={"roles": ["admin"]}, user_id=USER)


def _module(monkeypatch: pytest.MonkeyPatch, db: CharactersRAGDB, sync_service=None) -> NotesModule:
    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _context: db)
    monkeypatch.setattr(db, "close_all_connections", lambda: None)
    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _user_id: sync_service)
    return module


def _plain_db(tmp_path) -> CharactersRAGDB:
    return CharactersRAGDB(db_path=str(tmp_path / "notes.sqlite"), client_id=USER)


def _trashed_with_keyword(db: CharactersRAGDB, title: str = "In Trash") -> tuple[str, int]:
    note_id = db.add_note(title=title, content="body")
    keyword_id = db.add_keyword("purge-me")
    db.link_note_to_keyword(note_id, int(keyword_id))
    assert db.soft_delete_note(note_id=note_id, expected_version=1) is True
    return note_id, int(db.get_note_by_id(note_id, include_deleted=True)["version"])


def _keyword_links(db: CharactersRAGDB, note_id: str) -> int:
    with db.transaction() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM note_keywords WHERE note_id = ?", (note_id,)).fetchone()[0])


@pytest.mark.asyncio
async def test_permanent_delete_refuses_a_note_that_is_not_in_trash(tmp_path, monkeypatch) -> None:
    db = _plain_db(tmp_path)
    module = _module(monkeypatch, db)
    note_id = db.add_note(title="Live", content="still here")

    with pytest.raises(ConflictError, match="Move the note to Trash"):
        await module.execute_tool("notes.delete", {"note_id": note_id, "permanent": True}, context=ADMIN)

    assert db.get_note_by_id(note_id) is not None


@pytest.mark.asyncio
async def test_permanent_delete_refuses_a_stale_version(tmp_path, monkeypatch) -> None:
    db = _plain_db(tmp_path)
    module = _module(monkeypatch, db)
    note_id, version = _trashed_with_keyword(db)

    with pytest.raises(ConflictError, match="version mismatch"):
        await module.execute_tool(
            "notes.delete",
            {"note_id": note_id, "permanent": True, "expected_version": version - 1},
            context=ADMIN,
        )

    assert db.get_note_by_id(note_id, include_deleted=True) is not None


@pytest.mark.asyncio
async def test_permanent_delete_purges_a_note_in_trash_and_its_dependent_rows(tmp_path, monkeypatch) -> None:
    db = _plain_db(tmp_path)
    module = _module(monkeypatch, db)
    note_id, version = _trashed_with_keyword(db)
    assert _keyword_links(db, note_id) == 1

    result = await module.execute_tool(
        "notes.delete",
        {"note_id": note_id, "permanent": True, "expected_version": version},
        context=ADMIN,
    )

    assert result == {
        "note_id": note_id,
        "action": "permanently_deleted",
        "success": True,
        "sync_tombstone_published": False,
    }
    assert db.get_note_by_id(note_id, include_deleted=True) is None
    assert _keyword_links(db, note_id) == 0


@pytest.mark.asyncio
async def test_permanent_delete_of_an_unknown_note_is_not_found(tmp_path, monkeypatch) -> None:
    db = _plain_db(tmp_path)
    module = _module(monkeypatch, db)

    with pytest.raises(ValueError, match="Note not found"):
        await module.execute_tool("notes.delete", {"note_id": "missing", "permanent": True}, context=ADMIN)


@pytest.mark.asyncio
async def test_permanent_delete_still_requires_an_admin(tmp_path, monkeypatch) -> None:
    db = _plain_db(tmp_path)
    module = _module(monkeypatch, db)
    note_id, _version = _trashed_with_keyword(db)

    with pytest.raises(PermissionError):
        await module.execute_tool(
            "notes.delete",
            {"note_id": note_id, "permanent": True},
            context=SimpleNamespace(metadata={"roles": []}, user_id=USER),
        )

    assert db.get_note_by_id(note_id, include_deleted=True) is not None


@pytest.mark.asyncio
async def test_permanent_delete_with_sync_active_publishes_instead_of_refusing(tmp_path, monkeypatch) -> None:
    db, sync_store, service = build_ready_notes_sync_stack(tmp_path, user_id=USER)
    module = _module(monkeypatch, db, service)
    note_id = db.add_note(title="Sync never saw this", content="kept outside Sync")
    assert db.soft_delete_note(note_id=note_id, expected_version=1) is True

    result = await module.execute_tool("notes.delete", {"note_id": note_id, "permanent": True}, context=ADMIN)

    assert result["action"] == "permanently_deleted"
    assert result["sync_tombstone_published"] is True
    assert db.get_note_by_id(note_id, include_deleted=True) is None
    dataset_id = service.profile(user_id=USER).active_dataset_id or ""
    head = sync_store.get_current_head(dataset_id, "notes.note", note_id)
    assert head is not None
    assert head.operation == "tombstone"
    assert set(head.payload) == {"deleted_at", "reason"}
    assert head.payload["reason"] == "user_purged"
