from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
)


def _make_notes_db(tmp_path) -> CharactersRAGDB:
    db_path = tmp_path / "notes_purge_test.db"
    return CharactersRAGDB(db_path=str(db_path), client_id="test_user")


def _make_test_app(db: CharactersRAGDB) -> FastAPI:
    app = FastAPI()
    app.include_router(notes_endpoint.router, prefix="/api/v1/notes")

    async def _override_db():
        return db

    async def _override_user():
        return SimpleNamespace(id=1, username="tester", role="admin", is_active=True)

    async def _override_rate_limiter():
        limiter = SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {})))
        return limiter

    app.dependency_overrides[get_chacha_db_for_user] = _override_db
    app.dependency_overrides[get_request_user] = _override_user
    app.dependency_overrides[notes_endpoint.get_rate_limiter_dep] = _override_rate_limiter
    return app


def test_db_purge_deleted_note_requires_trash_and_matching_version(tmp_path):
    db = _make_notes_db(tmp_path)
    note_id = db.add_note(title="Active Note", content="Hello")
    active_note = db.get_note_by_id(note_id)
    assert active_note is not None

    # Active note cannot be permanently purged directly
    with pytest.raises(ConflictError):
        db.note_store.purge_deleted_note(note_id=note_id, expected_version=int(active_note["version"]))

    # Move to Trash first
    assert db.soft_delete_note(note_id=note_id, expected_version=int(active_note["version"])) is True
    trashed = db.get_note_by_id(note_id, include_deleted=True)
    assert trashed is not None and bool(trashed["deleted"]) is True

    # Stale expected_version is rejected
    with pytest.raises(ConflictError):
        db.note_store.purge_deleted_note(note_id=note_id, expected_version=int(trashed["version"]) + 99)

    # Matching expected_version permanently deletes it
    assert db.note_store.purge_deleted_note(note_id=note_id, expected_version=int(trashed["version"])) is True
    assert db.get_note_by_id(note_id, include_deleted=True) is None


def test_db_empty_notes_trash_purges_only_deleted_notes(tmp_path):
    db = _make_notes_db(tmp_path)
    keep_id = db.add_note(title="Keep Me", content="Active")
    trash_a = db.add_note(title="Trash A", content="A")
    trash_b = db.add_note(title="Trash B", content="B")

    db.soft_delete_note(note_id=trash_a, expected_version=1)
    db.soft_delete_note(note_id=trash_b, expected_version=1)

    purged_count = db.note_store.empty_notes_trash()
    assert purged_count == 2
    assert db.get_note_by_id(keep_id) is not None
    assert db.get_note_by_id(trash_a, include_deleted=True) is None
    assert db.get_note_by_id(trash_b, include_deleted=True) is None
    assert db.note_store.empty_notes_trash() == 0


def test_api_purge_and_empty_trash_sync_aware_messages(tmp_path, monkeypatch):
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)

    # Bypass RBAC dependency for isolated unit test
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in list(route.dependant.dependencies):
                if getattr(dep.call, "__name__", "") == "_enforce" or "rbac" in str(dep.call):
                    app.dependency_overrides[dep.call] = lambda: None

    # 1. Sync inactive
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _user_id: None,
    )
    n1 = db.add_note(title="Trashed 1", content="Body 1")
    db.soft_delete_note(note_id=n1, expected_version=1)
    v1 = int(db.get_note_by_id(n1, include_deleted=True)["version"])

    resp = client.delete(f"/api/v1/notes/{n1}/purge", headers={"expected-version": str(v1)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["purged"] is True
    assert body["sync_retention_active"] is False
    assert "permanently deleted" in body["message"].lower()

    # 2. Sync active reports cloud backup retention policy clearly (ADR-142 Decision #5)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _user_id: object(),
    )
    n2 = db.add_note(title="Trashed 2", content="Body 2")
    n3 = db.add_note(title="Trashed 3", content="Body 3")
    db.soft_delete_note(note_id=n2, expected_version=1)
    db.soft_delete_note(note_id=n3, expected_version=1)
    v2 = int(db.get_note_by_id(n2, include_deleted=True)["version"])

    resp_single = client.delete(f"/api/v1/notes/{n2}/purge", headers={"expected-version": str(v2)})
    assert resp_single.status_code == 200
    body_single = resp_single.json()
    assert body_single["purged"] is True
    assert body_single["sync_retention_active"] is True
    assert "cloud backup retained per sync policy" in body_single["message"].lower()

    resp_empty = client.post("/api/v1/notes/trash/empty")
    assert resp_empty.status_code == 200
    body_empty = resp_empty.json()
    assert body_empty["purged_count"] == 1
    assert body_empty["sync_retention_active"] is True
    assert "cloud backup retained per sync policy" in body_empty["message"].lower()


def test_db_purge_note_with_tasks_and_task_events_succeeds(tmp_path):
    """Purging trashed notes with ON DELETE RESTRICT task_events must not raise FK errors."""
    from tldw_Server_API.app.core.Notes_Tasks import NotesTaskService, TaskActor

    db = _make_notes_db(tmp_path)
    task_service = NotesTaskService()
    actor = TaskActor(actor_type="user", actor_id="test_user")
    note_a = db.add_note(title="Note With Task A", content="# Work\n- [ ] Item A")
    note_b = db.add_note(title="Note With Task B", content="# Work\n- [ ] Item B")

    # Create canonical tasks + task_events rows referencing both notes
    task_service.create_task_for_note(
        db=db,
        owner_user_id="test_user",
        note_id=note_a,
        text="Structured task A",
        status="open",
        metadata={},
        expected_note_version=1,
        actor=actor,
    )
    task_service.create_task_for_note(
        db=db,
        owner_user_id="test_user",
        note_id=note_b,
        text="Structured task B",
        status="open",
        metadata={},
        expected_note_version=1,
        actor=actor,
    )

    row_a = db.get_note_by_id(note_a)
    row_b = db.get_note_by_id(note_b)
    assert row_a is not None and row_b is not None

    db.soft_delete_note(note_id=note_a, expected_version=int(row_a["version"]))
    db.soft_delete_note(note_id=note_b, expected_version=int(row_b["version"]))

    trashed_a = db.get_note_by_id(note_a, include_deleted=True)
    assert trashed_a is not None
    assert db.note_store.purge_deleted_note(note_id=note_a, expected_version=int(trashed_a["version"])) is True
    assert db.get_note_by_id(note_a, include_deleted=True) is None

    # Empty trash also succeeds cleanly when trashed note has task_events
    assert db.note_store.empty_notes_trash() == 1
    assert db.get_note_by_id(note_b, include_deleted=True) is None


def test_db_purge_clears_cross_note_corrects_activity_id_and_preserves_other_tenants(tmp_path):
    """Cross-note corrects_activity_id links clear cleanly and other tenants' rows stay intact."""
    from tldw_Server_API.app.core.Notes_Tasks import NotesTaskService, TaskActor

    db_path = tmp_path / "shared_purge_test.db"
    db_a = CharactersRAGDB(db_path=str(db_path), client_id="tenant_a")
    db_b = CharactersRAGDB(db_path=str(db_path), client_id="tenant_b")
    task_service = NotesTaskService()

    note_a1 = db_a.add_note(title="Tenant A Note 1", content="- [ ] A1")
    note_a2 = db_a.add_note(title="Tenant A Note 2", content="- [ ] A2")
    note_b1 = db_b.add_note(title="Tenant B Note 1", content="- [ ] B1")

    task_service.create_task_for_note(
        db=db_a,
        owner_user_id="tenant_a",
        note_id=note_a1,
        text="Task A1",
        status="open",
        metadata={},
        expected_note_version=1,
        actor=TaskActor(actor_type="user", actor_id="tenant_a"),
    )
    task_service.create_task_for_note(
        db=db_a,
        owner_user_id="tenant_a",
        note_id=note_a2,
        text="Task A2",
        status="open",
        metadata={},
        expected_note_version=1,
        actor=TaskActor(actor_type="user", actor_id="tenant_a"),
    )
    task_service.create_task_for_note(
        db=db_b,
        owner_user_id="tenant_b",
        note_id=note_b1,
        text="Task B1",
        status="open",
        metadata={},
        expected_note_version=1,
        actor=TaskActor(actor_type="user", actor_id="tenant_b"),
    )

    # Link note_a2's task_event.corrects_activity_id -> note_a1's task_event.id
    with db_a.transaction() as conn:
        ev_a1 = conn.execute(
            "SELECT id, dataset_id FROM task_events WHERE note_id = ? AND owner_user_id = ? LIMIT 1",
            (note_a1, "tenant_a"),
        ).fetchone()
        ev_a2 = conn.execute(
            "SELECT id FROM task_events WHERE note_id = ? AND owner_user_id = ? LIMIT 1",
            (note_a2, "tenant_a"),
        ).fetchone()
        assert ev_a1 is not None and ev_a2 is not None
        conn.execute(
            "UPDATE task_events SET corrects_activity_id = ? WHERE id = ? AND owner_user_id = ?",
            (str(ev_a1["id"]), str(ev_a2["id"]), "tenant_a"),
        )

    row_a1 = db_a.get_note_by_id(note_a1)
    assert row_a1 is not None
    db_a.soft_delete_note(note_id=note_a1, expected_version=int(row_a1["version"]))
    trashed_a1 = db_a.get_note_by_id(note_a1, include_deleted=True)
    assert trashed_a1 is not None

    assert db_a.note_store.purge_deleted_note(note_id=note_a1, expected_version=int(trashed_a1["version"])) is True
    assert db_a.get_note_by_id(note_a1, include_deleted=True) is None

    # note_a2's event survived with corrects_activity_id cleared to NULL; tenant_b's rows are untouched
    with db_a.transaction() as conn:
        updated_a2 = conn.execute(
            "SELECT corrects_activity_id FROM task_events WHERE id = ? AND owner_user_id = ?",
            (str(ev_a2["id"]), "tenant_a"),
        ).fetchone()
        assert updated_a2 is not None
        assert updated_a2["corrects_activity_id"] is None

        b_events = conn.execute(
            "SELECT COUNT(*) AS c FROM task_events WHERE note_id = ? AND owner_user_id = ?",
            (note_b1, "tenant_b"),
        ).fetchone()
        assert int(b_events["c"]) >= 1
    assert db_b.get_note_by_id(note_b1) is not None


def test_api_purge_and_empty_trash_clean_up_local_legacy_attachment_dirs(tmp_path, monkeypatch):
    """Purging trashed notes removes their local legacy attachment directories."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _user_id: None,
    )
    user_root = tmp_path / "user_1"
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _uid: user_root)

    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in list(route.dependant.dependencies):
                if getattr(dep.call, "__name__", "") == "_enforce" or "rbac" in str(dep.call):
                    app.dependency_overrides[dep.call] = lambda: None

    n1 = db.add_note(title="Single Purge", content="Body")
    n2 = db.add_note(title="Trash Empty", content="Body")
    dir1 = notes_endpoint._get_note_attachments_dir(1, n1, create=True)
    dir2 = notes_endpoint._get_note_attachments_dir(1, n2, create=True)
    (dir1 / "diagram.png").write_bytes(b"png-bytes")
    (dir2 / "sheet.pdf").write_bytes(b"pdf-bytes")
    assert dir1.exists() and dir2.exists()

    db.soft_delete_note(note_id=n1, expected_version=1)
    db.soft_delete_note(note_id=n2, expected_version=1)
    v1 = int(db.get_note_by_id(n1, include_deleted=True)["version"])

    resp1 = client.delete(f"/api/v1/notes/{n1}/purge", headers={"expected-version": str(v1)})
    assert resp1.status_code == 200
    assert not dir1.exists()
    assert dir2.exists()

    resp2 = client.post("/api/v1/notes/trash/empty")
    assert resp2.status_code == 200
    assert not dir2.exists()
