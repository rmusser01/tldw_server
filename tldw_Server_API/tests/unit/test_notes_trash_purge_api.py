import asyncio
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


def _set_last_modified(db: CharactersRAGDB, note_id: str, value: str) -> None:
    with db.transaction() as conn:
        conn.execute("UPDATE notes SET last_modified = ? WHERE id = ?", (value, note_id))


def test_db_trash_purge_candidates_compare_mixed_timestamp_formats_by_instant(tmp_path):
    """The app writes ``...T...Z`` and CURRENT_TIMESTAMP writes ``... ...``; text order would misplace them."""
    db = _make_notes_db(tmp_path)
    old_plain = db.add_note(title="Old plain", content="a")
    old_iso = db.add_note(title="Old ISO", content="b")
    new_plain = db.add_note(title="New plain", content="c")
    live_old = db.add_note(title="Live", content="d")
    for note_id in (old_plain, old_iso, new_plain):
        db.soft_delete_note(note_id=note_id, expected_version=1)
    _set_last_modified(db, old_plain, "2026-01-01 08:00:00")
    _set_last_modified(db, old_iso, "2026-01-01T09:00:00.000Z")
    # As text, "2026-01-01 12:00:00" sorts before "2026-01-01T10:30..."; as an instant it is later.
    _set_last_modified(db, new_plain, "2026-01-01 12:00:00")
    _set_last_modified(db, live_old, "2025-01-01 00:00:00")

    candidates = db.note_store.list_trash_purge_candidates(older_than="2026-01-01T10:30:00.000Z")

    assert [item["id"] for item in candidates] == [old_plain, old_iso]
    assert all(item["version"] == 2 for item in candidates)
    assert [item["id"] for item in db.note_store.list_trash_purge_candidates()] == [old_plain, old_iso, new_plain]
    assert [item["id"] for item in db.note_store.list_trash_purge_candidates(limit=1)] == [old_plain]


def test_db_trash_purge_candidates_page_past_notes_left_in_trash(tmp_path):
    """A job that leaves a note in place (failed, skipped) pages past it instead of listing it again."""
    db = _make_notes_db(tmp_path)
    same_instant = [db.add_note(title=f"Same {index}", content="x") for index in range(2)]
    later = db.add_note(title="Later", content="y")
    for note_id in (*same_instant, later):
        db.soft_delete_note(note_id=note_id, expected_version=1)
    _set_last_modified(db, same_instant[0], "2026-01-01 08:00:00")
    _set_last_modified(db, same_instant[1], "2026-01-01T08:00:00.000Z")
    _set_last_modified(db, later, "2026-01-01T09:00:00.000Z")
    ordered = sorted(same_instant) + [later]

    pages: list[str] = []
    after = None
    while True:
        page = db.note_store.list_trash_purge_candidates(older_than="2026-06-01T00:00:00.000Z", limit=1, after=after)
        if not page:
            break
        pages.extend(item["id"] for item in page)
        after = (page[-1]["last_modified"], page[-1]["id"])

    assert pages == ordered


def _bypass_rbac(app: FastAPI) -> None:
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in list(route.dependant.dependencies):
                if getattr(dep.call, "__name__", "") == "_enforce" or "rbac" in str(dep.call):
                    app.dependency_overrides[dep.call] = lambda: None


def _set_sync_service(monkeypatch, service) -> None:
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _user_id: service,
    )


class _BrokenSyncService:
    """A Sync service whose store fails on every call, as an unreachable Sync database does."""

    def __getattr__(self, name):
        raise RuntimeError("sync store unavailable")


def test_api_purge_and_empty_trash_without_sync_publish_nothing(tmp_path, monkeypatch):
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)
    _set_sync_service(monkeypatch, None)

    n1 = db.add_note(title="Trashed 1", content="Body 1")
    n2 = db.add_note(title="Trashed 2", content="Body 2")
    db.soft_delete_note(note_id=n1, expected_version=1)
    db.soft_delete_note(note_id=n2, expected_version=1)
    v1 = int(db.get_note_by_id(n1, include_deleted=True)["version"])

    resp = client.delete(f"/api/v1/notes/{n1}/purge", headers={"expected-version": str(v1)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["purged"] is True
    assert body["sync_tombstone_queued"] is False
    assert body["sync_retention_active"] is False
    assert body["sync_tombstone_published"] is False
    assert "permanently deleted" in body["message"].lower()

    resp_empty = client.post("/api/v1/notes/trash/empty")
    assert resp_empty.status_code == 200
    body_empty = resp_empty.json()
    assert body_empty["purged_count"] == 1
    assert body_empty["sync_queued_count"] == 0
    assert body_empty["sync_retention_active"] is False
    assert body_empty["sync_tombstone_published"] is False
    assert db.get_note_by_id(n2, include_deleted=True) is None


def test_api_purge_never_fails_because_of_sync(tmp_path, monkeypatch):
    """Decision 28 / Q8: a Sync failure leaves the purge working; it only publishes nothing."""
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)
    _set_sync_service(monkeypatch, _BrokenSyncService())

    n1 = db.add_note(title="Trashed 1", content="Body 1")
    n2 = db.add_note(title="Trashed 2", content="Body 2")
    db.soft_delete_note(note_id=n1, expected_version=1)
    db.soft_delete_note(note_id=n2, expected_version=1)
    v1 = int(db.get_note_by_id(n1, include_deleted=True)["version"])

    resp_single = client.delete(f"/api/v1/notes/{n1}/purge", headers={"expected-version": str(v1)})
    assert resp_single.status_code == 200, resp_single.text
    body_single = resp_single.json()
    assert body_single["purged"] is True
    assert body_single["sync_tombstone_queued"] is True
    assert body_single["sync_retention_active"] is True
    assert body_single["sync_tombstone_published"] is False
    assert "cloud backup" not in body_single["message"].lower()
    assert db.get_note_by_id(n1, include_deleted=True) is None

    resp_empty = client.post("/api/v1/notes/trash/empty")
    assert resp_empty.status_code == 200, resp_empty.text
    body_empty = resp_empty.json()
    assert body_empty["purged_count"] == 1
    assert body_empty["sync_queued_count"] == 1
    assert body_empty["sync_retention_active"] is True
    assert body_empty["sync_tombstone_published"] is False
    assert db.get_note_by_id(n2, include_deleted=True) is None


def _trash(db: CharactersRAGDB, title: str) -> str:
    note_id = db.add_note(title=title, content=f"{title} body")
    db.soft_delete_note(note_id=note_id, expected_version=1)
    return note_id


def test_api_empty_trash_reports_the_notes_it_skipped_and_the_ones_that_failed(tmp_path, monkeypatch):
    """Each note is purged on its own; one that changed is skipped and one that fails is reported, not hidden."""
    from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)
    _set_sync_service(monkeypatch, _BrokenSyncService())
    purged, changed, broken = _trash(db, "Purged"), _trash(db, "Changed"), _trash(db, "Broken")
    real_list, real_purge = NoteStore.list_trash_purge_candidates, NoteStore.purge_deleted_note

    def list_with_a_stale_version(self, *args, **kwargs):
        rows = real_list(self, *args, **kwargs)
        return [{**row, "version": row["version"] + 1} if row["id"] == changed else row for row in rows]

    def purge_failing_one(self, note_id, expected_version, **kwargs):
        if note_id == broken:
            raise CharactersRAGDBError("disk I/O error")
        return real_purge(self, note_id, expected_version, **kwargs)

    monkeypatch.setattr(NoteStore, "list_trash_purge_candidates", list_with_a_stale_version)
    monkeypatch.setattr(NoteStore, "purge_deleted_note", purge_failing_one)

    resp = client.post("/api/v1/notes/trash/empty")

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["purged_count"], body["skipped_count"], body["failed_count"]) == (1, 1, 1)
    assert body["sync_queued_count"] == 1
    # Sync is down, so the purged note's tombstone waits in the outbox (decision 35).
    assert body["message"] == (
        "Permanently deleted 1 note(s) from Trash. The deletion of 1 note(s) is queued for Sync: synced "
        "devices will delete their copies once Sync can publish it. 1 note(s) changed while Trash was being "
        "emptied and were left in Trash. 1 note(s) could not be deleted; try again."
    )
    assert db.get_note_by_id(purged, include_deleted=True) is None
    assert db.get_note_by_id(changed, include_deleted=True) is not None
    assert db.get_note_by_id(broken, include_deleted=True) is not None


def test_api_empty_trash_says_nothing_was_deleted_when_every_note_was_skipped(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore

    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)
    _set_sync_service(monkeypatch, _BrokenSyncService())
    changed = _trash(db, "Changed")
    real_list = NoteStore.list_trash_purge_candidates

    def list_with_a_stale_version(self, *args, **kwargs):
        return [{**row, "version": row["version"] + 1} for row in real_list(self, *args, **kwargs)]

    monkeypatch.setattr(NoteStore, "list_trash_purge_candidates", list_with_a_stale_version)

    body = client.post("/api/v1/notes/trash/empty").json()

    assert (body["purged_count"], body["skipped_count"], body["failed_count"]) == (0, 1, 0)
    assert body["message"] == (
        "No notes were deleted. 1 note(s) changed while Trash was being emptied and were left in Trash."
    )
    assert db.get_note_by_id(changed, include_deleted=True) is not None

    monkeypatch.setattr(NoteStore, "list_trash_purge_candidates", real_list)
    db.note_store.purge_deleted_note(note_id=changed, expected_version=2)
    empty = client.post("/api/v1/notes/trash/empty").json()
    assert (empty["purged_count"], empty["skipped_count"], empty["failed_count"]) == (0, 0, 0)
    assert empty["message"] == "Trash is already empty."


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_api_purge_and_empty_trash_run_database_and_sync_work_off_the_event_loop(tmp_path, monkeypatch):
    """Both routes are async; their blocking database and Sync calls must not run on the event loop."""
    from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore

    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)
    seen: list[tuple[str, bool]] = []
    real_purge, real_empty = NoteStore.purge_deleted_note, NoteStore.empty_notes_trash

    def lookup(_user_id):
        seen.append(("sync lookup", _on_event_loop()))

    def purge(self, *args, **kwargs):
        seen.append(("purge", _on_event_loop()))
        return real_purge(self, *args, **kwargs)

    def empty(self, *args, **kwargs):
        seen.append(("empty trash", _on_event_loop()))
        return real_empty(self, *args, **kwargs)

    _set_sync_service(monkeypatch, None)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lookup
    )
    monkeypatch.setattr(NoteStore, "purge_deleted_note", purge)
    monkeypatch.setattr(NoteStore, "empty_notes_trash", empty)
    single, rest = _trash(db, "Single"), _trash(db, "Rest")

    assert client.delete(f"/api/v1/notes/{single}/purge", headers={"expected-version": "2"}).status_code == 200
    assert client.post("/api/v1/notes/trash/empty").json()["purged_count"] == 1

    assert seen == [("sync lookup", False), ("purge", False), ("sync lookup", False), ("empty trash", False)]
    assert db.get_note_by_id(rest, include_deleted=True) is None


def test_api_purge_answers_404_for_an_unknown_note(tmp_path, monkeypatch):
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)

    for service in (None, _BrokenSyncService()):
        _set_sync_service(monkeypatch, service)
        resp = client.delete("/api/v1/notes/no-such-note/purge", headers={"expected-version": "1"})
        assert resp.status_code == 404, resp.text


def test_api_purge_keeps_409_for_a_live_note_and_a_stale_version(tmp_path, monkeypatch):
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    client = TestClient(app)
    _bypass_rbac(app)

    for service in (None, _BrokenSyncService()):
        _set_sync_service(monkeypatch, service)
        live = db.add_note(title="Live", content="Not in Trash")
        not_in_trash = client.delete(f"/api/v1/notes/{live}/purge", headers={"expected-version": "1"})
        assert not_in_trash.status_code == 409, not_in_trash.text
        assert db.get_note_by_id(live) is not None

        trashed = db.add_note(title="Trashed", content="In Trash")
        db.soft_delete_note(note_id=trashed, expected_version=1)
        version = int(db.get_note_by_id(trashed, include_deleted=True)["version"])
        stale = client.delete(f"/api/v1/notes/{trashed}/purge", headers={"expected-version": str(version + 5)})
        assert stale.status_code == 409, stale.text
        assert db.get_note_by_id(trashed, include_deleted=True) is not None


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
    _bypass_rbac(app)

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


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, 30),
        ({"NOTES_TRASH_RETENTION_DAYS": "7"}, 7),
        ({"NOTES_TRASH_RETENTION_DAYS": "0"}, None),
        ({"NOTES_TRASH_PURGE_ENABLED": "false"}, None),
    ],
)
def test_api_trash_list_reports_how_long_notes_stay_in_trash(tmp_path, monkeypatch, env, expected):
    """Decision 28 of #3101: the Trash tells clients its retention window, or null when nothing expires."""
    for key in ("NOTES_TRASH_PURGE_ENABLED", "NOTES_TRASH_RETENTION_DAYS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    db = _make_notes_db(tmp_path)
    app = _make_test_app(db)
    _bypass_rbac(app)
    client = TestClient(app)

    response = client.get("/api/v1/notes/trash")

    assert response.status_code == 200, response.text
    body = response.json()
    assert "trash_retention_days" in body
    assert body["trash_retention_days"] == expected
