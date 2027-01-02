"""Files written for a note that is permanently deleted meanwhile must not stay on disk."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.api.v1.schemas.web_clipper_schemas import WebClipperSaveRequest
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Notes.trash_purge import cleanup_local_note_attachments, purge_trashed_note
from tldw_Server_API.app.core.WebClipper.service import WebClipperService
from tldw_Server_API.app.services import admin_data_subject_requests_service as erasure

pytestmark = pytest.mark.integration

OWNER = 7


@pytest.fixture(params=["sqlite", "postgresql"])
def notes_db(request, tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", request.param)
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    backend = None
    if request.param == "postgresql":
        config = request.getfixturevalue("pg_database_config")
        monkeypatch.setenv("TLDW_CONTENT_PG_DSN", config.postgres_connection_string())
        backend = content_backend.get_content_backend(load_comprehensive_config())
    db = CharactersRAGDB(DatabasePaths.get_chacha_db_path(OWNER), client_id=str(OWNER), backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        content_backend.clear_cached_backend()


def _trash(db: CharactersRAGDB, note_id: str) -> None:
    db.soft_delete_note(note_id=note_id, expected_version=int(db.get_note_by_id(note_id)["version"]))


def _purge(db: CharactersRAGDB, note_id: str) -> None:
    _trash(db, note_id)
    version = int(db.get_note_by_id(note_id, include_deleted=True)["version"])
    result = purge_trashed_note(
        db, user_id=str(OWNER), note_id=note_id, expected_version=version, reason="user_purged", sync_service=None
    )
    assert result.purged


def _erase(_db: CharactersRAGDB, _note_id: str) -> None:
    # Its own thread, as in a real erasure: another connection, and no running event loop.
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(asyncio.run, erasure._erase_notes(OWNER)).result() == 1


permanent_deletes = pytest.mark.parametrize("delete_note", [_purge, _erase], ids=["trash-purge", "erasure"])


def _files() -> list[str]:
    root = DatabasePaths.get_user_base_directory(OWNER) / "notes_attachments"
    return sorted(path.name for path in root.rglob("*") if path.is_file())


def _clip() -> WebClipperSaveRequest:
    return WebClipperSaveRequest(
        clip_id="clip-1",
        clip_type="article",
        source_url="https://example.com/story",
        source_title="Example Story",
        destination_mode="note",
        note=WebClipperSaveRequest.NotePayload(title="Example Story"),
        content=WebClipperSaveRequest.ContentPayload(visible_body="Alpha paragraph."),
        attachments=[
            WebClipperSaveRequest.AttachmentPayload(
                slot=slot, file_name=f"{slot}.txt", media_type="text/plain", text_content=f"private {slot}"
            )
            for slot in ("first", "second")
        ],
    )


ALL_CLIP_FILES = ["first.txt", "first.txt.meta.json", "second.txt", "second.txt.meta.json"]


def _between_attachments(monkeypatch, db: CharactersRAGDB, action) -> None:
    """Run ``action`` once, after the first attachment is on disk and before the second is written."""
    persist = WebClipperService._persist_attachment

    def persist_then_act(self, *, note_id, attachment, max_bytes):
        record = persist(self, note_id=note_id, attachment=attachment, max_bytes=max_bytes)
        if attachment.slot == "first":
            action(db, note_id)
        return record

    monkeypatch.setattr(WebClipperService, "_persist_attachment", persist_then_act)


@permanent_deletes
def test_clip_save_leaves_no_files_when_its_note_is_deleted_between_attachments(notes_db, monkeypatch, delete_note):
    _between_attachments(monkeypatch, notes_db, delete_note)

    with pytest.raises(ConflictError):
        WebClipperService(notes_db, OWNER).save_clip(_clip())

    assert _files() == []


def test_clip_save_that_breaks_off_leaves_no_files_of_a_deleted_note(notes_db, monkeypatch):
    respond = WebClipperService._attachment_response

    def delete_first(self, *, note_id, file_path):
        # What a purge leaves when it lists the folder between the two writes of one attachment.
        sidecar = file_path.with_name(f"{file_path.name}.meta.json")
        metadata = sidecar.read_text()
        _purge(notes_db, note_id)
        sidecar.parent.mkdir()
        sidecar.write_text(metadata)
        return respond(self, note_id=note_id, file_path=file_path)

    monkeypatch.setattr(WebClipperService, "_attachment_response", delete_first)

    with pytest.raises(ConflictError):
        WebClipperService(notes_db, OWNER).save_clip(_clip())

    assert _files() == []


def test_clip_save_keeps_the_files_of_a_note_moved_to_trash_meanwhile(notes_db, monkeypatch):
    _between_attachments(monkeypatch, notes_db, _trash)

    with pytest.raises(ConflictError, match="restore it"):
        WebClipperService(notes_db, OWNER).save_clip(_clip())

    assert _files() == ALL_CLIP_FILES


def test_clip_save_and_resave_keep_their_files(notes_db):
    for _ in range(2):
        response = WebClipperService(notes_db, OWNER).save_clip(_clip())
        assert response.status == "saved"
        assert [record.slot for record in response.attachments] == ["first", "second"]
        assert _files() == ALL_CLIP_FILES


@pytest.fixture
def upload(notes_db):
    class _NoopRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return True, {}

    app = FastAPI()
    app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    app.dependency_overrides[get_request_user] = lambda: User(id=OWNER, username="tester", is_active=True, is_admin=True)
    app.dependency_overrides[get_chacha_db_for_user] = lambda: notes_db
    app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    note_id = notes_db.add_note(title="Sample", content="Body")
    with TestClient(app) as client:
        yield lambda content=b"private": client.post(
            f"/api/v1/notes/{note_id}/attachments", files={"file": ("upload.txt", content, "text/plain")}
        )


def _before_upload_creates_its_folder(monkeypatch, action) -> None:
    get_dir = notes_endpoint._get_note_attachments_dir

    def act_then_get_dir(user_id, note_id, *, create=False):
        action(note_id)
        return get_dir(user_id, note_id, create=create)

    monkeypatch.setattr(notes_endpoint, "_get_note_attachments_dir", act_then_get_dir)


@permanent_deletes
def test_upload_leaves_no_files_when_its_note_is_deleted_after_the_note_check(
    notes_db, upload, monkeypatch, delete_note
):
    _before_upload_creates_its_folder(monkeypatch, lambda note_id: delete_note(notes_db, note_id))

    assert upload().status_code == 404
    assert _files() == []


def test_refused_upload_leaves_no_folder_of_a_deleted_note(notes_db, upload, monkeypatch):
    _before_upload_creates_its_folder(monkeypatch, lambda note_id: _purge(notes_db, note_id))

    assert upload(b"").status_code == 400
    assert list((DatabasePaths.get_user_base_directory(OWNER) / "notes_attachments").iterdir()) == []


def test_upload_keeps_the_file_of_a_note_moved_to_trash_meanwhile(notes_db, upload, monkeypatch):
    _before_upload_creates_its_folder(monkeypatch, lambda note_id: _trash(notes_db, note_id))

    assert upload().status_code == 201
    assert _files() == ["upload.txt", "upload.txt.meta.json"]


def test_cleanup_removes_every_file_when_another_cleanup_takes_one_first(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    note_dir = notes_endpoint._get_note_attachments_dir(OWNER, "note-1", create=True)
    for name in ("a.txt", "b.txt", "c.txt"):
        (note_dir / name).write_text("private")
    unlink, taken = os.unlink, []

    def taken_by_the_other_cleanup(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        if not taken:
            taken.append(path)
            raise FileNotFoundError(path)

    monkeypatch.setattr(os, "unlink", taken_by_the_other_cleanup)

    cleanup_local_note_attachments(OWNER, ("note-1",))

    assert taken
    assert not note_dir.exists()
