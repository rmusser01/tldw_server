"""Workspace projections stay atomic and agree with the canonical clip revision."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.WebClipper.schemas import WebClipperSaveRequest
from tldw_Server_API.app.core.WebClipper.service import WebClipperService

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(tmp_path / "clips.db", client_id="910001", backend=backend)
    try:
        database.workspace_store.upsert_workspace("desk", "Desk")
        yield database
    finally:
        database.close_connection()


def _request(title="First", workspace="desk"):
    return WebClipperSaveRequest(
        clip_id="my-clip",
        clip_type="article",
        source_url="https://example.com/article",
        source_title=title,
        destination_mode="both" if workspace else "note",
        workspace={"workspace_id": workspace} if workspace else None,
        note={"title": title, "keywords": [title.lower()]},
        content={"visible_body": f"{title} body"},
    )


@pytest.mark.parametrize("existing", [False, True], ids=["create", "update"])
def test_placement_failure_rolls_back_workspace_note(db, existing):
    service = WebClipperService(db=db, user_id=db.client_id)
    store = db.workspace_store
    if existing:
        assert service.save_clip(_request()).status == "saved"
    before = store.list_workspace_notes("desk")
    placements = store.list_note_clipper_workspace_placements("my-clip")

    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            conn.execute("ALTER TABLE note_clipper_workspace_placements ADD CHECK (source_note_version < 1) NOT VALID")
        else:
            conn.execute(
                "CREATE TRIGGER reject_placement BEFORE INSERT ON note_clipper_workspace_placements "
                "BEGIN SELECT RAISE(ABORT, 'injected placement write failure'); END"
            )

    # An enclosing ordinary transaction is refused before anything is written.
    with db.transaction(), pytest.raises(InputError, match="Keyword publication requires a fresh"):
        service.save_clip(_request("Changed"))
    assert store.list_workspace_notes("desk") == before

    # The service deliberately absorbs placement failure, but must never commit half the projection.
    result = service.save_clip(_request("Changed"))

    assert result.status == "partially_saved"
    assert store.list_workspace_notes("desk") == before
    assert store.list_note_clipper_workspace_placements("my-clip") == placements


def test_replay_returns_target_placement_without_listing_other_workspaces(db, monkeypatch):
    service = WebClipperService(db=db, user_id=db.client_id)
    store = db.workspace_store
    store.upsert_workspace("another", "Another")
    assert service.save_clip(_request(workspace="another")).status == "saved"
    placement = service.save_clip(_request()).workspace_placement
    assert placement is not None

    def fail_list(*_args):
        pytest.fail("a single placement save enumerated other workspaces")

    monkeypatch.setattr(store, "list_note_clipper_workspace_placements", fail_list)
    assert service.save_clip(_request()).workspace_placement == placement
    assert store.list_workspace_notes("desk")[0]["version"] == 1


def test_save_fills_legacy_placement_without_a_workspace_note(db):
    service = WebClipperService(db=db, user_id=db.client_id)
    assert service.save_clip(_request(workspace=None)).status == "saved"
    legacy = db.workspace_store.upsert_note_clipper_workspace_placement(clip_id="my-clip", workspace_id="desk")
    assert legacy["workspace_note_id"] is None

    placed = service.save_clip(_request())
    assert placed.status == "saved"
    assert service.save_clip(_request()).workspace_placement == placed.workspace_placement
    (workspace_note,) = db.workspace_store.list_workspace_notes("desk")
    assert workspace_note["id"] == placed.workspace_placement.workspace_note_id


def test_simultaneous_placements_share_one_workspace_note(db, monkeypatch):
    request = _request()
    service = WebClipperService(db=db, user_id=db.client_id)
    assert service.save_clip(_request(workspace=None)).status == "saved"
    barrier = Barrier(2)
    place = WebClipperService._ensure_workspace_placement

    def place_together(self, **kwargs):
        barrier.wait(timeout=15)
        return place(self, **kwargs)

    monkeypatch.setattr(WebClipperService, "_ensure_workspace_placement", place_together)

    def save():
        try:
            return service.save_clip(request)
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        saves = [workers.submit(save) for _ in range(2)]
        results = [job.result(timeout=30) for job in saves]
    assert [result.status for result in results] == ["saved", "saved"]
    assert results[0].workspace_placement == results[1].workspace_placement
    notes = db.workspace_store.list_workspace_notes("desk")
    assert [note["id"] for note in notes] == [results[0].workspace_placement.workspace_note_id]
    assert results[0].workspace_placement.source_note_version == results[0].note.version


@pytest.mark.parametrize("keyword_only", [False, True], ids=["new-revision", "keywords-only"])
def test_delayed_first_save_projects_the_current_note_revision(db, monkeypatch, keyword_only):
    paused, resume = Event(), Event()
    service = WebClipperService(db=db, user_id=db.client_id)
    place = WebClipperService._ensure_workspace_placement

    def delay_first(self, *, request, **kwargs):
        if request.note.keywords == ["first"]:
            paused.set()
            assert resume.wait(timeout=15)
        return place(self, request=request, **kwargs)

    monkeypatch.setattr(WebClipperService, "_ensure_workspace_placement", delay_first)

    def save_first():
        try:
            return service.save_clip(_request())
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=1) as workers:
        first = workers.submit(save_first)
        try:
            assert paused.wait(timeout=15)
            newer_request = _request() if keyword_only else _request("Newer")
            newer_request.note.keywords = ["newer"]
            newer = service.save_clip(newer_request)
            assert newer.status == "saved"
        finally:
            resume.set()
        delayed = first.result(timeout=30)

    assert delayed.workspace_placement == newer.workspace_placement
    (note,) = db.workspace_store.list_workspace_notes("desk")
    assert note["title"] == newer_request.note.title
    assert newer_request.content.visible_body in note["content"]
    assert json.loads(note["keywords_json"]) == ["newer"]
    assert db.note_clipper_store.get_note_clipper_document_by_clip_id("my-clip")["source_note_version"] == newer.note.version
