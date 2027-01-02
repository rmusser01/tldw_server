"""Optimistic deletes must protect the note and every dependent write."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def database(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(db_path=str(tmp_path / "notes.db"), client_id="910001", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()


def test_stale_hard_delete_preserves_updated_note_and_sidecars(database: CharactersRAGDB) -> None:
    db = database
    note_id = db.add_note(title="Clip", content="old")
    db.update_note(note_id, {"content": "new"}, expected_version=1)
    db.create_note_studio_document(
        note_id=note_id,
        payload_json={"sections": [{"id": "notes-1", "kind": "notes", "title": "Notes", "content": "new"}]},
        template_type="lined",
        handwriting_mode="accented",
        source_note_id=None,
        excerpt_snapshot=None,
        excerpt_hash=None,
        companion_content_hash="sha256:markdown",
        render_version=1,
    )
    db.note_clipper_store.upsert_note_clipper_document(
        clip_id="capture",
        note_id=note_id,
        clip_type="article",
        source_url="https://example.org/",
        source_title="Clip",
        capture_metadata={},
        enrichments={},
        content_budget={},
        source_note_version=2,
    )
    db.workspace_store.upsert_workspace("ws", "Notebook")
    db.workspace_store.upsert_note_clipper_workspace_placement(
        clip_id="capture",
        workspace_id="ws",
        source_note_id=note_id,
        source_note_version=2,
    )

    def snapshot() -> tuple:
        return (
            db.get_note_by_id(note_id),
            db.get_note_studio_document(note_id),
            db.note_clipper_store.get_note_clipper_document_by_clip_id("capture"),
            db.workspace_store.list_note_clipper_workspace_placements("capture"),
        )

    before = snapshot()
    assert all(before)  # nosec B101
    with pytest.raises(ConflictError, match="(?i)version mismatch"):
        db.delete_note(note_id, expected_version=1, hard_delete=True)
    assert snapshot() == before  # nosec B101
    assert db.delete_note(note_id, expected_version=2, hard_delete=True)  # nosec B101
    assert snapshot() == (None, None, None, [])  # nosec B101


@pytest.mark.parametrize("hard", [False, True])
def test_update_and_delete_have_one_winner(database: CharactersRAGDB, hard: bool) -> None:
    db = database
    note_id = db.add_note(title="Race", content="old")
    start = Barrier(2, timeout=10)

    def write(delete: bool) -> bool:
        start.wait()
        try:
            if delete:
                return db.delete_note(note_id, expected_version=1, hard_delete=hard)
            return bool(db.update_note(note_id, {"content": "new"}, expected_version=1))
        except ConflictError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        updated, deleted = pool.map(write, [False, True])
    assert updated != deleted  # nosec B101
    row = db.get_note_by_id(note_id, include_deleted=True)
    if updated:
        assert row["content"] == "new" and row["version"] == 2 and not row["deleted"]  # nosec B101
    elif hard:
        assert row is None  # nosec B101
    else:
        assert row["content"] == "old" and row["version"] == 2 and row["deleted"]  # nosec B101


def test_lost_delete_rolls_back_sidecar_cleanup(tmp_path) -> None:
    """A write during cleanup must never leave half a deletion committed."""
    db = CharactersRAGDB(db_path=str(tmp_path / "rollback.db"), client_id="910001")
    try:
        note_id = db.add_note(title="Clip", content="original")
        db.note_clipper_store.upsert_note_clipper_document(
            clip_id="capture",
            note_id=note_id,
            clip_type="article",
            source_url="https://example.org/",
            source_title="Clip",
            capture_metadata={},
            enrichments={},
            content_budget={},
            source_note_version=1,
        )
        with db.transaction() as conn:
            conn.execute(
                """CREATE TRIGGER advance_version AFTER DELETE ON note_clipper_documents
                   BEGIN UPDATE notes SET version = version + 1 WHERE id = OLD.note_id; END"""
            )
        with pytest.raises(ConflictError):
            db.delete_note(note_id, expected_version=1, hard_delete=True)
        assert db.get_note_by_id(note_id)["version"] == 1  # nosec B101
        assert db.note_clipper_store.get_note_clipper_document_by_clip_id("capture") is not None  # nosec B101
    finally:
        db.close_all_connections()
