"""Commit imported note changes with their handoff receipts on both ChaCha backends."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.ingestion_sink_receipts import IngestionSinkReceipts
from tldw_Server_API.app.core.Ingestion_Sources.product_publication import commit_product
from tldw_Server_API.app.services import ingestion_sources_worker as worker

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def notes_db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    db = CharactersRAGDB(str(tmp_path / "notes.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def test_changed_note_commits_and_local_edit_records_a_detached_receipt(notes_db):
    receipts = IngestionSinkReceipts(notes_db, "notes", 7)
    attempt = SimpleNamespace(job_uuid="job", jid=1, guard=nullcontext)
    apply = partial(worker._product_projection, notes_db, "notes")

    def sync(event, text, binding):
        change = {
            "source_id": 7, "event_type": event, "relative_path": "alpha.md", "text": text, "content_hash": text,
        }
        return commit_product(
            receipts, attempt, apply, binding=binding, previous=None, change=change, policy="canonical"
        )

    created = sync("created", "First", {})
    note_id = created["binding"]["note_id"]
    updated = sync("changed", "Second", created["binding"])
    assert (updated["action"], updated["status"]) == ("updated", "sync_managed")
    assert notes_db.get_note_by_id(note_id)["content"] == "Second"
    assert receipts.load("alpha.md") == updated

    version = updated["binding"]["current_version"]
    assert notes_db.update_note(note_id, {"content": "Edited here"}, expected_version=version)
    detached = sync("changed", "Third", updated["binding"])
    assert (detached["action"], detached["status"]) == ("detached_conflict", "conflict_detached")
    assert notes_db.get_note_by_id(note_id)["content"] == "Edited here"
    assert receipts.load("alpha.md") == detached
