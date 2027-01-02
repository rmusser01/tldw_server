"""A permanent delete from Trash reaches Sync v2 devices as an id-only tombstone (NL-06, decision 28 of #3101).

``DELETE /notes/{id}/purge`` and ``POST /notes/trash/empty`` remove a trashed
note for good. Decision 28 applies the #3198 rule (D7 §5.2 Q8 with §5.4):

* a note Sync never saw (no head, no object state) is purged and one id-only
  tombstone is published: a first-revision ``server-origin`` envelope with no
  base and no content, already applied, with object state ``deleted``;
* a note the log already tombstoned (it went to Trash through the log) is purged
  and nothing is published, so no second tombstone exists;
* a note the log still holds live although its row is in Trash (trashed outside
  the log) gets a tombstone the way the delete route records one, then is purged;
* the purge never blocks: while the dataset is blocked, and for a note another
  dataset of the owner holds, the row is purged and nothing is published then;
* a purge that could not publish because the dataset was blocked or Sync failed
  records the id-only tombstone in the Sync outbox, in its own transaction
  (owner decision 35, #3182), and the outbox drain publishes it once Sync can
  take it. A record whose tombstone the log already holds, or whose note
  another dataset holds, is dropped by the drain.

A device that never had the note applies the tombstone as a no-op, one that kept
a copy outside Sync deletes it, and one that later pushes the same id meets a
push conflict that blocks nothing (§5.4).
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.DB_Management.chacha.note_store import NoteStore
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import M1_SYNC_DOMAINS
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult
from tldw_Server_API.app.core.Sync.v2.server_origin import SERVER_ORIGIN_DEVICE_ID
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Sync.test_sync_v2_satisfied_tombstone_objects import (
    PUSHER,
    THIRD,
    USER,
    _block_dataset,
    _blocker,
    _copy_outside_sync,
    _dataset_id,
    _deliver,
    _envelope,
    _is_deleted,
    _log,
    _pull,
    _push,
    _service,
    _state,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import _drain, _outbox, _resolve_blocker

pytestmark = pytest.mark.integration

NOTE = "notes.note"
PUBLISHED_MESSAGE = "Note permanently deleted. Synced devices will delete their copies."
QUEUED_MESSAGE = (
    "Note permanently deleted. Its deletion is queued for Sync: synced devices will delete their copies "
    "once Sync can publish it."
)


class _NoopRateLimiter:
    async def check_user_rate_limit(self, user_id: int, endpoint: str, role: str = "user"):
        return True, {}


@pytest.fixture()
def chacha_db(tmp_path: Path) -> Iterator[CharactersRAGDB]:
    database = CharactersRAGDB(db_path=str(tmp_path / "ChaChaNotes.db"), client_id=USER)
    try:
        yield database
    finally:
        database.close_all_connections()


@pytest.fixture()
def sync_service(tmp_path: Path, chacha_db: CharactersRAGDB) -> Iterator[SyncV2Service]:
    projection = CharactersRAGDB(db_path=chacha_db.db_path_str, client_id=USER)
    try:
        service = _service(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"), projection)
        service.register_device(user_id=USER, display_name="Phone", client_type="chatbook", device_id=THIRD)
        yield service
    finally:
        projection.close_all_connections()


@pytest.fixture()
def notes_client(
    monkeypatch: pytest.MonkeyPatch, chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> TestClient:
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes_endpoint.router, prefix="/api/v1/notes")

    async def _db_override():
        return chacha_db

    async def _user_override():
        return User(id=USER, username=USER, is_admin=True)

    app.dependency_overrides[notes_endpoint.get_chacha_db_for_user] = _db_override
    app.dependency_overrides[notes_endpoint.get_request_user] = _user_override
    app.dependency_overrides[notes_endpoint.get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda user_id: sync_service,
        raising=False,
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def replica(tmp_path: Path) -> Iterator[tuple[SyncV2Service, CharactersRAGDB]]:
    """Another replica that runs the same projection: its own Sync store and its own database."""
    database = CharactersRAGDB(db_path=str(tmp_path / "replica" / "ChaChaNotes.db"), client_id=USER)
    projection = CharactersRAGDB(db_path=database.db_path_str, client_id=USER)
    try:
        yield _service(SyncDatabase(sqlite_path=tmp_path / "replica" / "Sync_v2.db"), projection), database
    finally:
        projection.close_all_connections()
        database.close_all_connections()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _trashed_outside_sync(db: CharactersRAGDB, note_id: str) -> int:
    """A note written and trashed by a path that publishes nothing; returns its Trash version."""
    _copy_outside_sync(db, NOTE, note_id)
    _trash_directly(db, note_id)
    return int(db.get_note_by_id(note_id, include_deleted=True)["version"])


def _trash_directly(db: CharactersRAGDB, note_id: str) -> int:
    """Move a live note to Trash without the log; returns its Trash version."""
    version = int(db.get_note_by_id(note_id)["version"])
    assert db.soft_delete_note(note_id=note_id, expected_version=version) is True
    return int(db.get_note_by_id(note_id, include_deleted=True)["version"])


def _purge(client: TestClient, note_id: str, version: int):
    return client.delete(f"/api/v1/notes/{note_id}/purge", headers={"expected-version": str(version)})


def _create_through_the_log(client: TestClient, title: str) -> str:
    created = client.post("/api/v1/notes/", json={"title": title, "content": f"{title} body"})
    assert created.status_code in {200, 201}, created.text
    return str(created.json()["id"])


def _note_entries(service: SyncV2Service, note_id: str) -> list[tuple[str, str, str, str]]:
    return [entry for entry in _log(service) if entry[0] == NOTE and entry[2] == note_id]


_SERVER_ORIGIN = "tldw_Server_API.app.core.Sync.v2.server_origin"


def _phone_edit(service: SyncV2Service, note_id: str) -> None:
    """A device edits the note it holds live; the projection writes the edit back, out of Trash."""
    state = _state(service, NOTE, note_id)
    pushed = _push(
        service,
        _envelope(
            service,
            NOTE,
            "upsert",
            note_id,
            envelope_id=f"env-phone-edit-{note_id}",
            object_revision=state.object_revision + 1,
            base_server_cursor=state.latest_server_cursor,
            base_object_revision=state.object_revision,
            base_object_hash=state.object_hash,
            payload={
                "title": "Phone edit",
                "content": "Edited on the phone",
                "conversation_id": None,
                "message_id": None,
            },
            payload_hash=f"sha256:phone-edit-{note_id}",
        ),
    )
    assert [item.apply_status for item in pushed.accepted] == ["applied"], (pushed.rejected, pushed.conflicts)


def _run_first(monkeypatch: pytest.MonkeyPatch, target: str, action) -> None:
    """Run ``action`` once, just before the first call of ``target`` goes through."""
    module_name, _, name = target.rpartition(".")
    real = getattr(importlib.import_module(module_name), name)

    def first(*args, **kwargs):
        monkeypatch.setattr(target, real)
        action()
        return real(*args, **kwargs)

    monkeypatch.setattr(target, first)


def _assert_phone_edit_kept(service: SyncV2Service, db: CharactersRAGDB, note_id: str) -> None:
    row = db.get_note_by_id(note_id, include_deleted=True)
    assert row is not None
    assert (bool(row["deleted"]), row["content"]) == (False, "Edited on the phone")
    assert [entry[1] for entry in _note_entries(service, note_id)] == ["upsert", "upsert"]
    assert _state(service, NOTE, note_id).deleted is False
    assert _blocker(service) is None


# ---------------------------------------------------------------------------
# A note Sync never saw
# ---------------------------------------------------------------------------


def test_retention_product_rollback_preserves_versioned_restore(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An applied retention tombstone must still match Trash if the product commit fails."""
    from contextlib import contextmanager

    from tldw_Server_API.app.core.Notes.trash_purge import purge_trashed_note
    from tldw_Server_API.app.core.Sync.v2.server_origin import (
        SyncServerOriginRestoreConflictError,
        capture_server_origin_note_restore,
    )

    note_id = "retention-rollback"
    version = _trashed_outside_sync(chacha_db, note_id)
    assert version > 1
    savepoint = chacha_db.savepoint_transaction

    @contextmanager
    def fail_commit() -> Iterator[None]:
        with savepoint():
            yield
            assert _state(sync_service, NOTE, note_id).deleted
            raise RuntimeError("product commit failed")

    with monkeypatch.context() as patch:
        patch.setattr(chacha_db, "savepoint_transaction", fail_commit)
        with pytest.raises(RuntimeError, match="product commit failed"):
            purge_trashed_note(
                chacha_db, user_id=USER, note_id=note_id, expected_version=version,
                reason="retention_purged", sync_service=sync_service, defer_unpublished=True,
            )

    retained = chacha_db.get_note_by_id(note_id, include_deleted=True)
    assert retained["deleted"] and retained["version"] == version
    assert _state(sync_service, NOTE, note_id).object_revision == version
    with pytest.raises(SyncServerOriginRestoreConflictError):
        capture_server_origin_note_restore(
            sync_service, user_id=USER, object_id=note_id, note=retained,
            expected_version=version - 1, source="notes_api",
        )
    restored = capture_server_origin_note_restore(
        sync_service, user_id=USER, object_id=note_id, note=retained,
        expected_version=version, source="notes_api",
    )
    assert restored.envelope.apply_status == "applied"
    assert chacha_db.get_note_by_id(note_id)["version"] == version + 1


def test_purging_a_note_sync_never_saw_publishes_one_id_only_tombstone(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    version = _trashed_outside_sync(chacha_db, "legacy-note")

    purged = _purge(notes_client, "legacy-note", version)

    assert purged.status_code == 200, purged.text
    body = purged.json()
    assert (body["purged"], body["sync_retention_active"], body["sync_tombstone_published"]) == (True, True, True)
    assert body["message"] == PUBLISHED_MESSAGE
    assert chacha_db.get_note_by_id("legacy-note", include_deleted=True) is None
    assert _log(sync_service) == [(NOTE, "tombstone", "legacy-note", "applied")]
    (tombstone,) = _pull(sync_service, THIRD)
    assert (tombstone.device_id, tombstone.base_server_cursor, tombstone.object_revision, tombstone.deleted) == (
        SERVER_ORIGIN_DEVICE_ID, None, 1, True,
    )
    assert set(tombstone.payload) == {"deleted_at", "reason"}
    assert tombstone.payload["reason"] == "user_purged"
    assert "Before the profile" not in str(tombstone.payload)
    assert _state(sync_service, NOTE, "legacy-note").deleted is True
    assert _blocker(sync_service) is None
    # The purge recorded the tombstone in the outbox too (decision 35); it was published at once,
    # so the drain finds it in the log and publishes nothing twice.
    assert _outbox(chacha_db) == [(NOTE, "legacy-note", "tombstone", "pending")]
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=1)
    assert _log(sync_service) == [(NOTE, "tombstone", "legacy-note", "applied")]
    assert _outbox(chacha_db) == []


def test_a_replica_that_kept_a_copy_deletes_it_and_one_that_never_had_it_changes_nothing(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    replica: tuple[SyncV2Service, CharactersRAGDB],
) -> None:
    version = _trashed_outside_sync(chacha_db, "legacy-note")
    assert _purge(notes_client, "legacy-note", version).status_code == 200
    pulled = _pull(sync_service, THIRD)
    replica_service, replica_db = replica

    _copy_outside_sync(replica_db, NOTE, "legacy-note")
    delivered = _deliver(replica_service, pulled)

    assert delivered.conflicts == []
    assert [item.apply_status for item in delivered.accepted] == ["applied"]
    assert _is_deleted(replica_db, NOTE, "legacy-note")
    assert _state(replica_service, NOTE, "legacy-note").deleted is True


def test_a_device_that_later_pushes_the_purged_id_gets_a_conflict_that_blocks_nothing(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    version = _trashed_outside_sync(chacha_db, "legacy-note")
    assert _purge(notes_client, "legacy-note", version).status_code == 200

    pushed = _push(sync_service, _envelope(sync_service, NOTE, "upsert", "legacy-note", device=PUSHER))

    assert pushed.accepted == []
    assert [item.entity_id for item in pushed.conflicts] == ["legacy-note"]
    assert _blocker(sync_service) is None
    assert chacha_db.get_note_by_id("legacy-note", include_deleted=True) is None
    _create_through_the_log(notes_client, "Still writable")


# ---------------------------------------------------------------------------
# A note the log already tombstoned, and one it still holds live
# ---------------------------------------------------------------------------


def test_purging_a_note_trashed_through_the_log_publishes_nothing(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    note_id = _create_through_the_log(notes_client, "Synced note")
    version = int(chacha_db.get_note_by_id(note_id)["version"])
    trashed = notes_client.delete(f"/api/v1/notes/{note_id}", headers={"expected-version": str(version)})
    assert trashed.status_code == 204, trashed.text
    before = _log(sync_service)
    trash_version = int(chacha_db.get_note_by_id(note_id, include_deleted=True)["version"])

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is False
    assert purged.json()["message"] == "Note permanently deleted."
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _log(sync_service) == before
    assert _note_entries(sync_service, note_id) == [
        (NOTE, "upsert", note_id, "applied"),
        (NOTE, "tombstone", note_id, "applied"),
    ]


def test_purging_a_note_the_log_holds_live_records_its_tombstone_first(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    """Trashed outside the log, so devices still hold it live: the purge tells them."""
    note_id = _create_through_the_log(notes_client, "Synced note")
    trash_version = _trash_directly(chacha_db, note_id)
    assert _state(sync_service, NOTE, note_id).deleted is False

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is True
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _note_entries(sync_service, note_id) == [
        (NOTE, "upsert", note_id, "applied"),
        (NOTE, "tombstone", note_id, "applied"),
    ]
    head = sync_service.store.get_current_head(_dataset_id(sync_service), NOTE, note_id)
    assert head.payload["reason"] == "user_purged"
    assert set(head.payload) == {"deleted_at", "reason"}
    assert _state(sync_service, NOTE, note_id).deleted is True
    assert _blocker(sync_service) is None
    # The tombstone went through the log before the purge, so nothing waits in the outbox.
    assert _outbox(chacha_db) == []


def test_empty_trash_publishes_only_for_notes_sync_never_saw(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    _trashed_outside_sync(chacha_db, "legacy-note")
    synced = _create_through_the_log(notes_client, "Synced note")
    version = int(chacha_db.get_note_by_id(synced)["version"])
    assert notes_client.delete(f"/api/v1/notes/{synced}", headers={"expected-version": str(version)}).status_code == 204
    live = _create_through_the_log(notes_client, "Keep me")

    emptied = notes_client.post("/api/v1/notes/trash/empty")

    assert emptied.status_code == 200, emptied.text
    body = emptied.json()
    assert (body["purged_count"], body["sync_tombstone_published"]) == (2, True)
    assert chacha_db.get_note_by_id("legacy-note", include_deleted=True) is None
    assert chacha_db.get_note_by_id(synced, include_deleted=True) is None
    assert chacha_db.get_note_by_id(live) is not None
    assert _note_entries(sync_service, "legacy-note") == [(NOTE, "tombstone", "legacy-note", "applied")]
    assert len(_note_entries(sync_service, synced)) == 2


# ---------------------------------------------------------------------------
# A note the log holds live, changed while it is purged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edit_lands_before", ["default_dataset_object_state", "capture_server_origin_mutation"])
def test_a_device_edit_that_lands_during_a_purge_is_kept_and_the_purge_answers_409(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    edit_lands_before: str,
) -> None:
    """The Trash version was checked before Sync was read; a phone edit landing after that check wins."""
    note_id = _create_through_the_log(notes_client, "Synced note")
    trash_version = _trash_directly(chacha_db, note_id)
    _run_first(monkeypatch, f"{_SERVER_ORIGIN}.{edit_lands_before}", lambda: _phone_edit(sync_service, note_id))

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 409, purged.text
    _assert_phone_edit_kept(sync_service, chacha_db, note_id)


def test_the_retention_job_skips_a_note_a_device_edits_while_it_is_purged(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    note_id = _create_through_the_log(notes_client, "Synced note")
    _trash_directly(chacha_db, note_id)
    _run_first(
        monkeypatch, f"{_SERVER_ORIGIN}.capture_server_origin_mutation", lambda: _phone_edit(sync_service, note_id)
    )

    result = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )

    assert (result.purged_ids, result.skipped_ids, result.failed_ids) == ([], [note_id], [])
    _assert_phone_edit_kept(sync_service, chacha_db, note_id)


def test_a_change_that_lands_after_the_tombstone_answers_409_not_404(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tombstone is published, then the note comes back (a device restore) before the row is purged: it stays."""
    note_id = _create_through_the_log(notes_client, "Synced note")
    trash_version = _trash_directly(chacha_db, note_id)
    real = NoteStore.purge_deleted_note

    def restored_first(self: NoteStore, note_id: str, expected_version: int, **kwargs):
        monkeypatch.setattr(NoteStore, "purge_deleted_note", real)
        with chacha_db.transaction() as conn:
            conn.execute("UPDATE notes SET deleted = 0, version = version + 1 WHERE id = ?", (note_id,))
        return real(self, note_id, expected_version, **kwargs)

    monkeypatch.setattr(NoteStore, "purge_deleted_note", restored_first)

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 409, purged.text
    row = chacha_db.get_note_by_id(note_id, include_deleted=True)
    assert row is not None and not bool(row["deleted"])


@pytest.mark.parametrize("other_runs_before", ["capture", "insert"])
def test_two_purges_of_a_note_the_log_holds_live_publish_one_tombstone(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    other_runs_before: str,
) -> None:
    """Two processes run the job, or a user purges while it runs: the second skips and appends nothing."""
    from tldw_Server_API.app.core.Notes.trash_purge import NotePurgeResult, purge_trashed_note
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    note_id = _create_through_the_log(notes_client, "Synced note")
    trash_version = _trash_directly(chacha_db, note_id)
    first: list[NotePurgeResult] = []

    def other_purge() -> None:
        first.append(
            purge_trashed_note(
                chacha_db,
                user_id=USER,
                note_id=note_id,
                expected_version=trash_version,
                reason="user_purged",
                sync_service=sync_service,
            )
        )

    if other_runs_before == "capture":
        _run_first(monkeypatch, f"{_SERVER_ORIGIN}.capture_server_origin_mutation", other_purge)
    else:
        real_insert = sync_service.store.insert_envelope

        def insert_after_the_other_purge(envelope):
            monkeypatch.setattr(sync_service.store, "insert_envelope", real_insert)
            other_purge()
            return real_insert(envelope)

        monkeypatch.setattr(sync_service.store, "insert_envelope", insert_after_the_other_purge)

    second = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )

    assert first == [NotePurgeResult(purged=True, tombstone_published=True)]
    assert (second.purged_ids, second.skipped_ids, second.failed_ids) == ([], [note_id], [])
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert [entry[1] for entry in _note_entries(sync_service, note_id)] == ["upsert", "tombstone"]
    assert _blocker(sync_service) is None


# ---------------------------------------------------------------------------
# A Sync head that was accepted but never applied
# ---------------------------------------------------------------------------


def _fail_projection(monkeypatch: pytest.MonkeyPatch, method: str, *, times: int | None) -> list[str]:
    """Make the note projection ``method`` raise ``times`` times (every time when ``None``)."""
    real = getattr(NoteStore, method)
    failures: list[str] = []

    def flaky(self: NoteStore, **kwargs):
        if times is None or len(failures) < times:
            failures.append(str(kwargs["note_id"]))
            raise CharactersRAGDBError("database is locked")
        return real(self, **kwargs)

    monkeypatch.setattr(NoteStore, method, flaky)
    return failures


def _job(db: CharactersRAGDB, service: SyncV2Service):
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    return purge_owner_trash(db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=service)


def _job_leaves_a_failed_tombstone(client: TestClient, db: CharactersRAGDB, service: SyncV2Service) -> tuple[str, int]:
    """The job appends a tombstone whose projection fails, and leaves the note in Trash."""
    note_id = _create_through_the_log(client, "Synced note")
    trash_version = _trash_directly(db, note_id)

    deferred = _job(db, service)

    assert (deferred.purged_ids, deferred.deferred_ids) == ([], [note_id])
    assert _note_entries(service, note_id) == [(NOTE, "upsert", note_id, "applied"), (NOTE, "tombstone", note_id, "failed")]
    assert db.get_note_by_id(note_id, include_deleted=True) is not None
    return note_id, trash_version


def test_the_next_retention_pass_completes_the_tombstone_whose_projection_failed(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The log already tells devices; the next pass applies that tombstone and purges at its revision."""
    _fail_projection(monkeypatch, "tombstone_note_from_sync", times=1)
    note_id, _version = _job_leaves_a_failed_tombstone(notes_client, chacha_db, sync_service)

    again = _job(chacha_db, sync_service)

    assert (again.purged_ids, again.published_ids, again.skipped_ids, again.deferred_ids) == ([note_id], [note_id], [], [])
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _note_entries(sync_service, note_id) == [
        (NOTE, "upsert", note_id, "applied"),
        (NOTE, "tombstone", note_id, "applied"),
    ]
    assert _state(sync_service, NOTE, note_id).deleted is True
    assert _blocker(sync_service) is None


@pytest.mark.parametrize("route", ["purge", "empty"])
def test_a_user_purge_completes_the_tombstone_whose_projection_failed(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    _fail_projection(monkeypatch, "tombstone_note_from_sync", times=1)
    note_id, trash_version = _job_leaves_a_failed_tombstone(notes_client, chacha_db, sync_service)

    if route == "purge":
        purged = _purge(notes_client, note_id, trash_version)
        assert purged.status_code == 200, purged.text
        assert purged.json()["sync_tombstone_published"] is True
    else:
        emptied = notes_client.post("/api/v1/notes/trash/empty")
        assert emptied.status_code == 200, emptied.text
        body = emptied.json()
        assert (body["purged_count"], body["skipped_count"], body["sync_tombstone_published"]) == (1, 0, True)

    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _note_entries(sync_service, note_id) == [
        (NOTE, "upsert", note_id, "applied"),
        (NOTE, "tombstone", note_id, "applied"),
    ]


@pytest.mark.parametrize("route", ["purge", "empty"])
def test_a_tombstone_that_never_projects_never_blocks_a_user_purge(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    """Q8: Sync never makes a purge the user asked for fail; the job keeps waiting and says so."""
    _fail_projection(monkeypatch, "tombstone_note_from_sync", times=None)
    note_id, trash_version = _job_leaves_a_failed_tombstone(notes_client, chacha_db, sync_service)
    before = _log(sync_service)

    again = _job(chacha_db, sync_service)

    assert (again.purged_ids, again.skipped_ids, again.deferred_ids) == ([], [], [note_id])
    assert _log(sync_service) == before
    if route == "purge":
        purged = _purge(notes_client, note_id, trash_version)
        assert purged.status_code == 200, purged.text
        assert purged.json()["sync_tombstone_published"] is False
    else:
        emptied = notes_client.post("/api/v1/notes/trash/empty")
        assert emptied.status_code == 200, emptied.text
        body = emptied.json()
        assert (body["purged_count"], body["skipped_count"], body["failed_count"]) == (1, 0, 0)
        assert "changed" not in body["message"]
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _log(sync_service) == before


def _trashed_behind_a_failed_phone_edit(
    client: TestClient, db: CharactersRAGDB, service: SyncV2Service, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, int]:
    """A note in Trash whose log head is a phone edit the server never applied; returns its id and Trash version."""
    note_id = _create_through_the_log(client, "Synced note")
    trash_version = _trash_directly(db, note_id)
    failures = _fail_projection(monkeypatch, "upsert_note_from_sync", times=None)
    state = _state(service, NOTE, note_id)
    _push(
        service,
        _envelope(
            service,
            NOTE,
            "upsert",
            note_id,
            envelope_id=f"env-phone-edit-{note_id}",
            object_revision=state.object_revision + 1,
            base_server_cursor=state.latest_server_cursor,
            base_object_revision=state.object_revision,
            base_object_hash=state.object_hash,
            payload={"title": "Phone edit", "content": "Edited", "conversation_id": None, "message_id": None},
            payload_hash=f"sha256:phone-edit-{note_id}",
        ),
    )
    assert failures and _note_entries(service, note_id)[-1] == (NOTE, "upsert", note_id, "failed")
    return note_id, trash_version


@pytest.mark.parametrize("blocked", [False, True], ids=["unblocked", "blocked"])
def test_a_device_edit_whose_projection_failed_never_blocks_a_purge(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    blocked: bool,
) -> None:
    """The log's head is a phone edit the server never applied: the job waits, a user purge goes ahead unpublished.

    No tombstone can build on that history, now or once a conflict that blocks
    the dataset is resolved: the outbox drain refuses it (``history_not_applied``).
    So nothing is queued, and the purge does not say its deletion is queued.
    Before the fix, the blocked purge queued a record the drain then failed for good.
    """
    note_id, trash_version = _trashed_behind_a_failed_phone_edit(notes_client, chacha_db, sync_service, monkeypatch)
    if blocked:
        _block_dataset(sync_service)
    before = _log(sync_service)

    deferred = _job(chacha_db, sync_service)
    purged = _purge(notes_client, note_id, trash_version)

    assert (deferred.purged_ids, deferred.skipped_ids, deferred.deferred_ids) == ([], [], [note_id])
    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is False
    assert purged.json()["message"] == "Note permanently deleted."
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _log(sync_service) == before
    assert _outbox(chacha_db) == []


# ---------------------------------------------------------------------------
# It never blocks
# ---------------------------------------------------------------------------


_TRASH_CASES = ["never_seen", "tombstoned_in_the_log", "live_in_the_log"]


def _in_trash(client: TestClient, db: CharactersRAGDB, case: str) -> tuple[str, int]:
    """A note in Trash, in one of decision 28's three Sync cases; returns its id and Trash version."""
    if case == "never_seen":
        return "legacy-note", _trashed_outside_sync(db, "legacy-note")
    note_id = _create_through_the_log(client, "Synced note")
    if case == "live_in_the_log":
        return note_id, _trash_directly(db, note_id)
    version = int(db.get_note_by_id(note_id)["version"])
    deleted = client.delete(f"/api/v1/notes/{note_id}", headers={"expected-version": str(version)})
    assert deleted.status_code == 204, deleted.text
    return note_id, int(db.get_note_by_id(note_id, include_deleted=True)["version"])


@pytest.mark.parametrize("case", _TRASH_CASES)
def test_a_blocked_dataset_still_takes_the_purge_and_publishes_its_tombstone_once_the_conflict_is_resolved(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    case: str,
) -> None:
    """Nothing is published while the dataset is blocked; the tombstone waits in the outbox (decision 35).

    Before decision 35 it was never published, so a device that held the note
    kept it for good. A note the log already tombstoned needs nothing.
    """
    note_id, trash_version = _in_trash(notes_client, chacha_db, case)
    _block_dataset(sync_service)
    before = _log(sync_service)
    entries_before = _note_entries(sync_service, note_id)

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is False
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _log(sync_service) == before
    assert _blocker(sync_service).conflict_id == "conflict-unresolved"
    if case == "tombstoned_in_the_log":
        assert purged.json()["message"] == "Note permanently deleted."
        assert _outbox(chacha_db) == []
        return
    assert purged.json()["message"] == QUEUED_MESSAGE
    assert _outbox(chacha_db) == [(NOTE, note_id, "tombstone", "pending")]
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(pending=1)
    assert _log(sync_service) == before

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=1)

    assert _note_entries(sync_service, note_id) == [*entries_before, (NOTE, "tombstone", note_id, "applied")]
    head = sync_service.store.get_current_head(_dataset_id(sync_service), NOTE, note_id)
    assert (head.device_id, head.object_revision) == (SERVER_ORIGIN_DEVICE_ID, len(entries_before) + 1)
    assert set(head.payload) == {"deleted_at", "reason"}
    assert head.payload["reason"] == "user_purged"
    assert _state(sync_service, NOTE, note_id).deleted is True
    assert _outbox(chacha_db) == []
    # A device that still holds the note receives the delete now.
    assert [(item.operation, item.object_id) for item in _pull(sync_service, THIRD) if item.domain == NOTE][-1] == (
        "tombstone",
        note_id,
    )


def test_empty_trash_under_a_blocked_dataset_says_which_deletions_wait_for_sync(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
) -> None:
    """Two notes wait in the outbox; the one the log already tombstoned needs nothing."""
    for case in _TRASH_CASES:
        _in_trash(notes_client, chacha_db, case)
    _block_dataset(sync_service)

    emptied = notes_client.post("/api/v1/notes/trash/empty")

    assert emptied.status_code == 200, emptied.text
    body = emptied.json()
    assert (body["purged_count"], body["sync_tombstone_published"]) == (3, False)
    assert body["message"] == (
        "Permanently deleted 3 note(s) from Trash. The deletion of 2 note(s) is queued for Sync: "
        "synced devices will delete their copies once Sync can publish it."
    )
    assert len(_outbox(chacha_db)) == 2


@pytest.mark.parametrize("blocked", [False, True], ids=["unblocked", "blocked"])
def test_empty_trash_leaves_a_note_whose_outbox_record_cannot_be_written_and_purges_the_others(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    blocked: bool,
) -> None:
    """Each note's purge and its outbox record are one transaction, and one note's failure stops no other."""
    for note_id in ("a-note", "b-note"):
        _trashed_outside_sync(chacha_db, note_id)
    if blocked:
        _block_dataset(sync_service)
    before = _log(sync_service)
    real = chacha_db.sync_outbox.enqueue
    attempted: list[str] = []

    def first_record_fails(conn, **kwargs):
        attempted.append(str(kwargs["object_id"]))
        if len(attempted) == 1:
            raise CharactersRAGDBError("outbox is unavailable")
        return real(conn, **kwargs)

    monkeypatch.setattr(chacha_db.sync_outbox, "enqueue", first_record_fails)

    emptied = notes_client.post("/api/v1/notes/trash/empty")

    assert emptied.status_code == 200, emptied.text
    body = emptied.json()
    assert (body["purged_count"], body["skipped_count"], body["failed_count"]) == (1, 0, 1)
    assert body["message"].endswith("1 note(s) could not be deleted; try again.")
    failed, other = attempted
    # The failed note's purge rolled back with its record: it is still in Trash, and Sync was not told.
    assert bool(chacha_db.get_note_by_id(failed, include_deleted=True)["deleted"]) is True
    assert _note_entries(sync_service, failed) == []
    assert chacha_db.get_note_by_id(other, include_deleted=True) is None
    assert _outbox(chacha_db) == [(NOTE, other, "tombstone", "pending")]
    if blocked:
        assert body["sync_tombstone_published"] is False
        assert _log(sync_service) == before
    else:
        assert body["sync_tombstone_published"] is True
        assert _note_entries(sync_service, other) == [(NOTE, "tombstone", other, "applied")]

    monkeypatch.setattr(chacha_db.sync_outbox, "enqueue", real)
    again = notes_client.post("/api/v1/notes/trash/empty")

    assert again.status_code == 200, again.text
    assert (again.json()["purged_count"], again.json()["failed_count"]) == (1, 0)
    assert chacha_db.get_note_by_id(failed, include_deleted=True) is None
    assert sorted(row[1] for row in _outbox(chacha_db)) == ["a-note", "b-note"]


@pytest.mark.parametrize("failure", ["append", "fence"])
@pytest.mark.parametrize("case", ["never_seen", "live_in_the_log"])
def test_a_purge_whose_tombstone_sync_could_not_record_is_published_by_the_next_drain(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    failure: str,
) -> None:
    """Sync is down (no append, or no fence at all): the user's purge still succeeds, and its tombstone waits."""
    note_id, trash_version = _in_trash(notes_client, chacha_db, case)
    entries_before = _note_entries(sync_service, note_id)
    name = "insert_envelope" if failure == "append" else "materialization_transaction"
    original = getattr(SyncDatabase, name)

    def unavailable(*_args, **_kwargs):
        raise SyncStoreError("Sync is unavailable")

    monkeypatch.setattr(SyncDatabase, name, unavailable)

    purged = _purge(notes_client, note_id, trash_version)

    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is False
    assert purged.json()["message"] == QUEUED_MESSAGE
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    assert _note_entries(sync_service, note_id) == entries_before
    assert _outbox(chacha_db) == [(NOTE, note_id, "tombstone", "pending")]

    monkeypatch.setattr(SyncDatabase, name, original)
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(published=1)

    assert _note_entries(sync_service, note_id) == [*entries_before, (NOTE, "tombstone", note_id, "applied")]
    assert _state(sync_service, NOTE, note_id).deleted is True
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("case", _TRASH_CASES)
def test_the_retention_job_leaves_a_note_it_cannot_publish_for_a_later_pass(
    notes_client: TestClient,
    sync_service: SyncV2Service,
    chacha_db: CharactersRAGDB,
    case: str,
) -> None:
    """Unattended, the job waits for the dataset to unblock; only a note devices already deleted goes now."""
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    note_id, _version = _in_trash(notes_client, chacha_db, case)
    _block_dataset(sync_service)
    before = _log(sync_service)

    result = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )

    assert _log(sync_service) == before
    if case == "tombstoned_in_the_log":
        assert (result.purged_ids, result.deferred_ids) == ([note_id], [])
        assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
    else:
        assert (result.purged_ids, result.deferred_ids, result.failed_ids) == ([], [note_id], [])
        assert chacha_db.get_note_by_id(note_id, include_deleted=True) is not None
    assert _blocker(sync_service).conflict_id == "conflict-unresolved"
    # A deferred note is still in Trash, so there is nothing to record in the outbox.
    assert _outbox(chacha_db) == []


def test_a_note_another_dataset_holds_is_purged_and_not_published(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    """Q9 of #3299: the default dataset does not speak for a note another dataset holds."""
    sync_service.enroll_dataset(user_id=USER, dataset_id="second-dataset", domains=list(M1_SYNC_DOMAINS))
    other = _push(
        sync_service,
        _envelope(sync_service, NOTE, "upsert", "from-elsewhere", dataset_id="second-dataset", envelope_id="env-other"),
    )
    assert [item.apply_status for item in other.accepted] == ["applied"], (other.rejected, other.conflicts)
    trash_version = _trash_directly(chacha_db, "from-elsewhere")

    purged = _purge(notes_client, "from-elsewhere", trash_version)

    assert purged.status_code == 200, purged.text
    assert purged.json()["sync_tombstone_published"] is False
    # Nothing will be published for it (Q9), so the message does not say the deletion is queued.
    assert purged.json()["message"] == "Note permanently deleted."
    assert chacha_db.get_note_by_id("from-elsewhere", include_deleted=True) is None
    assert _note_entries(sync_service, "from-elsewhere") == []
    assert _state(sync_service, NOTE, "from-elsewhere") is None
    assert _blocker(sync_service) is None
    # The outbox record of the purge is dropped by the drain, not published (Q9).
    assert _drain(chacha_db, sync_service) == SyncOutboxDrainResult(dropped=1)
    assert _note_entries(sync_service, "from-elsewhere") == []
    assert _outbox(chacha_db) == []


# ---------------------------------------------------------------------------
# The Trash retention job
# ---------------------------------------------------------------------------


def test_the_retention_job_publishes_its_purge_as_retention_purged(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB
) -> None:
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    _trashed_outside_sync(chacha_db, "expired-legacy")
    synced = _create_through_the_log(notes_client, "Expired synced")
    version = int(chacha_db.get_note_by_id(synced)["version"])
    assert notes_client.delete(f"/api/v1/notes/{synced}", headers={"expected-version": str(version)}).status_code == 204
    with chacha_db.transaction() as conn:
        conn.execute("UPDATE notes SET last_modified = ? WHERE deleted = 1", ("2026-01-01T00:00:00.000Z",))
    recent = _create_through_the_log(notes_client, "Recently trashed")
    recent_version = int(chacha_db.get_note_by_id(recent)["version"])
    assert notes_client.delete(f"/api/v1/notes/{recent}", headers={"expected-version": str(recent_version)}).status_code == 204

    result = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2026-06-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )

    assert sorted(result.purged_ids) == sorted(["expired-legacy", synced])
    assert result.published_ids == ["expired-legacy"]
    assert chacha_db.get_note_by_id(recent, include_deleted=True) is not None
    head = sync_service.store.get_current_head(_dataset_id(sync_service), NOTE, "expired-legacy")
    assert head.payload["reason"] == "retention_purged"
    assert set(head.payload) == {"deleted_at", "reason"}
    assert len(_note_entries(sync_service, synced)) == 2
    assert _blocker(sync_service) is None


def test_retention_rolls_back_an_unseen_purge_when_append_fails(
    notes_client: TestClient, sync_service: SyncV2Service, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unlike a manual purge, retention can retry the entire operation next pass."""
    from tldw_Server_API.app.services.notes_trash_purge_service import purge_owner_trash

    version = _trashed_outside_sync(chacha_db, "expired-legacy")
    original = SyncDatabase.insert_envelope

    def unavailable(*_args, **_kwargs):
        raise SyncStoreError("append is unavailable")

    monkeypatch.setattr(SyncDatabase, "insert_envelope", unavailable)

    result = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )

    assert (result.purged_ids, result.published_ids, result.deferred_ids) == ([], [], ["expired-legacy"])
    assert _note_entries(sync_service, "expired-legacy") == []
    row = chacha_db.get_note_by_id("expired-legacy", include_deleted=True)
    assert row["deleted"] and row["version"] == version
    assert _outbox(chacha_db) == []

    monkeypatch.setattr(SyncDatabase, "insert_envelope", original)
    retry = purge_owner_trash(
        chacha_db, owner_id=USER, cutoff="2999-01-01T00:00:00.000Z", batch_size=10, sync_service=sync_service
    )
    assert retry.purged_ids == retry.published_ids == ["expired-legacy"]
    assert chacha_db.get_note_by_id("expired-legacy", include_deleted=True) is None
    assert _drain(chacha_db, sync_service).published == 0

    head = sync_service.store.get_current_head(_dataset_id(sync_service), NOTE, "expired-legacy")
    assert (head.operation, head.payload["reason"]) == ("tombstone", "retention_purged")
    assert _outbox(chacha_db) == []


@pytest.mark.parametrize("enrolled", [False, True])
def test_stale_native_restore_cannot_recreate_purged_note(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, monkeypatch: pytest.MonkeyPatch, enrolled: bool
) -> None:
    from tldw_Server_API.app.core.Notes import trash_purge
    from tldw_Server_API.app.core.Sync.v2 import server_origin

    monkeypatch.setattr(trash_purge, "cleanup_local_note_attachments", lambda *_: None)
    note_id = "restore-race"
    if enrolled:
        for operation, payload in [
            ("upsert", {"title": "Original", "content": "body"}),
            ("tombstone", {"deleted_at": sync_service.clock(), "reason": "user_deleted"}),
        ]:
            server_origin.capture_server_origin_mutation(
                sync_service, user_id=USER, domain=NOTE, object_id=note_id,
                operation=operation, payload=payload, source="server_api",
            )
    else:
        _trashed_outside_sync(chacha_db, note_id)
    stale = chacha_db.get_note_by_id(note_id, include_deleted=True)
    assert trash_purge.purge_trashed_note(
        chacha_db, user_id=USER, note_id=note_id, expected_version=stale["version"],
        reason="user_purged", sync_service=sync_service,
    ).purged
    before = _note_entries(sync_service, note_id)
    with pytest.raises(SyncStoreError):
        server_origin.capture_server_origin_note_restore(
            sync_service, user_id=USER, object_id=note_id, note=stale,
            expected_version=stale["version"], source="server_api",
        )
    assert _note_entries(sync_service, note_id) == before
    assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None


@pytest.mark.parametrize("outcome", ["restored", "archived", "purged", "changed"])
def test_pending_snapshot_cannot_replay_after_restore_or_archive(
    sync_service: SyncV2Service, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from dataclasses import replace

    from tldw_Server_API.app.core.Notes import trash_purge
    from tldw_Server_API.app.core.Sync.v2 import server_origin
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    note_id = "pending-restore"
    monkeypatch.setattr(trash_purge, "cleanup_local_note_attachments", lambda *_: None)
    for operation, payload in [
        ("upsert", {"title": "Original", "content": "body"}),
        ("tombstone", {"deleted_at": sync_service.clock(), "reason": "user_deleted"}),
    ]:
        server_origin.capture_server_origin_mutation(
            sync_service, user_id=USER, domain=NOTE, object_id=note_id,
            operation=operation, payload=payload, source="server_api",
        )
    row = chacha_db.get_note_by_id(note_id, include_deleted=True)
    with monkeypatch.context() as pause:
        pause.setattr(sync_service, "_materialize_envelope", lambda *args, **kwargs: None)
        with pytest.raises(server_origin.SyncServerOriginMaterializationError):
            server_origin.capture_server_origin_note_restore(
                sync_service, user_id=USER, object_id=note_id, note=row,
                expected_version=row["version"], source="server_api",
            )
    pending = sync_service.store.get_current_head(_dataset_id(sync_service), NOTE, note_id)
    assert pending.apply_status == "pending" and pending.routing_metadata["restore_intent"]
    with pytest.raises(trash_purge.ConflictError):
        trash_purge.purge_trashed_note(
            chacha_db, user_id=USER, note_id=note_id, expected_version=row["version"],
            reason="user_purged", sync_service=sync_service,
        )
    if outcome == "changed":
        # A replacement Trash row can have the same version and different bytes.
        with chacha_db.transaction() as conn:
            conn.execute("UPDATE notes SET content = ? WHERE id = ?", ("replacement", note_id))
        with pytest.raises(server_origin.SyncServerOriginMaterializationError):
            server_origin.complete_server_origin_capture(sync_service, pending)
        current = chacha_db.get_note_by_id(note_id, include_deleted=True)
        assert current["deleted"] and current["content"] == "replacement"
        assert _state(sync_service, NOTE, note_id).deleted
        return
    if outcome == "purged":
        # The owner can purge locally when the Sync service is unavailable.
        assert trash_purge.purge_trashed_note(
            chacha_db, user_id=USER, note_id=note_id, expected_version=row["version"],
            reason="user_purged", sync_service=None,
        ).purged
        with pytest.raises(server_origin.SyncServerOriginMaterializationError):
            server_origin.complete_server_origin_capture(sync_service, pending)
        assert chacha_db.get_note_by_id(note_id, include_deleted=True) is None
        return
    if outcome == "archived":
        original = SyncV2Store.get_dataset
        monkeypatch.setattr(
            SyncV2Store, "get_dataset",
            lambda self, *args, **kw: replace(original(self, *args, **kw), archived_at=sync_service.clock()),
        )
    else:
        server_origin.complete_server_origin_capture(sync_service, pending)
        assert chacha_db.get_note_by_id(note_id)["version"] == row["version"] + 1
    monkeypatch.setattr(sync_service, "_materialize_envelope", lambda *a, **kw: pytest.fail("stale replay"))
    if outcome == "archived":
        with pytest.raises(SyncStoreError):
            server_origin.complete_server_origin_capture(sync_service, pending)
        assert chacha_db.get_note_by_id(note_id, include_deleted=True)["deleted"]
    else:
        assert server_origin.complete_server_origin_capture(sync_service, pending).apply_status == "applied"


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("expected", [None, str(USER), "different-owner"])
def test_permanent_delete_checks_captured_account_before_mutating(
    notes_client, chacha_db, sync_service, monkeypatch, empty, expected,
):
    async def principal(request):
        return SimpleNamespace(user_id=USER)

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.auth_deps.get_auth_principal", principal)
    version = _trashed_outside_sync(chacha_db, "account-bound")
    headers = {} if expected is None else {"X-TLDW-Expected-User-ID": expected}
    if empty:
        result = notes_client.post("/api/v1/notes/trash/empty", headers=headers)
    else:
        headers["expected-version"] = str(version)
        result = notes_client.delete("/api/v1/notes/account-bound/purge", headers=headers)

    row = chacha_db.get_note_by_id("account-bound", include_deleted=True)
    if expected == "different-owner":
        assert result.status_code == 412, result.text
        assert row is not None and row["deleted"] and row["version"] == version
        assert _log(sync_service) == []
    else:
        assert result.status_code == 200, result.text
        assert row is None
        assert _log(sync_service) == [(NOTE, "tombstone", "account-bound", "applied")]
