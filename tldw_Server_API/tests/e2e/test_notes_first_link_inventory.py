"""Exercise first-link coverage through the authenticated Sync HTTP surface."""

import pytest

from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelopeCreate
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as companion
from tldw_Server_API.tests.e2e.test_chatbook_sync_v2_restore import (
    _enroll_dataset,
    _note_envelope,
    _push_dataset,
    _register_device,
    _sync_client,
    _user,
)

harness = companion.harness

PATH = "/api/v1/sync/notes/first-link-inventory"


@pytest.fixture
def registered(harness):
    """Bootstrap a real personal dataset and return the request binding."""
    return _bootstrap(harness, "inventory")


def _bootstrap(harness, profile_id):
    result = harness.client.post(
        "/api/v1/sync/profile/bootstrap",
        json={
            "mode": "offline_sync",
            "client_family": "chatbook",
            "client_profile_id": profile_id,
            "device_name": profile_id,
            "requested_domains": ["notes.note"],
        },
    )
    assert result.status_code == 200, result.text
    profile = result.json()
    assert all(isinstance(profile["dataset"][field], str) for field in ("created_at", "updated_at"))
    return {"device_id": profile["device"]["device_id"], "dataset_id": profile["active_dataset_id"]}


def _assert_frontiers(harness, scope, cursor):
    capture = harness.client.post("/api/v1/sync/notes/first-link-capture", json=scope)
    inventory = harness.client.get(PATH, params=scope)
    for page in (capture, inventory):
        assert page.status_code == 200, page.text
        assert page.json()["through_server_cursor"] == cursor


def test_sqlite_profile_read_preserves_stored_timestamp_strings(harness, registered):
    created = "2026-05-09T13:00:00Z"
    updated = "2026-05-10T04:00:00-08:00"
    harness.service.store.db.execute(
        "UPDATE sync_datasets SET created_at = ?, updated_at = ? WHERE dataset_id = ?",
        (created, updated, registered["dataset_id"]),
    )
    result = harness.client.get("/api/v1/sync/profile", params={"device_id": registered["device_id"]})
    assert result.status_code == 200, result.text
    dataset = result.json()["dataset"]
    assert (dataset["created_at"], dataset["updated_at"]) == (created, updated)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.integration)])
def journal(harness, request):
    if request.param == "sqlite":
        yield harness
        return
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        harness.service.store = SyncV2Store(SyncDatabase(backend, user_id=companion._test_user().id))
        yield harness
    finally:
        backend.get_pool().close_all()


def test_first_link_watermark_follows_accepted_pull_after_competing_creates(journal):
    first = _bootstrap(journal, "first-device")
    second = _bootstrap(journal, "second-device")
    assert first["dataset_id"] == second["dataset_id"] and first["device_id"] != second["device_id"]
    for scope in (first, second):
        profile = journal.client.get("/api/v1/sync/profile", params={"device_id": scope["device_id"]})
        assert profile.status_code == 200, profile.text
        assert profile.json()["active_dataset_id"] == scope["dataset_id"]
        assert all(isinstance(profile.json()["dataset"][field], str) for field in ("created_at", "updated_at"))
    original = _note_envelope(**first)
    accepted = _push_dataset(journal.client, **first, envelopes=[original])["accepted"][0]["server_cursor"]
    competing = _note_envelope(
        **second,
        client_envelope_id="competing-create",
        payload_hash="sha256:competing",
        payload={"title": "Second local Note", "content": "Other body"},
    )
    rejected = _push_dataset(journal.client, **second, envelopes=[competing])
    assert len(rejected["conflicts"]) == 1 and not rejected["accepted"]
    tail = journal.service.store.list_envelopes_after(
        first["dataset_id"], accepted, domains=["notes.note"], status="conflict"
    )
    assert [row.client_envelope_id for row in tail] == ["competing-create"]
    for scope in (first, second):
        pulled = journal.client.get(
            "/api/v1/sync/pull",
            params={**scope, "cursor": "0", "domain": "notes.note", "include_own_changes": "true"},
        )
        assert pulled.status_code == 200, pulled.text
        assert [row["client_envelope_id"] for row in pulled.json()["envelopes"]] == [original["client_envelope_id"]]
        assert isinstance(pulled.json()["envelopes"][0]["applied_at"], str)
        assert int(pulled.json()["next_cursor"]) == accepted
        for _ in range(2):
            _assert_frontiers(journal, scope, accepted)


@pytest.mark.parametrize("apply_status", ["pending", "failed", "conflict", "superseded"])
def test_first_link_frontier_keeps_unresolved_accepted_work(harness, registered, apply_status):
    store = harness.service.store
    envelope = store.insert_envelope(SyncEnvelopeCreate(**_note_envelope(**registered)))
    assert envelope.status == "accepted"
    assert envelope.server_cursor > 0
    store.mark_envelope_apply_status(envelope.server_cursor, apply_status=apply_status)
    _assert_frontiers(harness, registered, 0 if apply_status == "superseded" else envelope.server_cursor)


def test_first_link_frontier_excludes_other_adapter_versions(harness, registered):
    envelope = harness.service.store.insert_envelope(
        SyncEnvelopeCreate(**_note_envelope(**registered, adapter_version=2))
    )
    assert envelope.status == "accepted" and envelope.server_cursor > 0
    _assert_frontiers(harness, registered, 0)


def test_existing_product_and_trash_survive_an_empty_journal(harness):
    db = harness.chacha_db
    one = db.add_note("Private title", "Old body")
    two = db.add_note("Private trash", "Trashed body")
    db.soft_delete_note(two, expected_version=1)
    before = [db.get_note_by_id(i, include_deleted=True) for i in (one, two)]
    result = harness.client.post(
        "/api/v1/sync/profile/bootstrap",
        json={
            "mode": "offline_sync",
            "client_family": "chatbook",
            "client_profile_id": "existing",
            "device_name": "Existing device",
            "requested_domains": ["notes.note"],
        },
    )
    profile = result.json()
    scope = {"dataset_id": profile["active_dataset_id"], "device_id": profile["device"]["device_id"]}
    pages = []
    for offset in (0, 1):
        res = harness.client.get(PATH, params={**scope, "limit": 1, "offset": offset})
        assert res.status_code == 200, res.text
        pages.append(res.json())
        assert all(word not in res.text for word in (one, two, "Private", "body"))
    assert [p["through_server_cursor"] for p in pages] == [0, 0]
    assert [p["next_offset"] for p in pages] == [1, None]
    assert [p["scan_complete"] for p in pages] == [False, True]
    assert sum(p["counts"]["trashed"] for p in pages) == 1
    assert all(p["counts"]["untracked"] == 1 for p in pages)
    assert [db.get_note_by_id(i, include_deleted=True) for i in (one, two)] == before


def test_inventory_distinguishes_projected_foreign_and_divergent(harness, registered):
    env = _note_envelope(**registered)
    ack = _push_dataset(harness.client, **registered, envelopes=[env])["accepted"][0]
    _register_device(harness.client, "device-a", "Other device")
    _enroll_dataset(harness.client)
    other = _note_envelope(object_id="foreign-note", stable_key="note:foreign-note")
    _push_dataset(harness.client, dataset_id="dataset-1", device_id="device-a", envelopes=[other])
    first = harness.client.get(PATH, params=registered)
    assert first.status_code == 200, first.text
    assert first.json()["counts"] == {"projected": 1, "divergent": 0, "untracked": 0, "held": 1, "trashed": 0}
    assert first.json()["through_server_cursor"] == ack["server_cursor"]
    assert "foreign-note" not in first.text
    harness.chacha_db.update_note("note-1", {"content": "local edit"}, expected_version=1)
    second = harness.client.get(PATH, params=registered)
    assert second.json()["counts"]["divergent"] == 1
    assert second.json()["counts"]["projected"] == 0


def test_inventory_refuses_wrong_owner_device_and_dataset(harness, registered):
    assert _sync_client(harness.service, _user("other")).get(PATH, params=registered).status_code == 404
    assert harness.client.get(PATH, params={**registered, "device_id": "unknown"}).status_code == 404
    _enroll_dataset(harness.client)
    assert harness.client.get(PATH, params={**registered, "dataset_id": "dataset-1"}).status_code == 404
    for invalid in ({"limit": 101}, {"offset": -1}):
        assert harness.client.get(PATH, params={**registered, **invalid}).status_code == 422


def test_history_move_during_page_requires_retry(harness, registered, monkeypatch):
    store = harness.chacha_db.note_store
    original = store.first_link_inventory_rows

    def scan_during_write(*, offset: int, limit: int):
        rows = original(offset=offset, limit=limit)
        ack = _push_dataset(harness.client, **registered, envelopes=[_note_envelope(**registered)])
        assert ack["accepted"]
        return rows

    monkeypatch.setattr(store, "first_link_inventory_rows", scan_during_write)
    response = harness.client.get(PATH, params=registered)
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "notes_inventory_unavailable"


def test_unavailable_or_wrong_product_db_yields_no_inventory(harness, registered, monkeypatch):
    materializer = harness.service.materializers["notes.note"]
    monkeypatch.setattr(materializer.note_db, "client_id", "other-owner")
    response = harness.client.get(PATH, params=registered)
    assert response.status_code == 503
    assert "counts" not in response.json()


def test_same_version_product_bytes_must_match_history(harness, registered, monkeypatch):
    _push_dataset(harness.client, **registered, envelopes=[_note_envelope(**registered)])
    db = harness.chacha_db
    stored = db.get_note_by_id("note-1")
    monkeypatch.setattr(db.note_store, "get_note_by_id", lambda note_id: {**stored, "content": "Different restored bytes"})
    response = harness.client.get(PATH, params=registered)
    assert response.status_code == 200
    assert response.json()["counts"]["divergent"] == 1
    assert "Different" not in response.text


@pytest.mark.parametrize("same_content", [False, True])
def test_remote_writer_cannot_replace_an_unadopted_product_note(harness, registered, same_content):
    """A coincident portable ID cannot confer ownership of an existing Note."""
    note_id = harness.chacha_db.add_note("Older local note", "Keep this content")
    original = harness.chacha_db.get_note_by_id(note_id)
    env = _note_envelope(**registered, object_id=note_id, stable_key=f"note:{note_id}")
    if same_content:
        env["payload"] = {"title": original["title"], "content": original["content"]}
    reply = _push_dataset(harness.client, **registered, envelopes=[env])
    assert reply["accepted"] == []
    assert reply["rejected"][0]["error_code"] == "notes_adoption_required"
    assert harness.chacha_db.get_note_by_id(note_id, include_deleted=True) == original
    assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", note_id) is None


def test_first_peer_create_protects_a_row_inserted_after_preflight(harness, registered, monkeypatch):
    db = harness.chacha_db
    probe = db.note_store.owns_note_id

    def concurrent_local_create(note_id):
        previous = probe(note_id)
        db.add_note("Created concurrently", "Keep these bytes", note_id=note_id)
        return previous

    monkeypatch.setattr(db.note_store, "owns_note_id", concurrent_local_create)
    result = _push_dataset(harness.client, **registered, envelopes=[_note_envelope(**registered)])
    assert not result["accepted"] and len(result["conflicts"]) == 1
    assert db.get_note_by_id("note-1")["content"] == "Keep these bytes"
    assert harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1") is None
    held, = harness.service.store.list_envelopes_after(registered["dataset_id"], 0, status="accepted")
    assert held.apply_status == "conflict" and held.server_cursor > 0
    _assert_frontiers(harness, registered, held.server_cursor)
    pulled = harness.client.get(
        "/api/v1/sync/pull",
        params={**registered, "cursor": "0", "domain": "notes.note", "include_own_changes": "true"},
    )
    assert pulled.status_code == 200, pulled.text
    assert pulled.json()["envelopes"] == [] and int(pulled.json()["next_cursor"]) == 0


def test_exact_first_peer_create_can_finish_after_a_lost_sync_state_commit(harness, registered, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer

    project = NotesMaterializer.project_product
    envelope = _note_envelope(**registered)
    with monkeypatch.context() as patch:

        def lose_second_commit(self, *args, **kwargs):
            project(self, *args, **kwargs)
            raise RuntimeError("simulated loss after ChaChaNotes commit")

        patch.setattr(NotesMaterializer, "project_product", lose_second_commit)
        _push_dataset(harness.client, **registered, envelopes=[envelope])
    original = harness.chacha_db.get_note_by_id("note-1")
    assert original["content"] == envelope["payload"]["content"]
    assert harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1") is None
    retry = _push_dataset(harness.client, **registered, envelopes=[envelope])
    assert retry["accepted"][0]["apply_status"] == "applied"
    assert harness.chacha_db.get_note_by_id("note-1") == original


def test_first_peer_create_respects_another_dataset_when_product_row_is_missing(harness, registered):
    note_id = "foreign-held"
    _register_device(harness.client, "device-a", "Other device")
    _enroll_dataset(harness.client)
    original = _note_envelope(object_id=note_id, stable_key=f"note:{note_id}")
    assert _push_dataset(harness.client, dataset_id="dataset-1", device_id="device-a", envelopes=[original])["accepted"]
    # Model a restored product DB missing a row whose ownership still exists in the other dataset.
    with harness.chacha_db.transaction() as conn:
        conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    attempt = _note_envelope(
        **registered, client_envelope_id="peer-new", object_id=note_id, stable_key=f"note:{note_id}"
    )
    reply = _push_dataset(harness.client, **registered, envelopes=[attempt])
    assert reply["rejected"][0]["error_code"] == "notes_adoption_required"
    assert harness.chacha_db.get_note_by_id(note_id, include_deleted=True) is None
