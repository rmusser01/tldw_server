"""Explicit initial Notes capture through real HTTP and the product Notes database."""

import pytest

from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as transport
from tldw_Server_API.tests.e2e import test_notes_deletion_sync_admission as recovery
from tldw_Server_API.tests.e2e import test_notes_first_link_inventory as inventory

harness = transport.harness
registered = inventory.registered
enrolled = recovery.enrolled
recovery_transport = transport.harness
PATH = "/api/v1/sync/notes/first-link-capture"


def capture(client, scope, **page):
    return client.post(PATH, json={**scope, **page})


def test_native_create_and_sync_projection_keep_private_values_out_of_diagnostics(harness, monkeypatch):
    import secrets

    from loguru import logger

    from tldw_Server_API.tests.e2e import test_notes_rest_deletion_admission as rest

    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", secrets.token_urlsafe(32))
    db = harness.chacha_db
    messages = []
    selected = {
        "tldw_Server_API.app.api.v1.endpoints.notes",
        "tldw_Server_API.app.core.DB_Management.chacha.note_store",
    }
    sink = logger.add(lambda line: messages.append(line.record["message"]),
                      filter=lambda record: record["name"] in selected)
    title, body = "private-title-marker", "private-body-marker"
    projected = "private-record-marker"
    try:
        with rest.client_for(rest.restore._test_user(), db, []) as client:
            created = client.post("/notes/", json={"title": title, "content": body})
            assert created.status_code == 201, created.text
            native = created.json()["id"]
            assert client.get(f"/notes/{native}").json()["content"] == body
            def parser_failure(self, *, content, **kwargs):
                raise ValueError(content)

            monkeypatch.setattr(rest.notes.NotesTaskService, "reconcile_note", parser_failure)
            edited = client.put(f"/notes/{native}", json={"content": body + "!"}, headers={"expected-version": "1"})
            assert edited.status_code == 200, edited.text
            deleted = client.delete(f"/notes/{native}", headers={"expected-version": "2"})
            assert deleted.is_success, deleted.text
            restored = client.post(f"/notes/{native}/restore", params={"expected_version": 3})
            assert restored.is_success, restored.text
        assert db.get_note_by_id(native)["content"] == body + "!"
        assert db.upsert_note_from_sync(
            note_id=projected, title=title, content=body, conversation_id=None, message_id=None,
            sync_client_id="sync-test", object_revision=1, object_hash="v1",
        )
        assert db.get_note_by_id(projected)["content"] == body
        assert db.tombstone_note_from_sync(
            note_id=projected, sync_client_id="sync-test", object_revision=2, object_hash="v2",
        )
    finally:
        logger.remove(sink)
    assert "notes_task_reconciliation_failed" in messages
    assert all(private not in str(messages) for private in (title, body, native, projected))


def test_empty_real_library_returns_zero_frontier(harness, registered):
    result = capture(harness.client, registered)
    assert result.status_code == 200, result.text
    assert result.json() == {
        **registered,
        "through_server_cursor": 0,
        "next_after_note_id": None,
        "scan_complete": True,
        "counts": {"captured": 0, "projected": 0, "held": 0, "divergent": 0, "trashed": 0},
    }


def test_current_rows_and_trash_across_pages_and_restart(harness, request):
    db = harness.chacha_db
    first = db.add_note("private active", "original body")
    db.update_note(first, {"content": "private retained body"}, expected_version=1)
    second = db.add_note("private trash", "untouched text in trash")
    db.soft_delete_note(second, expected_version=1)
    before = {key: db.get_note_by_id(key, include_deleted=True) for key in (first, second)}
    # Both real product rows predate the first device enrollment.
    registered = request.getfixturevalue("registered")
    for key in before:
        assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", key) is None
    one = capture(harness.client, registered, limit=1)
    assert one.status_code == 200, one.text
    page = one.json()
    assert (page["next_after_note_id"], page["scan_complete"], page["counts"]["captured"]) == (
        min(first, second),
        False,
        1,
    )
    two = capture(harness.client, registered, limit=1, after_note_id=page["next_after_note_id"])
    assert two.status_code == 200, two.text
    last = two.json()
    assert (last["next_after_note_id"], last["scan_complete"], last["counts"]["captured"]) == (None, True, 1)
    assert last["through_server_cursor"] > page["through_server_cursor"]
    assert page["counts"]["trashed"] + last["counts"]["trashed"] == 1
    assert all(s not in one.text + two.text for s in ("private", "original body", "untouched text"))
    assert before == {key: db.get_note_by_id(key, include_deleted=True) for key in before}
    for key, operation in ((first, "upsert"), (second, "tombstone")):
        head = harness.service.store.get_current_head(registered["dataset_id"], "notes.note", key)
        assert (head.operation, head.object_revision) == (operation, before[key]["version"])
    # Reopen Sync storage before retrying the complete scan from its first page.
    service = SyncV2Service(
        store=SyncV2Store(SyncDatabase(sqlite_path=harness.service.store.db.backend.config.sqlite_path)),
        adapters=harness.service.adapters,
        materializers=harness.service.materializers,
        settings=harness.service.settings,
    )
    retry = capture(transport._sync_client(service, transport._test_user()), registered)
    assert retry.status_code == 200, retry.text
    assert retry.json()["counts"] == {"captured": 0, "projected": 2, "held": 0, "divergent": 0, "trashed": 1}
    assert retry.json()["through_server_cursor"] == last["through_server_cursor"]


@pytest.mark.parametrize("trashed", [False, True])
def test_capture_resumes_the_same_snapshot_after_checkpoint_interruption(harness, registered, monkeypatch, trashed):
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase

    db = harness.chacha_db
    note_id = db.add_note("Recovered", "Kept content")
    if trashed:
        db.soft_delete_note(note_id, expected_version=1)
    else:
        db.update_note(note_id, {"content": "Retained second version"}, expected_version=1)
    before = db.get_note_by_id(note_id, include_deleted=True)
    with monkeypatch.context() as interrupted:
        def unavailable(*args, **kwargs):
            raise RuntimeError("simulated checkpoint interruption")

        interrupted.setattr(SyncDatabase, "mark_bootstrap_envelope_verified", unavailable)
        assert capture(harness.client, registered).status_code == 503
    initial = harness.service.store.get_current_head(registered["dataset_id"], "notes.note", note_id)
    assert initial.apply_status != "applied"
    response = capture(harness.client, registered)
    assert response.status_code == 200, response.text
    assert response.json()["counts"]["projected"] == 1
    assert response.json()["through_server_cursor"] == initial.server_cursor
    assert db.get_note_by_id(note_id, include_deleted=True) == before


def test_capture_reports_foreign_and_divergent_without_adopting_them(harness, registered):
    transport._register_device(harness.client, "device-a", "Independent")
    transport._enroll_dataset(harness.client)
    foreign = transport._note_envelope(object_id="other-notes-id", stable_key="note:other-notes-id")
    transport._push_dataset(harness.client, dataset_id="dataset-1", device_id="device-a", envelopes=[foreign])
    ack = transport._push_dataset(harness.client, **registered, envelopes=[transport._note_envelope(**registered)])
    harness.chacha_db.update_note("note-1", {"content": "changed independently"}, expected_version=1)
    response = capture(harness.client, registered)
    assert response.status_code == 200, response.text
    assert response.json()["counts"] == {"captured": 0, "projected": 0, "held": 1, "divergent": 1, "trashed": 0}
    assert response.json()["through_server_cursor"] == ack["accepted"][0]["server_cursor"]
    assert "other-notes-id" not in response.text and "changed independently" not in response.text
    assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", "other-notes-id") is None
    assert harness.chacha_db.get_note_by_id("note-1")["content"] == "changed independently"


def test_revocation_during_a_page_stops_before_the_next_note(harness, registered, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import notes_first_link

    for note_id in ("first-note", "second-note"):
        harness.chacha_db.add_note("Private", "Current text", note_id=note_id)
    capture_note = notes_first_link.capture_existing_note_head

    def revoke_after_first(**kwargs):
        outcome = capture_note(**kwargs)
        if kwargs["note"]["id"] == "first-note":
            harness.service.revoke_device(user_id=transport._test_user().id, device_id=registered["device_id"])
        return outcome

    monkeypatch.setattr(notes_first_link, "capture_existing_note_head", revoke_after_first)
    response = capture(harness.client, registered)
    assert response.status_code == 404
    store = harness.service.store
    assert store.get_current_head(registered["dataset_id"], "notes.note", "first-note") is not None
    assert store.get_current_head(registered["dataset_id"], "notes.note", "second-note") is None


def test_blank_credentials_are_rejected_before_capture(harness, registered):
    key = harness.chacha_db.add_note("private", "unpublished before authentication")
    client = transport._sync_client(harness.service, transport._test_user())
    del client.app.dependency_overrides[transport.get_request_user]
    result = client.post(PATH, json=registered, headers={"X-API-KEY": ""})
    assert result.status_code == 401, result.text
    assert "unpublished" not in result.text
    assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", key) is None


def test_wrong_owner_dataset_or_device_cannot_capture(harness, registered):
    key = harness.chacha_db.add_note("undisclosed", "secret")
    other = transport._sync_client(harness.service, transport._user("not-the-owner"))
    assert capture(other, registered).status_code == 404
    assert capture(harness.client, registered, device_id="missing").status_code == 404
    transport._enroll_dataset(harness.client)
    assert capture(harness.client, registered, dataset_id="dataset-1").status_code == 404
    harness.service.pause_device(user_id=transport._test_user().id, device_id=registered["device_id"])
    assert capture(harness.client, registered).status_code == 404
    assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", key) is None


@pytest.mark.parametrize(
    "invalid", [{"limit": 0}, {"limit": 101}, {"limit": "2"}, {"after_note_id": ""}, {"offset": 5}]
)
def test_invalid_capture_request_rejected(harness, registered, invalid):
    assert capture(harness.client, registered, **invalid).status_code == 422


def test_disappearing_product_row_returns_retryable_conflict_without_an_envelope(harness, registered, monkeypatch):
    db = harness.chacha_db
    key = db.add_note("never publish", "private row removed before the capture witness")
    original = db.note_store.list_note_ids_page

    def select_then_remove(*, after_note_id, limit):
        keys = original(after_note_id=after_note_id, limit=limit)
        assert db.note_store.delete_note(key, expected_version=1, hard_delete=True)
        return keys

    monkeypatch.setattr(db.note_store, "list_note_ids_page", select_then_remove)
    res = capture(harness.client, registered)
    assert res.status_code == 409, res.text
    assert res.json()["detail"] == {"error_code": "notes_first_link_source_changed"}
    assert harness.service.store.get_current_head(registered["dataset_id"], "notes.note", key) is None


def test_capture_checks_a_real_missing_deletion_ledger_before_product_reads(enrolled, monkeypatch):
    h, dataset, ledger, _, _ = enrolled
    key = h.chacha_db.add_note("unpublished", "private")
    ledger.location.path.unlink()

    def unexpected(*args, **kwargs):
        pytest.fail("protected Notes were read while the ledger was missing")

    monkeypatch.setattr(h.chacha_db.note_store, "list_note_ids_page", unexpected)
    res = capture(h.client, {"dataset_id": dataset, "device_id": "device-a"})
    assert res.status_code == 503
    assert res.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"
    assert h.service.store.get_current_head(dataset, "notes.note", key) is None
