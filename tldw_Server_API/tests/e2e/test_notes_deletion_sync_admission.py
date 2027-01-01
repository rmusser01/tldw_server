"""Live Sync routes respect the independent ledger on explicitly enrolled Notes homes."""

import base64
import json
import secrets

import pytest

from tldw_Server_API.app.core.DB_Management.notes_deletion_home import NotesDeletionHome
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import (
    LedgerLocation,
    NotePurgeSelection,
    NotesDeletionLedger,
)
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as restore
from tldw_Server_API.tests.e2e.test_chatbook_sync_v2_restore import _enroll_dataset, _note_envelope, _register_device

recovery_transport = restore.harness

BASE = "/api/v1/sync"
OWNER = "user-1"
BINDINGS = "SYNC_V2_NOTES_DELETION_BINDINGS"


@pytest.fixture
def enrolled(recovery_transport, tmp_path_factory, tmp_path, monkeypatch):
    harness = recovery_transport
    client = harness.client
    _register_device(client, "device-a", "Original")
    _enroll_dataset(client)
    bootstrap = client.post(BASE + "/profile/bootstrap", json={"mode": "server_frontend", "device_id": "device-a"})
    assert bootstrap.status_code == 200, bootstrap.text
    dataset = bootstrap.json()["dataset"]["dataset_id"]
    ext = tmp_path_factory.mktemp("outside-home-backups")
    ext.chmod(0o700)
    backups = tmp_path / "backups"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backups))
    key = secrets.token_bytes(32)
    ledger, genesis = NotesDeletionLedger.provision(
        LedgerLocation(ext / "notes.db", tmp_path, backups), authority_id="home-1", key=key
    )
    cfg = {
        OWNER: {
            dataset: {
                "authority_id": "home-1",
                "generation": "original",
                "default_personal": True,
                "ledger_id": ledger.ledger_id,
                "path": str(ledger.location.path),
                "key": base64.b64encode(key).decode(),
                "genesis_mac": genesis.mac,
            }
        }
    }
    monkeypatch.setenv(BINDINGS, json.dumps(cfg))
    admission = NotesDeletionHome(harness.service.store.db)
    harness.service.notes_deletion_home = admission
    admission.enroll(OWNER, dataset)
    return harness, dataset, ledger, genesis, cfg


def read(client, dataset, domain=None):
    params = {"dataset_id": dataset, "device_id": "device-a", "cursor": 0}
    if domain:
        params["domain"] = domain
    return client.get(BASE + "/pull", params=params)


@pytest.mark.parametrize("failure", ["missing", "damaged", "wrong-id", "removed-binding", "wrong-key"])
def test_missing_or_untrusted_ledger_pauses_enrolled_scope_across_http(enrolled, monkeypatch, failure):
    harness, dataset, ledger, _, cfg = enrolled
    client = harness.client
    if failure == "missing":
        ledger.location.path.unlink()
    elif failure == "damaged":
        ledger.location.path.write_bytes(b"invalid")
    elif failure == "removed-binding":
        monkeypatch.delenv(BINDINGS)
    else:
        cfg[OWNER][dataset].update(
            {"ledger_id": "different"} if failure == "wrong-id" else {"key": base64.b64encode(b"x" * 32).decode()}
        )
        monkeypatch.setenv(BINDINGS, json.dumps(cfg))
    requests = [
        read(client, dataset),
        client.post(
            BASE + "/push",
            json={"dataset_id": dataset, "device_id": "device-a", "envelopes": [_note_envelope(dataset_id=dataset)]},
        ),
        client.get(BASE + "/restore-manifest", params={"dataset_id": dataset}),
        client.post(BASE + "/restore/preview", json={"dataset_ids": [dataset]}),
        client.post(BASE + "/profile/bootstrap", json={"mode": "server_frontend", "device_id": "new-device"}),
        client.post(BASE + "/repair", json={"dataset_id": dataset, "device_id": "device-a"}),
        client.post(BASE + "/background-leases", json={"dataset_id": dataset, "device_id": "device-a"}),
        client.get(BASE + "/notes/first-link-inventory", params={"dataset_id": dataset, "device_id": "device-a"}),
    ]
    for response in requests:
        assert response.status_code == 503, (response.request.url, response.text)
        assert response.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"
    assert harness.service.store.get_device(OWNER, "new-device") is None
    assert read(client, "dataset-1").status_code == 200
    assert read(client, dataset, "chat.conversation").status_code == 200
    assert "notes.purge.v1" not in client.get(BASE + "/capabilities").text


def test_restored_home_installs_external_barrier_and_quarantines_its_scope(enrolled):
    harness, dataset, ledger, genesis, _ = enrolled
    assert read(harness.client, dataset).status_code == 200
    stamp = ledger.append(
        genesis, "decision-1", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
    )
    response = read(harness.client, dataset)
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "notes_purge_cleanup_pending"
    db = harness.service.store.db
    state = db.execute("SELECT sequence, stamp_mac FROM sync_notes_deletion_home WHERE dataset_id=?", (dataset,)).rows[
        0
    ]
    assert (state["sequence"], state["stamp_mac"]) == (stamp.sequence, stamp.mac)
    assert db.execute("SELECT note_id FROM sync_notes_deletion_barriers WHERE dataset_id=?", (dataset,)).rows == [
        {"note_id": "note-1"}
    ]
    assert read(harness.client, dataset).status_code == 503
    assert read(harness.client, "dataset-1").status_code == 200


def test_external_history_for_another_scope_advances_verified_stamp_without_disabling_notes(enrolled):
    harness, dataset, ledger, genesis, _ = enrolled
    unrelated = NotePurgeSelection("another-user", "another-dataset", "original", "purge-2", (("note-1", "origin"),))
    ledger.append(genesis, "other-plan", unrelated)
    assert read(harness.client, dataset).status_code == 200
    assert harness.service.store.db.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]["sequence"] == 1


def test_pre_enrollment_home_snapshot_pauses_instead_of_automatically_trusting_genesis(enrolled):
    harness, dataset, _, _, _ = enrolled
    harness.service.store.db.execute("DELETE FROM sync_notes_deletion_home")
    assert read(harness.client, dataset).status_code == 503
    assert not harness.service.store.db.execute("SELECT * FROM sync_notes_deletion_home").rows


def test_old_external_ledger_after_reconciliation_stays_closed_after_restart(enrolled):
    import shutil

    harness, dataset, ledger, genesis, _ = enrolled
    saved = ledger.location.path.with_name("old.db")
    shutil.copyfile(ledger.location.path, saved)
    ledger.append(
        genesis, "confirmed", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
    )
    assert read(harness.client, dataset).json()["detail"]["error_code"] == "notes_purge_cleanup_pending"
    shutil.copyfile(saved, ledger.location.path)
    harness.service.notes_deletion_home = NotesDeletionHome(harness.service.store.db)
    response = read(harness.client, dataset)
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"


def test_already_installed_quarantine_cannot_clear_when_local_index_is_lost(enrolled):
    harness, dataset, ledger, genesis, _ = enrolled
    ledger.append(
        genesis, "confirmed", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
    )
    assert read(harness.client, dataset).status_code == 503
    harness.service.store.db.execute("DELETE FROM sync_notes_deletion_barriers")
    assert read(harness.client, dataset).status_code == 503


def test_projection_error_rolls_back_home_stamp_and_retries_recovery(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    harness, dataset, ledger, genesis, _ = enrolled
    ledger.append(
        genesis, "confirmed", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
    )
    db = harness.service.store.db
    real_execute = db.execute

    def interrupt(query, *args, **kwargs):
        if "INSERT INTO sync_notes_deletion_barriers" in query:
            raise DatabaseError("synthetic interruption")
        return real_execute(query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db, "execute", interrupt)
        response = read(harness.client, dataset)
    assert response.status_code == 503
    assert db.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]["sequence"] == 0
    assert read(harness.client, dataset).json()["detail"]["error_code"] == "notes_purge_cleanup_pending"


def test_chat_only_pull_returns_only_independently_owned_chat_content_while_notes_is_paused(enrolled):
    from tldw_Server_API.tests.e2e.test_chatbook_sync_v2_restore import _conversation_envelope

    harness, dataset, ledger, _, _ = enrolled
    client = harness.client
    batch = [
        _note_envelope(dataset_id=dataset),
        _conversation_envelope(dataset_id=dataset, payload={"title": "Personal chat"}),
    ]
    accepted = client.post(BASE + "/push", json={"dataset_id": dataset, "device_id": "device-a", "envelopes": batch})
    assert len(accepted.json()["accepted"]) == 2, accepted.text
    ledger.location.path.unlink()
    params = {
        "dataset_id": dataset,
        "device_id": "device-a",
        "cursor": 0,
        "domain": "chat.conversation",
        "include_own_changes": "true",
    }
    got = client.get(BASE + "/pull", params=params)
    assert got.status_code == 200
    assert [item["domain"] for item in got.json()["envelopes"]] == ["chat.conversation"]
    assert read(client, dataset).status_code == 503


def test_http_withholds_completed_pull_when_ledger_disappears_before_publication(enrolled, monkeypatch):
    harness, dataset, ledger, _, _ = enrolled
    original = harness.service.pull

    def lose_ledger_after_read(**kwargs):
        result = original(**kwargs)
        ledger.location.path.unlink()
        return result

    monkeypatch.setattr(harness.service, "pull", lose_ledger_after_read)
    response = read(harness.client, dataset)
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"


def test_restored_sync_database_replays_the_external_suffix_before_serving(enrolled, tmp_path):
    import sqlite3
    from contextlib import closing

    harness, dataset, ledger, genesis, _ = enrolled
    db = harness.service.store.db
    with (
        closing(sqlite3.connect(db.backend.config.sqlite_path)) as live,
        closing(sqlite3.connect(tmp_path / "old-home.db")) as backup,
    ):
        live.backup(backup)
        ledger.append(
            genesis, "confirmed", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
        )
        assert read(harness.client, dataset).status_code == 503
        backup.backup(live)
    restored = db.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]
    assert restored["sequence"] == 0
    assert read(harness.client, dataset).json()["detail"]["error_code"] == "notes_purge_cleanup_pending"
    assert db.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]["sequence"] == 1


def test_production_composition_enforces_the_same_http_pause(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import sync_owner_storage
    from tldw_Server_API.app.core.Sync.v2 import factory
    from tldw_Server_API.tests.e2e.test_chatbook_sync_v2_restore import _sync_client, _test_user

    harness, dataset, ledger, _, _ = enrolled
    monkeypatch.setattr(factory, "_sync_v2_store_for_user", lambda *args: harness.service.store)
    monkeypatch.setattr(factory, "_chacha_notes_db_for_user", lambda *args: harness.chacha_db)
    monkeypatch.setattr(sync_owner_storage, "chacha_notes_db_for_user", lambda *args: harness.chacha_db)
    service = factory.sync_v2_service_for_user(OWNER)
    client = _sync_client(service, _test_user())
    ledger.location.path.unlink()
    response = read(client, dataset)
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "notes_purge_recovery_unavailable"


def test_registered_default_cannot_remint_a_new_dataset_from_a_prebootstrap_home(enrolled):
    harness, dataset, _, _, _ = enrolled
    db = harness.service.store.db
    db.execute("UPDATE sync_datasets SET metadata_json='{}' WHERE dataset_id=?", (dataset,))
    db.execute("DELETE FROM sync_notes_deletion_home")
    response = harness.client.post(BASE + "/profile/bootstrap", json={"mode": "server_frontend", "device_id": "unseen"})
    assert response.status_code == 503
    assert harness.service.store.get_device(OWNER, "unseen") is None


def test_protected_stream_checks_each_chunk_before_publishing(enrolled, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    harness, dataset, ledger, _, _ = enrolled
    service = harness.service
    monkeypatch.setattr(
        service, "_require_download_blob", lambda **kwargs: (object(), SimpleNamespace(storage_key="synthetic"))
    )
    monkeypatch.setattr(service, "_validate_blob_storage_metadata", lambda **kwargs: None)
    monkeypatch.setattr(service, "_iter_blob_storage_range", lambda **kwargs: iter([b"alpha", b"bravo"]))
    chunks = service.iter_blob_bytes(user_id=OWNER, dataset_id=dataset, attachment_id="synthetic")
    assert next(chunks) == b"alpha"
    ledger.location.path.unlink()
    with pytest.raises(LedgerUnavailable):
        next(chunks)


def test_another_principal_cannot_probe_a_missing_private_ledger(enrolled):
    harness, dataset, ledger, _, _ = enrolled
    ledger.location.path.unlink()
    foreign = restore._sync_client(harness.service, restore._user("other-owner"))
    response = read(foreign, dataset)
    assert response.status_code == 404
    assert "notes_purge" not in response.text


def test_valid_external_prefix_outweighs_a_cleared_home_quarantine(enrolled):
    harness, dataset, ledger, genesis, _ = enrolled
    ledger.append(
        genesis, "decision", NotePurgeSelection(OWNER, dataset, "original", "purge-1", (("note-1", "origin"),))
    )
    assert read(harness.client, dataset).status_code == 503
    db = harness.service.store.db
    db.execute("UPDATE sync_notes_deletion_home SET quarantined=0")
    db.execute("DELETE FROM sync_notes_deletion_barriers")
    assert read(harness.client, dataset).status_code == 503


def test_unfiltered_restore_cannot_hide_missing_registered_dataset(enrolled):
    harness, dataset, _, _, _ = enrolled
    db = harness.service.store.db
    db.execute("UPDATE sync_datasets SET archived_at='2026-01-01' WHERE dataset_id=?", (dataset,))
    assert harness.client.get(BASE + "/restore-manifest").status_code == 503
    assert harness.client.post(BASE + "/restore/preview", json={}).status_code == 503
    assert harness.client.get(BASE + "/restore-manifest", params={"dataset_id": "dataset-1"}).status_code == 200


def test_wrong_default_row_cannot_replace_independently_pinned_home(enrolled):
    harness, dataset, _, _, _ = enrolled
    db = harness.service.store.db
    db.execute("UPDATE sync_datasets SET metadata_json='{}' WHERE dataset_id=?", (dataset,))
    db.execute(
        "UPDATE sync_datasets SET metadata_json=? WHERE dataset_id='dataset-1'",
        (json.dumps({"default_personal": True, "client_family": "chatbook"}),),
    )
    response = harness.client.post(BASE + "/profile/bootstrap", json={"mode": "server_frontend", "device_id": "unseen"})
    assert response.status_code == 503
    assert harness.service.store.get_device(OWNER, "unseen") is None
