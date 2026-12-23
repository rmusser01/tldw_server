"""Real REST provenance boundaries with and without canonical Sync capture."""

import csv
import io
import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import notes as endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    TransactionContextManager,
)
from tldw_Server_API.app.core.Personalization import companion_activity
from tldw_Server_API.app.core.Sync.v2.factory import default_sync_v2_registry
from tldw_Server_API.app.core.Sync.v2.notes_provenance_contract import (
    notes_provenance_object_hash,
    read_notes_provenance,
    retain_notes_provenance,
    validate_notes_provenance_payload,
)
from tldw_Server_API.tests.Notes import test_notes_organization_sync_api as organization_fixtures

chacha_db = organization_fixtures.chacha_db
client = organization_fixtures.client
sync_service = organization_fixtures.sync_service

PAYLOAD = {
    "origin": "knowledge_qa",
    "question": "What happened?",
    "scope": {"include_media_ids": [999]},
    "sources": [
        {
            "title": "Retained source",
            "excerpt": "Saved evidence",
            "type": "text",
            "originalId": "foreign-note",
            "mediaId": None,
            "sourceType": None,
        }
    ],
}
BASE = "/api/v1/notes"


@pytest.fixture(params=[False, True], ids=["inactive", "active"])
def api(request, client, sync_service, monkeypatch):
    sync_service.adapters = default_sync_v2_registry()
    if not request.param:
        monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    return client, request.param


def create(api, **fields):
    client, _ = api
    response = client.post(
        BASE + "/",
        json={
            "title": "Evidence",
            "content": "Body",
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 0,
            **fields,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_create_roundtrip_read_list_search_and_omission(api):
    client, _ = api
    saved = create(api, keywords=["Source"], folder_paths=["Research"])
    assert saved["knowledge_provenance_state"] == "active"
    assert saved["knowledge_provenance_version"] == 1
    assert validate_notes_provenance_payload(saved["knowledge_provenance"]) == PAYLOAD
    assert saved["knowledge_provenance_hash"] == notes_provenance_object_hash(PAYLOAD)
    note_id = saved["id"]
    for path in [f"/{note_id}", "/", "/search?query=Evidence"]:
        response = client.get(BASE + path)
        assert response.status_code == 200, response.text
        value = response.json()
        if "notes" in value:
            value = value["notes"][0]
        assert value["knowledge_provenance"] == PAYLOAD
    update = client.put(BASE + f"/{note_id}", headers={"expected-version": "1"}, json={"content": "Rewritten"})
    assert update.status_code == 200, update.text
    assert update.json()["knowledge_provenance_version"] == 1
    assert update.json()["knowledge_provenance"] == PAYLOAD


@pytest.mark.parametrize("method", ["put", "patch"])
def test_independent_stale_save_changes_neither_parent_nor_child(api, chacha_db, method):
    client, _ = api
    saved = create(api)
    path = BASE + "/" + saved["id"]
    first = getattr(client, method)(
        path,
        headers={"expected-version": "1"},
        json={
            "content": "Second",
            "knowledge_provenance": {"origin": "reviewed_sources"},
            "expected_provenance_version": 1,
        },
    )
    assert first.status_code == 200, first.text
    stale = getattr(client, method)(
        path,
        headers={"expected-version": "2"},
        json={"content": "Must not persist", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 1},
    )
    assert stale.status_code == 409, stale.text
    assert chacha_db.get_note_by_id(saved["id"])["content"] == "Second"
    assert client.get(path).json()["knowledge_provenance_version"] == 2


def test_delete_core_restore_and_explicit_child_restore(api):
    client, _ = api
    saved = create(api, content=retain_notes_provenance("Body", PAYLOAD))
    path = BASE + "/" + saved["id"]
    assert client.delete(path, headers={"expected-version": "1"}).status_code == 204
    trash = client.get(BASE + "/trash").json()["notes"][0]
    assert trash["knowledge_provenance_state"] == "deleted"
    assert trash["knowledge_provenance_version"] == 2
    assert trash["knowledge_provenance"] is None
    restored = client.post(path + "/restore?expected_version=2")
    assert restored.status_code == 200, restored.text
    assert restored.json()["knowledge_provenance_state"] == "deleted"
    export = client.post(BASE + "/export", json={"note_ids": [saved["id"]]}).json()["notes"][0]
    assert read_notes_provenance(export["content"]) is None
    reject = client.put(
        path,
        headers={"expected-version": "3"},
        json={"content": "No revival", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 2},
    )
    assert reject.status_code == 409, reject.text
    response = client.post(
        path + "/provenance/restore",
        headers={"expected-version": "3"},
        json={"expected_provenance_version": 2, "expected_provenance_hash": trash["knowledge_provenance_hash"]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["knowledge_provenance"] == PAYLOAD
    assert response.json()["knowledge_provenance_version"] == 3
    assert response.json()["version"] == 4


@pytest.mark.parametrize(
    "method,suffix", [("get", "/export"), ("post", "/export"), ("get", "/export.csv"), ("post", "/export.csv")]
)
def test_portable_exports_use_canonical_history(api, method, suffix):
    client, _ = api
    saved = create(api, content=retain_notes_provenance("Body", {"origin": "reviewed_sources"}))
    response = getattr(client, method)(
        BASE + suffix, **({"json": {"note_ids": [saved["id"]]}} if method == "post" else {})
    )
    assert response.status_code == 200, response.text
    row = next(csv.DictReader(io.StringIO(response.text))) if suffix.endswith("csv") else response.json()["notes"][0]
    assert read_notes_provenance(row["content"]) == PAYLOAD
    read = client.get(BASE + "/" + saved["id"]).json()
    assert read["knowledge_provenance_reconciliation"] == "canonical_wins"


@pytest.mark.parametrize(
    "field,value",
    [
        ("knowledge_provenance", {"origin": "knowledge_qa", "scope": {"sources": None}}),
        ("knowledge_provenance", {"origin": "knowledge_qa", "token": "secret"}),
        ("expected_provenance_version", True),
    ],
)
def test_strict_request_validation(api, field, value):
    client, _ = api
    response = client.post(
        BASE + "/",
        json={
            "title": "Reject",
            "content": "Body",
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 0,
            field: value,
        },
    )
    assert response.status_code == 422, response.text


def test_bulk_and_import_preserve_portable_history(api):
    client, _ = api
    bulk = client.post(
        BASE + "/bulk",
        json={
            "notes": [
                {"title": "Bulk", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
            ]
        },
    )
    assert bulk.status_code == 200, bulk.text
    assert bulk.json()["results"][0]["note"]["knowledge_provenance"] == PAYLOAD
    imported = client.post(
        BASE + "/import",
        json={"items": [{"format": "markdown", "content": retain_notes_provenance("# Imported\n\nText", PAYLOAD)}]},
    )
    assert imported.status_code == 200, imported.text
    assert imported.json()["created_count"] == 1
    notes = client.get(BASE + "/").json()["notes"]
    assert all(note["knowledge_provenance"] == PAYLOAD for note in notes)


def test_plain_and_historical_reads_are_absent_until_exact_save(api, chacha_db):
    client, active = api
    note_id = chacha_db.add_note("Historical", retain_notes_provenance("Body", PAYLOAD))
    before = client.get(BASE + "/" + note_id).json()
    assert before["knowledge_provenance_state"] == "absent"
    assert before["knowledge_provenance_version"] == 0
    response = client.put(
        BASE + "/" + note_id,
        headers={"expected-version": "1"},
        json={"content": "Saved", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0},
    )
    if active:
        assert response.status_code == 409, response.text
        response = client.put(
            BASE + "/" + note_id,
            headers={"expected-version": "1"},
            json={"content": "Saved", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 1},
        )
    assert response.status_code == 200, response.text
    assert response.json()["knowledge_provenance"] == PAYLOAD


def test_lost_ack_replays_before_stale_checks_or_title_generation(api, monkeypatch):
    client, _ = api
    calls = []

    def title(*args, **kwargs):
        calls.append(1)
        return "Generated " + str(len(calls))

    monkeypatch.setattr(endpoint, "_generate_note_title_with_service_prompt", title)
    body = {"content": "Body", "auto_title": True, "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
    headers = {"Idempotency-Key": "lost-create"}
    first = client.post(BASE + "/", json=body, headers=headers)
    assert first.status_code == 201, first.text
    path = BASE + "/" + first.json()["id"]
    later = client.put(path, headers={"expected-version": "1"}, json={"content": "Later"})
    assert later.status_code == 200, later.text
    retry = client.post(BASE + "/", json=body, headers=headers)
    assert retry.status_code == 201, retry.text
    assert retry.json() == first.json()
    assert len(calls) == 1
    conflict = client.post(BASE + "/", json={**body, "expected_provenance_version": 1}, headers=headers)
    assert conflict.status_code == 409, conflict.text


def test_stale_parent_and_missing_patch_base_are_rejected(api, chacha_db):
    client, _ = api
    saved = create(api)
    path = BASE + "/" + saved["id"]
    missing = client.patch(path, json={"knowledge_provenance": PAYLOAD, "expected_provenance_version": 1})
    assert missing.status_code == 400
    stale = client.put(
        path,
        headers={"expected-version": "99"},
        json={
            "content": "Bad",
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 1,
            "keywords": ["Must not exist"],
            "folder_paths": ["Must not exist"],
        },
    )
    assert stale.status_code == 409
    assert chacha_db.get_note_by_id(saved["id"])["version"] == 1
    assert chacha_db.get_keyword_by_text("Must not exist") is None
    assert client.get(path).json()["knowledge_provenance_version"] == 1


def test_retained_pointers_grant_no_access_to_foreign_or_deleted_notes(api, chacha_db):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    client, _ = api
    foreign = CharactersRAGDB(str(Path(chacha_db.db_path).with_name("foreign.db")), client_id="other-owner")
    foreign.add_note("Private", "Never expose this", note_id="foreign-note")
    local = chacha_db.add_note("Deleted", "Deleted source", note_id="deleted-source")
    chacha_db.soft_delete_note(local, 1)
    saved = create(api)
    assert saved["knowledge_provenance"]["sources"][0]["excerpt"] == "Saved evidence"
    assert client.get(BASE + "/foreign-note").status_code == 404
    assert client.get(BASE + "/deleted-source").status_code == 404
    retained_foreign = foreign.get_note_by_id("foreign-note")
    assert retained_foreign is not None
    assert retained_foreign["content"] == "Never expose this"
    foreign.close_all_connections()


def test_restore_requires_active_parent_and_exact_head(api):
    client, _ = api
    saved = create(api)
    path = BASE + "/" + saved["id"]
    assert client.delete(path, headers={"expected-version": "1"}).status_code == 204
    trash = client.get(BASE + "/trash").json()["notes"][0]
    body = {"expected_provenance_version": 2, "expected_provenance_hash": trash["knowledge_provenance_hash"]}
    assert client.post(path + "/provenance/restore", headers={"expected-version": "2"}, json=body).status_code == 404
    assert client.post(path + "/restore?expected_version=2").status_code == 200
    assert (
        client.post(
            path + "/provenance/restore",
            headers={"expected-version": "3"},
            json={**body, "knowledge_provenance": {"origin": "reviewed_sources"}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            path + "/provenance/restore",
            headers={"expected-version": "3"},
            json={**body, "expected_provenance_hash": "sha256:" + "0" * 64},
        ).status_code
        == 409
    )
    assert client.get(path).json()["knowledge_provenance_state"] == "deleted"


def test_json_import_roundtrip_overwrite_preserves_omission_and_rejects_stale_child(api):
    client, _ = api
    saved = create(api)
    exported = client.post(BASE + "/export", json={"note_ids": [saved["id"]]}).json()
    copy = client.post(BASE + "/import", json={"items": [{"format": "json", "content": json.dumps(exported)}]})
    assert copy.status_code == 200, copy.text
    assert copy.json()["created_count"] == 1
    rows = client.get(BASE + "/").json()["notes"]
    assert len(rows) == 2
    assert all(row["knowledge_provenance"] == PAYLOAD for row in rows)
    omitted = {"id": saved["id"], "title": "Import overwrite", "content": "New text"}
    response = client.post(
        BASE + "/import",
        json={"duplicate_strategy": "overwrite", "items": [{"format": "json", "content": json.dumps(omitted)}]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["updated_count"] == 1
    path = BASE + "/" + saved["id"]
    assert client.get(path).json()["knowledge_provenance_version"] == 1
    stale = {**omitted, "content": "Do not write", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
    response = client.post(
        BASE + "/import",
        json={"duplicate_strategy": "overwrite", "items": [{"format": "json", "content": json.dumps(stale)}]},
    )
    assert response.status_code in {200, 409}, response.text
    if response.status_code == 200:
        assert response.json()["failed_count"] == 1
    assert client.get(path).json()["content"] == "New text"


@pytest.mark.parametrize("method", ["put", "patch"])
def test_lost_update_ack_returns_acknowledged_pair_after_later_child_edit(api, method):
    client, _ = api
    saved = create(api)
    path = BASE + "/" + saved["id"]
    headers = {"expected-version": "1", "Idempotency-Key": "update-lost"}
    body = {
        "content": "Accepted",
        "knowledge_provenance": {"origin": "reviewed_sources"},
        "expected_provenance_version": 1,
        "keywords": ["First"],
        "folder_paths": ["First"],
    }
    accepted = getattr(client, method)(path, headers=headers, json=body)
    assert accepted.status_code == 200, accepted.text
    later = client.put(
        path,
        headers={"expected-version": "2"},
        json={
            "content": "Later",
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 2,
            "keywords": ["Later"],
            "folder_paths": ["Later"],
        },
    )
    assert later.status_code == 200, later.text
    replay = getattr(client, method)(path, headers=headers, json=body)
    assert replay.status_code == 200, replay.text
    assert replay.json() == accepted.json()
    assert client.get(path).json()["content"] == "Later"


def test_plain_provenance_save_without_organization_profile(client, sync_service):
    from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate

    sync_service.adapters = default_sync_v2_registry()
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    sync_service.store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id=dataset.dataset_id,
            owner_user_id="user-1",
            domains=["notes.note"],
            metadata={"default_personal": True, "client_family": "chatbook"},
        )
    )
    response = client.post(
        BASE + "/",
        headers={"Idempotency-Key": "plain-only"},
        json={"title": "Plain", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0},
    )
    assert response.status_code == 201, response.text
    replay = client.post(
        BASE + "/",
        headers={"Idempotency-Key": "plain-only"},
        json={"title": "Plain", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0},
    )
    assert replay.status_code == 201, replay.text
    assert replay.json() == response.json()


def test_unavailable_encryption_never_falls_back_to_local(client, sync_service, chacha_db, monkeypatch):
    from dataclasses import replace

    sync_service.adapters = default_sync_v2_registry()
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    monkeypatch.setattr(
        sync_service.store, "list_datasets_for_user", lambda _: [replace(dataset, encryption_policy="client_e2ee_v1")]
    )
    response = client.post(
        BASE + "/",
        json={"title": "Reject", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0},
    )
    assert response.status_code == 409, response.text
    assert chacha_db.count_notes() == 0


def test_capability_absent_is_distinct_from_no_history(api, chacha_db, monkeypatch):
    client, _ = api
    note_id = chacha_db.add_note("Plain", "Body")
    monkeypatch.setattr(chacha_db, "note_provenance_store", None)
    response = client.get(BASE + "/" + note_id)
    assert response.status_code == 200, response.text
    assert response.json()["knowledge_provenance_state"] == "unsupported"
    assert response.json()["knowledge_provenance_version"] is None


def test_marker_only_tombstone_exports_empty_content_without_reviving_history(api):
    client, _ = api
    saved = create(api, content=retain_notes_provenance("", PAYLOAD))
    path = BASE + "/" + saved["id"]
    assert client.delete(path, headers={"expected-version": "1"}).status_code == 204
    assert client.post(path + "/restore?expected_version=2").status_code == 200
    exported = client.post(BASE + "/export", json={"note_ids": [saved["id"]]})
    assert exported.status_code == 200, exported.text
    assert exported.json()["notes"][0]["content"] == ""
    assert exported.json()["notes"][0]["knowledge_provenance_state"] == "deleted"


def test_disabled_encryption_attestation_rejects_before_marker_backfill(client, sync_service, chacha_db):
    from dataclasses import replace

    from tldw_Server_API.app.core.Sync.v2.security import server_trusted_encryption_status_from_config

    sync_service.adapters = default_sync_v2_registry()
    note_id = chacha_db.add_note("Historical", retain_notes_provenance("Body", PAYLOAD))
    sync_service.settings = replace(
        sync_service.settings,
        server_trusted_encryption=server_trusted_encryption_status_from_config(
            mode=None, server_trusted_enabled=False, auth_mode="multi_user"
        ),
    )
    response = client.put(
        BASE + "/" + note_id,
        headers={"expected-version": "1"},
        json={"content": "Must not save", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0},
    )
    assert response.status_code == 409, response.text
    assert chacha_db.get_note_by_id(note_id)["version"] == 1
    assert chacha_db.note_provenance_store.get(note_id, include_deleted=True) is None


def test_ready_profile_enrolls_existing_plain_target_before_organization_pair(client, sync_service, chacha_db):
    sync_service.adapters = default_sync_v2_registry()
    create((client, True))
    note_id = chacha_db.add_note("Unsynced", "First")
    chacha_db.update_note(note_id, {"content": "Second"}, 1)
    chacha_db.update_note(note_id, {"content": "Third"}, 2)
    response = client.put(
        BASE + "/" + note_id,
        headers={"expected-version": "3"},
        json={
            "content": "Fourth",
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 0,
            "keywords": ["Target"],
            "folder_paths": ["Target"],
        },
    )
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["version"] == 4
    assert saved["knowledge_provenance_version"] == 1
    dataset = sync_service.store.list_datasets_for_user("user-1")[0]
    core = sync_service.store.get_current_head(dataset.dataset_id, "notes.note", note_id)
    child = sync_service.store.get_current_head(dataset.dataset_id, "notes.provenance", note_id)
    assert core.object_revision == 4
    assert core.base_object_revision == 3
    assert child.mutation_group_id == core.mutation_group_id
    assert child.mutation_step == core.mutation_step + 1
    assert "knowledge_provenance" not in core.payload


@pytest.mark.parametrize("policy", ["withdrawn", "unsupported"])
@pytest.mark.parametrize("state", ["active", "deleted", "marker"])
def test_read_and_exports_fail_closed_after_encryption_policy_change(
    client, sync_service, chacha_db, monkeypatch, policy, state
):
    from dataclasses import replace

    from tldw_Server_API.app.core.Sync.v2.security import server_trusted_encryption_status_from_config

    sync_service.adapters = default_sync_v2_registry()
    if state == "marker":
        note_id = chacha_db.add_note("Historical", retain_notes_provenance("Body", PAYLOAD))
    else:
        saved = create((client, True), content=retain_notes_provenance("Body", PAYLOAD))
        note_id = saved["id"]
        if state == "deleted":
            assert client.delete(BASE + "/" + note_id, headers={"expected-version": "1"}).status_code == 204
            assert client.post(BASE + "/" + note_id + "/restore?expected_version=2").status_code == 200
    if policy == "withdrawn":
        sync_service.settings = replace(
            sync_service.settings,
            server_trusted_encryption=server_trusted_encryption_status_from_config(
                mode=None, server_trusted_enabled=False, auth_mode="multi_user"
            ),
        )
    else:
        dataset = sync_service.store.list_datasets_for_user("user-1")[0]
        monkeypatch.setattr(
            sync_service.store,
            "list_datasets_for_user",
            lambda _: [replace(dataset, encryption_policy="client_e2ee_v1")],
        )
    for method, suffix in [
        ("get", "/" + note_id),
        ("get", "/"),
        ("get", "/export"),
        ("post", "/export"),
        ("get", "/export.csv"),
        ("post", "/export.csv"),
    ]:
        response = getattr(client, method)(
            BASE + suffix, **({"json": {"note_ids": [note_id]}} if method == "post" else {})
        )
        assert response.status_code == 409, response.text
        assert "Saved evidence" not in response.text
        assert "notes_provenance_encryption_unsupported" in response.text


def test_bulk_lost_ack_is_immutable_and_rejects_changed_input(api, monkeypatch):
    client, _ = api
    calls = []

    def title(*args, **kwargs):
        calls.append(1)
        return "Bulk generated " + str(len(calls))

    monkeypatch.setattr(endpoint, "_generate_note_title_with_service_prompt", title)
    item = {
        "content": "Body",
        "auto_title": True,
        "knowledge_provenance": PAYLOAD,
        "expected_provenance_version": 0,
        "keywords": ["Original"],
        "folder_paths": ["Original"],
    }
    body = {"notes": [item, {**item, "content": "Second"}]}
    headers = {"Idempotency-Key": "bulk-lost"}
    first = client.post(BASE + "/bulk", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["created_count"] == 2, first.text
    notes = client.get(BASE + "/").json()["notes"]
    for note in notes:
        assert (
            client.put(
                BASE + "/" + note["id"],
                headers={"expected-version": "1"},
                json={"content": "Later", "keywords": ["Later"]},
            ).status_code
            == 200
        )
    replay = client.post(BASE + "/bulk", json=body, headers=headers)
    assert replay.json() == first.json(), replay.text
    assert len(calls) == 2
    assert len(client.get(BASE + "/").json()["notes"]) == 2
    changed = client.post(
        BASE + "/bulk", json={"notes": [{**item, "content": "Altered"}, body["notes"][1]]}, headers=headers
    )
    assert changed.status_code == 207, changed.text
    assert changed.json()["failed_count"] == 1
    assert len(calls) == 2


def test_inactive_receipt_rejects_retry_with_provenance_removed(client, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    body = {"title": "First", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
    headers = {"Idempotency-Key": "remove-provenance"}
    saved = client.post(BASE + "/", json=body, headers=headers)
    assert saved.status_code == 201, saved.text
    changed = client.post(BASE + "/", json={"title": "First", "content": "Body"}, headers=headers)
    assert changed.status_code == 409, changed.text
    assert len(client.get(BASE + "/").json()["notes"]) == 1


@pytest.mark.parametrize("sourced", [False, True], ids=["plain", "sourced"])
def test_inactive_rest_receipt_rolls_back_organization_then_replays_after_reopen(
    client, chacha_db, monkeypatch, sourced
):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    store = chacha_db.note_provenance_store
    original = store.complete_receipt

    def fail(*args, **kwargs):
        raise CharactersRAGDBError("Injected acknowledgment failure")

    monkeypatch.setattr(store, "complete_receipt", fail)
    body = {
        "title": "First",
        "content": "Body",
        "knowledge_provenance": PAYLOAD,
        "expected_provenance_version": 0,
        "keywords": ["Atomic"],
        "folder_paths": ["Atomic"],
    }
    if not sourced:
        body.pop("knowledge_provenance")
        body.pop("expected_provenance_version")
    headers = {"Idempotency-Key": "rollback-reopen"}
    assert client.post(BASE + "/", json=body, headers=headers).status_code == 500
    assert chacha_db.count_notes() == 0
    assert chacha_db.get_keyword_by_text("Atomic") is None
    with chacha_db.transaction() as conn:
        assert conn.execute("SELECT * FROM notes_provenance_receipts").fetchall() == []
        assert conn.execute("SELECT * FROM notes_knowledge_provenance").fetchall() == []
        assert conn.execute("SELECT * FROM note_folders").fetchall() == []
    monkeypatch.setattr(store, "complete_receipt", original)
    first = client.post(BASE + "/", json=body, headers=headers)
    assert first.status_code == 201, first.text
    chacha_db.close_all_connections()
    reopened = CharactersRAGDB(chacha_db.db_path, client_id="user-1")
    client.app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: reopened
    try:
        assert client.post(BASE + "/", json=body, headers=headers).json() == first.json()
    finally:
        reopened.close_all_connections()


@pytest.fixture()
def companion_events(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Opt the user in to companion activity and collect the events that would be stored."""
    events: list[dict[str, Any]] = []

    def insert(*, user_id: str, events: list[dict[str, Any]], _stored: list[dict[str, Any]] = events) -> list[str]:
        _stored.extend(events)
        return []

    store = SimpleNamespace(insert_companion_activity_events_bulk=insert)
    monkeypatch.setattr(companion_activity, "is_personalization_enabled", lambda: True)
    monkeypatch.setattr(companion_activity, "_open_db_for_user", lambda user_id: (store, str(user_id)))
    monkeypatch.setattr(companion_activity, "_profile_opted_in", lambda *_: True)
    return events


@pytest.fixture()
def local_provenance_client(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, CharactersRAGDB]]:
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "local_notes_provenance.db"), client_id="1", backend=backend)
    app = FastAPI()
    if backend is not None:
        app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(endpoint.router, prefix=BASE)

    async def user() -> endpoint.User:
        return endpoint.User(id=1, username="tester", is_active=True, is_admin=True)

    app.dependency_overrides[endpoint.get_request_user] = user
    app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[endpoint.get_rate_limiter_dep] = organization_fixtures._NoopRateLimiter
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _: None,
    )
    try:
        with TestClient(app) as local_client:
            yield local_client, db
    finally:
        db.close_all_connections()


_LOCAL_PROVENANCE_BACKENDS = pytest.mark.parametrize(
    "local_provenance_client", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True,
)


@_LOCAL_PROVENANCE_BACKENDS
@pytest.mark.parametrize("strategy", ["skip", "overwrite", "create_copy"])
def test_local_import_settles_note_and_tags_per_row(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    companion_events: list[dict[str, Any]],
    strategy: str,
) -> None:
    client, db = local_provenance_client
    target = str(uuid4())
    if strategy != "skip":
        db.add_note("Original", "Before", note_id=target)
        assert db.link_note_to_keyword(target, db.add_keyword("Original tag"))
    original = db.get_note_by_id(target)
    row = {"id": target, "title": "Changed", "content": "After", "keywords": ["Alpha", "Beta"]}
    events = companion_events

    def submit(rows):
        response = client.post(f"{BASE}/import", json={
            "duplicate_strategy": strategy,
            "items": [{"file_name": "notes.json", "format": "json", "content": json.dumps(rows)}],
        })
        assert response.status_code == 200, response.text
        return response.json()

    def tags(note_id):
        return {tag["keyword"] for tag in db.get_keywords_for_note(note_id)}

    link = db.link_note_to_keyword
    pending = []

    def interrupt(note_id, keyword_id):
        assert link(note_id, keyword_id)
        if tags(note_id) == {"Alpha", "Beta"}:
            pending.append(db.get_note_by_id(note_id))
            if strategy == "create_copy":
                raise endpoint.ConflictError("Keyword conflict", entity="keywords")
            if strategy == "overwrite":
                return False
            raise CharactersRAGDBError("Late link failure")
        return True

    with monkeypatch.context() as patch:
        patch.setattr(db, "link_note_to_keyword", interrupt)
        result = submit([
            {"title": "First", "content": "One", "keywords": ["First tag"]},
            row,
            {"title": "Last", "content": "Three", "keywords": ["Last tag"]},
        ])
    assert len(pending) == 1 and pending[0]["content"] == "After"
    assert (result["created_count"], result["updated_count"], result["failed_count"]) == (2, 0, 1)
    assert result["files"][0]["errors"][0].startswith("Note 2:")
    with db.transaction():
        assert db.get_note_by_id(target) == original
        assert tags(target) == ({"Original tag"} if original else set())
        if strategy == "create_copy":
            assert db.get_note_by_id(pending[0]["id"]) is None
        assert all(db.get_keyword_by_text(tag) is None for tag in row["keywords"])
        assert [tags(event["source_id"]) for event in events] == [{"First tag"}, {"Last tag"}]

    retry = submit([row])
    assert retry["failed_count"] == 0 and len(events) == 3
    saved_id = events[-1]["source_id"]
    assert (saved_id != target) == (strategy == "create_copy")
    saved = db.get_note_by_id(saved_id)
    assert saved["content"] == "After" and saved["version"] == (2 if strategy == "overwrite" else 1)
    assert tags(saved_id) == {"Alpha", "Beta"}
    if strategy == "overwrite":
        without_tags = {key: value for key, value in row.items() if key != "keywords"}
        assert submit([without_tags])["updated_count"] == 1
        assert tags(target) == {"Alpha", "Beta"}
        assert submit([{**row, "keywords": []}])["updated_count"] == 1
        assert tags(target) == set()


@_LOCAL_PROVENANCE_BACKENDS
@pytest.mark.parametrize("fault", ["late_exception", "false_link"])
def test_local_bulk_note_and_keyword_writes_settle_per_item(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    companion_events: list[dict[str, Any]],
    fault: str,
) -> None:
    local_client, db = local_provenance_client
    first_id, failed_id, last_id = (str(uuid4()) for _ in range(3))
    alias_id = db.add_keyword("Previous spelling")
    survivor_id = db.add_keyword("Canonical tag")
    assert alias_id is not None and survivor_id is not None
    db.merge_keywords(source_keyword_id=alias_id, target_keyword_id=survivor_id, expected_source_version=1)
    survivor = db.get_keyword_by_id(survivor_id)
    assert survivor is not None
    conversation_id = db.add_conversation({"title": "Bulk note context"})
    message_id = db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "Source message"})
    assert conversation_id and message_id
    failed_tags = ["Discard first tag", "Discard second tag"]
    failed_item = {"id": failed_id, "title": "Interrupted note", "content": "Atomic body", "keywords": failed_tags}
    items = [
        {"id": first_id, "title": "First", "content": "Before", "keywords": ["Previous spelling"]},
        failed_item,
        {
            "id": last_id,
            "title": "Last",
            "content": "After",
            "keywords": ["Previous spelling", "Canonical tag", "New sibling tag"],
            "conversation_id": conversation_id,
            "message_id": message_id,
        },
    ]
    attempted = []
    pending = []
    original_link = db.link_note_to_keyword

    def snapshot(note_id):
        return db.get_note_by_id(note_id), {row["keyword"] for row in db.get_keywords_for_note(note_id)}

    def fault_second_link(note_id, keyword_id):
        if note_id != failed_id:
            return original_link(note_id, keyword_id)
        attempted.append(keyword_id)
        if len(attempted) == 1:
            return original_link(note_id, keyword_id)
        if fault == "false_link":
            pending.append(snapshot(note_id))
            return False
        assert original_link(note_id, keyword_id)
        pending.append(snapshot(note_id))
        driver_error = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError
        diagnostic = "Injected internal keyword write diagnostic"
        raise CharactersRAGDBError(diagnostic) from driver_error(diagnostic)

    with monkeypatch.context() as patch:
        patch.setattr(db, "link_note_to_keyword", fault_second_link)
        response = local_client.post(f"{BASE}/bulk", json={"notes": items})

    assert response.status_code == 207, response.text
    body = response.json()
    assert (body["created_count"], body["failed_count"]) == (2, 1)
    first, rejected, last = body["results"]
    assert [result["success"] for result in (first, rejected, last)] == [True, False, True]
    assert rejected["note"] is None
    assert rejected["error"] == (
        "Failed to save local note." if fault == "late_exception" else "Note keyword link did not change the relationship"
    )
    assert [result["note"]["id"] for result in (first, last)] == [first_id, last_id]
    assert [event["source_id"] for event in companion_events] == [first_id, last_id]

    assert len(attempted) == 2 and len(pending) == 1
    pending_note, pending_tags = pending[0]
    assert pending_note["id"] == failed_id
    assert pending_tags == (set(failed_tags) if fault == "late_exception" else {failed_tags[0]})
    # TestClient runs the writer on a different thread and database checkout.
    with db.transaction():
        assert snapshot(failed_id) == (None, set())
        assert all(db.get_keyword_by_text(tag) is None for tag in failed_tags)
        assert snapshot(first_id)[1] == {"Canonical tag"}
        assert snapshot(last_id)[1] == {"Canonical tag", "New sibling tag"}
        assert db.get_keyword_by_id(alias_id) is None
        assert db.get_keyword_by_id(survivor_id) == survivor
        last_note, _ = snapshot(last_id)
        assert (last_note["conversation_id"], last_note["message_id"]) == (conversation_id, message_id)

    retry = local_client.post(f"{BASE}/bulk", json={"notes": [failed_item]})
    assert retry.status_code == 200, retry.text
    saved, keywords = snapshot(failed_id)
    assert saved["content"] == failed_item["content"] and saved["version"] == 1
    assert keywords == set(failed_tags)
    assert {row["keyword"] for row in retry.json()["results"][0]["note"]["keywords"]} == keywords


@_LOCAL_PROVENANCE_BACKENDS
def test_local_bulk_tagged_note_acknowledges_committed_snapshot(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_client, db = local_provenance_client
    note_id = str(uuid4())
    read_provenance = db.note_provenance_store.get

    def fail_after_commit(requested_id, **kwargs):
        if requested_id == note_id and getattr(db._connection_state(), "publication_admission", None) is None:
            raise CharactersRAGDBError("Injected post-commit provenance read failure")
        return read_provenance(requested_id, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db.note_provenance_store, "get", fail_after_commit)
        response = local_client.post(
            f"{BASE}/bulk",
            json={"notes": [{"id": note_id, "title": "Keep acknowledgment", "content": "Body", "keywords": ["Ready"]}]},
        )

    saved = db.get_note_by_id(note_id)
    assert saved is not None and saved["version"] == 1
    assert [row["keyword"] for row in db.get_keywords_for_note(note_id)] == ["Ready"]
    assert response.status_code == 200, response.text
    result, = response.json()["results"]
    assert result["success"] and result["note"]["id"] == note_id
    assert [row["keyword"] for row in result["note"]["keywords"]] == ["Ready"]


@_LOCAL_PROVENANCE_BACKENDS
@pytest.mark.parametrize("operation", ["create", "replace"])
def test_local_note_provenance_settles_parent_receipt_and_children_together(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    local_client, db = local_provenance_client
    store = db.note_provenance_store
    note_id = str(uuid4())
    headers = {"Idempotency-Key": "atomic-provenance"}
    body = {
        "title": "Accepted evidence",
        "content": "Accepted body",
        "knowledge_provenance": PAYLOAD,
        "expected_provenance_version": 0,
        "keywords": ["Evidence"],
        "folder_paths": ["Sources"],
    }
    if operation == "replace":
        db.add_note("Original", "Original body", note_id=note_id)
        store.put(note_id, {"origin": "reviewed_sources"}, expected_version=0)
        original_tag = db.add_keyword("Original")
        alias = db.add_keyword("Earlier evidence")
        survivor = db.add_keyword("Evidence")
        assert original_tag is not None and alias is not None and survivor is not None
        assert db.link_note_to_keyword(note_id, original_tag)
        db.sync_note_folders(note_id, ["Original sources"])
        db.merge_keywords(source_keyword_id=alias, target_keyword_id=survivor, expected_source_version=1)
        headers["expected-version"] = "1"
        body["expected_provenance_version"] = 1
        body["keywords"] = ["Earlier evidence", "Evidence"]
        method, path, status_code = "PATCH", f"{BASE}/{note_id}", 200
    else:
        body["id"] = note_id
        method, path, status_code = "POST", f"{BASE}/", 201

    def snapshot(conn: Any) -> dict[str, Any]:
        rows = conn.execute(
            "SELECT response_json FROM notes_provenance_receipts WHERE owner_user_id = ?", (db.owner_user_id,),
        ).fetchall()
        return {
            "note": db.get_note_by_id(note_id),
            "provenance": store.get(note_id, include_deleted=True, conn=conn),
            "receipts": [json.loads(row["response_json"]) if row["response_json"] else None for row in rows],
            "keywords": [row["keyword"] for row in db.get_keywords_for_note(note_id)],
            "folders": [row["path"] for row in db.get_note_folders_for_note(note_id)],
        }

    with db.transaction() as conn:
        before = snapshot(conn)
        existing_keyword = db.get_keyword_by_text("Evidence")
        existing_folders = db.list_note_folders()
    complete = store.complete_receipt
    pending = []

    def fail_after_receipt(key, fingerprint, response, conn):
        complete(key, fingerprint, response, conn)
        pending.append(snapshot(conn))
        error = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError
        raise error("Injected failure after all pending provenance writes")

    with monkeypatch.context() as patch:
        patch.setattr(store, "complete_receipt", fail_after_receipt)
        failed = local_client.request(method, path, json=body, headers=headers)

    assert failed.status_code == 500, failed.text
    assert failed.json()["detail"] == "A database error occurred while processing your request for note."
    assert len(pending) == 1
    with db.transaction() as conn:
        assert snapshot(conn) == before
        assert db.get_keyword_by_text("Evidence") == existing_keyword
        assert db.list_note_folders() == existing_folders

    retried = local_client.request(method, path, json=body, headers=headers)
    assert retried.status_code == status_code, retried.text
    response = retried.json()
    with db.transaction() as conn:
        saved = snapshot(conn)

    version = 2 if operation == "replace" else 1
    for state in (pending[0], saved):
        assert state["note"]["version"] == version
        assert state["note"]["content"] == body["content"]
        assert state["provenance"]["version"] == version
        assert state["provenance"]["payload"] == PAYLOAD
        assert state["keywords"] == ["Evidence"]
        assert state["folders"] == ["Sources"]
        [ack] = state["receipts"]
        assert (ack["id"], ack["version"], ack["knowledge_provenance_version"]) == (note_id, version, version)
    assert saved["receipts"] == [response]
    replay = local_client.request(method, path, json=body, headers=headers)
    assert replay.status_code == status_code, replay.text
    assert replay.json() == response
    with db.transaction() as conn:
        assert snapshot(conn) == saved


@_LOCAL_PROVENANCE_BACKENDS
def test_local_provenance_receipt_survives_confirmed_commit_cleanup(
    local_provenance_client: tuple[TestClient, CharactersRAGDB], monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_client, db = local_provenance_client
    manager_type = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
    finish = manager_type._finish_publication
    discarded = []

    def discard_after_commit(manager, *, discard=False):
        admission = manager._publication_admission
        if admission.native_outcome == "committed":
            discarded.append(admission.connection)
            discard = True
        return finish(manager, discard=discard)

    body = {"title": "Evidence", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
    headers = {"Idempotency-Key": "provenance-confirmed-commit"}
    with monkeypatch.context() as patch:
        patch.setattr(manager_type, "_finish_publication", discard_after_commit)
        response = local_client.post(f"{BASE}/", json=body, headers=headers)

    assert len(discarded) == 1
    assert response.status_code == 201, response.text
    ack = response.json()
    note = db.get_note_by_id(ack["id"])
    child = db.note_provenance_store.get(ack["id"])
    assert note is not None and note["version"] == 1
    assert child is not None and child["payload"] == PAYLOAD
    replay = local_client.post(f"{BASE}/", json=body, headers=headers)
    assert replay.status_code == 201, replay.text
    assert replay.json() == ack


@pytest.mark.postgres
@pytest.mark.parametrize("local_provenance_client", ["postgres"], indirect=True)
def test_local_provenance_accepts_link_to_message_on_postgres(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    local_client, db = local_provenance_client
    conversation_id = db.add_conversation({"title": "Source chat"})
    assert conversation_id is not None
    message_id = db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "Source message"})
    assert message_id is not None

    response = local_client.post(
        f"{BASE}/",
        json={
            "title": "Linked evidence",
            "content": "Body",
            "message_id": message_id,
            "conversation_id": conversation_id,
            "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 0,
        },
        headers={"Idempotency-Key": "linked-provenance"},
    )

    assert response.status_code == 201, response.text
    stored = db.get_note_by_id(response.json()["id"])
    assert stored is not None
    assert (stored["conversation_id"], stored["message_id"]) == (conversation_id, message_id)
    assert response.json()["knowledge_provenance"] == PAYLOAD


@_LOCAL_PROVENANCE_BACKENDS
@pytest.mark.parametrize("method", ["PUT", "PATCH"])
@pytest.mark.parametrize("delete_after_commit", [False, True], ids=["retained", "deleted"])
def test_local_provenance_rechecks_receipt_before_parent_version(
    local_provenance_client: tuple[TestClient, CharactersRAGDB],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    delete_after_commit: bool,
) -> None:
    local_client, db = local_provenance_client
    store = db.note_provenance_store
    note_id = db.add_note("Existing note", "Original body")
    assert note_id is not None
    body = {"knowledge_provenance": PAYLOAD, "expected_provenance_version": 0, "keywords": ["Evidence"]}
    headers = {"expected-version": "1", "Idempotency-Key": "concurrent-provenance"}
    path = f"{BASE}/{note_id}"
    missed = Event()
    release = Event()
    read_receipt = store.read_receipt

    def pause_after_miss(key, fingerprint, conn=None):
        result = read_receipt(key, fingerprint, conn=conn)
        if conn is None and result is None and not missed.is_set():
            missed.set()
            assert release.wait(15), "Timed out waiting for the winning save to commit"
        return result

    monkeypatch.setattr(store, "read_receipt", pause_after_miss)
    # A separate portal lets the winning request finish while the retry is paused.
    retry_client = TestClient(local_client.app)
    with ThreadPoolExecutor(max_workers=1) as executor:
        retry = executor.submit(retry_client.request, method, path, headers=headers, json=body)
        try:
            assert missed.wait(15), "The retry did not reach receipt preflight"
            winner = local_client.request(method, path, headers=headers, json=body)
            assert winner.status_code == 200, winner.text
            if delete_after_commit:
                deleted = local_client.delete(path, headers={"expected-version": "2"})
                assert deleted.status_code == 204, deleted.text
        finally:
            release.set()
        replayed = retry.result(timeout=15)

    assert replayed.status_code == 200, replayed.text
    assert replayed.json() == winner.json()
    note = db.get_note_by_id(note_id, include_deleted=True)
    child = store.get(note_id, include_deleted=True)
    assert note is not None and note["content"] == "Original body"
    assert child is not None and child["version"] + 1 == note["version"]
    assert note["version"] == (3 if delete_after_commit else 2)
    assert bool(note["deleted"]) is child["deleted"] is delete_after_commit


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_local_provenance_replacement_never_creates_at_version_zero(client, chacha_db, monkeypatch, method):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _: None,
    )
    body = {"knowledge_provenance": PAYLOAD, "expected_provenance_version": 0, "keywords": ["Evidence"]}
    note_id = chacha_db.add_note("Existing", "Original body")
    response = client.request(
        method, f"{BASE}/{note_id}", headers={"expected-version": "0", "Idempotency-Key": "existing-zero"}, json=body,
    )
    assert response.status_code == 409, response.text
    assert "modified since you last fetched it" in response.json()["detail"]
    assert chacha_db.get_note_by_id(note_id)["version"] == 1
    assert chacha_db.note_provenance_store.get(note_id) is None

    missing_id = str(uuid4())
    missing = client.request(
        method,
        f"{BASE}/{missing_id}",
        headers={"expected-version": "0", "Idempotency-Key": "missing-zero"},
        json={**body, "title": "Do not create", "content": "Body"},
    )
    assert missing.status_code in {404, 409}, missing.text
    assert chacha_db.get_note_by_id(missing_id) is None


@pytest.mark.parametrize("policy", ["withdrawn", "unsupported"])
def test_acknowledgment_replay_cannot_bypass_read_policy(client, sync_service, monkeypatch, policy):
    from dataclasses import replace

    from tldw_Server_API.app.core.Sync.v2.security import server_trusted_encryption_status_from_config

    sync_service.adapters = default_sync_v2_registry()
    body = {
        "title": "First",
        "content": retain_notes_provenance("Body", PAYLOAD),
        "knowledge_provenance": PAYLOAD,
        "expected_provenance_version": 0,
    }
    headers = {"Idempotency-Key": "policy-replay"}
    assert client.post(BASE + "/", json=body, headers=headers).status_code == 201
    if policy == "withdrawn":
        sync_service.settings = replace(
            sync_service.settings,
            server_trusted_encryption=server_trusted_encryption_status_from_config(
                mode=None, server_trusted_enabled=False, auth_mode="multi_user"
            ),
        )
    else:
        dataset = sync_service.store.list_datasets_for_user("user-1")[0]
        monkeypatch.setattr(
            sync_service.store,
            "list_datasets_for_user",
            lambda _: [replace(dataset, encryption_policy="client_e2ee_v1")],
        )
    denied = client.post(BASE + "/", json=body, headers=headers)
    assert denied.status_code == 409, denied.text
    assert "Saved evidence" not in denied.text


@pytest.mark.parametrize("strategy", ["create_copy", "overwrite"])
def test_inactive_import_lost_ack_replays_before_duplicate_or_child_checks(client, monkeypatch, strategy):
    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    row = {
        "title": "Imported",
        "content": "Body",
        "knowledge_provenance": PAYLOAD,
        "expected_provenance_version": 0,
        "keywords": ["Imported"],
    }
    if strategy == "overwrite":
        saved = create((client, False))
        row.update(id=saved["id"], expected_provenance_version=1)
    body = {"duplicate_strategy": strategy, "items": [{"format": "json", "content": json.dumps(row)}]}
    headers = {"Idempotency-Key": "import-lost"}
    first = client.post(BASE + "/import", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["failed_count"] == 0
    notes = client.get(BASE + "/").json()["notes"]
    for note in notes:
        assert (
            client.put(
                BASE + "/" + note["id"], json={"content": "Later"}, headers={"expected-version": str(note["version"])}
            ).status_code
            == 200
        )
    replay = client.post(BASE + "/import", json=body, headers=headers)
    assert replay.json() == first.json(), replay.text
    assert len(client.get(BASE + "/").json()["notes"]) == 1
    altered = {**body, "items": [{"format": "json", "content": json.dumps({**row, "content": "Changed"})}]}
    rejected = client.post(BASE + "/import", json=altered, headers=headers)
    assert rejected.json()["failed_count"] == 1, rejected.text
    assert len(client.get(BASE + "/").json()["notes"]) == 1


def test_lost_retained_restore_ack_uses_original_parent_child_pair(api):
    client, _ = api
    note = create(api)
    path = BASE + "/" + note["id"]
    assert client.delete(path, headers={"expected-version": "1"}).status_code == 204
    trash = client.get(BASE + "/trash").json()["notes"][0]
    assert client.post(path + "/restore?expected_version=2").status_code == 200
    body = {"expected_provenance_version": 2, "expected_provenance_hash": trash["knowledge_provenance_hash"]}
    headers = {"Idempotency-Key": "restore-lost", "expected-version": "3"}
    first = client.post(path + "/provenance/restore", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert client.put(path, json={"content": "Later"}, headers={"expected-version": "4"}).status_code == 200
    assert client.post(path + "/provenance/restore", json=body, headers=headers).json() == first.json()


@pytest.mark.parametrize("sourced", [False, True], ids=["plain", "sourced"])
def test_inactive_owner_receipts_and_created_ids_are_independent(client, chacha_db, monkeypatch, sourced):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    body = {"title": "Owner", "content": "Body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}
    if not sourced:
        body.pop("knowledge_provenance")
        body.pop("expected_provenance_version")
    headers = {"Idempotency-Key": "same-key-for-each-owner"}
    first = client.post(BASE + "/", json=body, headers=headers)
    assert first.status_code == 201, first.text
    foreign = CharactersRAGDB(str(Path(chacha_db.db_path).with_name("receipt-owner.db")), client_id="other-owner")
    client.app.dependency_overrides[endpoint.get_chacha_db_for_user] = lambda: foreign
    client.app.dependency_overrides[endpoint.get_request_user] = lambda: endpoint.User(
        id="other-owner", username="other-owner", is_active=True, is_admin=True
    )
    try:
        other = client.post(BASE + "/", json={**body, "title": "Other"}, headers=headers)
        assert other.status_code == 201, other.text
        assert other.json()["id"] != first.json()["id"]
        assert other.json()["title"] == "Other"
        assert client.post(BASE + "/", json={**body, "title": "Other"}, headers=headers).json() == other.json()
    finally:
        foreign.close_all_connections()


@pytest.mark.parametrize("failure", ["product", "checkpoint"])
@pytest.mark.parametrize(
    "method,suffix",
    [
        ("get", "/{note_id}"),
        ("get", "/"),
        ("get", "/search?query=Evidence"),
        ("get", "/export"),
        ("post", "/export"),
        ("get", "/export.csv"),
        ("post", "/export.csv"),
    ],
)
def test_reads_wait_for_replacement_pair_projection(
    client, sync_service, chacha_db, monkeypatch, failure, method, suffix
):
    """Accepted history must never replace the committed body's evidence."""
    sync_service.adapters = default_sync_v2_registry()
    saved = create((client, True), content=retain_notes_provenance("Original answer", PAYLOAD))
    note_id = saved["id"]
    path = BASE + "/" + note_id
    replacement = {**PAYLOAD, "question": "Replacement question"}
    target = chacha_db.note_provenance_store if failure == "product" else sync_service.store.db
    operation = "apply_sync" if failure == "product" else "upsert_object_state"
    original = getattr(target, operation)

    def fail_second(*args, **kwargs):
        if failure == "product" or args[0].domain == "notes.provenance":
            raise RuntimeError("injected second product write or checkpoint failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(target, operation, fail_second)
    body = {
        "content": "Replacement answer",
        "knowledge_provenance": replacement,
        "expected_provenance_version": 1,
    }
    headers = {"expected-version": "1", "Idempotency-Key": "replacement"}
    failed = client.put(path, headers=headers, json=body)
    assert failed.status_code >= 400, failed.text
    committed = chacha_db.get_note_by_id(note_id)
    assert committed["version"] == (1 if failure == "product" else 2)
    assert committed["content"] == (saved["content"] if failure == "product" else "Replacement answer")
    if failure == "product":
        dataset_id = sync_service.store.list_datasets_for_user("user-1")[0].dataset_id
        accepted = sync_service.store.get_current_head(dataset_id, "notes.provenance", note_id)
        assert (accepted.object_revision, accepted.apply_status, accepted.payload) == (2, "failed", replacement)
    assert chacha_db.note_provenance_store.get(note_id)["payload"] == (PAYLOAD if failure == "product" else replacement)
    route = BASE + suffix.format(note_id=note_id)
    kwargs = {"json": {"note_ids": [note_id]}} if method == "post" else {}
    blocked = getattr(client, method)(route, **kwargs)
    assert blocked.status_code == 409, blocked.text
    assert "notes_provenance_projection_incomplete" in blocked.text
    assert "Saved evidence" not in blocked.text
    assert "Replacement question" not in blocked.text
    monkeypatch.setattr(target, operation, original)
    replay = client.put(path, headers=headers, json=body)
    assert replay.status_code == 200, replay.text
    recovered = getattr(client, method)(route, **kwargs)
    assert recovered.status_code == 200, recovered.text
    row: dict[str, Any] = (
        next(csv.DictReader(io.StringIO(recovered.text))) if suffix.endswith("csv") else recovered.json()
    )
    if "notes" in row:
        row = row["notes"][0]
    if "/export" in suffix:
        assert read_notes_provenance(row["content"]) == replacement
        assert row["content"].startswith("Replacement answer")
    else:
        assert row["content"] == "Replacement answer"
        assert row["knowledge_provenance"] == replacement
    assert int(row["version"]) == 2


@pytest.mark.parametrize("change", ["parent", "child", "tombstone"])
def test_reads_fence_pending_independent_heads_then_recover(client, sync_service, chacha_db, monkeypatch, change):
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
    from tldw_Server_API.app.core.Sync.v2.notes_provenance import NotesProvenanceMaterializer
    from tldw_Server_API.app.core.Sync.v2.server_origin import capture_server_origin_mutation

    sync_service.adapters = default_sync_v2_registry()
    sync_service.materializers["notes.provenance"] = NotesProvenanceMaterializer(chacha_db)
    saved = create((client, True), content=retain_notes_provenance("Body", PAYLOAD))
    note_id = saved["id"]
    target = chacha_db if change == "parent" else chacha_db.note_provenance_store
    method = "upsert_note_from_sync" if change == "parent" else "apply_sync"
    original = getattr(target, method)

    def fail(*args, **kwargs):
        raise RuntimeError("injected independent projection failure")

    mutation = {
        "service": sync_service,
        "user_id": "user-1",
        "domain": "notes.note" if change == "parent" else "notes.provenance",
        "operation": "tombstone" if change == "tombstone" else "upsert",
        "object_id": note_id,
        "parent_id": None if change == "parent" else note_id,
        "payload": (
            {"title": "Evidence", "content": "Old-client edit", "conversation_id": None, "message_id": None}
            if change == "parent"
            else PAYLOAD if change == "tombstone" else {**PAYLOAD, "question": "Child-only edit"}
        ),
        "source": "read-regression",
        "stable_key": change,
    }
    monkeypatch.setattr(target, method, fail)
    with pytest.raises(SyncStoreError):
        capture_server_origin_mutation(**mutation)
    for suffix in ["/" + note_id, "/", "/export", "/export.csv"]:
        blocked = client.get(BASE + suffix)
        assert blocked.status_code == 409, blocked.text
        assert "Saved evidence" not in blocked.text
    monkeypatch.setattr(target, method, original)
    capture_server_origin_mutation(**mutation)
    current = client.get(BASE + "/" + note_id)
    assert current.status_code == 200, current.text
    row = current.json()
    if change == "parent":
        assert row["content"] == "Old-client edit"
        assert row["knowledge_provenance"] == PAYLOAD
        assert (row["version"], row["knowledge_provenance_version"]) == (2, 1)
    elif change == "child":
        assert row["content"] == saved["content"]
        assert row["knowledge_provenance"]["question"] == "Child-only edit"
        assert (row["version"], row["knowledge_provenance_version"]) == (1, 2)
    else:
        assert row["knowledge_provenance_state"] == "deleted"
        assert row["knowledge_provenance"] is None
        exported = client.get(BASE + "/export").json()["notes"][0]
        assert read_notes_provenance(exported["content"]) is None


def test_reads_fence_committed_child_ahead_of_rolled_back_applied_head(client, sync_service, chacha_db, monkeypatch):
    from dataclasses import replace

    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
    from tldw_Server_API.app.core.Sync.v2.models import SyncDeviceUpsert, SyncEnvelopeCreate
    from tldw_Server_API.app.core.Sync.v2.notes_provenance import NotesProvenanceMaterializer

    sync_service.adapters = default_sync_v2_registry()
    sync_service.materializers["notes.provenance"] = NotesProvenanceMaterializer(chacha_db)
    saved = create((client, True))
    note_id = saved["id"]
    dataset_id = sync_service.store.list_datasets_for_user("user-1")[0].dataset_id
    base = sync_service.store.get_current_head(dataset_id, "notes.provenance", note_id)
    later = client.put(
        BASE + "/" + note_id,
        headers={"expected-version": "1"},
        json={"content": "Later body", "knowledge_provenance": PAYLOAD, "expected_provenance_version": 1},
    )
    assert later.status_code == 200, later.text
    sync_service.store.upsert_device(
        SyncDeviceUpsert(
            device_id="review-device",
            user_id="user-1",
            display_name="Review device",
            client_type="test",
            capabilities={
                "supported_domains": ["notes.note", "notes.provenance"],
                "supported_adapter_versions": {"notes.note": [1], "notes.provenance": [1]},
            },
        )
    )
    payload = {**PAYLOAD, "question": "Resolved question"}
    request = SyncEnvelopeCreate(
        dataset_id=dataset_id,
        device_id="review-device",
        client_envelope_id="conflict",
        domain="notes.provenance",
        operation="upsert",
        object_id=note_id,
        parent_id=note_id,
        payload=payload,
        payload_hash=notes_provenance_object_hash(payload),
        base_server_cursor=base.server_cursor,
        base_object_revision=base.object_revision,
        base_object_hash=base.payload_hash,
        object_revision=2,
    )
    pushed = sync_service.push(user_id="user-1", dataset_id=dataset_id, device_id="review-device", envelopes=[request])
    conflict_id = pushed.conflicts[0].conflict_id
    before = sync_service.store.get_current_head(dataset_id, "notes.provenance", note_id)
    original = sync_service.store.db.upsert_object_state

    def fail(*args, **kwargs):
        raise RuntimeError("injected post-product checkpoint failure")

    resolution = {
        "user_id": "user-1",
        "dataset_id": dataset_id,
        "conflict_id": conflict_id,
        "action": "overwrite",
        "resolved_by_device_id": "review-device",
        "resolution_envelope": replace(
            request,
            client_envelope_id="resolution",
            base_server_cursor=before.server_cursor,
            base_object_revision=before.object_revision,
            base_object_hash=before.payload_hash,
            object_revision=3,
        ),
    }
    monkeypatch.setattr(sync_service.store.db, "upsert_object_state", fail)
    with pytest.raises(SyncStoreError, match="notes_provenance_checkpoint_failed"):
        sync_service.resolve_conflict(**resolution)
    assert chacha_db.note_provenance_store.get(note_id)["version"] == 3
    assert sync_service.store.get_current_head(dataset_id, "notes.provenance", note_id) == before
    assert before.apply_status == "applied"
    for suffix in ["/" + note_id, "/", "/export", "/export.csv"]:
        blocked = client.get(BASE + suffix)
        assert blocked.status_code == 409, blocked.text
        assert "Saved evidence" not in blocked.text
    monkeypatch.setattr(sync_service.store.db, "upsert_object_state", original)
    assert sync_service.resolve_conflict(**resolution).status == "resolved"
    current = client.get(BASE + "/" + note_id).json()
    assert current["content"] == "Later body"
    assert current["knowledge_provenance"] == payload
    assert (current["version"], current["knowledge_provenance_version"]) == (2, 3)


@pytest.mark.parametrize("sourced", [False, True], ids=["plain", "sourced"])
@pytest.mark.parametrize("organized", [False, True], ids=["bare", "organized"])
def test_inactive_keyed_create_replays_original_ack_after_edit(client, chacha_db, monkeypatch, sourced, organized):
    from uuid import uuid4

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    body: dict[str, Any] = {"id": str(uuid4()), "title": "Original", "content": "Original body"}
    if sourced:
        body.update(knowledge_provenance=PAYLOAD, expected_provenance_version=0)
    if organized:
        body.update(keywords=["Original"], folder_paths=["Original"])
    headers = {"Idempotency-Key": "plain-or-sourced-create"}
    first = client.post(BASE + "/", json=body, headers=headers)
    assert first.status_code == 201, first.text
    immediate = client.post(BASE + "/", json=body, headers=headers)
    assert immediate.status_code == 201, immediate.text
    assert immediate.json() == first.json()
    changed = client.put(BASE + "/" + body["id"], json={"content": "Later body"}, headers={"expected-version": "1"})
    assert changed.status_code == 200, changed.text
    replay = client.post(BASE + "/", json=body, headers=headers)
    assert replay.status_code == 201, replay.text
    assert replay.json() == first.json()
    assert chacha_db.get_note_by_id(body["id"])["version"] == 2
    assert chacha_db.get_note_by_id(body["id"])["content"] == "Later body"
    assert chacha_db.count_notes() == 1
    conflict = client.post(BASE + "/", json={**body, "content": "Altered request"}, headers=headers)
    assert conflict.status_code == 409, conflict.text
    other_key = client.post(BASE + "/", json=body, headers={"Idempotency-Key": "other-create-key"})
    assert other_key.status_code == 409, other_key.text
    assert chacha_db.count_notes() == 1


def test_inactive_unkeyed_plain_create_keeps_duplicate_id_conflict(client, monkeypatch):
    from uuid import uuid4

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    body = {"id": str(uuid4()), "title": "Plain", "content": "Body"}
    assert client.post(BASE + "/", json=body).status_code == 201
    assert client.post(BASE + "/", json=body).status_code == 409


@pytest.mark.parametrize("method", ["put", "patch"])
@pytest.mark.parametrize("organized", [False, True])
def test_inactive_keyed_plain_update_replays_exact_ack(client, chacha_db, monkeypatch, method, organized):
    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    saved = client.post(BASE + "/", json={"title": "Plain", "content": "Before"}).json()
    path = BASE + "/" + saved["id"]
    body: dict[str, Any] = {"content": "Accepted"}
    if organized:
        body.update(keywords=["Accepted"], folder_paths=["Accepted"])
    headers = {"expected-version": "1", "Idempotency-Key": "plain-update"}
    first = getattr(client, method)(path, json=body, headers=headers)
    assert first.status_code == 200, first.text
    retry = getattr(client, method)(path, json=body, headers=headers)
    assert retry.status_code == 200, retry.text
    assert retry.json() == first.json()
    assert client.put(path, json={"content": "Later"}, headers={"expected-version": "2"}).status_code == 200
    assert getattr(client, method)(path, json=body, headers=headers).json() == first.json()
    assert chacha_db.get_note_by_id(saved["id"])["version"] == 3
    assert chacha_db.get_note_by_id(saved["id"])["content"] == "Later"
    assert chacha_db.count_notes() == 1
    assert getattr(client, method)(path, json={**body, "content": "Altered"}, headers=headers).status_code == 409
    assert getattr(client, method)(path, json=body, headers={**headers, "expected-version": "3"}).status_code == 409


@pytest.mark.parametrize("route", ["bulk", "import"])
def test_inactive_keyed_plain_batch_replays_exact_ack(client, chacha_db, monkeypatch, route):
    from uuid import uuid4

    monkeypatch.setattr("tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user", lambda _: None)
    row = {"id": str(uuid4()), "title": "Plain batch", "content": "Original", "keywords": ["Atomic"]}
    body = (
        {"notes": [row]}
        if route == "bulk"
        else {"duplicate_strategy": "create_copy", "items": [{"format": "json", "content": json.dumps(row)}]}
    )
    path = BASE + "/" + route
    headers = {"Idempotency-Key": "plain-batch"}
    first = client.post(path, json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["failed_count"] == 0
    retry = client.post(path, json=body, headers=headers)
    assert retry.status_code == 200, retry.text
    assert retry.json() == first.json(), retry.text
    assert chacha_db.count_notes() == 1
    changed_row = {**row, "content": "Altered request"}
    changed_body = (
        {"notes": [changed_row]}
        if route == "bulk"
        else {"duplicate_strategy": "create_copy", "items": [{"format": "json", "content": json.dumps(changed_row)}]}
    )
    conflict = client.post(path, json=changed_body, headers=headers)
    assert conflict.json()["failed_count"] == 1, conflict.text
    assert chacha_db.count_notes() == 1


def test_local_provenance_save_refuses_missing_created_id_without_committing(chacha_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
    from tldw_Server_API.app.core.Notes.provenance import save_local_note

    original = chacha_db.add_note

    def create_without_ack(**kwargs):
        original(**kwargs)
        return None

    monkeypatch.setattr(chacha_db, "add_note", create_without_ack)
    with pytest.raises(CharactersRAGDBError):
        save_local_note(
            chacha_db,
            note_id="missing-ack",
            fields={"title": "Title", "content": "Body"},
            provenance=PAYLOAD,
            expected_provenance_version=0,
        )
    assert chacha_db.get_note_by_id("missing-ack") is None


@pytest.mark.parametrize("replay", [False, True])
def test_local_provenance_save_refuses_non_object_ack_without_committing(chacha_db, replay):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError
    from tldw_Server_API.app.core.Notes.provenance import save_local_note

    def invalid_ack(_note_id, _conn):
        return "invalid acknowledgment"

    if replay:
        with chacha_db.transaction() as conn:
            chacha_db.note_provenance_store.claim_receipt("bad-ack", "same-request", conn)
            chacha_db.note_provenance_store.complete_receipt("bad-ack", "same-request", invalid_ack("unused", conn), conn)
    with pytest.raises(InputError):
        save_local_note(
            chacha_db,
            note_id="invalid-ack",
            fields={"title": "Title", "content": "Body"},
            provenance=PAYLOAD,
            expected_provenance_version=0,
            receipt_key="bad-ack",
            request_fingerprint="same-request",
            load_result=invalid_ack,
        )
    assert chacha_db.get_note_by_id("invalid-ack") is None


def test_research_placement_evidence_and_body_commit_together(client, sync_service, chacha_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha import research_quick_notes as placement
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    sync_service.adapters = default_sync_v2_registry()
    chacha_db.workspace_store.upsert_workspace("desk", "Desk")
    body = {"title": "Original", "content": "Retained", "knowledge_provenance": PAYLOAD,
            "expected_provenance_version": 0, "research_workspace_id": "desk", "research_workspace_tags": ["first"]}
    first = client.post(BASE + "/", headers={"Idempotency-Key": "create-workspace-pair"}, json=body)
    assert first.is_success, first.text
    note = first.json()
    assert note["knowledge_provenance"] == PAYLOAD and note["research_workspace_link"]["tags"] == ["first"]

    def conflict(*args, **kwargs):
        raise ConflictError("Newer shared tags")

    monkeypatch.setattr(placement.tags_store, "propagate", conflict)
    path = BASE + "/" + note["id"]
    second = client.put(path, headers={"expected-version": "1", "Idempotency-Key": "edit-workspace-pair"},
                        json={"content": "Discard", "research_workspace_id": "desk", "research_workspace_tags": ["later"],
                              "expected_workspace_link_version": 1, "expected_provenance_version": 1,
                              "knowledge_provenance": {"origin": "reviewed_sources"}})
    assert second.status_code == 409, second.text
    current = client.get(path).raise_for_status().json()
    assert current["content"] == "Retained" and current["version"] == 1 and current["knowledge_provenance"] == PAYLOAD
