"""Mounted Notes creation contracts with local storage and server-origin Sync."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import notes as endpoint
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.app.core.Sync.v2.factory import default_sync_v2_registry
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.tests.Notes import test_notes_organization_sync_api as organization
from tldw_Server_API.tests.Notes.test_notes_provenance_api import PAYLOAD

client = organization.client
chacha_db = organization.chacha_db
sync_service = organization.sync_service
BASE = "/api/v1/notes"


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("deleted", [False, True])
def test_second_create_preserves_first_note_and_bulk_siblings(
    client: TestClient, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, active: bool, deleted: bool
) -> None:
    if not active:
        monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: None)
    original = {"id": str(uuid4()), "title": "First", "content": "Keep"}
    assert client.post(BASE + "/", json=original).status_code == 201
    if deleted:
        assert client.delete(BASE + "/" + original["id"], headers={"Expected-Version": "1"}).status_code == 204
    before = chacha_db.get_note_by_id(original["id"], include_deleted=True)
    duplicate = {**original, "title": "Second", "content": "Losing"}
    conflict = client.post(BASE + "/", json=duplicate)
    assert conflict.status_code == 409, conflict.text
    bulk = client.post(BASE + "/bulk", json={"notes": [duplicate, {"title": "Sibling", "content": "Save"}]})
    assert bulk.status_code == 207, bulk.text
    assert [item["success"] for item in bulk.json()["results"]] == [False, True]
    assert chacha_db.get_note_by_id(original["id"], include_deleted=True) == before


@pytest.mark.parametrize("deleted", [False, True])
def test_sync_create_protects_local_note_predating_journal(
    client: TestClient, chacha_db: CharactersRAGDB, deleted: bool
) -> None:
    key = str(uuid4())
    chacha_db.add_note(title="Original", content="Kept", note_id=key)
    if deleted:
        chacha_db.soft_delete_note(key, expected_version=1)
    before = chacha_db.get_note_by_id(key, include_deleted=True)
    response = client.post(
        BASE + "/", json={"id": key, "title": "New", "content": "Replacement", "keywords": ["Other"]}
    )
    assert response.status_code == 409, response.text
    assert chacha_db.get_note_by_id(key, include_deleted=True) == before
    assert not chacha_db.get_keywords_for_note(key)


@pytest.mark.parametrize("mode", ["local", "plain", "organized"])
def test_independent_create_requests_choose_one_winner(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    if mode == "local":
        monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: None)
        target, method = endpoint, "save_local_note"
    else:
        target, method = sync_service.store, "insert_envelopes_atomic" if mode == "organized" else "insert_envelope"
    original = getattr(target, method)
    gate = Barrier(2, timeout=15)

    def together(*args, **kwargs):
        gate.wait()
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, together)
    note_id = str(uuid4())

    def submit(body: str):
        payload = {"id": note_id, "title": body, "content": body}
        if mode == "organized":
            payload["keywords"] = [body]
        return client.post(BASE + "/", json=payload)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(submit, ["One", "Two"]))
    assert sorted(r.status_code for r in responses) == [201, 409], [r.text for r in responses]
    winner = next(r.json()["content"] for r in responses if r.status_code == 201)
    saved = chacha_db.get_note_by_id(note_id)
    assert (saved["content"], saved["version"]) == (winner, 1)
    if mode == "organized":
        assert [k["keyword"] for k in chacha_db.get_keywords_for_note(note_id)] == [winner]


@pytest.mark.parametrize("organized_first", [False, True])
def test_bulk_key_matches_request_shape_and_replays_after_deletion(
    client: TestClient, chacha_db: CharactersRAGDB, organized_first: bool
) -> None:
    plain = {"title": "First", "content": "Original"}
    organized = {**plain, "keywords": ["Topic"]}
    first, changed = (organized, plain) if organized_first else (plain, organized)
    headers = {"Idempotency-Key": "bulk-replay-contract"}

    def submit(item):
        return client.post(BASE + "/bulk", headers=headers, json={"notes": [item]})

    acknowledged = submit(first)
    assert acknowledged.status_code == 200, acknowledged.text
    note_id = acknowledged.json()["results"][0]["note"]["id"]
    conflict = submit({**changed, "id": str(uuid4())})
    assert conflict.status_code == 207, conflict.text
    assert conflict.json()["failed_count"] == 1
    assert chacha_db.count_notes() == 1
    assert client.delete(BASE + "/" + note_id, headers={"Expected-Version": "1"}).status_code == 204
    replay = submit(first)
    assert replay.status_code == 200, replay.text
    assert replay.json() == acknowledged.json()
    assert chacha_db.get_note_by_id(note_id) is None


@pytest.mark.parametrize(
    "fields", [{}, {"keywords": ["Topic"]}, {"knowledge_provenance": PAYLOAD, "expected_provenance_version": 0}]
)
def test_local_winner_after_journal_admission_is_preserved(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    monkeypatch: pytest.MonkeyPatch,
    fields: dict,
) -> None:
    sync_service.adapters = default_sync_v2_registry()
    key = str(uuid4())
    method = "insert_envelopes_atomic" if fields else "insert_envelope"
    append = getattr(sync_service.store, method)

    def insert_then_compete(*args, **kwargs):
        result = append(*args, **kwargs)
        chacha_db.add_note(title="Local", content="Keep", note_id=key)
        return result

    monkeypatch.setattr(sync_service.store, method, insert_then_compete)
    response = client.post(BASE + "/", json={"id": key, "title": "Sync", "content": "Losing", **fields})
    assert response.status_code == 409, response.text
    assert chacha_db.get_note_by_id(key)["content"] == "Keep"
    assert not chacha_db.get_keywords_for_note(key)
    assert chacha_db.note_provenance_store.get(key) is None
    dataset = sync_service.profile(user_id="user-1").active_dataset_id
    head = sync_service.store.get_current_head(dataset, "notes.note", key)
    assert (head.apply_status, head.apply_error_code) == ("conflict", "notes_note_already_exists")
