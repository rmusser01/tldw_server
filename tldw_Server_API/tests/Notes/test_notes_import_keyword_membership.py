"""Real Notes JSON import/export routes distinguish omitted and explicit keyword membership."""

import json

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Notes import test_notes_provenance_api as fixtures

api = fixtures.api
chacha_db = fixtures.chacha_db
client = fixtures.client
sync_service = fixtures.sync_service

BASE = "/api/v1/notes"


def _create(client: TestClient, title: str, keywords: list[str]) -> str:
    response = client.post(f"{BASE}/", json={"title": title, "content": "Body", "keywords": keywords})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _keywords(db: CharactersRAGDB, note_id: str) -> set[str]:
    return {row["keyword"] for row in db.get_keywords_for_note(note_id)}


def _overwrite(client: TestClient, content: str, *, key: str | None = None):
    return client.post(
        f"{BASE}/import",
        headers={"Idempotency-Key": key} if key else {},
        json={"duplicate_strategy": "overwrite", "items": [{"format": "json", "content": content}]},
    )


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_default_export_overwrite_preserves_tagged_and_untagged_notes(api, chacha_db, sync_service, method):
    client, active = api
    tagged = _create(client, "Tagged", ["Alpha", "Beta"])
    untagged = _create(client, "Untagged", [])
    exported = client.request(
        method, f"{BASE}/export", **({"json": {"note_ids": [tagged, untagged]}} if method == "POST" else {})
    )
    assert exported.status_code == 200, exported.text
    assert {row["id"]: row.get("keywords") for row in exported.json()["notes"]} == {tagged: None, untagged: None}

    if active:
        dataset = sync_service.profile(user_id="user-1").active_dataset_id
        before = sync_service.store.list_envelopes_after(dataset, 0, domains=["notes.keyword_link"])
    imported = _overwrite(client, exported.text)

    assert imported.status_code == 200, imported.text
    assert (imported.json()["updated_count"], imported.json()["failed_count"]) == (2, 0)
    assert _keywords(chacha_db, tagged) == {"Alpha", "Beta"}
    assert _keywords(chacha_db, untagged) == set()
    if active:
        assert sync_service.store.list_envelopes_after(dataset, 0, domains=["notes.keyword_link"]) == before


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, {"Keep"}),
        ({"keywords": None}, {"Keep"}),
        ({"metadata": {"keywords": None}}, {"Keep"}),
        ({"metadata": {"keywords": ["Historical"]}}, {"Historical"}),
        ({"keywords": None, "metadata": {"keywords": [{"keyword": "Historical"}]}}, {"Historical"}),
        ({"keywords": None, "metadata": {"keywords": []}}, set()),
        ({"keywords": [], "metadata": {"keywords": ["Historical"]}}, set()),
        ({"keywords": ["Current"], "metadata": {"keywords": ["Historical"]}}, {"Current"}),
    ],
    ids=[
        "omitted",
        "null",
        "legacy-null",
        "legacy-list",
        "null-with-legacy-list",
        "null-with-legacy-empty",
        "clear",
        "replace",
    ],
)
def test_overwrite_chooses_first_explicit_keyword_representation(api, chacha_db, fields, expected):
    client, _ = api
    note_id = _create(client, "Original", ["Keep"])
    row = {"id": note_id, "title": "Edited", "content": "Changed", **fields}
    result = _overwrite(client, json.dumps({"results": [row]}))
    assert result.status_code == 200, result.text
    assert result.json()["updated_count"] == 1
    assert chacha_db.get_note_by_id(note_id)["title"] == "Edited"
    assert _keywords(chacha_db, note_id) == expected


def test_ready_sync_replays_unspecified_membership_and_rejects_reusing_its_key_to_clear(client, chacha_db):
    note_id = _create(client, "Original", ["Keep"])
    row = {"id": note_id, "title": "Edited", "content": "Changed"}
    key = "same-omitted-membership"
    first = _overwrite(client, json.dumps({**row, "keywords": None}), key=key)
    assert first.status_code == 200, first.text
    version = chacha_db.get_note_by_id(note_id)["version"]

    replay = _overwrite(client, json.dumps(row), key=key)
    assert replay.status_code == 200, replay.text
    conflict = _overwrite(client, json.dumps({**row, "keywords": []}), key=key)
    assert conflict.status_code == 409, conflict.text
    assert chacha_db.get_note_by_id(note_id)["version"] == version
    assert _keywords(chacha_db, note_id) == {"Keep"}


def test_export_with_keywords_restores_explicit_membership(api, chacha_db):
    client, _ = api
    tagged = _create(client, "Tagged", ["Alpha"])
    untagged = _create(client, "Untagged", [])
    exported = client.get(f"{BASE}/export", params={"include_keywords": True})
    assert exported.status_code == 200, exported.text
    assert {row["id"]: [kw["keyword"] for kw in row["keywords"]] for row in exported.json()["notes"]} == {
        tagged: ["Alpha"],
        untagged: [],
    }
    for note_id in (tagged, untagged):
        edited = client.patch(
            f"{BASE}/{note_id}",
            headers={"Expected-Version": str(chacha_db.get_note_by_id(note_id)["version"])},
            json={"keywords": ["Later"]},
        )
        assert edited.status_code == 200, edited.text

    imported = _overwrite(client, exported.text)
    assert imported.status_code == 200, imported.text
    assert imported.json()["updated_count"] == 2
    assert _keywords(chacha_db, tagged) == {"Alpha"}
    assert _keywords(chacha_db, untagged) == set()
