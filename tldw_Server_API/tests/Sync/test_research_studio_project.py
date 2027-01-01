"""Owner-only project creation publishes exactly one complete workspace revision."""

import json
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import research_studio_exchange as studio
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library
from tldw_Server_API.tests.Sync.test_research_studio_file_exchange import NATIVE
from tldw_Server_API.tests.Sync.test_research_studio_file_exchange import http as http

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

DECK = {"title": "Trip 🪨", "slides": [{"content": "A", "speaker_notes": "B"}]}
FILE = "Presentation.json"


def test_owner_can_start_and_revise_a_project_with_no_incomplete_card(http):
    key = str(uuid4())
    path = f"{NATIVE}/{key}/file"
    fresh = path + "?version=0&filename=Presentation.json"
    data = json.dumps(DECK).encode()
    for bad in (
        b"{}",
        b"broken",
        json.dumps({**DECK, "title": " "}).encode(),
        json.dumps({**DECK, "title": "X" * 1025}).encode(),
    ):
        assert http.put(fresh, content=bad).status_code == 422
    assert http.put(fresh.replace(key, "bad"), content=data).status_code == 422
    assert http.put(fresh.replace(".json", ".pdf"), content=b"%PDF-1.4").status_code == 422
    assert http.put(fresh.replace("/real/", "/absent/"), content=data).status_code == 404
    assert http.get(NATIVE).json() == []
    saved = http.put(fresh, content=data)
    assert saved.status_code == 200, saved.text
    item = saved.json()
    assert item["version"] == 1 and item["id"] == key and item["title"] == DECK["title"]
    assert item["artifact_type"] == "slides" and item["status"] == "completed"
    assert item["version_metadata"]["studioFile"]["display_name"] == FILE
    assert http.put(fresh, content=data).status_code == 409
    assert http.get(path + "?version=1").content == data
    changed = json.dumps({**DECK, "title": "Edited"}).encode()
    assert http.put(fresh.replace("version=0", "version=1"), content=changed).json()["version"] == 2
    assert http.put(fresh.replace("version=0", "version=1"), content=data).status_code == 409
    assert http.get(path + "?version=2").json() == {**json.loads(changed), "history": {"versions": [DECK]}}
    assert len(http.get(NATIVE).json()) == 1


def test_failed_project_install_rolls_back_native_card_and_first_version(library, monkeypatch):
    db, _, _ = library

    def fail(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(studio.transfer, "install", fail)
    uid = str(uuid4())
    with pytest.raises(RuntimeError, match="disk full"):
        studio.save_native_file(db, "real", uid, 0, FILE, json.dumps(DECK).encode())
    assert db.workspace_store.list_workspace_artifacts("real") == []
    assert not db.workspace_store.list_workspace_artifact_versions("real", uid)


def test_project_creation_cannot_retarget_an_existing_artifact(library):
    db, _, _ = library
    uid = str(uuid4())
    db.workspace_store.upsert_workspace("other", "Other")
    saved = db.workspace_store.add_workspace_artifact(
        "other", {"id": uid, "artifact_type": "summary", "status": "completed", "title": "Private"}
    )
    with pytest.raises(BookmarkConflict):
        studio.save_native_file(db, "real", uid, 0, FILE, json.dumps(DECK).encode())
    assert db.workspace_store.get_workspace_artifact("other", uid) == saved
    assert db.workspace_store.list_workspace_artifacts("real") == []
    with pytest.raises(BookmarkSelectionError):
        studio.save_native_file(db, "missing", str(uuid4()), 0, FILE, json.dumps(DECK).encode())


def test_workspace_slide_edit_clears_verification_for_previous_text(http):
    row = {
        "id": "generated",
        "artifact_type": "slides",
        "title": "Report",
        "content": "My own accompanying note",
        "status": "completed",
        "version_metadata": {
            "workspaceClient": {
                "schemaVersion": 1,
                "id": "generated",
                "data": {"claimVerification": {"verdict": "verified"}, "sourceCount": 4},
            },
        },
        "producer_metadata": {
            "producerType": "research_workspace_claim_verification",
            "claimsVerificationVerdict": "verified",
        },
    }
    assert http.post(NATIVE, json=row).is_success
    saved = http.put(NATIVE + "/generated/file?version=1&filename=Trip.json", content=json.dumps(DECK).encode())
    assert saved.is_success
    edit = saved.json()
    assert edit["content"] == row["content"]
    assert edit["version_metadata"]["workspaceClient"]["data"] == {"sourceCount": 4}
    assert edit["producer_metadata"] == {}


def test_check_history_prefix_and_restore_without_losing_intervening_versions(http):
    path = f"{NATIVE}/{uuid4()}/file"

    def write(version, deck):
        return http.put(path, params={"version": version, "filename": FILE}, content=json.dumps(deck).encode())

    def load(version):
        return http.get(path, params={"version": version}).raise_for_status()

    assert write(0, DECK).status_code == 200
    second = dict(DECK, title="Edited")
    assert write(1, second).status_code == 200
    assert load(2).json() == dict(second, history={"versions": [DECK]})
    third = dict(DECK, title="Latest")
    submitted = dict(third, history={"versions": [DECK, second]})
    assert write(2, submitted).status_code == 200
    assert load(3).content == json.dumps(submitted).encode()
    # A stale restore or an attempt to forge the prefix cannot mutate the card.
    assert write(2, DECK).status_code == 409
    for bad in ([second], [third, second, DECK], [dict(DECK, history={})], []):
        assert write(3, dict(DECK, history={"versions": bad})).status_code == 422
    assert http.put(path + "?version=3&filename=deck.pdf", content=b"%PDF-1.4").status_code == 422
    assert load(3).json() == submitted
    assert write(3, DECK).status_code == 200
    restored = dict(DECK, history={"versions": [DECK, second, third]})
    assert load(4).json() == restored
    assert write(4, DECK).status_code == 200
    assert load(5).json() == restored
    assert len(http.get(NATIVE).json()) == 1
