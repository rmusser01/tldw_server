"""Notes responses and topic notifications follow successfully committed changes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import notes
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.Notes_NEW.integration.test_notes_pins import notes_client as notes_client
from tldw_Server_API.tests.Notes_NEW.integration.test_notes_pins import notes_db as notes_db

pytestmark = pytest.mark.integration
ROOT = "/api/v1/notes/"
MonitorCapture = tuple[str, list[tuple[str, str, dict]], Mock]


@pytest.mark.parametrize("linked", [False, True])
def test_restored_note_retains_links_and_organization(
    notes_client: TestClient, notes_db: CharactersRAGDB, linked: bool
) -> None:
    conversation = message = None
    if linked:
        card = notes_db.add_character_card({"name": "Restored"})
        conversation = notes_db.add_conversation({"character_id": card, "title": "Thread"})
        message = notes_db.add_message({"conversation_id": conversation, "sender": "user", "content": "Question"})
    response = notes_client.post(
        ROOT,
        json={
            "title": "Reference",
            "content": "Details",
            "conversation_id": conversation,
            "message_id": message,
            "keywords": ["topic"],
            "folder_paths": ["Research"],
        },
    )
    assert response.status_code == 201, response.text  # nosec B101
    path = ROOT + response.json()["id"]
    before = notes_client.get(path).json()
    deleted = notes_client.delete(path, headers={"expected-version": str(before["version"])})
    assert deleted.status_code == 204, deleted.text  # nosec B101
    restored = notes_client.post(path + "/restore", params={"expected_version": before["version"] + 1})
    assert restored.status_code == 200, restored.text  # nosec B101
    after = notes_client.get(path).json()
    for row in (before, restored.json(), after):
        assert row["conversation_id"] == conversation and row["message_id"] == message  # nosec B101
        assert [kw["keyword"] for kw in row["keywords"]] == ["topic"]  # nosec B101
        assert [folder["path"] for folder in row["folders"]] == ["Research"]  # nosec B101
    assert after["version"] == restored.json()["version"] == before["version"] + 2  # nosec B101


@pytest.fixture
def monitored(notes_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> MonitorCapture:
    note_id = notes_db.add_note(title="Before", content="Original")
    observed = []

    def schedule(**kwargs: str) -> None:
        row = notes_db.get_note_by_id(note_id)
        observed.append((row["title"], row["content"], kwargs))

    monitor = SimpleNamespace(schedule_evaluate_and_alert=schedule)
    monkeypatch.setattr(notes, "get_topic_monitoring_service", lambda: monitor)
    activity = Mock()
    monkeypatch.setattr(notes, "record_note_updated", activity)
    return note_id, observed, activity


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_topic_monitor_sees_saved_fields_once(
    notes_client: TestClient, notes_db: CharactersRAGDB, monitored: MonitorCapture, method: str
) -> None:
    note_id, observed, activity = monitored
    changes = {"title": "  After  ", "content": "  Revised  "}
    response = notes_client.request(
        method, ROOT + note_id, json=changes, headers={"expected-version": "1"} if method == "PUT" else {}
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["version"] == 2  # nosec B101
    expected = [
        (
            "After",
            "  Revised  ",
            {
                "text": text,
                "source": "notes.update",
                "source_id": note_id,
                "user_id": notes_db.client_id,
                "scope_type": "user",
                "scope_id": notes_db.client_id,
            },
        )
        for text in ("After", "  Revised  ")
    ]
    assert observed == expected  # nosec B101
    assert activity.call_args.kwargs["action"] == ("update" if method == "PUT" else "patch")  # nosec B101
    assert activity.call_args.kwargs["patch"] == changes  # nosec B101


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_topic_monitor_skips_unchanged_text_and_keyword_only_edits(
    notes_client: TestClient, monitored: MonitorCapture, method: str
) -> None:
    note_id, observed, _ = monitored
    version = 1
    for update in (
        {"title": "Before", "content": "Original"},
        {"keywords": ["topic"]},
        {"title": "Before", "content": "Changed"},
    ):
        response = notes_client.request(method, ROOT + note_id, json=update, headers={"expected-version": str(version)})
        assert response.status_code == 200, response.text  # nosec B101
        version = response.json()["version"]
    assert [call["text"] for _, _, call in observed] == ["Changed"]  # nosec B101


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
@pytest.mark.parametrize(("failure", "status"), [("stale", 409), ("unsupported", 409), ("write", 500)])
def test_rejected_save_never_schedules_topic_monitor(
    notes_client: TestClient,
    notes_db: CharactersRAGDB,
    monitored: MonitorCapture,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    failure: str,
    status: int,
) -> None:
    note_id, observed, activity = monitored
    if failure == "unsupported":
        monkeypatch.setattr(notes, "_active_notes_sync_service", lambda user: object())
        unsupported = notes.SyncServerOriginMutationNotSupportedError(
            SimpleNamespace(dataset_id="dataset"), "notes.note"
        )
        monkeypatch.setattr(notes, "capture_server_origin_mutation", Mock(side_effect=unsupported))
    elif failure == "write":
        monkeypatch.setattr(notes_db, "update_note", Mock(side_effect=CharactersRAGDBError("storage unavailable")))
    response = notes_client.request(
        method,
        ROOT + note_id,
        json={"content": "Never saved"},
        headers={"expected-version": "8" if failure == "stale" else "1"},
    )
    assert response.status_code == status, response.text  # nosec B101
    assert notes_db.get_note_by_id(note_id)["content"] == "Original"  # nosec B101
    assert not observed  # nosec B101
    activity.assert_not_called()


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_replayed_receipt_does_not_reissue_topic_alert(
    notes_client: TestClient, monitored: MonitorCapture, method: str
) -> None:
    note_id, observed, _ = monitored
    for _attempt in range(2):
        response = notes_client.request(
            method,
            ROOT + note_id,
            json={"content": "Saved"},
            headers={"expected-version": "1", "Idempotency-Key": "note-save"},
        )
        assert response.status_code == 200, response.text  # nosec B101
        assert response.json()["version"] == 2  # nosec B101
    assert [call["text"] for _, _, call in observed] == ["Saved"]  # nosec B101


def test_missing_put_version_does_not_monitor(notes_client: TestClient, monitored: MonitorCapture) -> None:
    note_id, observed, _ = monitored
    response = notes_client.put(ROOT + note_id, json={"title": "Missing"})
    assert response.status_code == 422  # nosec B101
    assert not observed  # nosec B101


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_monitor_outage_does_not_fail_the_save(
    notes_client: TestClient,
    notes_db: CharactersRAGDB,
    monitored: MonitorCapture,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    note_id, _, _ = monitored
    schedule = Mock(side_effect=RuntimeError("monitor unavailable"))
    monkeypatch.setattr(notes.get_topic_monitoring_service(), "schedule_evaluate_and_alert", schedule)
    response = notes_client.request(
        method, ROOT + note_id, json={"content": "Saved"}, headers={"expected-version": "1"}
    )
    assert response.status_code == 200, response.text  # nosec B101
    schedule.assert_called_once()
    assert notes_db.get_note_by_id(note_id)["content"] == "Saved"  # nosec B101


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_monitor_does_not_evaluate_a_later_writers_text(
    notes_client: TestClient,
    notes_db: CharactersRAGDB,
    monitored: MonitorCapture,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    note_id, observed, _ = monitored
    save = notes_db.update_note

    def interleaved_save(**kwargs) -> bool | None:
        result = save(**kwargs)
        save(note_id, {"content": "Other writer"}, expected_version=2)
        return result

    monkeypatch.setattr(notes_db, "update_note", interleaved_save)
    response = notes_client.request(
        method, ROOT + note_id, json={"content": "First writer"}, headers={"expected-version": "1"}
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert notes_db.get_note_by_id(note_id)["content"] == "Other writer"  # nosec B101
    assert not observed  # nosec B101


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_failed_title_notification_does_not_skip_saved_content(
    notes_client: TestClient,
    monitored: MonitorCapture,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """A scheduling error for one changed field must not suppress the other."""
    note_id, observed, _ = monitored
    monitor = notes.get_topic_monitoring_service()
    schedule = monitor.schedule_evaluate_and_alert

    def fail_title(**kwargs: str) -> None:
        if kwargs["text"] == "After":
            raise RuntimeError("title scheduling failed")
        schedule(**kwargs)

    monkeypatch.setattr(monitor, "schedule_evaluate_and_alert", fail_title)
    response = notes_client.request(
        method, ROOT + note_id, json={"title": "After", "content": "Revised"}, headers={"expected-version": "1"}
    )
    assert response.status_code == 200, response.text  # nosec B101
    saved = [(title, body, call["text"]) for title, body, call in observed]
    assert saved == [("After", "Revised", "Revised")]  # nosec B101
