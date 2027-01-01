"""Storage and HTTP regressions for atomic character chat writes."""

import pytest

from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
    create_character_conversation,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_chat import start_new_chat_session
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

pytestmark = pytest.mark.integration


def test_failed_greeting_rolls_back_chat_and_returns_no_history(character_db, monkeypatch):
    character_id = character_db.add_character_card({"name": "Ari", "first_message": "Hello"})

    def fail_seed(data, *, conn):
        assert conn is not None and data["content"] == "Hello"
        raise InputError("Greeting write failed")

    monkeypatch.setattr(character_db, "add_message", fail_seed)
    chat_id, _, history, _ = start_new_chat_session(character_db, character_id, "Sam")

    assert chat_id is None
    assert character_db.get_conversations_for_character(character_id) == []
    assert history == []


@pytest.mark.parametrize(
    ("strategy", "index", "template", "display"),
    [
        ("default", None, "{{char}} welcomes {{user}}", "Ari welcomes Sam"),
        ("alternate_index", 1, "Hello {{user}}, from {{char}}", "Hello Sam, from Ari"),
        ("alternate_index", 0, "", ""),
    ],
)
def test_session_history_matches_the_committed_greeting(character_db, strategy, index, template, display):
    character_id = character_db.add_character_card(
        {
            "name": "Ari",
            "first_message": "{{char}} welcomes {{user}}",
            "alternate_greetings": ["", "Hello {{user}}, from {{char}}"],
        }
    )
    chat_id, _, history, _ = start_new_chat_session(
        character_db, character_id, "Sam", greeting_strategy=strategy, alternate_index=index
    )

    assert chat_id
    stored = character_db.get_messages_for_conversation(chat_id)
    assert [row["content"] for row in stored] == ([template] if template else [])
    assert history == ([(None, display)] if display else [])


@pytest.fixture
def editable_message(character_db):
    character_id = character_db.add_character_card({"name": "Editor"})
    message_id = "documented-turn"
    create_character_conversation(
        character_db,
        conversation_data={
            "character_id": character_id,
            "client_id": str(character_db.client_id),
            "title": "Edit session",
        },
        provider="local-llm",
        model="local-test",
        initial_messages=[
            {
                "id": message_id,
                "sender": "user",
                "content": "Original",
                "extra_metadata": {"annotation": "keep"},
            }
        ],
    )
    return message_id


@pytest.mark.parametrize("stale_edit", [{"pinned": False}, {"content": "stale"}])
def test_pin_only_edit_rejects_other_writers_using_the_same_version(
    test_client, auth_headers, character_db, editable_message, stale_edit
):
    url = f"/api/v1/messages/{editable_message}"
    params = {"expected_version": 1}
    accepted = test_client.put(url, params=params, headers=auth_headers, json={"pinned": True})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["version"] == 2

    stale = test_client.put(url, params=params, headers=auth_headers, json=stale_edit)
    assert stale.status_code == 409, stale.text
    message = character_db.get_message_by_id(editable_message)
    assert (message["version"], message["content"]) == (2, "Original")
    assert character_db.get_message_metadata(editable_message)["extra"] == {
        "pinned": True,
        "annotation": "keep",
    }


def test_metadata_failure_rolls_back_content_pin_and_version(
    test_client, auth_headers, character_db, editable_message, monkeypatch
):
    def fail_metadata(*args, **kwargs):
        raise InputError("Metadata write failed")

    monkeypatch.setattr(character_db, "set_message_metadata_extra", fail_metadata)
    response = test_client.put(
        f"/api/v1/messages/{editable_message}",
        params={"expected_version": 1},
        headers=auth_headers,
        json={"pinned": True, "content": "Changed"},
    )
    assert response.status_code == 400, response.text
    message = character_db.get_message_by_id(editable_message)
    assert (message["version"], message["content"]) == (1, "Original")
    assert character_db.get_message_metadata(editable_message)["extra"] == {"annotation": "keep"}
