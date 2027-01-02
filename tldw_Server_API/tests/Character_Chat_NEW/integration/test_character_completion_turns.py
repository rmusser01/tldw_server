"""Atomic character completions, including answers consisting only of tool calls."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Character_Chat.modules.character_chat import post_message_to_conversation
from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, InputError
from tldw_Server_API.tests.Character_Chat_NEW.integration.character_completion_fixtures import (
    character_db as character_db,
)
from tldw_Server_API.tests.Character_Chat_NEW.integration.character_completion_fixtures import (
    create_character_chat,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("failure", ["assistant", "metadata_false", "metadata_error"])
def test_complete_v2_rolls_back_then_publishes_one_tool_turn(
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A failed turn has no durable messages or enrichment, and can be retried."""
    chat_id = create_character_chat(test_client, auth_headers)
    url = f"/api/v1/chats/{chat_id}/complete-v2"
    body = {"provider": "llama", "model": "tool-fixture", "append_user_message": "Find this", "save_to_db": True}
    calls = [{"id": "call_1", "type": "function", "function": {"name": "find", "arguments": "{}"}}]
    store = character_db.message_store
    before = store.get_messages_for_conversation(chat_id)
    observed = []

    def provider(**kwargs: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": None, "tool_calls": calls}}]}

    def on_tag(db: CharactersRAGDB, conversation_id: str, *, owner_user_id: int) -> None:
        assert not db.get_connection().in_transaction
        messages = db.message_store.get_messages_for_conversation(conversation_id)
        observed.append((owner_user_id, len(messages), db.message_store.get_message_metadata(messages[-1]["id"])))

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.conversation_enrichment.schedule_auto_tagging", on_tag)
    unsaved = test_client.post(url, headers=auth_headers, json={**body, "save_to_db": False})
    assert unsaved.status_code == 200, unsaved.text
    assert unsaved.json()["saved"] is False
    assert store.get_messages_for_conversation(chat_id) == before
    assert observed == []

    insert = store.add_message

    def fail_assistant(data: dict[str, Any], **kwargs: Any) -> str | None:
        if data["sender"] == "user":
            return insert(data, **kwargs)
        return None

    def fail_metadata(*args: Any, **kwargs: Any) -> bool:
        if failure == "metadata_error":
            raise CharactersRAGDBError("Injected failure")
        return False

    target_attr, target_fn = (
        ("add_message", fail_assistant) if failure == "assistant" else ("add_message_metadata", fail_metadata)
    )
    with monkeypatch.context() as patch:
        patch.setattr(store, target_attr, target_fn)
        failed = test_client.post(url, headers=auth_headers, json=body)
        assert failed.status_code == 500, failed.text
        assert store.get_messages_for_conversation(chat_id) == before
        assert observed == []

    retry = test_client.post(url, headers=auth_headers, json=body)
    assert retry.status_code == 200, retry.text
    result = retry.json()
    assert result["saved"] is True
    user, assistant = store.get_messages_for_conversation(chat_id)[len(before) :]
    assert user["id"] == result["user_message_id"] == assistant["parent_message_id"]
    assert assistant["id"] == result["assistant_message_id"]
    metadata = store.get_message_metadata(assistant["id"])
    assert metadata["tool_calls"] == calls
    assert metadata["extra"]["speaker_character_id"] == result["character_id"]
    assert metadata["extra"]["speaker_character_name"] == "Vision Character"
    assert observed == [(1, len(before) + 2, metadata)]


def test_saved_completion_survives_invalid_stored_memory_interval(
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid optional setting must not invite a retry of a committed turn."""
    chat_id = create_character_chat(test_client, auth_headers)
    character_db.upsert_conversation_settings(
        chat_id, {"characterMemoryExtraction": {"enabled": True, "intervalMessages": "invalid"}}
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "Answer"}}]},
    )
    store = character_db.message_store
    before = store.get_messages_for_conversation(chat_id)
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={"provider": "llama", "model": "fixture", "append_user_message": "Ask", "save_to_db": True},
    )
    user, assistant = store.get_messages_for_conversation(chat_id)[len(before) :]
    assert response.status_code == 200, response.text
    assert response.json()["user_message_id"] == user["id"]
    assert response.json()["assistant_message_id"] == assistant["id"]


def test_completion_is_refused_when_the_chat_moves_to_a_workspace_meanwhile(
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reply takes a while, so ownership and scope are checked again under the lock."""
    chat_id = create_character_chat(test_client, auth_headers)
    character_db.workspace_store.upsert_workspace("fixture", "Fixture")
    store = character_db.message_store
    before = store.get_messages_for_conversation(chat_id)

    def provider(**kwargs: Any) -> dict[str, Any]:
        with character_db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET scope_type = 'workspace', workspace_id = 'fixture' WHERE id = ?", (chat_id,)
            )
        return {"choices": [{"message": {"content": "Answer"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={"provider": "llama", "model": "fixture", "append_user_message": "Ask", "save_to_db": True},
    )
    assert response.status_code == 404, response.text
    assert store.get_messages_for_conversation(chat_id) == before


@pytest.mark.parametrize("error", [InputError("refused"), PublicationControlError()])
def test_saved_completion_survives_a_refused_metadata_update(
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    """An error after the commit would invite a retry that saves the turn twice."""
    chat_id = create_character_chat(test_client, auth_headers)
    store = character_db.message_store
    before = len(store.get_messages_for_conversation(chat_id))
    attempts = []

    def refuse(*args: Any, **kwargs: Any) -> bool:
        attempts.append(args)
        raise error

    monkeypatch.setattr(character_db.conversation_store, "update_conversation", refuse)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "Answer"}}]},
    )
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={"provider": "llama", "model": "fixture", "append_user_message": "Ask", "save_to_db": True},
    )
    assert attempts
    assert response.status_code == 200, response.text
    assert len(store.get_messages_for_conversation(chat_id)) == before + 2


def test_a_post_without_a_caller_transaction_keeps_its_files(
    test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB
) -> None:
    """A files-only message is valid, so its files must reach the database."""
    chat_id = create_character_chat(test_client, auth_headers)
    message_id = post_message_to_conversation(
        character_db, chat_id, "Vision Character", "", True,
        original_files=[{"display_name": "a.txt", "mime_type": "text/plain", "data": b"note"}],
    )
    with character_db.transaction() as conn:
        row = conn.execute(
            "SELECT display_name, size_bytes FROM message_files WHERE message_id = ?", (message_id,)
        ).fetchone()
    assert (row["display_name"], row["size_bytes"]) == ("a.txt", 4)
