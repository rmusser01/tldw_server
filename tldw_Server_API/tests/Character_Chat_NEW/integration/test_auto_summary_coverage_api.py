"""Check summary coverage at preparation and live completion boundaries."""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def summary_chat(test_client, character_db):
    """Enable summaries on a 50-turn chat owned by the test client."""
    character_id = character_db.add_character_card({"name": "Summary Coverage"})
    chat_id = character_db.add_conversation({"character_id": character_id, "title": "Summary overflow"})
    contents = [f"turn-{n}" for n in range(50)]
    contents[24] = "first-overflow-marker"
    ids = [
        character_db.add_message(
            {
                "conversation_id": chat_id,
                "sender": "assistant" if n % 2 else "user",
                "content": content,
            }
        )
        for n, content in enumerate(contents)
    ]
    character_db.upsert_conversation_settings(
        chat_id,
        {
            "schemaVersion": 2,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "autoSummaryEnabled": True,
            "autoSummaryThresholdMessages": 12,
            "autoSummaryWindowMessages": 10,
        },
    )
    return chat_id, contents, ids


@pytest.fixture
def chat_calls(monkeypatch):
    """Capture provider input while the mounted completion route runs."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    def capture_chat(api_endpoint, messages_payload, **kwargs):
        calls.append(messages_payload)
        return {"choices": [{"message": {"content": "fresh-reply"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", capture_chat)
    return calls


def test_capped_summary_preserves_overflow_across_turns(
    test_client, character_db, auth_headers, chat_calls, summary_chat
):
    chat_id, contents, ids = summary_chat
    url = f"/api/v1/chats/{chat_id}"
    prep = test_client.post(
        f"{url}/completions",
        headers=auth_headers,
        json={"include_character_context": False},
    )
    assert prep.status_code == 200, prep.text
    prepared = prep.json()["messages"]
    assert [m["content"] for m in prepared[1:]] == contents[24:]
    assert prepared[0]["role"] == "system"
    assert prepared[0]["content"].startswith("Conversation summary:\n")

    expected_tail = contents[24:]
    for question in ("first-question", "next-question"):
        response = test_client.post(
            f"{url}/complete-v2",
            headers=auth_headers,
            json={
                "provider": "openai",
                "model": "gpt-x",
                "include_character_context": False,
                "append_user_message": question,
                "save_to_db": True,
            },
        )
        assert response.status_code == 200, response.text
        expected_tail.append(question)
        assert chat_calls[-1][0]["content"] == prepared[0]["content"]
        assert [m["content"] for m in chat_calls[-1][1:]] == expected_tail
        current = character_db.get_conversation_settings(chat_id)["settings"]
        summary = current["summary"]
        assert summary["compressedCount"] == 24
        assert summary["sourceRange"] == {
            "fromMessageId": ids[0],
            "toMessageId": ids[23],
        }
        assert prepared[0]["content"] == "Conversation summary:\n" + summary["content"]
        expected_tail.append("fresh-reply")


def test_prompt_preview_recomputes_stale_summary_without_writing(
    test_client, character_db, auth_headers, summary_chat, monkeypatch, chat_calls
):
    from tldw_Server_API.app.core.Character_Chat import world_book_prompt_context

    chat_id, contents, ids = summary_chat
    settings = character_db.get_conversation_settings(chat_id)["settings"]
    settings["summary"] = {
        "enabled": True,
        "content": "stale-summary",
        "sourceRange": {"fromMessageId": ids[0], "toMessageId": ids[1]},
        "thresholdMessages": 12,
        "windowMessages": 10,
        "compressedCount": 2,
        "updatedAt": settings["updatedAt"],
    }
    assert character_db.upsert_conversation_settings(chat_id, settings)
    original = character_db.get_conversation_settings(chat_id)
    version = character_db.get_conversation_by_id(chat_id)["version"]
    url = f"/api/v1/chats/{chat_id}/prompt-preview"

    def preview():
        # The response contains diagnostics. Observe the assembled messages
        # before lorebook matching discards system turns from its search text.
        with patch.object(
            world_book_prompt_context,
            "build_recent_world_book_scan_text",
            wraps=world_book_prompt_context.build_recent_world_book_scan_text,
        ) as context:
            response = test_client.post(url, headers=auth_headers, json={"include_character_context": False})
        assert response.status_code == 200, response.text
        assert response.json()["message_count"] == len(contents)
        prompt = context.call_args.args[0]
        assert prompt[0]["role"] == "system"
        assert prompt[0]["content"].startswith("Conversation summary:\n- user: turn-0\n")
        assert "stale-summary" not in prompt[0]["content"]
        assert [m["content"] for m in prompt[1:]] == contents[24:]
        return response.json(), prompt

    first = preview()
    assert preview() == first
    assert character_db.get_conversation_settings(chat_id) == original
    assert character_db.get_conversation_by_id(chat_id)["version"] == version

    # Interleave an independent preference edit between the settings snapshot
    # and summary calculation. Only that edit may advance either version.
    read_messages = character_db.get_messages_for_conversation
    changed = {**settings, "autoSummaryThresholdMessages": 13}

    def edit_before_read(*args, **kwargs):
        monkeypatch.setattr(character_db, "get_messages_for_conversation", read_messages)
        assert character_db.upsert_conversation_settings(
            chat_id, changed, expected_settings_version=original["settings_version"]
        )
        return read_messages(*args, **kwargs)

    monkeypatch.setattr(character_db, "get_messages_for_conversation", edit_before_read)
    assert preview() == first
    after = character_db.get_conversation_settings(chat_id)
    assert after["settings"] == changed
    assert after["settings_version"] == original["settings_version"] + 1
    assert character_db.get_conversation_by_id(chat_id)["version"] == version + 1

    live = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={
            "provider": "openai",
            "model": "gpt-x",
            "include_character_context": False,
            "append_user_message": "new-turn",
            "save_to_db": True,
        },
    )
    assert live.status_code == 200, live.text
    assert chat_calls[-1][0] == first[1][0]
    saved = character_db.get_conversation_settings(chat_id)
    assert saved["settings"]["autoSummaryThresholdMessages"] == 13
    assert saved["settings"]["summary"]["thresholdMessages"] == 13
    assert chat_calls[-1][0]["content"] == "Conversation summary:\n" + saved["settings"]["summary"]["content"]
