"""Check summary coverage at preparation and live completion boundaries."""

from datetime import datetime, timezone

import pytest

pytestmark = pytest.mark.integration


def test_capped_summary_preserves_overflow_across_turns(test_client, character_db, auth_headers, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    def capture_chat(api_endpoint, messages_payload, **kwargs):
        calls.append(messages_payload)
        return {"choices": [{"message": {"content": "fresh-reply"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", capture_chat)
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
        assert calls[-1][0]["content"] == prepared[0]["content"]
        assert [m["content"] for m in calls[-1][1:]] == expected_tail
        current = character_db.get_conversation_settings(chat_id)["settings"]
        summary = current["summary"]
        assert summary["compressedCount"] == 24
        assert summary["sourceRange"] == {
            "fromMessageId": ids[0],
            "toMessageId": ids[23],
        }
        assert prepared[0]["content"] == "Conversation summary:\n" + summary["content"]
        expected_tail.append("fresh-reply")
