"""
Integration tests for streaming stub (offline-sim) and persist endpoint.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

pytestmark = pytest.mark.integration
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Character_Chat.emote_directives import EMOTE_EVENT_LIMIT


def _create_character_and_chat(client: TestClient, headers) -> tuple[int, str]:
    char_resp = client.post(
        "/api/v1/characters/",
        json={
            "name": "StreamChar",
            "description": "Streaming test",
            "personality": "Calm",
            "first_message": "Hello!"
        },
        headers=headers,
    )
    assert char_resp.status_code == 201
    char_id = char_resp.json()["id"]
    chat_resp = client.post(
        "/api/v1/chats/",
        json={"character_id": char_id, "title": "Streaming Chat"},
        headers=headers,
    )
    assert chat_resp.status_code == 201
    return char_id, chat_resp.json()["id"]


def test_offline_streaming_and_persist_flow(test_client: TestClient, auth_headers) -> None:
    # Ensure offline-sim mode by not enabling any ENABLE_LOCAL_LLM_PROVIDER, etc.
    char_id, chat_id = _create_character_and_chat(test_client, auth_headers)

    # Request a streamed completion with an appended user message
    user_prompt = "This is a streamed test"
    with test_client.stream(
        "POST",
        f"/api/v1/chats/{chat_id}/complete-v2",
        json={
            "provider": "local-llm",
            "model": "local-test",
            "append_user_message": user_prompt,
            "stream": True,
            "include_character_context": False,
        },
        headers=auth_headers,
    ) as resp:
        assert resp.status_code == 200
        # Collect lines; expect at least one data line and a final [DONE]
        body = resp.iter_lines()
        lines = []
        for line in body:
            if not line:
                continue
            try:
                s = line.decode() if isinstance(line, (bytes, bytearray)) else str(line)
            except Exception:
                s = str(line)
            lines.append(s)
            if s.strip().lower() == "data: [done]":
                break

        assert any(l.startswith("data: ") for l in lines), "Expected SSE data lines"
        assert any(l.strip().lower() == "data: [done]" for l in lines), "Expected final [DONE]"
        # Combined payload should contain the user prompt content (echo behavior)
        combined = "\n".join(lines)
        assert user_prompt in combined

    # Persist the assistant content after streaming
    persist_resp = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": user_prompt,
            "user_message_id": None,
        },
        headers=auth_headers,
    )
    assert persist_resp.status_code == 200
    data = persist_resp.json()
    assert data.get("saved") is True
    assert data.get("assistant_message_id")

    # Verify message was persisted
    messages_resp = test_client.get(
        f"/api/v1/chats/{chat_id}/messages",
        headers=auth_headers,
    )
    assert messages_resp.status_code == 200
    msgs = messages_resp.json().get("messages")
    assert any(m.get("content") == user_prompt and m.get("sender") == "StreamChar" for m in msgs)


def test_persist_streamed_message_preserves_active_speaker_identity(test_client: TestClient, auth_headers) -> None:
    """Persist endpoint should allow preserving the directed/active character speaker."""
    # Primary character + chat
    char_resp = test_client.post(
        "/api/v1/characters/",
        json={
            "name": "PrimarySpeaker",
            "description": "Primary character",
            "personality": "Calm",
            "first_message": "Hello!",
        },
        headers=auth_headers,
    )
    assert char_resp.status_code == 201
    primary = char_resp.json()
    primary_id = primary["id"]

    # Secondary character participant
    secondary_resp = test_client.post(
        "/api/v1/characters/",
        json={
            "name": "SecondarySpeaker",
            "description": "Secondary character",
            "personality": "Assertive",
            "first_message": "Hi!",
        },
        headers=auth_headers,
    )
    assert secondary_resp.status_code == 201
    secondary = secondary_resp.json()
    secondary_id = secondary["id"]
    secondary_name = secondary["name"]

    chat_resp = test_client.post(
        "/api/v1/chats/",
        json={"character_id": primary_id, "title": "Persist Speaker Identity"},
        headers=auth_headers,
    )
    assert chat_resp.status_code == 201
    chat_id = chat_resp.json()["id"]

    # Enable round-robin participant context
    settings_resp = test_client.put(
        f"/api/v1/chats/{chat_id}/settings",
        json={
            "settings": {
                "schemaVersion": 2,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
                "turnTakingMode": "round_robin",
                "participantCharacterIds": [secondary_id],
            }
        },
        headers=auth_headers,
    )
    assert settings_resp.status_code == 200

    # Dry-run a directed turn to confirm active speaker resolution points at secondary
    directed_resp = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        json={
            "provider": "local-llm",
            "model": "local-test",
            "append_user_message": "direct this to secondary",
            "save_to_db": False,
            "directed_character_id": secondary_id,
        },
        headers=auth_headers,
    )
    assert directed_resp.status_code == 200
    directed_payload = directed_resp.json()
    assert directed_payload.get("speaker_character_id") == secondary_id
    assert directed_payload.get("speaker_character_name") == secondary_name

    # Persist streamed text and request secondary as speaker identity.
    persist_resp = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "secondary streamed response",
            "speaker_character_id": secondary_id,
            "speaker_character_name": secondary_name,
            "mood_label": "happy",
            "mood_confidence": 0.92,
            "mood_topic": "celebration",
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "total_tokens": 20,
            },
        },
        headers=auth_headers,
    )
    assert persist_resp.status_code == 200
    persisted = persist_resp.json()
    assistant_message_id = persisted.get("assistant_message_id")
    assert assistant_message_id

    # The persisted sender should match the requested active speaker.
    messages_resp = test_client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers)
    assert messages_resp.status_code == 200
    messages = messages_resp.json().get("messages") or []
    persisted_msg = next((m for m in messages if m.get("id") == assistant_message_id), None)
    assert persisted_msg is not None
    assert persisted_msg.get("sender") == secondary_name

    message_resp = test_client.get(
        f"/api/v1/messages/{assistant_message_id}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    metadata_extra = message_resp.json().get("metadata_extra") or {}
    assert metadata_extra.get("speaker_character_id") == secondary_id
    assert metadata_extra.get("speaker_character_name") == secondary_name
    assert metadata_extra.get("turn_taking_mode") == "round_robin"
    assert metadata_extra.get("mood_label") == "happy"
    assert metadata_extra.get("mood_confidence") == pytest.approx(0.92)
    assert metadata_extra.get("mood_topic") == "celebration"
    assert metadata_extra.get("usage") == {
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "total_tokens": 20,
    }

    # Round robin resumes at the primary after the directed streamed reply.
    base = f"/api/v1/chats/{chat_id}"
    for options, expected in [({}, primary_id), ({"directed_character_id": secondary_id}, secondary_id)]:
        preview = test_client.post(base + "/prompt-preview", json=options, headers=auth_headers)
        assert preview.status_code == 200, preview.text
        assert preview.json()["character_id"] == expected

    completion = test_client.post(
        base + "/complete-v2",
        json={"provider": "local-llm", "model": "local-test", "append_user_message": "Next", "save_to_db": False},
        headers=auth_headers,
    )
    assert completion.status_code == 200, completion.text
    assert completion.json()["speaker_character_id"] == primary_id
    resumed = test_client.post(
        base + "/completions/persist", json={"assistant_content": "next streamed response"}, headers=auth_headers
    )
    assert resumed.status_code == 200, resumed.text
    message = test_client.get(
        f"/api/v1/messages/{resumed.json()['assistant_message_id']}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message.status_code == 200
    assert message.json()["sender"] == primary["name"]
    assert message.json()["metadata_extra"]["speaker_character_id"] == primary_id


def test_persist_streamed_message_stores_emote_events(test_client: TestClient, auth_headers) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "What now?\nFine.",
            "mood_label": "happy",
            "mood_confidence": 0.91,
            "mood_topic": "fallback",
            "emote_events": [
                {"state": "annoyed", "at_char": 0},
                {"state": "smug", "at_char": 10},
            ],
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    assistant_message_id = response.json()["assistant_message_id"]
    message_resp = test_client.get(
        f"/api/v1/messages/{assistant_message_id}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    metadata_extra = message_resp.json()["metadata_extra"]
    assert metadata_extra["mood_label"] == "smug"
    assert "mood_confidence" not in metadata_extra
    assert "mood_topic" not in metadata_extra
    assert metadata_extra["emote_events"] == [
        {"state": "annoyed", "at_char": 0},
        {"state": "smug", "at_char": 10},
    ]


def test_persist_streamed_message_sanitizes_raw_emote_directives(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "Emote: smug\nVisible reply",
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    assistant_message_id = response.json()["assistant_message_id"]
    message_resp = test_client.get(
        f"/api/v1/messages/{assistant_message_id}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    stored = message_resp.json()
    assert stored["content"] == "Visible reply"
    metadata_extra = stored["metadata_extra"]
    assert metadata_extra["mood_label"] == "smug"
    assert metadata_extra["emote_events"] == [{"state": "smug", "at_char": 0}]


def test_persist_streamed_message_rejects_invalid_emote_events(test_client: TestClient, auth_headers) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "bad metadata",
            "emote_events": [{"state": "../../bad", "at_char": 0}],
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_rejects_too_many_emote_events(test_client: TestClient, auth_headers) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "too many",
            "emote_events": [
                {"state": f"state-{index}", "at_char": 0}
                for index in range(EMOTE_EVENT_LIMIT + 1)
            ],
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_rejects_emote_event_offset_beyond_clean_content(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "Emote: smug\nVisible",
            "emote_events": [{"state": "smug", "at_char": 99}],
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_retry_preserves_emote_events(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    user_resp = test_client.post(
        f"/api/v1/chats/{chat_id}/messages",
        json={"role": "user", "content": "trigger duplicate guard"},
        headers=auth_headers,
    )
    assert user_resp.status_code == 201

    payload = {
        "assistant_content": "idempotent emote reply",
        "user_message_id": user_resp.json()["id"],
        "mood_label": "happy",
        "mood_confidence": 0.8,
        "mood_topic": "fallback",
        "emote_events": [{"state": "smug", "at_char": 0}],
    }

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )
    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["assistant_message_id"] == second.json()["assistant_message_id"]

    message_resp = test_client.get(
        f"/api/v1/messages/{second.json()['assistant_message_id']}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    metadata_extra = message_resp.json()["metadata_extra"]
    assert metadata_extra["mood_label"] == "smug"
    assert "mood_confidence" not in metadata_extra
    assert "mood_topic" not in metadata_extra
    assert metadata_extra["emote_events"] == [
        {"state": "smug", "at_char": 0}
    ]


def test_complete_v2_sanitizes_emote_directives_for_non_streaming_response_and_storage(
    test_client: TestClient,
    auth_headers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    monkeypatch.setenv("ENABLE_LOCAL_LLM_PROVIDER", "1")

    import tldw_Server_API.app.api.v1.endpoints.character_chat_sessions as mod

    def _stub_chat_api_call(api_endpoint, messages_payload, **kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": "Emote: annoyed\nWhat now?\nEmote: smug\nFine."
                    }
                }
            ]
        }

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", _stub_chat_api_call)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        json={
            "provider": "local-llm",
            "model": "local-test",
            "append_user_message": "continue",
            "include_character_context": False,
            "save_to_db": True,
            "mood_label": "happy",
            "mood_confidence": 0.9,
            "mood_topic": "fallback",
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["assistant_content"] == "What now?\nFine."
    assert payload["mood_label"] == "smug"
    assert payload["mood_confidence"] is None
    assert payload["mood_topic"] is None

    message_resp = test_client.get(
        f"/api/v1/messages/{payload['assistant_message_id']}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    stored = message_resp.json()
    assert stored["content"] == "What now?\nFine."
    assert stored["metadata_extra"]["mood_label"] == "smug"
    assert stored["metadata_extra"]["emote_events"] == [
        {"state": "annoyed", "at_char": 0},
        {"state": "smug", "at_char": 10},
    ]


def test_complete_v2_prompt_contract_mentions_available_emote_states(
    test_client: TestClient,
    auth_headers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    char_resp = test_client.post(
        "/api/v1/characters/",
        json={
            "name": "EmotePromptChar",
            "description": "Streaming test",
            "personality": "Calm",
            "first_message": "Hello!",
            "extensions": {
                "tldw": {
                    "mood_images": {
                        "smug": "data:image/png;base64,AA==",
                        "thinking hard": "data:image/png;base64,AA==",
                        "../../bad": "data:image/png;base64,AA==",
                    }
                }
            },
        },
        headers=auth_headers,
    )
    assert char_resp.status_code == 201
    chat_resp = test_client.post(
        "/api/v1/chats/",
        json={"character_id": char_resp.json()["id"], "title": "Prompt Contract"},
        headers=auth_headers,
    )
    assert chat_resp.status_code == 201
    captured = {}
    monkeypatch.setenv("ENABLE_LOCAL_LLM_PROVIDER", "1")

    import tldw_Server_API.app.api.v1.endpoints.character_chat_sessions as mod

    def _stub_chat_api_call(api_endpoint, messages_payload, **kwargs):
        captured["messages"] = messages_payload
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", _stub_chat_api_call)

    response = test_client.post(
        f"/api/v1/chats/{chat_resp.json()['id']}/complete-v2",
        json={
            "provider": "local-llm",
            "model": "local-test",
            "append_user_message": "go",
            "include_character_context": True,
            "save_to_db": False,
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    system_text = "\n".join(
        message.get("content", "")
        for message in captured["messages"]
        if message.get("role") == "system"
    )
    assert "Emote: <state>" in system_text
    assert "Prefer these available states: smug, thinking-hard." in system_text
    assert "../../bad" not in system_text

    prep_response = test_client.post(
        f"/api/v1/chats/{chat_resp.json()['id']}/completions",
        json={
            "append_user_message": "go",
            "include_character_context": True,
        },
        headers=auth_headers,
    )
    assert prep_response.status_code == 200
    prep_system_text = "\n".join(
        message.get("content", "")
        for message in prep_response.json()["messages"]
        if message.get("role") == "system"
    )
    assert "Emote: <state>" in prep_system_text
    assert "Prefer these available states: smug, thinking-hard." in prep_system_text
    assert "../../bad" not in prep_system_text

    preview_response = test_client.post(
        f"/api/v1/chats/{chat_resp.json()['id']}/prompt-preview",
        json={
            "append_user_message": "go",
            "include_character_context": True,
        },
        headers=auth_headers,
    )
    assert preview_response.status_code == 200
    preset_section = next(
        section
        for section in preview_response.json()["sections"]
        if section["name"] == "preset"
    )
    assert "Emote: <state>" in preset_section["content"]
    assert "Prefer these available states: smug, thinking-hard." in preset_section["content"]
    assert "../../bad" not in preset_section["content"]


def test_persist_streamed_message_saves_then_returns_503_when_counting_degrades(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    original_count = character_db.count_messages_for_conversation

    def broken_count(_chat_id: str) -> int:
        raise RuntimeError("count unavailable")

    monkeypatch.setattr(character_db, "count_messages_for_conversation", broken_count)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "saved once despite degraded validation",
            "assistant_message_id": "assistant-count-degraded-1",
        },
        headers=auth_headers,
    )

    assert response.status_code == 503
    payload = response.json()["detail"]
    assert payload["code"] == "persist_validation_degraded"
    assert payload["saved"] is True
    assert payload["assistant_message_id"]

    monkeypatch.setattr(character_db, "count_messages_for_conversation", original_count)
    messages = test_client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers).json()["messages"]
    assert [m["content"] for m in messages].count("saved once despite degraded validation") == 1


def test_chat_export_json_returns_503_when_counting_degrades(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JSON export does not emit null canonical pagination totals."""
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    monkeypatch.setattr(
        character_db,
        "count_messages_for_conversation",
        lambda _chat_id: (_ for _ in ()).throw(RuntimeError("count unavailable")),
    )

    response = test_client.get(f"/api/v1/chats/{chat_id}/export", headers=auth_headers)

    assert response.status_code == 503
    assert response.json()["detail"] == "Unable to compute canonical pagination metadata for export"


def test_persist_streamed_message_retry_reuses_saved_degraded_outcome(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    monkeypatch.setattr(
        character_db,
        "count_messages_for_conversation",
        lambda _chat_id: (_ for _ in ()).throw(RuntimeError("count unavailable")),
    )

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "duplicate guard text",
            "assistant_message_id": "assistant-retry-guard-1",
            "user_message_id": None,
        },
        headers=auth_headers,
    )
    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "duplicate guard text",
            "assistant_message_id": "assistant-retry-guard-1",
            "user_message_id": None,
        },
        headers=auth_headers,
    )

    assert first.status_code == 503
    assert second.status_code == 503
    assert first.json()["detail"]["assistant_message_id"] == second.json()["detail"]["assistant_message_id"]

    messages = test_client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers).json()["messages"]
    assert [m["content"] for m in messages].count("duplicate guard text") == 1


def test_persist_streamed_message_retry_reuses_assistant_message_id_when_metadata_write_fails(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    monkeypatch.setattr(character_db, "add_message_metadata", lambda *args, **kwargs: False)

    payload = {
        "assistant_content": "metadata failure duplicate guard",
        "assistant_message_id": "assistant-metadata-failure-1",
        "user_message_id": None,
    }

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )
    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["assistant_message_id"] == payload["assistant_message_id"]
    assert second.json()["assistant_message_id"] == payload["assistant_message_id"]

    messages = test_client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers).json()["messages"]
    assert [m["content"] for m in messages].count("metadata failure duplicate guard") == 1


def _stream_parent(db, chat_id: str) -> str:
    parent = db.add_message({"conversation_id": chat_id, "sender": "user", "content": "Question"})
    assert parent
    return parent


@pytest.mark.parametrize("legacy", [False, True])
def test_fallback_retry_after_history_growth(test_client: TestClient, auth_headers, character_db, legacy: bool) -> None:
    from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions

    speaker, chat_id = _create_character_and_chat(test_client, auth_headers)
    parent = _stream_parent(character_db, chat_id)
    url = f"/api/v1/chats/{chat_id}/completions/persist"
    payload = {"user_message_id": parent, "assistant_content": "original", "ranking": 1}
    if legacy:
        original_id = character_db.add_message(
            {
                "conversation_id": chat_id,
                "parent_message_id": parent,
                "sender": "StreamChar",
                "content": "original",
                "ranking": 1,
            }
        )
        fingerprint = sessions._build_stream_persist_fingerprint(chat_id, "original", parent, speaker, 1)
        assert character_db.add_message_metadata(original_id, extra={"stream_persist_fingerprint": fingerprint})
    else:
        first = test_client.post(url, json=payload, headers=auth_headers)
        assert first.status_code == 200
        original_id = first.json()["assistant_message_id"]

    with character_db.transaction() as conn:
        for index in range(101):
            character_db.add_message(
                {"conversation_id": chat_id, "sender": "user", "content": f"Later {index}"}, conn=conn
            )
    count = character_db.count_messages_for_conversation(chat_id)
    retry = test_client.post(url, json=payload, headers=auth_headers)
    assert retry.status_code == 200
    assert retry.json()["assistant_message_id"] == original_id
    assert character_db.count_messages_for_conversation(chat_id) == count


def test_fallback_retry_recovers_from_lost_metadata(
    test_client: TestClient, auth_headers, character_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    parent = _stream_parent(character_db, chat_id)
    url = f"/api/v1/chats/{chat_id}/completions/persist"
    payload = {"user_message_id": parent, "assistant_content": "answer", "mood_label": "happy"}
    with monkeypatch.context() as patch:
        patch.setattr(character_db, "add_message_metadata", lambda *args, **kwargs: False)
        first = test_client.post(url, json=payload, headers=auth_headers)
    assert first.status_code == 200
    saved_id = first.json()["assistant_message_id"]
    assert not character_db.get_message_metadata(saved_id)

    retry = test_client.post(url, json=payload, headers=auth_headers)
    assert retry.status_code == 200
    assert retry.json()["assistant_message_id"] == saved_id
    assert len(character_db.message_store.get_messages_for_conversation_by_parent_ids(chat_id, [parent])) == 1
    assert character_db.get_message_metadata(saved_id)["extra"]["mood_label"] == "happy"


def test_fallback_overlapping_deliveries_save_once(
    test_client: TestClient, auth_headers, character_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.Character_Chat.character_rate_limiter import get_character_rate_limiter

    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    parent = _stream_parent(character_db, chat_id)
    url = f"/api/v1/chats/{chat_id}/completions/persist"
    payload = {"user_message_id": parent, "assistant_content": "overlapping"}
    barrier = asyncio.Barrier(2)
    arrivals: list[int] = []
    limiter = get_character_rate_limiter()
    check = limiter.check_message_limit

    async def overlap(chat: str, count: int) -> bool:
        # Both requests must finish the initial lookup before either can write.
        arrivals.append(await asyncio.wait_for(barrier.wait(), timeout=10))
        return await check(chat, count)

    monkeypatch.setattr(limiter, "check_message_limit", overlap)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(test_client.post, url, json=payload, headers=auth_headers) for _ in range(2)]
        first, second = [request.result(timeout=20) for request in requests]
    assert sorted(arrivals) == [0, 1]
    assert first.status_code == second.status_code == 200
    assert first.json()["assistant_message_id"] == second.json()["assistant_message_id"]
    assert len(character_db.message_store.get_messages_for_conversation_by_parent_ids(chat_id, [parent])) == 1


def test_fallback_variants_distinguish_speaker_parent_and_ranking(
    test_client: TestClient, auth_headers, character_db
) -> None:
    speaker, chat_id = _create_character_and_chat(test_client, auth_headers)
    other = test_client.post(
        "/api/v1/characters/", json={"name": "Other", "description": "Second speaker"}, headers=auth_headers
    )
    assert other.status_code == 201
    other_id = other.json()["id"]
    settings = test_client.put(
        f"/api/v1/chats/{chat_id}/settings",
        json={
            "settings": {
                "schemaVersion": 2,
                "updatedAt": datetime.now(timezone.utc).isoformat(),
                "turnTakingMode": "round_robin",
                "participantCharacterIds": [other_id],
            }
        },
        headers=auth_headers,
    )
    assert settings.status_code == 200
    payload = {
        "assistant_content": "same reply",
        "user_message_id": _stream_parent(character_db, chat_id),
        "ranking": 1,
        "speaker_character_id": speaker,
    }
    ids = set()
    for change in (
        {},
        {"ranking": 2},
        {"speaker_character_id": other_id},
        {"user_message_id": _stream_parent(character_db, chat_id)},
    ):
        result = test_client.post(
            f"/api/v1/chats/{chat_id}/completions/persist", json={**payload, **change}, headers=auth_headers
        )
        assert result.status_code == 200, result.text
        ids.add(result.json()["assistant_message_id"])
    assert len(ids) == 4


def test_fallback_retry_rejects_a_colliding_message(test_client: TestClient, auth_headers, character_db) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    parent = _stream_parent(character_db, chat_id)
    url = f"/api/v1/chats/{chat_id}/completions/persist"
    payload = {"user_message_id": parent, "assistant_content": "answer", "ranking": 1}
    first = test_client.post(url, json=payload, headers=auth_headers)
    assert first.status_code == 200
    saved_id = first.json()["assistant_message_id"]
    original = character_db.get_message_by_id(saved_id)
    assert character_db.update_message(saved_id, {"ranking": 2}, original["version"])
    retry = test_client.post(url, json=payload, headers=auth_headers)
    assert retry.status_code == 409
    assert len(character_db.message_store.get_messages_for_conversation_by_parent_ids(chat_id, [parent])) == 1


@pytest.mark.parametrize(
    ("access", "expected"),
    [({"client_id": "2"}, 403), ({"scope_type": "workspace", "workspace_id": "ws"}, 404), ({}, 400)],
)
def test_fallback_persist_checks_owner_and_scope_before_parent_lookup(
    test_client: TestClient, auth_headers, character_db, access: dict[str, str], expected: int
) -> None:
    speaker, original = _create_character_and_chat(test_client, auth_headers)
    if "workspace_id" in access:
        character_db.workspace_store.upsert_workspace(access["workspace_id"], "Restricted")
    chat_id = character_db.add_conversation({"character_id": speaker, "title": "Restricted", **access})
    result = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"user_message_id": _stream_parent(character_db, original), "assistant_content": "answer"},
        headers=auth_headers,
    )
    assert result.status_code == expected
    assert character_db.count_messages_for_conversation(chat_id) == 0


def test_persist_streamed_message_retry_reapplies_metadata_and_rating(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    real_add_message_metadata = character_db.add_message_metadata
    monkeypatch.setattr(character_db, "add_message_metadata", lambda *args, **kwargs: False)

    payload = {
        "assistant_content": "retry should restore metadata",
        "assistant_message_id": "assistant-retry-side-effects-1",
        "mood_label": "focused",
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 7,
            "total_tokens": 12,
        },
        "chat_rating": 4,
    }

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )
    assert first.status_code == 200

    monkeypatch.setattr(character_db, "add_message_metadata", real_add_message_metadata)

    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )

    assert second.status_code == 200

    message_resp = test_client.get(
        f"/api/v1/messages/{payload['assistant_message_id']}",
        params={"include_metadata": "true"},
        headers=auth_headers,
    )
    assert message_resp.status_code == 200
    metadata_extra = message_resp.json().get("metadata_extra") or {}
    assert metadata_extra.get("mood_label") == "focused"
    assert metadata_extra.get("usage") == {
        "prompt_tokens": 5,
        "completion_tokens": 7,
        "total_tokens": 12,
    }

    conversation = character_db.get_conversation_by_id(chat_id) or {}
    assert conversation.get("rating") == 4


def test_persist_streamed_message_rejects_non_object_usage(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "invalid usage payload",
            "usage": ["not", "an", "object"],
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_allows_duplicate_content_without_idempotency_key(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": "same visible reply", "user_message_id": None},
        headers=auth_headers,
    )
    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": "same visible reply", "user_message_id": None},
        headers=auth_headers,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["assistant_message_id"] != second.json()["assistant_message_id"]

    messages = test_client.get(f"/api/v1/chats/{chat_id}/messages", headers=auth_headers).json()["messages"]
    assert [m["content"] for m in messages].count("same visible reply") == 2


def test_persist_streamed_message_accepts_senderless_existing_message_for_idempotent_retry(
    test_client: TestClient,
    auth_headers,
    character_db,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)
    payload = {
        "assistant_content": "senderless idempotent reply",
        "assistant_message_id": "assistant-senderless-retry-1",
    }

    first = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )
    assert first.status_code == 200

    character_db.execute_query(
        "UPDATE messages SET sender = '' WHERE id = ?",
        (payload["assistant_message_id"],),
        commit=True,
    )

    second = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json=payload,
        headers=auth_headers,
    )

    assert second.status_code == 200
    assert second.json()["assistant_message_id"] == payload["assistant_message_id"]


def test_persist_streamed_message_requires_request_body(test_client: TestClient, auth_headers) -> None:
    """Persist endpoint should return 422 when request body is missing."""
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_rejects_empty_assistant_content(test_client: TestClient, auth_headers) -> None:
    """Persist endpoint should reject empty assistant_content with 422."""
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": ""},
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_rejects_blank_assistant_message_id(
    test_client: TestClient,
    auth_headers,
) -> None:
    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={
            "assistant_content": "valid reply",
            "assistant_message_id": "   ",
        },
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_persist_streamed_message_maps_input_error_to_400(
    test_client: TestClient,
    auth_headers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    def _raise_input_error(*args, **kwargs):
        raise InputError("persist payload is invalid")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade.post_message_to_conversation",
        _raise_input_error,
    )

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": "valid reply"},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "persist payload is invalid"


def test_persist_streamed_message_maps_oversize_input_error_to_413(
    test_client: TestClient,
    auth_headers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    _, chat_id = _create_character_and_chat(test_client, auth_headers)

    def _raise_input_error(*args, **kwargs):
        raise InputError("Persist attachment exceeds maximum size")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade.post_message_to_conversation",
        _raise_input_error,
    )

    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        json={"assistant_content": "valid reply"},
        headers=auth_headers,
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Persist attachment exceeds maximum size"


@pytest.mark.parametrize("limit", ["count", "size"])
def test_versioned_legacy_persist_normalizes_tools_before_protecting_retry(
    test_client,
    character_db,
    auth_headers,
    monkeypatch,
    limit,
):
    from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as endpoint
    from tldw_Server_API.app.core.Chat.history_selection import resolve_history_selection

    db = character_db
    cid = db.add_conversation({"character_id": None, "title": "Legacy tool retry"})
    for mid in ("old-a", "old-b"):
        db.add_message(
            {"id": mid, "conversation_id": cid, "sender": "user", "content": mid, "parent_message_id": None}
        )
    view = {
        "view_session_id": "legacy",
        "conversation_id": cid,
        "interpretation": {"kind": "parent_graph_v1"},
        "cursor": {"kind": "empty"},
        "selection_revision": 1,
    }
    route = f"/api/v1/chat/conversations/{cid}/history"
    captured = test_client.post(
        route + "/selection", headers=auth_headers, json={"purpose": "send", "view": view}
    ).json()
    snapshot = captured["snapshot"]
    confirmation = {
        "version": 1,
        "projection_id": "tool-legacy",
        "owner_key": snapshot["owner_key"],
        "conversation_id": cid,
        "source_digest": snapshot["source_digest"],
        "fences": snapshot["fences"],
        "source_members": [{"id": row["id"], "revision": row["revision"]} for row in snapshot["nodes"]],
        "ordered_path_ids": ["old-a", "old-b"],
        "cursor": {"kind": "before_message", "message_id": "old-a"},
        "selection_revision": 1,
    }
    confirmed = test_client.post(
        route + "/legacy-projection", headers=auth_headers, json={"confirmation": confirmation}
    )
    assert confirmed.status_code == 200, confirmed.text
    view.update(
        interpretation={"kind": "legacy_linear_v1", "projection_id": "tool-legacy"}, cursor=confirmation["cursor"]
    )
    captured = test_client.post(
        route + "/selection", headers=auth_headers, json={"purpose": "send", "view": view}
    ).json()
    selection = resolve_history_selection(captured["snapshot"], captured["view"], "send", "tools")["selection"]
    accepted = test_client.post(
        f"/api/v1/chats/{cid}/messages",
        headers=auth_headers,
        json={"id": "accepted-input", "role": "user", "content": "question", "tldw_history_selection_v1": selection},
    )
    assert accepted.status_code == 201, accepted.text
    admission = accepted.json()["tldw_history_admission_v1"]
    reference = {
        key: admission[key]
        for key in (
            "version",
            "owner_key",
            "conversation_id",
            "input_message_id",
            "input_message_revision",
            "selection_digest",
        )
    }
    calls = [
        {"id": str(i), "type": "function", "function": {"name": "test", "arguments": "{}"}}
        for i in range(endpoint.MAX_TOOL_CALLS_COUNT + 1)
    ]
    if limit == "size":
        calls = [
            {
                "id": "huge",
                "type": "function",
                "function": {"name": "test", "arguments": "x" * (endpoint.MAX_TOOL_CALLS_SIZE + 1)},
            }
        ]
    expected = endpoint._validate_and_truncate_tool_calls(calls)
    payload = {
        "assistant_message_id": "bounded-result",
        "assistant_content": "result",
        "tool_calls": calls,
        "chat_rating": 4,
        "tldw_history_admission_v1": reference,
    }
    first = test_client.post(f"/api/v1/chats/{cid}/completions/persist", headers=auth_headers, json=payload)
    assert first.status_code == 200, first.text
    metadata = db.get_message_metadata("bounded-result")
    assert metadata["tool_calls"] == expected
    assert db.get_message_by_id("accepted-input")["parent_message_id"] is None
    assert db.get_conversation_by_id(cid)["rating"] == 4

    def no_post_settlement_metadata(*args, **kwargs):
        raise AssertionError("Protected result metadata must not be rewritten after settlement")

    monkeypatch.setattr(endpoint, "_try_store_stream_persist_metadata", no_post_settlement_metadata)
    replay = test_client.post(f"/api/v1/chats/{cid}/completions/persist", headers=auth_headers, json=payload)
    assert replay.status_code == 200, replay.text
    assert db.get_message_metadata("bounded-result") == metadata
    assert db.count_messages_for_conversation(cid) == 4
