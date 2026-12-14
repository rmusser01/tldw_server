"""Integration coverage for auto-model routing in character chat completions."""

from unittest.mock import patch

import pytest

pytest_plugins = ("tldw_Server_API.tests.Chat.credential_runtime_fixtures",)


@pytest.mark.integration
def test_complete_v2_routes_auto_model_before_provider_call(test_client, auth_headers, router_usage_rows, monkeypatch):
    monkeypatch.setenv("ENABLE_LOCAL_LLM_PROVIDER", "1")
    char_resp = test_client.post(
        "/api/v1/characters/",
        json={
            "name": "AutoRouteCharacter",
            "description": "",
            "personality": "",
            "first_message": "Hello there",
        },
        headers=auth_headers,
    )
    assert char_resp.status_code == 201
    char_id = char_resp.json()["id"]

    chat_resp = test_client.post(
        "/api/v1/chats/",
        json={"character_id": char_id, "title": "Auto route integration"},
        headers=auth_headers,
    )
    assert chat_resp.status_code == 201
    chat_id = chat_resp.json()["id"]

    router_calls = []
    completions = []

    async def router_call(**kwargs):
        router_calls.append(kwargs["model"])
        return {
            "choices": [{"message": {"content": '{"provider":"local-llm","model":"local-test-routed"}'}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
        }

    def completion_call(api_endpoint, messages_payload, **kwargs):
        completions.append((api_endpoint, kwargs["model"]))
        return {"choices": [{"message": {"content": "auto routed response"}}]}

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.character_chat_sessions.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "local-llm",
                        "default_model": "local-test-router",
                        "models_info": [
                            {"name": "local-test-router"},
                            {
                                "name": "local-test-routed",
                                "tool_support": True,
                                "vision_support": False,
                                "quality_rank": 10,
                            },
                        ],
                        "is_configured": True,
                    }
                ],
                "default_provider": "local-llm",
            },
        ),
        patch.multiple(
            "tldw_Server_API.app.core.Chat.chat_service",
            perform_chat_api_call_async=router_call,
            perform_chat_api_call=completion_call,
        ),
    ):
        for turn in range(10):
            response = test_client.post(
                f"/api/v1/chats/{chat_id}/complete-v2",
                json={
                    "model": "auto",
                    "routing": {"mode": "sticky_session"},
                    "append_user_message": f"Route turn {turn} automatically",
                    "stream": False,
                    "include_character_context": False,
                    "save_to_db": False,
                },
                headers=auth_headers,
            )
            assert response.status_code == 200
            payload = response.json()
            assert payload["provider"] == "local-llm"
            assert payload["model"] == "local-test-routed"
            assert payload["assistant_content"] == "auto routed response"

    assert completions == [("local-llm", "local-test-routed")] * 10
    assert router_calls == ["local-test-router"]
    assert len(router_usage_rows) == 1
    assert router_usage_rows[0]["operation"] == "character_chat_router"
    assert router_usage_rows[0]["conversation_id"] == chat_id
    assert router_usage_rows[0]["total_tokens"] == 9
