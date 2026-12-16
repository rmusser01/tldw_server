"""Ordinary chat routing preserves admission before credentials and generation."""

from unittest.mock import patch

import pytest
from fastapi import status

from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import (
    ChatCompletionRequest,
    ChatCompletionUserMessageParam,
)
from tldw_Server_API.app.core import feature_flags
from tldw_Server_API.app.core.LLM_Calls.routing.decision_store import InMemoryRoutingDecisionStore
from tldw_Server_API.app.core.LLM_Calls.routing.models import RoutingDecision
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context
from tldw_Server_API.tests.Chat.integration.test_persona_backed_chat_conversations import (
    _create_persona_conversation,
)
from tldw_Server_API.tests.Chat.integration.test_persona_backed_chat_conversations import (
    persona_chat_client as persona_chat_client,
)
from tldw_Server_API.tests.Chat.integration.test_persona_backed_chat_conversations import (
    persona_chat_db as persona_chat_db,
)
from tldw_Server_API.tests.Moderation.conftest import make_service as make_service

pytest_plugins = (
    "tldw_Server_API.tests.Chat.credential_runtime_fixtures",
)


@pytest.mark.integration
@pytest.mark.parametrize("model", ["gpt-4", "auto"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", ["inactive", "deleted", "missing", "wrong_owner", "disabled", "malformed"])
def test_persona_rejection_precedes_router_credentials_and_message_effects(
    persona_chat_client, persona_chat_db, monkeypatch, model, stream, failure,
):
    """Fixed/auto and streaming requests cannot route or write with an unusable Persona."""
    client, headers, provider_call = persona_chat_client
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: failure != "disabled")
    cid, _ = _create_persona_conversation(persona_chat_db, persona_id="admission-persona")
    expected = {"inactive": (409, "persona_unavailable"), "deleted": (404, "persona_not_found"),
                "missing": (404, "persona_not_found"), "wrong_owner": (404, "persona_not_found"),
                "disabled": (503, "persona_feature_disabled"), "malformed": (409, "persona_binding_invalid")}[failure]
    with persona_chat_db.transaction() as conn:
        if failure == "inactive":
            conn.execute("UPDATE persona_profiles SET is_active = ? WHERE id = ?", (False, "admission-persona"))
        elif failure == "deleted":
            conn.execute("UPDATE persona_profiles SET deleted = ? WHERE id = ?", (True, "admission-persona"))
        elif failure == "wrong_owner":
            conn.execute("UPDATE persona_profiles SET user_id = ? WHERE id = ?", ("other", "admission-persona"))
        elif failure in {"missing", "malformed"}:
            conn.execute("UPDATE conversations SET assistant_id = ? WHERE id = ?",
                         (None if failure == "malformed" else "private-missing", cid))
    with (
        patch.object(chat_endpoint, "ProviderCredentialRuntime", wraps=chat_endpoint.ProviderCredentialRuntime) as credentials,
        patch.object(chat_endpoint, "_resolve_auto_chat_routing_decision", wraps=chat_endpoint._resolve_auto_chat_routing_decision) as router,
        patch.object(persona_chat_db, "add_message", wraps=persona_chat_db.add_message) as message,
    ):
        response = client.post("/api/v1/chat/completions", headers=headers, json={
            "model": model, "api_provider": "openai", "conversation_id": cid,
            "stream": stream, "save_to_db": True,
            "messages": [{"role": "user", "content": "Private turn"}],
        })
    assert response.status_code == expected[0], response.text
    assert response.json()["detail"]["code"] == expected[1]
    assert credentials.call_count == router.call_count == message.call_count == provider_call.call_count == 0
    assert persona_chat_db.get_messages_for_conversation(cid) == []


@pytest.mark.integration
def test_chat_endpoint_routes_auto_before_provider_normalization(
    authenticated_client,
    mock_chacha_db,
    setup_dependencies,
    execution_scoped_provider_credentials,
):
    request_data = ChatCompletionRequest(
        model="auto",
        api_provider="openrouter",
        messages=[ChatCompletionUserMessageParam(role="user", content="Summarize this")],
    )
    captured: dict[str, object] = {}

    async def fake_execute_non_stream_call(**kwargs):
        captured["selected_provider"] = kwargs.get("selected_provider")
        captured["model"] = kwargs.get("model")
        return {
            "id": "chatcmpl-auto-routing",
            "object": "chat.completion",
            "model": kwargs.get("model"),
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
        }

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            return_value=RoutingDecision(
                provider="openrouter",
                model="anthropic/claude-4.5-sonnet",
                canonical=True,
                decision_source="rules_router",
            ),
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openrouter",
                        "models_info": [
                            {
                                "name": "anthropic/claude-4.5-sonnet",
                                "tool_support": True,
                                "vision_support": True,
                                "quality_rank": 20,
                            }
                        ],
                    }
                ],
                "default_provider": "openrouter",
            },
        ),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call",
            side_effect=fake_execute_non_stream_call,
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert response.status_code == status.HTTP_200_OK
    assert captured["selected_provider"] == "openrouter"
    assert captured["model"] == "anthropic/claude-4.5-sonnet"
    assert response.json()["model"] == "anthropic/claude-4.5-sonnet"


@pytest.mark.integration
def test_chat_endpoint_returns_503_when_auto_router_has_candidates_but_no_decision(
    authenticated_client,
    mock_chacha_db,
    setup_dependencies,
):
    request_data = ChatCompletionRequest(
        model="auto",
        messages=[ChatCompletionUserMessageParam(role="user", content="Route this")],
    )

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            return_value=None,
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openai",
                        "models_info": [
                            {
                                "name": "gpt-test",
                                "tool_support": True,
                                "quality_rank": 1,
                            }
                        ],
                    }
                ],
                "default_provider": "openai",
            },
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert response.json()["detail"]["error_code"] == "auto_routing_failed"
    assert response.json()["detail"]["routing"]["candidate_count"] == 1


@pytest.mark.integration
def test_chat_endpoint_returns_400_when_auto_router_has_no_candidates(
    authenticated_client,
    mock_chacha_db,
    setup_dependencies,
):
    request_data = ChatCompletionRequest(
        model="auto",
        messages=[ChatCompletionUserMessageParam(role="user", content="Route this")],
    )

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            return_value=None,
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={"providers": [], "default_provider": "openai"},
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"]["error_code"] == "auto_routing_no_candidates"
    assert response.json()["detail"]["routing"]["candidate_count"] == 0


@pytest.mark.integration
def test_chat_endpoint_auto_routing_runs_llm_router_logs_usage_and_wires_sticky_mode(
    persona_chat_client,
    persona_chat_db,
    execution_scoped_provider_credentials,
):
    """Sticky routing uses a real accessible conversation before credential resolution."""
    authenticated_client, headers, _ = persona_chat_client
    persona_chat_db.add_conversation({"id": "conv-router", "client_id": "1", "title": "Sticky routing"})
    injected_store = InMemoryRoutingDecisionStore()
    authenticated_client.app.state.routing_decision_store = injected_store
    request_data = ChatCompletionRequest(
        model="auto",
        api_provider="openrouter",
        conversation_id="conv-router",
        routing={"mode": "sticky_session"},
        messages=[ChatCompletionUserMessageParam(role="user", content="Summarize this")],
    )
    captured: dict[str, object] = {}

    router_call_flags: list[bool] = []

    async def fake_router_call(**kwargs):
        captured["router_call"] = kwargs
        router_call_flags.append(current_llm_call_context().records_itself)
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"provider":"openrouter","model":"anthropic/claude-4.5-sonnet"}'
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 3,
                "total_tokens": 14,
            },
        }

    async def fake_router_usage(**kwargs):
        captured.setdefault("router_usage", []).append(kwargs)

    def fake_route_model(**kwargs):
        captured["route_model_kwargs"] = kwargs
        decision = RoutingDecision(
            provider="openrouter",
            model="anthropic/claude-4.5-sonnet",
            canonical=True,
            decision_source="llm_router",
        )
        sticky_store = kwargs.get("sticky_store")
        request = kwargs.get("request")
        if sticky_store is not None and request is not None:
            sticky_store.save(
                scope=request.scope,
                fingerprint="persisted-for-test",
                provider=decision.provider,
                model=decision.model,
            )
        return decision

    async def fake_execute_non_stream_call(**kwargs):
        captured["selected_provider"] = kwargs.get("selected_provider")
        captured["model"] = kwargs.get("model")
        return {
            "id": "chatcmpl-auto-routing",
            "object": "chat.completion",
            "model": kwargs.get("model"),
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
        }

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openrouter",
                        "default_model": "anthropic/claude-4.5-sonnet",
                        "models_info": [
                            {
                                "name": "anthropic/claude-4.5-sonnet",
                                "tool_support": True,
                                "vision_support": True,
                                "quality_rank": 20,
                            },
                            {
                                "name": "openai/gpt-4.1-mini",
                                "tool_support": True,
                                "vision_support": True,
                                "quality_rank": 10,
                            },
                        ],
                    }
                ],
                "default_provider": "openrouter",
            },
        ),
        patch(
            'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call_async',
            side_effect=fake_router_call,
            create=True,
        ),
        patch(
            "tldw_Server_API.app.core.LLM_Calls.routing.log_model_router_usage",
            side_effect=fake_router_usage,
            create=True,
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            side_effect=fake_route_model,
        ),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call",
            side_effect=fake_execute_non_stream_call,
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", headers=headers, json=request_data.model_dump())

    assert response.status_code == status.HTTP_200_OK
    assert captured["selected_provider"] == "openrouter"
    assert captured["model"] == "anthropic/claude-4.5-sonnet"
    assert captured["route_model_kwargs"]["sticky_store"] is injected_store
    assert captured["route_model_kwargs"]["llm_router_choice"] == {
        "provider": "openrouter",
        "model": "anthropic/claude-4.5-sonnet",
    }
    assert captured["router_call"]["model"] == "anthropic/claude-4.5-sonnet"
    assert captured["router_usage"][0]["provider"] == "openrouter"
    # The fixture's runtime resolves the user's own key, so the router's row says so (TASK-13956).
    assert captured["router_usage"][0].get("credential_source") == "user"
    assert router_call_flags == [True]


@pytest.mark.integration
@pytest.mark.parametrize("query,parent_state,allowed", [
    ({"scope_type": "workspace", "workspace_id": "ws"}, "active", True),
    ({}, "active", True),
    ({"scope_type": "workspace", "workspace_id": "other"}, "active", False),
    ({"scope_type": "global"}, "active", False),
    *[(query, state, state == "archived")
      for state in ("deleted", "closing", "transferred", "archived")
      for query in ({}, {"scope_type": "workspace", "workspace_id": "ws"})],
])
def test_workspace_persona_generation_requires_current_scope_access(
    persona_chat_client, persona_chat_db, monkeypatch, query, parent_state, allowed,
):
    """Ordinary generation supports Workspace Persona only with current parent access."""
    client, headers, provider_call = persona_chat_client
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    cid, _ = _create_persona_conversation(persona_chat_db, persona_id="workspace-persona")
    persona_chat_db.workspace_store.upsert_workspace("ws", name="Private Workspace")
    with persona_chat_db.transaction() as conn:
        conn.execute("UPDATE conversations SET scope_type = ?, workspace_id = ? WHERE id = ?", ("workspace", "ws", cid))
        if parent_state == "deleted":
            conn.execute("UPDATE workspaces SET deleted = ? WHERE id = ?", (True, "ws"))
        elif parent_state == "closing":
            conn.execute("UPDATE workspaces SET system_operation_state = ? WHERE id = ?", ("staged", "ws"))
        elif parent_state == "transferred":
            conn.execute("UPDATE workspaces SET client_id = ? WHERE id = ?", ("other", "ws"))
        elif parent_state == "archived":
            conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", (True, "ws"))
    with (
        patch.object(chat_endpoint, "ProviderCredentialRuntime", wraps=chat_endpoint.ProviderCredentialRuntime) as credentials,
        patch.object(chat_endpoint, "_resolve_auto_chat_routing_decision", wraps=chat_endpoint._resolve_auto_chat_routing_decision) as router,
        patch.object(persona_chat_db, "add_message", wraps=persona_chat_db.add_message) as message,
    ):
        response = client.post("/api/v1/chat/completions", headers=headers, params=query, json={
            "model": "gpt-4", "api_provider": "openai", "conversation_id": cid, "save_to_db": True,
            "messages": [{"role": "user", "content": "Private Workspace turn"}],
        })
    if allowed:
        assert response.status_code == 200, response.text
        assert provider_call.call_count == 1
        assert provider_call.call_args.kwargs["system_message"] == "You are Garden Helper."
    else:
        assert response.status_code == 404, response.text
        assert credentials.call_count == router.call_count == message.call_count == provider_call.call_count == 0
        assert persona_chat_db.get_messages_for_conversation(cid) == []


@pytest.mark.integration
@pytest.mark.parametrize("target", ["missing", "deleted"])
@pytest.mark.parametrize("stream", [False, True])
def test_supplied_missing_or_deleted_target_rejects_before_generation(
    persona_chat_client, persona_chat_db, target, stream,
) -> None:
    """An explicit stale id cannot silently create a replacement or bypass admission."""
    client, headers, provider_call = persona_chat_client
    cid = "unknown-conversation"
    if target == "deleted":
        cid = persona_chat_db.add_conversation({"client_id": "1", "title": "Deleted target"})
        persona_chat_db.soft_delete_conversation(cid, expected_version=persona_chat_db.get_conversation_by_id(cid)["version"])
    with (
        patch.object(chat_endpoint, "ProviderCredentialRuntime", wraps=chat_endpoint.ProviderCredentialRuntime) as credentials,
        patch.object(chat_endpoint, "_resolve_auto_chat_routing_decision", wraps=chat_endpoint._resolve_auto_chat_routing_decision) as router,
        patch.object(persona_chat_db, "add_conversation", wraps=persona_chat_db.add_conversation) as create,
        patch.object(persona_chat_db, "add_message", wraps=persona_chat_db.add_message) as message,
    ):
        response = client.post("/api/v1/chat/completions", headers=headers, json={
            "model": "auto", "api_provider": "openai", "conversation_id": cid,
            "stream": stream, "save_to_db": True,
            "messages": [{"role": "user", "content": "Do not create a replacement"}],
        })
    assert response.status_code == 404, response.text
    assert credentials.call_count == router.call_count == create.call_count == message.call_count == provider_call.call_count == 0


@pytest.mark.integration
def test_service_rechecks_persona_revoked_after_endpoint_admission(
    persona_chat_client, persona_chat_db, monkeypatch,
):
    """Endpoint approval is not cached across later ordinary context assembly."""
    client, headers, provider_call = persona_chat_client
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    cid, _ = _create_persona_conversation(persona_chat_db, persona_id="revoked-persona")
    original = chat_endpoint.require_current_persona

    def admit_then_revoke(*args, **kwargs):
        """Revoke the real profile after the point-in-time endpoint check."""
        profile = original(*args, **kwargs)
        with persona_chat_db.transaction() as conn:
            conn.execute("UPDATE persona_profiles SET is_active = ? WHERE id = ?", (False, "revoked-persona"))
        return profile

    monkeypatch.setattr("tldw_Server_API.app.core.Persona.conversation_admission.require_current_persona", admit_then_revoke)
    with patch.object(persona_chat_db, "add_message", wraps=persona_chat_db.add_message) as message:
        response = client.post("/api/v1/chat/completions", headers=headers, json={
            "model": "gpt-4", "api_provider": "openai", "conversation_id": cid, "save_to_db": True,
            "messages": [{"role": "user", "content": "Private revoked turn"}],
        })
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "persona_unavailable"
    assert message.call_count == provider_call.call_count == 0
    assert persona_chat_db.get_messages_for_conversation(cid) == []


@pytest.mark.integration
def test_chat_endpoint_disables_provider_fallback_for_pinned_provider_auto_routing(
    authenticated_client,
    mock_chacha_db,
    setup_dependencies,
    execution_scoped_provider_credentials,
):
    request_data = ChatCompletionRequest(
        model="auto",
        api_provider="openai",
        messages=[ChatCompletionUserMessageParam(role="user", content="Route inside OpenAI")],
    )
    captured: dict[str, object] = {}

    async def fake_execute_non_stream_call(**kwargs):
        captured["enable_provider_fallback"] = kwargs.get("enable_provider_fallback")
        return {
            "id": "chatcmpl-auto-routing",
            "object": "chat.completion",
            "model": kwargs.get("model"),
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
        }

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            return_value=RoutingDecision(
                provider="openai",
                model="gpt-4.1-mini",
                canonical=True,
                decision_source="rules_router",
            ),
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openai",
                        "default_model": "gpt-4.1-mini",
                        "models_info": [
                            {
                                "name": "gpt-4.1-mini",
                                "tool_support": True,
                                "quality_rank": 10,
                            }
                        ],
                    }
                ],
                "default_provider": "openai",
            },
        ),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call",
            side_effect=fake_execute_non_stream_call,
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert response.status_code == status.HTTP_200_OK
    assert captured["enable_provider_fallback"] is False


@pytest.mark.integration
def test_chat_endpoint_auto_routing_uses_post_validation_tool_capabilities(
    authenticated_client,
    mock_chacha_db,
    setup_dependencies,
    execution_scoped_provider_credentials,
):
    request_data = ChatCompletionRequest(
        model="auto",
        messages=[ChatCompletionUserMessageParam(role="user", content="Route after tool injection")],
    )
    captured: dict[str, object] = {}

    def fake_route_model(**kwargs):
        captured["requested_capabilities"] = kwargs["request"].requested_capabilities
        return RoutingDecision(
            provider="openai",
            model="gpt-4.1-mini",
            canonical=True,
            decision_source="rules_router",
        )

    async def fake_execute_non_stream_call(**kwargs):
        return {
            "id": "chatcmpl-auto-routing",
            "object": "chat.completion",
            "model": kwargs.get("model"),
            "choices": [
                {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
        }

    async def fake_add_skill_tools(tools, **_kwargs):
        return [
            {
                "type": "function",
                "function": {"name": "skills.lookup", "parameters": {"type": "object"}},
            }
        ]

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.route_model",
            side_effect=fake_route_model,
        ),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openai",
                        "default_model": "gpt-4.1-mini",
                        "models_info": [
                            {
                                "name": "gpt-4.1-mini",
                                "tool_support": True,
                                "quality_rank": 10,
                            }
                        ],
                    }
                ],
                "default_provider": "openai",
            },
        ),
        patch(
            "tldw_Server_API.app.core.Skills.context_integration.add_skill_tool_to_tools_list_async",
            side_effect=fake_add_skill_tools,
        ),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call",
            side_effect=fake_execute_non_stream_call,
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert response.status_code == status.HTTP_200_OK
    assert captured["requested_capabilities"]["tools"] is True


def _refuse_after_router_admission(monkeypatch):
    """Admit the router preflight, then simulate a change in quota at the call itself."""
    from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work

    refuse_llm_work(monkeypatch)
    refusal = usage_quota_deps.llm_quota_refusal
    admitted = False

    async def allow_first_check(*args, **kwargs):
        nonlocal admitted
        if not admitted:
            admitted = True
            return None
        return await refusal(*args, **kwargs)

    monkeypatch.setattr(usage_quota_deps, "llm_quota_refusal", allow_first_check)


@pytest.mark.integration
def test_a_refused_router_call_is_not_a_provider_failure_and_the_request_gets_the_402(
    persona_chat_client,
    persona_chat_db,
    execution_scoped_provider_credentials,
    monkeypatch,
):
    """Refusal after the initial preflight must not mark the provider unhealthy."""
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402

    authenticated_client, headers, _ = persona_chat_client
    _refuse_after_router_admission(monkeypatch)
    request_data = ChatCompletionRequest(
        model="auto",
        api_provider="openrouter",
        messages=[ChatCompletionUserMessageParam(role="user", content="Summarize this")],
    )

    class _RecordingProviderManager:
        def __init__(self) -> None:
            self.failures: list[str] = []

        def record_failure(self, provider, error) -> None:
            self.failures.append(provider)

        def record_success(self, provider, latency) -> None:
            pass

        def get_available_provider(self, exclude=None):
            return None

    provider_manager = _RecordingProviderManager()
    dispatched: list[dict] = []

    async def refused_router_call(**kwargs):
        raise LLMQuotaExceededError(
            category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
        )

    def rules_route_model(**kwargs):
        return RoutingDecision(
            provider="openrouter",
            model="anthropic/claude-4.5-sonnet",
            canonical=True,
            decision_source="rules",
        )

    async def must_not_dispatch(**kwargs):
        dispatched.append(kwargs)
        raise AssertionError("dispatched")

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openrouter",
                        "default_model": "anthropic/claude-4.5-sonnet",
                        "models_info": [
                            {"name": "anthropic/claude-4.5-sonnet", "tool_support": True, "vision_support": True, "quality_rank": 20},
                            {"name": "openai/gpt-4.1-mini", "tool_support": True, "vision_support": True, "quality_rank": 10},
                        ],
                    }
                ],
                "default_provider": "openrouter",
            },
        ),
        patch(
            'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call_async',
            side_effect=refused_router_call,
            create=True,
        ),
        patch("tldw_Server_API.app.core.Chat.provider_manager.get_provider_manager", return_value=provider_manager),
        patch("tldw_Server_API.app.api.v1.endpoints.chat.route_model", side_effect=rules_route_model),
        patch("tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call", side_effect=must_not_dispatch),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", headers=headers, json=request_data.model_dump())

    assert_llm_quota_402(response)
    assert provider_manager.failures == []
    assert dispatched == []


@pytest.mark.integration
def test_a_refused_router_call_that_leaves_no_route_still_gets_the_402(
    persona_chat_client,
    persona_chat_db,
    execution_scoped_provider_credentials,
    monkeypatch,
):
    """Under failure_mode=error a refused router call leaves no route: the over-limit user gets the 402, not a 503."""
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402

    authenticated_client, headers, _ = persona_chat_client
    _refuse_after_router_admission(monkeypatch)
    request_data = ChatCompletionRequest(
        model="auto",
        api_provider="openrouter",
        routing={"failure_mode": "error"},
        messages=[ChatCompletionUserMessageParam(role="user", content="Summarize this")],
    )

    async def refused_router_call(**kwargs):
        raise LLMQuotaExceededError(
            category="llm_tokens_month", current=0, limit=0, message="Monthly LLM token limit reached", retry_after=60
        )

    with (
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={
                "providers": [
                    {
                        "name": "openrouter",
                        "default_model": "anthropic/claude-4.5-sonnet",
                        "models_info": [
                            {"name": "anthropic/claude-4.5-sonnet", "tool_support": True, "vision_support": True, "quality_rank": 20},
                            {"name": "openai/gpt-4.1-mini", "tool_support": True, "vision_support": True, "quality_rank": 10},
                        ],
                    }
                ],
                "default_provider": "openrouter",
            },
        ),
        patch(
            'tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call_async',
            side_effect=refused_router_call,
            create=True,
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", headers=headers, json=request_data.model_dump())

    assert_llm_quota_402(response)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("providers", "expected"),
    [
        (
            [{"name": "openai", "models_info": [{"name": "gpt-test", "tool_support": True, "quality_rank": 1}]}],
            (503, "auto_routing_failed"),
        ),
        ([], (400, "auto_routing_no_candidates")),
    ],
    ids=["no-decision", "no-candidates"],
)
def test_an_over_limit_user_keeps_the_routing_error_when_no_router_call_was_refused(
    authenticated_client, mock_chacha_db, setup_dependencies, monkeypatch, providers, expected
):
    """Only a router call refused at the call turns a lost route into the 402; other routing errors stay (TASK-13956)."""
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work

    refuse_llm_work(monkeypatch)
    request_data = ChatCompletionRequest(
        model="auto",
        messages=[ChatCompletionUserMessageParam(role="user", content="Route this")],
    )

    with (
        patch("tldw_Server_API.app.api.v1.endpoints.chat.route_model", return_value=None),
        patch(
            "tldw_Server_API.app.api.v1.endpoints.chat.get_configured_providers",
            return_value={"providers": providers, "default_provider": "openai"},
        ),
    ):
        response = authenticated_client.post("/api/v1/chat/completions", json=request_data.model_dump())

    assert (response.status_code, response.json()["detail"].get("error_code")) == expected


@pytest.mark.integration
@pytest.mark.parametrize(
    "denial, expected", [("size", 413), ("rate", 429), ("quota", 402), ("block", 400), ("redact", 200)]
)
def test_raw_admission_precedes_router_provider(
    persona_chat_client, make_service, monkeypatch, denial, expected, request
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work

    if denial == "redact":
        request.getfixturevalue("execution_scoped_provider_credentials")
    client, headers, _ = persona_chat_client
    make_service()
    content = "summarize forbidden" if denial == "block" else "summarize secret"
    if denial == "size":
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_validators.max_request_size_chars", lambda _: 20)
    if denial == "quota":
        refuse_llm_work(monkeypatch)
    decision = SimpleNamespace(allowed=denial != "rate", retry_after=5)
    if denial in {"rate", "redact"}:
        monkeypatch.setattr("tldw_Server_API.app.core.config.rg_enabled", lambda *_: True)
        governor = SimpleNamespace(
            check=AsyncMock(return_value=decision),
            reserve=AsyncMock(return_value=(decision, "token-hold")),
            commit=AsyncMock(),
        )
        monkeypatch.setattr(client.app.state, "rg_governor", governor, raising=False)
        loader = SimpleNamespace(get_policy=lambda _: {})
        monkeypatch.setattr(client.app.state, "rg_policy_loader", loader, raising=False)
    models = [
        {"name": name, "tool_support": True, "vision_support": True, "quality_rank": rank}
        for rank, name in [(20, "anthropic/claude-4.5-sonnet"), (10, "openai/gpt-4.1-mini")]
    ]
    listing = {"providers": [{"name": "openrouter", "default_model": models[0]["name"], "models_info": models}],
               "default_provider": "openrouter"}
    choice = '{"provider":"openrouter","model":"anthropic/claude-4.5-sonnet"}'
    with (
        patch.object(chat_endpoint, "get_configured_providers", return_value=listing),
        patch("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call_async",
              new_callable=AsyncMock, return_value={"choices": [{"message": {"content": choice}}]}) as router,
        patch("tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call",
              new_callable=AsyncMock, return_value={"id": "ok", "model": models[0]["name"], "object": "chat.completion",
                                                   "choices": [{"message": {"role": "assistant", "content": "ok"},
                                                                "finish_reason": "stop"}]}) as provider,
    ):
        response = client.post("/api/v1/chat/completions", headers=headers, json={
            "model": "auto", "api_provider": "openrouter", "messages": [{"role": "user", "content": content}],
        })
    assert response.status_code == expected, response.text
    if denial == "redact":
        governor.check.assert_awaited_once()
        governor.reserve.assert_awaited_once()
        router.assert_awaited_once()
        assert router.await_args is not None
        sent = str(router.await_args.kwargs["messages_payload"])
        assert "secret" not in sent and "[X]" in sent
        provider.assert_awaited_once()
    else:
        router.assert_not_awaited()
        provider.assert_not_awaited()
