"""Unit boundary tests for POST /api/v1/chat/completions/media/{media_id}."""

from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.utils import media_analysis
from tldw_Server_API.app.core.Chat import chat_service, completion_execution, rate_limiter, request_queue
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError

pytestmark = pytest.mark.unit


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


@pytest.mark.parametrize("window, stream, source_length, prompt, completion_cap, expected_status, error_code", [
    (1_000_000, False, 1_000_000, "", None, 200, None),
    (1_000_000, True, 1_000_000, "", None, 200, None),
    (1_000_000, False, 1_405_967, "", None, 503, "moderation_unavailable"),
    (1_000_000, True, 1_405_967, "", None, 503, "moderation_unavailable"),
    (16_384, True, 1_405_967, "", None, 413, "media_analysis_context_too_large"),
    (1_000_000, True, 0, "", None, 422, "media_analysis_no_content"),
    (1_000_000, False, 100, "/time", None, 200, None),
    (16_384, False, 100, "", 32_768, 413, "media_analysis_context_too_large"),
    (2_048, False, 100, "", 32, 200, None),
])
def test_saved_media_analysis_dispatches_the_whole_book_only_when_it_fits(
    monkeypatch, test_client, auth_headers, window, stream, source_length, prompt, completion_cap, expected_status, error_code
):
    token_cap = 1 if error_code == "media_analysis_context_too_large" else 1_000_000
    monkeypatch.setattr(rate_limiter.get_rate_limiter().config, "per_user_tokens_per_minute", token_cap)
    text = "x" * source_length
    dispatched = []
    execute_completion = completion_execution.execute_chat_completion

    async def execute_without_fallback(state, *args, **kwargs):
        assert not state.allow_provider_fallback_for_request
        return await execute_completion(state, *args, **kwargs)

    async def media_db(_request, current_user):
        assert current_user.id == 1
        yield object()

    def call_provider(**kwargs):
        dispatched.extend(kwargs["messages_payload"])
        if stream:
            return iter([
                'data: {"choices":[{"delta":{"content":"book analyzed"}}]}\n\n',
                "data: [DONE]\n\n",
            ])
        return {"choices": [{"message": {"role": "assistant", "content": "book analyzed"}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    monkeypatch.setenv("CHAT_COMMAND_INJECTION_MODE", "system")
    monkeypatch.setenv("CHAT_ENABLE_PROVIDER_FALLBACK", "1")
    monkeypatch.setenv("CHAT_ENFORCE_STRICT_MODEL_SELECTION", "0")
    monkeypatch.setattr(completion_execution, "execute_chat_completion", execute_without_fallback)
    monkeypatch.setitem(test_client.app.dependency_overrides, get_media_db_for_user, media_db)
    monkeypatch.setattr(
        media_analysis, "read_saved_media_text", lambda _db, media_id, **_kwargs: text if media_id == 42 else ""
    )
    monkeypatch.setattr(chat_service, "resolve_model_context_window", lambda *_args: window)
    monkeypatch.setattr(gateway, "perform_chat_api_call", call_provider)

    response = test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "model": "openai/gpt-4o-mini", "stream": stream,
            "messages": [{"role": "user", "content": prompt}],
            **({"max_completion_tokens": completion_cap} if completion_cap is not None else {}),
        },
    )
    assert response.status_code == expected_status, response.text
    if expected_status == 200:
        assert _message_text(dispatched[-1]) == (f"{prompt}\n\n{text}" if prompt else text)
        metadata = (
            json.loads(response.text.splitlines()[0].removeprefix("data: "))
            if stream else response.json()
        )
        assert metadata["tldw_media_source_sha256"] == media_analysis.media_source_sha256(text)
    else:
        error_field = "error_code" if expected_status == 503 else "code"
        assert response.json()["detail"][error_field] == error_code
        assert dispatched == []


@pytest.mark.parametrize("store_unavailable", [False, True])
def test_saved_media_analysis_resolves_the_default_model_once(
    monkeypatch, test_client, auth_headers, store_unavailable
):
    lookups = []
    checked_models = []

    async def media_db(_request, _user):
        yield object()

    def default_model(provider):
        lookups.append(provider)
        if store_unavailable:
            raise ByokResolutionError("credential_store_unavailable", provider)
        return "gpt-4o-mini"

    def context_window(provider, model):
        checked_models.append((provider, model))
        return 1_000_000

    def call_provider(**kwargs):
        assert kwargs["model"] == "gpt-4o-mini"
        return {"choices": [{"message": {"role": "assistant", "content": "analysis"}}]}

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setitem(test_client.app.dependency_overrides, get_media_db_for_user, media_db)
    monkeypatch.setattr(media_analysis, "read_saved_media_text", lambda *_args, **_kwargs: "saved text")
    monkeypatch.setattr(llm_provider_overrides, "get_override_default_model", default_model)
    monkeypatch.setattr(chat_service, "resolve_model_context_window", context_window)
    monkeypatch.setattr(gateway, "perform_chat_api_call", call_provider)

    response = test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"api_provider": "openai", "messages": [{"role": "user", "content": "Summarize"}]},
    )
    if store_unavailable:
        assert response.status_code == 503, response.text
        assert response.json()["detail"]["error_code"] == "credential_store_unavailable"
        assert checked_models == []
    else:
        assert response.status_code == 200, response.text
        assert checked_models == [("openai", "gpt-4o-mini")]
    assert lookups == ["openai"]


@pytest.fixture
def saved_media_boundary(monkeypatch, credentialed_test_client):
    text = "Stored source for analysis."
    lookups = []
    dispatched = []
    checked = []

    async def media_db(_request, current_user):
        assert current_user.id == 1
        yield object()

    def read_source(_db, media_id, *, owner_user_id):
        lookups.append((media_id, owner_user_id))
        return text

    def context_window(provider, model):
        checked.append((provider, model))
        return 16_384

    def call_provider(**kwargs):
        dispatched.append((kwargs["api_endpoint"], kwargs["model"], kwargs["messages_payload"]))
        if kwargs.get("streaming") or kwargs.get("stream"):
            forged = {
                "tldw_media_source_sha256": "0" * 64,
                "choices": [{"delta": {"content": "Analysis"}}],
            }
            return iter(["data: " + json.dumps(forged) + "\n\n", "data: [DONE]\n\n"])
        return "Analysis"

    monkeypatch.setenv("CHAT_ENFORCE_STRICT_MODEL_SELECTION", "0")
    monkeypatch.setitem(credentialed_test_client.app.dependency_overrides, get_media_db_for_user, media_db)
    monkeypatch.setattr(media_analysis, "read_saved_media_text", read_source)
    monkeypatch.setattr(chat_service, "resolve_model_context_window", context_window)
    monkeypatch.setattr(gateway, "perform_chat_api_call", call_provider)
    return text, lookups, dispatched, checked


def test_saved_media_analysis_does_not_call_auto_router(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    routed = []

    async def route(*args, **kwargs):
        routed.append(True)
        return None, {}

    monkeypatch.setattr(auto_select, "select_auto_route", route)
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"model": " AUTO ", "messages": [{"role": "user", "content": "Summarize"}]},
    )
    assert response.status_code == 400, response.text
    assert routed == []
    assert saved_media_boundary[1:] == ([], [], [])


def test_saved_media_analysis_refuses_alternate_provider_models(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-openrouter-key")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "api_provider": "openrouter",
            "model": "openai/gpt-4o-mini",
            "extra_body": {"models": ["openai/other-model"]},
            "messages": [{"role": "user", "content": "Summarize"}],
        },
    )

    assert response.status_code == 400, response.text
    assert response.json()["detail"]["code"] == "media_analysis_explicit_model_required"
    assert saved_media_boundary[1:] == ([], [], [])


def test_saved_media_analysis_dispatches_the_same_provider_it_checked(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary
):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setattr(
        llm_provider_overrides, "get_override_default_model", lambda _provider: "fixture-local-default"
    )
    monkeypatch.setattr(
        chat_service, "resolve_provider_and_model", lambda **_kwargs: ("local-llm", "", "local-llm", "", {})
    )
    monkeypatch.setenv("CHAT_FORCE_NORMALIZE_STRING_RESPONSES", "true")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={"messages": [{"role": "user", "content": "Summarize"}]},
    )
    assert response.status_code == 200, response.text
    _, lookups, dispatched, checked = saved_media_boundary
    assert lookups == [(42, 1)]
    assert checked == [("local-llm", "fixture-local-default")]
    assert [(provider, model) for provider, model, _ in dispatched] == checked


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_saved_media_analysis_emits_one_server_owned_source_hash(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary, stream
):
    monkeypatch.setenv("CHAT_FORCE_NORMALIZE_STRING_RESPONSES", "false")
    response = credentialed_test_client.post(
        "/api/v1/chat/completions/media/42",
        headers=auth_headers,
        json={
            "model": "openai/gpt-4o-mini",
            "stream": stream,
            "messages": [{"role": "user", "content": "Summarize"}],
        },
    )
    assert response.status_code == 200, response.text
    text, lookups, dispatched, _ = saved_media_boundary
    frames = (
        [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ] if stream else [response.json()]
    )
    assert [frame["tldw_media_source_sha256"] for frame in frames if "tldw_media_source_sha256" in frame] == [
        media_analysis.media_source_sha256(text)
    ]
    choices = [choice for frame in frames for choice in frame.get("choices", [])]
    assert any((choice.get("delta") or choice.get("message") or {}).get("content") == "Analysis" for choice in choices)
    assert lookups == [(42, 1)]
    assert len(dispatched) == 1
    assert _message_text(dispatched[0][2][-1]) == "Summarize\n\n" + text


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("outcome", ["admitted", "context-too-large", "queue-refused"])
def test_saved_media_analysis_gates_real_queue_before_provider(
    monkeypatch, credentialed_test_client, auth_headers, saved_media_boundary, stream, outcome
):
    text, _, dispatched, _ = saved_media_boundary
    client = credentialed_test_client
    queue = request_queue.RequestQueue(max_queue_size=2, max_concurrent=1, timeout=5)
    enqueue = queue.enqueue
    estimates = []
    expanded_estimates = []

    async def observe_enqueue(*args, **kwargs):
        estimates.append(kwargs["estimated_tokens"])
        if outcome == "queue-refused":
            raise ValueError("rate limit reached")
        return await enqueue(*args, **kwargs)

    estimate = chat_service.estimate_tokens_from_json

    def observe_estimate(request_json):
        tokens = estimate(request_json)
        prompt = json.loads(request_json)["messages"][-1]["content"]
        if prompt == "Summarize\n\n" + text:
            expanded_estimates.append(tokens)
        return tokens

    monkeypatch.setattr(queue, "enqueue", observe_enqueue)
    monkeypatch.setattr(chat_service, "estimate_tokens_from_json", observe_estimate)
    monkeypatch.setattr(request_queue, "_request_queue", queue)
    monkeypatch.setattr(completion_execution, "_queued_execution_enabled", lambda _deps: True)
    if outcome == "context-too-large":
        monkeypatch.setattr(chat_service, "resolve_model_context_window", lambda *_args: 1)
    monkeypatch.setenv("FORCE_CHAT_QUEUE_IN_TESTS", "1")
    client.portal.call(queue.start)
    try:
        response = client.post(
            "/api/v1/chat/completions/media/42",
            headers=auth_headers,
            json={
                "model": "openai/gpt-4o-mini",
                "stream": stream,
                "messages": [{"role": "user", "content": "Summarize"}],
            },
        )
    finally:
        client.portal.call(queue.stop)

    expected = {"admitted": 200, "context-too-large": 413, "queue-refused": 429}
    assert response.status_code == expected[outcome], response.text
    assert len(expanded_estimates) == 1
    if outcome == "context-too-large":
        assert estimates == []
    else:
        assert estimates == expanded_estimates
    assert len(dispatched) == int(outcome == "admitted")
    if outcome != "admitted":
        assert "tldw_media_source_sha256" not in response.text
