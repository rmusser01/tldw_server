import asyncio
import threading

import pytest

from tldw_Server_API.app.core.Chat import command_router
from tldw_Server_API.tests.Moderation.conftest import make_service as make_service


@pytest.fixture(autouse=True)
def _relax_chat_rate_limits_for_command_tests(monkeypatch, _reset_chat_rate_limiter_between_tests):
    monkeypatch.setenv("TEST_CHAT_PER_USER_RPM", "1000")
    monkeypatch.setenv("TEST_CHAT_PER_CONVERSATION_RPM", "1000")
    monkeypatch.setenv("TEST_CHAT_GLOBAL_RPM", "1000")
    monkeypatch.setenv("TEST_CHAT_TOKENS_PER_MINUTE", "1000000")
    monkeypatch.setenv("TEST_CHAT_BURST_MULTIPLIER", "1.0")
    from tldw_Server_API.app.core.Chat.rate_limiter import initialize_rate_limiter
    initialize_rate_limiter()
    yield


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chat_command_concurrency_respects_rate_limit(
    credentialed_async_client,
    auth_headers,
    monkeypatch,
):
    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    monkeypatch.setenv("CHAT_COMMANDS_RATE_LIMIT_USER", "1")
    monkeypatch.setenv("CHAT_COMMANDS_RATE_LIMIT_GLOBAL", "100")
    monkeypatch.setenv("CHAT_COMMAND_INJECTION_MODE", "system")

    from tldw_Server_API.app.core.Moderation import async_execution

    # Keep all ten HTTP requests concurrent without racing the independent
    # four-worker moderation limit. The audit suite covers saturation.
    moderation_slots = asyncio.Semaphore(4)
    offload = async_execution._run_moderation_offload

    async def queued_offload(call, *, scope):
        async with moderation_slots:
            return await offload(call, scope=scope)

    monkeypatch.setattr(async_execution, "_run_moderation_offload", queued_offload)

    command_router._buckets.clear()
    command_router._global_buckets.clear()

    lock = threading.Lock()
    results = {"ok": 0, "rate_limited": 0}

    original_async_dispatch = command_router.async_dispatch_command

    async def wrapped_async_dispatch(ctx, name, args):
        fixed_ctx = command_router.CommandContext(
            user_id="concurrency-user",
            conversation_id=ctx.conversation_id,
            request_meta=ctx.request_meta,
            auth_user_id=ctx.auth_user_id,
        )
        res = await original_async_dispatch(fixed_ctx, name, args)
        with lock:
            if res.ok:
                results["ok"] += 1
            else:
                results["rate_limited"] += 1
        return res

    monkeypatch.setattr(command_router, "async_dispatch_command", wrapped_async_dispatch)

    def fake_call(**kwargs):
        return {
            "id": "mock",
            "object": "chat.completion",
            "created": 0,
            "model": kwargs.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    monkeypatch.setattr('tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call', fake_call)

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "/time"}],
        "stream": False,
    }

    async def call():
        return await credentialed_async_client.post(
            "/api/v1/chat/completions",
            json=payload,
            headers=auth_headers,
        )

    responses = await asyncio.gather(*[call() for _ in range(10)])
    failures = []
    for response in responses:
        if response.status_code != 200:
            detail = response.json().get("detail") if "application/json" in response.headers.get("content-type", "") else None
            code = detail.get("error_code") if isinstance(detail, dict) else None
            failures.append((response.status_code, response.headers.get("x-request-id"), code))
    assert not failures, "Unexpected status, request ID, and error code"
    assert results["ok"] + results["rate_limited"] == 10
    assert results["ok"] <= 1
    assert results["rate_limited"] >= 1


@pytest.mark.integration
@pytest.mark.parametrize("denial, expected", [("size", 413), ("rate", 429), ("quota", 402), ("block", 400)])
def test_raw_admission_precedes_command_dispatch(
    credentialed_test_client, auth_headers, make_service, monkeypatch, denial, expected
):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Chat import rate_limiter
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work

    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    make_service()
    content = "/time forbidden" if denial == "block" else "/time"
    if denial == "size":
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_validators.max_request_size_chars", lambda _: 20)
    if denial == "quota":
        refuse_llm_work(monkeypatch)
    if denial == "rate":
        monkeypatch.setattr("tldw_Server_API.app.core.config.rg_enabled", lambda *_: False)
        monkeypatch.setattr(rate_limiter.ConversationRateLimiter, "check_rate_limit",
                            AsyncMock(return_value=(False, "Token rate limit exceeded")))
    dispatch = AsyncMock(wraps=command_router.async_dispatch_command)
    monkeypatch.setattr(command_router, "async_dispatch_command", dispatch)
    provider = AsyncMock()
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.execute_non_stream_call", provider)
    response = credentialed_test_client.post(
        "/api/v1/chat/completions", headers=auth_headers,
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": content}]},
    )
    assert response.status_code == expected, response.text
    dispatch.assert_not_awaited()
    provider.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["system", "preface", "replace", "oversized"])
def test_command_admission_authorizes_redacted_arguments_and_checks_injection(
    credentialed_test_client, auth_headers, make_service, monkeypatch, mode
):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.Chat import completion_admission

    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    monkeypatch.setattr(command_router, "_buckets", command_router.UserCommandBuckets())
    monkeypatch.setattr(command_router, "_global_buckets", {})
    authorize = Mock(wraps=command_router.authorize_command)
    monkeypatch.setattr(command_router, "authorize_command", authorize)
    make_service()
    handler = Mock(return_value=command_router.CommandResult(True, "time", "answer secret", {}))
    monkeypatch.setattr(command_router._registry["time"], "handler", handler)
    sent = []
    monitor = Mock()
    monkeypatch.setattr(completion_admission, "get_topic_monitoring_service", lambda: monitor)

    def complete(**kwargs):
        messages = list(kwargs["messages_payload"])
        if kwargs.get("system_message"):
            messages.append({"role": "system", "content": kwargs["system_message"]})
        sent.append(messages)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call", complete)
    if mode == "oversized":
        validate = completion_admission.validate_request_size

        def bounded(payload):
            if "answer" in payload:
                raise ValueError("Request too large")
            return validate(payload)

        monkeypatch.setattr(completion_admission, "validate_request_size", bounded)

    response = credentialed_test_client.post(
        "/api/v1/chat/completions", headers=auth_headers,
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "earlier turn"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "/time secret"},
            ],
            "slash_command_injection_mode": "preface" if mode == "oversized" else mode,
        },
    )
    authorize.assert_called_once()
    handler.assert_called_once()
    assert handler.call_args.args[1] == "[X]"
    if mode == "oversized":
        assert response.status_code == 413 and not sent
    else:
        assert response.status_code == 200, response.text
        assert len(sent) == 1 and "secret" not in str(sent)
        observed = [call.kwargs["text"] for call in monitor.schedule_evaluate_and_alert.call_args_list]
        assert observed.count("earlier turn") == 1
        expected_role = "system" if mode == "system" else "user"
        assert any(m["role"] == expected_role and "answer [X]" in str(m["content"]) for m in sent[0])
