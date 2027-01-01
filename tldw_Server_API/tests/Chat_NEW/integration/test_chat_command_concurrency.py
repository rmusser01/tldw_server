import asyncio
import threading
import time

import pytest

from tldw_Server_API.app.core.Chat import command_router
from tldw_Server_API.app.core.Moderation import async_execution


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

    # Moderation admits four offloads and refuses the rest with 503 by design.
    # Queue for those slots so a slow runner still exercises the command limit.
    slots = asyncio.Semaphore(4)
    run_offload = async_execution._run_moderation_offload

    async def queued_offload(call, *, scope):
        queued_at = time.monotonic()
        async with slots:
            # Each call keeps its full moderation deadline once it holds a slot.
            scope.deadline += time.monotonic() - queued_at
            return await run_offload(call, scope=scope)

    monkeypatch.setattr(async_execution, "_run_moderation_offload", queued_offload)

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
