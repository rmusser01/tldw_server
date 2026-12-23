"""Standalone worker gateway policy lifetime and resolution (TASK-13950.205)."""

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Moderation import gateway_hooks as hooks
from tldw_Server_API.app.core.Moderation.moderation_service import ModerationService
from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context
from tldw_Server_API.tests.Moderation.conftest import PROVIDER, openai_frame, reply

pytestmark = pytest.mark.unit
SURFACE = "rag.generation"


def invoke(text="hi", *, stream=False, surface=SURFACE):
    return gateway.perform_chat_api_call(
        api_endpoint=PROVIDER,
        model="m",
        api_key="k",
        streaming=stream,
        messages_payload=[{"role": "user", "content": text}],
        llm_surface=surface,
    )


@pytest.fixture
def worker(make_service, monkeypatch):
    service = make_service()
    cache = Mock()
    cache.prepare.side_effect = assert_unlocked
    cache.current.return_value = service
    cache.async_current = AsyncMock(return_value=service)
    monkeypatch.setattr(hooks, "WorkerPolicy", lambda: cache)
    monkeypatch.setattr(service, "evaluator", service, raising=False)
    monkeypatch.setattr(hooks, "get_moderation_service", lambda: pytest.fail("API singleton accessed"))
    return cache


def assert_unlocked():
    assert not hooks._registration.lock.locked()


def test_worker_capture_survives_removal_and_stale_remover(worker, stub_llm_registry):
    def detach(call):
        remove()
        hooks.register_moderation_gateway_hooks()
        remove()

    first = gateway.add_policy_hooks(pre_call=detach)
    try:
        remove = hooks.register_moderation_gateway_hooks(worker=True)
        assert hooks.register_moderation_gateway_hooks(worker=True) is remove
        worker.prepare.assert_called_once()
        with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_REFUSAL):
            invoke("forbidden")
        assert stub_llm_registry.requests == []
    finally:
        first()
    assert list(gateway._POLICY_HOOKS) == [(hooks.pre_call, hooks.post_call)]


@pytest.mark.parametrize("worker_first", [True, False])
def test_api_wins_in_either_order(worker, worker_first, monkeypatch, make_service, stub_llm_registry):
    api = make_service(enabled=False)
    monkeypatch.setattr(hooks, "get_moderation_service", lambda: api)
    remove = hooks.register_moderation_gateway_hooks(worker=worker_first)
    assert hooks.register_moderation_gateway_hooks(worker=not worker_first) is remove
    hooks.register_moderation_gateway_hooks(worker=True)
    invoke("forbidden")
    assert len(gateway._POLICY_HOOKS) == 1
    assert worker.prepare.call_count == int(worker_first)
    worker.current.assert_not_called()
    remove()
    assert not gateway._POLICY_HOOKS


def test_captured_stream_uses_worker_evaluator_after_promotion(worker, stub_llm_registry):
    hooks.register_moderation_gateway_hooks(worker=True)
    stub_llm_registry.items = [openai_frame("secret")]
    stream = invoke(stream=True)
    hooks.register_moderation_gateway_hooks()
    assert "[X]" in "".join(stream)
    worker.current.assert_called_once()


def test_cold_failure_skips_exempt_and_recovers(worker, stub_llm_registry):
    hooks.register_moderation_gateway_hooks(worker=True)
    worker.current.side_effect = ValueError()
    for surface in (*hooks.EXEMPT_SURFACES, *hooks.CALLER_MODERATED_SURFACES):
        invoke(surface=surface)
    with hooks._evaluating():
        invoke()
    worker.current.assert_not_called()
    with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_UNCHECKED_REFUSAL):
        invoke()
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, None)
    result = gateway.run_policy_post_hooks(call, reply("secret"))
    assert result["choices"][0]["message"]["content"] == hooks.OUTPUT_REFUSAL
    worker.current.side_effect = None
    invoke()


@pytest.mark.asyncio
async def test_repeated_cold_failure_only_reports_sanitized_incident(monkeypatch):
    loader, incidents = Mock(), Mock()
    loader.load.side_effect = ReloadFailure("user_overrides", "invalid")
    cache = hooks.WorkerPolicy(loader, clock=lambda: 0.0, incidents=incidents)
    monkeypatch.setattr(hooks, "WorkerPolicy", lambda: cache)
    hooks.register_moderation_gateway_hooks(worker=True)
    pre, post = gateway._POLICY_HOOKS[0]
    warnings = []
    sink = hooks.logger.add(warnings.append, level="WARNING", filter=hooks.__name__)
    try:
        for is_async in (False, True, False, True):
            call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, 987654, is_async=is_async)
            with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_UNCHECKED_REFUSAL):
                if is_async:
                    await pre(call)
                else:
                    pre(call)
            result = post(call, reply("secret"))
            if is_async:
                result = await result
            assert result["choices"][0]["message"]["content"] == hooks.OUTPUT_REFUSAL
    finally:
        hooks.logger.remove(sink)
    incidents.report.assert_called_once_with("user_overrides", "invalid", "unavailable")
    assert warnings == []


@pytest.mark.asyncio
async def test_cold_refusal_closes_async_stream_before_first_frame(worker):
    hooks.register_moderation_gateway_hooks(worker=True)
    worker.async_current.side_effect = ReloadFailure("config", "unreadable")
    source = AsyncMock()
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, True, None, is_async=True)
    refused = await gateway._POLICY_HOOKS[0][1](call, source)
    await refused.__anext__()
    await refused.aclose()
    source.aclose.assert_awaited_once()
    source.__aiter__.assert_not_called()


@pytest.mark.asyncio
async def test_async_worker_post_only_redacts(worker):
    hooks.register_moderation_gateway_hooks(worker=True)
    _, post = gateway._POLICY_HOOKS[0]
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, None, is_async=True)
    result = await post(call, reply("secret"))
    assert result["choices"][0]["message"]["content"] == "[X]"
    worker.async_current.assert_awaited_once()
    worker.current.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError(), asyncio.CancelledError("close")])
async def test_cancel_post_only_closes_unread_source_once(worker, error):
    hooks.register_moderation_gateway_hooks(worker=True)
    _, post = gateway._POLICY_HOOKS[0]
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, True, None, is_async=True)
    source = AsyncMock()
    source.aclose.side_effect = error
    cancelled = asyncio.CancelledError("resolution")
    worker.async_current.side_effect = cancelled
    with pytest.raises(asyncio.CancelledError) as caught:
        await post(call, source)
    assert caught.value is cancelled
    source.aclose.assert_awaited_once()
    source.__aiter__.assert_not_called()
    assert not hasattr(call, "_moderation_policy")


@pytest.mark.asyncio
async def test_cancel_pre_during_refresh_then_retry_after_promotion(worker):
    entered = asyncio.Event()

    async def paused():
        entered.set()
        await asyncio.Event().wait()

    worker.async_current.side_effect = paused
    hooks.register_moderation_gateway_hooks(worker=True)
    pre, post = gateway._POLICY_HOOKS[0]
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, None, is_async=True)
    task = asyncio.create_task(pre(call))
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not hasattr(call, "_moderation_policy")
    worker.async_current.side_effect = None
    hooks.register_moderation_gateway_hooks()
    await pre(call)
    result = await post(call, reply("secret"))
    assert result["choices"][0]["message"]["content"] == "[X]"
    assert worker.async_current.await_count == 2


def test_worker_gateway_refreshes_persisted_files(make_service, tmp_path, monkeypatch, stub_llm_registry):
    from tldw_Server_API.app.core.Moderation.worker_refresh import WorkerPolicy

    api = make_service()
    factory = Mock(wraps=ModerationService.for_worker)
    monkeypatch.setattr(ModerationService, "for_worker", factory)
    now = [0.0]
    cache = WorkerPolicy(clock=lambda: now[0], incidents=Mock())
    monkeypatch.setattr(hooks, "WorkerPolicy", lambda: cache)
    monkeypatch.setattr(hooks, "get_moderation_service", lambda: pytest.fail("API singleton accessed"))
    hooks.register_moderation_gateway_hooks(worker=True)
    stub_llm_registry.items = [openai_frame("secret"), openai_frame(" newterm")]
    stream = invoke("newterm", stream=True)
    factory.assert_called_once()
    replacement = tmp_path / "replacement"
    replacement.write_text("newterm -> block\n")
    replacement.replace(tmp_path / "bl.txt")
    now[0] = 4.99
    invoke("newterm")
    now[0] = 5
    with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_REFUSAL):
        invoke("newterm")
    assert len(stub_llm_registry.requests) == 2
    assert "[X] newterm" in "".join(stream)

    with llm_call_context(user_id=7):
        (tmp_path / "uo.json").write_text('{"7":{"enabled":false}}')
        now[0] += 5
        invoke("newterm")
        (tmp_path / "uo.json").write_text("{}")
        now[0] += 5
        with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_REFUSAL):
            invoke("newterm")
    api.update_settings(categories_enabled=["PII"], persist=True)
    now[0] += 5
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, None)
    gateway.run_policy_pre_hooks(call)
    assert call._moderation_policy.categories_enabled == {"pii"}


@pytest.mark.asyncio
async def test_inflight_refresh_cannot_overwrite_api_promotion(make_service, monkeypatch, stub_llm_registry):
    from tldw_Server_API.app.core.Moderation.worker_policy import WorkerLoader

    api = make_service()
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loader = WorkerLoader()
    load = loader.load

    def paused(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return load(*args, **kwargs)

    monkeypatch.setattr(loader, "load", paused)
    cache = hooks.WorkerPolicy(loader, incidents=Mock())
    monkeypatch.setattr(hooks, "WorkerPolicy", lambda: cache)
    hooks.register_moderation_gateway_hooks(worker=True)
    task = asyncio.create_task(
        gateway.perform_chat_api_call_async(
            api_endpoint=PROVIDER,
            model="m",
            api_key="k",
            streaming=False,
            messages_payload=[{"role": "user", "content": "forbidden"}],
            llm_surface=SURFACE,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert not task.done()
        hooks.register_moderation_gateway_hooks()
        api.update_settings(categories_enabled=["api-only"], persist=False)
    finally:
        release.set()
    with pytest.raises(LLMPolicyRefusal, match=hooks.INPUT_REFUSAL):
        await task
    assert stub_llm_registry.requests == []
    call = gateway.GatewayCall(SURFACE, PROVIDER, {}, False, None)
    gateway.run_policy_pre_hooks(call)
    assert call._moderation_policy.categories_enabled == {"api-only"}
