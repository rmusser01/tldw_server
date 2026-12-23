"""The gateway's pre-call and post-call policy hooks (TASK-13950.13, PR D)."""

import gc
import threading
import warnings

import pytest

from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy
from tldw_Server_API.app.core.MCP_unified.modules.implementations.quizzes_module import QuizzesModule
from tldw_Server_API.app.core.RAG.rag_service.generation import GenerationConfig, LLMGenerator
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id, llm_call_context
from tldw_Server_API.app.core.Workflows.adapters.llm import run_llm_adapter

pytestmark = pytest.mark.unit


class _Adapter:
    """Answers every call with one fixed completion, or a two-chunk stream."""

    def chat(self, request, *, timeout=None):
        return {"choices": [{"message": {"role": "assistant", "content": '{"intent": "factual"}'}}],
                "seen_request": dict(request)}

    def stream(self, request, *, timeout=None):
        return iter(["data: a\n\n", "data: b\n\n"])

    async def astream(self, request, *, timeout=None):
        for chunk in ("data: a\n\n", "data: b\n\n"):
            yield chunk


class _Registry:
    def get_adapter(self, name):
        return _Adapter()


class _Refused(Exception):
    pass


_CALL = {"api_endpoint": "e2e-fake", "model": "m", "api_key": "k", "messages_payload": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def fake_provider(monkeypatch):
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.setattr(gateway, "_get_llm_registry", lambda: _Registry())


@pytest.fixture
def recorded():
    calls = {"pre": [], "post": []}
    remove = gateway.add_policy_hooks(
        pre_call=lambda call: calls["pre"].append((call.surface, call.provider)),
        post_call=lambda call, result: (calls["post"].append(call.surface), result)[1],
    )
    yield calls
    remove()


def test_replace_policy_hooks_preserves_order_and_captured_pair(monkeypatch):
    monkeypatch.setattr(gateway, "_POLICY_HOOKS", [])
    seen = []
    old = seen.append
    new = seen.extend
    remove_old = gateway.add_policy_hooks(pre_call=old)
    remove_last = gateway.add_policy_hooks(pre_call=seen.count)
    captured = tuple(gateway._POLICY_HOOKS)
    remove_new = gateway.replace_policy_hooks((old, None), pre_call=new)
    remove_old()
    assert captured[0] == (old, None)
    assert tuple(gateway._POLICY_HOOKS) == ((new, None), captured[1])
    remove_new()
    remove_last()
    assert not gateway._POLICY_HOOKS


def test_split_hooks_keep_the_original_stream_handler_after_removal(monkeypatch):
    monkeypatch.setattr(gateway, "_POLICY_HOOKS", [])
    call = gateway.GatewayCall("media.summarization", "fake", {}, True, None)
    remove = gateway.add_policy_hooks(post_call=lambda _call, data: (s.upper() for s in data))
    gateway.run_policy_pre_hooks(call)
    remove()
    gateway.add_policy_hooks(post_call=lambda _call, data: iter(["replacement"]))
    assert list(gateway.run_policy_post_hooks(call, iter(["original"]))) == ["ORIGINAL"]


def test_no_hook_is_registered_by_default_and_calls_are_unchanged(fake_provider):
    from tldw_Server_API.app.core.Moderation.gateway_hooks import _unregister

    _unregister()  # an app lifespan earlier in the process may have registered the moderation pair
    assert gateway._POLICY_HOOKS == []
    assert gateway.perform_chat_api_call(**_CALL)["choices"][0]["message"]["content"] == '{"intent": "factual"}'


async def _workflow():
    return await run_llm_adapter({"provider": "e2e-fake", "model": "m", "prompt": "hi", "api_key": "k"}, {"user_id": "1"})


async def _rag():  # RAG answer generation, the surface .27 moderates (rag_service/generation.py, perform_chat_api_call_async)
    config = GenerationConfig(provider="e2e-fake", model="m", api_key="k", streaming=False)
    return await LLMGenerator(config)._call_llm("hi")


async def _mcp():  # the weakest driver: a private method on an instance built without __init__
    return await QuizzesModule.__new__(QuizzesModule)._call_llm("make a quiz", provider="e2e-fake", model="m")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drive", "surface"),
    [(_workflow, "workflows.step"), (_rag, "rag.generation"), (_mcp, "study.quizzes")],
    ids=["workflows", "rag", "mcp"],
)
async def test_a_registered_hook_fires_for_workflow_rag_and_mcp_calls(fake_provider, recorded, drive, surface):
    result = await drive()

    assert result is not None
    assert recorded["pre"] == [(surface, "e2e-fake")]
    assert recorded["post"] == [surface]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_a_pre_call_refusal_reaches_the_caller_unchanged_and_skips_the_provider(fake_provider, monkeypatch, mode):
    refusal = _Refused("refused by policy")

    def refuse(call):
        raise refusal

    monkeypatch.setattr(_Adapter, "chat", lambda self, request, **kw: pytest.fail("provider called after a refusal"))
    remove = gateway.add_policy_hooks(pre_call=refuse)
    try:
        with pytest.raises(_Refused) as raised:
            kwargs = {**_CALL, "call_policy": ProviderCallPolicy(privacy_safe_errors=True)}
            if mode == "sync":
                gateway.perform_chat_api_call(**kwargs)
            else:
                await gateway.perform_chat_api_call_async(**kwargs)
    finally:
        remove()

    assert raised.value is refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_a_hook_registered_during_a_call_gets_neither_stage_of_it(fake_provider, mode):
    late = []
    late_removers = []

    def register_late(call):
        if not late_removers:
            late_removers.append(gateway.add_policy_hooks(
                pre_call=lambda c: late.append("pre"),
                post_call=lambda c, result: (late.append("post"), result)[1],
            ))

    async def call_gateway():
        if mode == "sync":
            return gateway.perform_chat_api_call(**_CALL)
        return await gateway.perform_chat_api_call_async(**_CALL)

    remove = gateway.add_policy_hooks(pre_call=register_late)
    try:
        first = await call_gateway()
        during_first = list(late)
        await call_gateway()
    finally:
        remove()
        for remove_late in late_removers:
            remove_late()

    assert first["choices"][0]["message"]["content"] == '{"intent": "factual"}'
    assert during_first == []
    assert late == ["pre", "post"]


def test_a_post_call_hook_can_wrap_a_sync_stream(fake_provider):
    remove = gateway.add_policy_hooks(post_call=lambda call, result: (chunk.upper() for chunk in result))
    try:
        assert list(gateway.perform_chat_api_call(**_CALL, streaming=True)) == ["DATA: A\n\n", "DATA: B\n\n"]
    finally:
        remove()


@pytest.mark.asyncio
async def test_a_post_call_hook_can_wrap_an_async_stream(fake_provider):
    def upper(call, stream):
        async def wrapper():
            async for chunk in stream:
                yield chunk.upper()

        return wrapper()

    remove = gateway.add_policy_hooks(post_call=upper)
    try:
        stream = await gateway.perform_chat_api_call_async(**_CALL, streaming=True)
        assert [c async for c in stream] == ["DATA: A\n\n", "DATA: B\n\n"]
    finally:
        remove()


def test_the_surface_id_reaches_hooks_but_not_the_provider(fake_provider):
    seen = {}

    def redact(call):
        seen["surface"] = call.surface
        call.request["messages"] = [{"role": "user", "content": "[redacted]"}]

    remove = gateway.add_policy_hooks(pre_call=redact)
    try:
        result = gateway.perform_chat_api_call(**_CALL, llm_surface="chat.completions")
    finally:
        remove()

    assert result["seen_request"]["messages"] == [{"role": "user", "content": "[redacted]"}]
    assert "llm_surface" not in result["seen_request"]
    assert seen["surface"] == "chat.completions"


def test_an_async_hook_on_a_sync_call_is_a_type_error(fake_provider):
    async def async_pre(call):
        return None

    remove = gateway.add_policy_hooks(pre_call=async_pre)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match="async_pre"):
                gateway.perform_chat_api_call(**_CALL)
            gc.collect()
    finally:
        remove()

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning) and "never awaited" in str(w.message)]


def test_a_stream_wrapper_consumed_in_another_thread_sees_the_user(fake_provider):
    seen = []

    def wrap(call, stream):
        def wrapper():
            for chunk in stream:
                seen.append((call.user_id, current_llm_user_id()))
                yield chunk

        return wrapper()

    remove = gateway.add_policy_hooks(post_call=wrap)
    try:
        with llm_call_context(user_id=41):
            stream = gateway.perform_chat_api_call(**_CALL, streaming=True)
        chunks = []
        consumer = threading.Thread(target=lambda: chunks.extend(stream))  # a plain thread carries no context
        consumer.start()
        consumer.join(timeout=10)
    finally:
        remove()

    assert chunks == ["data: a\n\n", "data: b\n\n"]
    assert seen == [(41, None), (41, None)]  # the call kept the user; the consuming thread's context has none


def test_public_runners_run_the_registered_hooks_in_order(fake_provider):
    from tldw_Server_API.app.core.LLM_Calls.gateway import GatewayCall, run_policy_post_hooks, run_policy_pre_hooks

    order = []
    removers = [
        gateway.add_policy_hooks(
            pre_call=lambda call, n=n: order.append(("pre", n)),
            post_call=lambda call, result, n=n: (order.append(("post", n)), result + [n])[1],
        )
        for n in (1, 2)
    ]
    call = GatewayCall(surface=None, provider="e2e-fake", request={}, stream=False, user_id=None)
    try:
        run_policy_pre_hooks(call)
        assert run_policy_post_hooks(call, []) == [1, 2]
    finally:
        for remove in removers:
            remove()
    assert order == [("pre", 1), ("pre", 2), ("post", 1), ("post", 2)]
    assert run_policy_post_hooks(call, "same") == "same"


def test_public_runners_refuse_async_hooks(fake_provider):
    from tldw_Server_API.app.core.LLM_Calls.gateway import GatewayCall, run_policy_pre_hooks

    async def async_pre(call):
        return None

    remove = gateway.add_policy_hooks(pre_call=async_pre)
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with pytest.raises(TypeError, match="async_pre"):
                run_policy_pre_hooks(GatewayCall(surface=None, provider="p", request={}, stream=False, user_id=None))
    finally:
        remove()
