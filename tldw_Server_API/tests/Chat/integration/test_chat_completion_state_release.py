"""A finished chat request must not stay in memory until the cyclic GC (TASK-13950.26 PR F1).

The handler's nested closures capture its per-call state and the state stores closures, so without a release
step the request body, DB handle and credentials outlive the request. The probe is a weakref to the
``refresh_provider_params`` closure that the handler hands to the executor (a per-call closure over the call
state); with the GC off, only refcounting can free it. The executors are wrapped at their core entry points.
"""

import contextlib
import gc
import weakref
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chat import call_state, chat_service
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime
from tldw_Server_API.tests.Chat.integration.test_chat_completion_error_ladder import (  # noqa: F401 (fixtures)
    _BODY,
    _stream_text,
    recorded_usage,
    stub_registry,
)

pytestmark = pytest.mark.integration


@contextmanager
def _gc_off():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@pytest.fixture
def probe(monkeypatch):
    """A weak reference to the per-call closure the non-stream executor receives; the executor still runs."""
    refs = []
    original_non_stream = chat_service.execute_non_stream_call

    async def non_stream(**kwargs):
        refs.append(weakref.ref(kwargs["refresh_provider_params"]))
        return await original_non_stream(**kwargs)

    monkeypatch.setattr(chat_service, "execute_non_stream_call", non_stream)
    return refs


def test_non_stream_success_frees_the_call_by_refcount(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, probe, state_refs
):
    with _gc_off():
        response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)
        assert response.status_code == 200, response.text
        assert len(probe) == 1
        assert probe[0]() is None
        (state_ref,) = state_refs  # the call object itself, not only one closure: a slot left set keeps it alive
        assert state_ref() is None


@pytest.fixture
def state_refs(monkeypatch):
    """Weak references to every ``ChatCompletionCall`` the handler builds; nothing here keeps a state alive."""
    refs = []
    build = call_state.ChatCompletionCall.from_call_locals.__func__

    def spy(cls, values, /):
        state = build(cls, values)
        refs.append(weakref.ref(state))
        return state

    monkeypatch.setattr(call_state.ChatCompletionCall, "from_call_locals", classmethod(spy))
    return refs


@pytest.fixture
def seen_states(monkeypatch):
    """Every ``ChatCompletionCall`` the handler builds (the class is core, so patching it is not an endpoint patch)."""
    seen = []
    build = call_state.ChatCompletionCall.from_call_locals.__func__

    def spy(cls, values, /):
        state = build(cls, values)
        seen.append(state)
        return state

    monkeypatch.setattr(call_state.ChatCompletionCall, "from_call_locals", classmethod(spy))
    return seen


def _closure_slots_still_set(state):
    still_set = []
    for name in call_state.CHAT_COMPLETION_CLOSURE_SLOTS:
        with contextlib.suppress(UnboundLocalError):
            getattr(state, name)
            still_set.append(name)
    return still_set


# The error and stream paths hold other references at the base too (an exception traceback, the response), so
# a refcount probe cannot isolate this change there. These two read the state itself, which the base lacks.
def test_non_stream_error_leaves_no_closure_on_the_call(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, monkeypatch, seen_states
):
    async def explode(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(chat_service, "execute_non_stream_call", explode)
    response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)

    assert response.status_code == 500
    (state,) = seen_states
    assert _closure_slots_still_set(state) == []
    assert state.request_data is not None  # plain data is kept


def test_stream_leaves_no_closure_on_the_call_when_the_body_ends(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, seen_states
):
    response = authenticated_client.post("/api/v1/chat/completions", json={**_BODY, "stream": True})

    assert _stream_text(response) == "provider reply"
    (state,) = seen_states
    assert _closure_slots_still_set(state) == []


def test_stream_callbacks_still_work_before_release(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, recorded_usage
):
    cid = mock_chacha_db.add_conversation({"character_id": 1, "title": "release guard"})
    body = {**_BODY, "stream": True, "save_to_db": True, "conversation_id": cid}
    response = authenticated_client.post("/api/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    assert _stream_text(response) == "provider reply"
    assert len(recorded_usage) == 1
    roles = [m["sender"] for m in mock_chacha_db.get_messages_for_conversation(cid)]
    assert roles.count("assistant") == 1


@pytest.fixture
def credential_events(monkeypatch):
    """An ordered log of the provider stream's chunks and of every ``ProviderCredentialRuntime.close`` call.

    The provider stub has the ladder file's shape, with a ``chunk`` event per frame it yields; ``close`` is
    wrapped on the core class (not on an endpoint).
    """
    events = []
    original_close = ProviderCredentialRuntime.close

    async def close(self):
        events.append("close")
        await original_close(self)

    def stream(request, *, timeout=None):
        def frames():
            for frame in (
                'data: {"choices":[{"index":0,"delta":{"content":"provider reply"}}]}\n\n',
                "data: [DONE]\n\n",
            ):
                events.append("chunk")
                yield frame

        return frames()

    def chat(request, *, timeout=None):
        events.append("chat")
        return {
            "id": "x", "object": "chat.completion", "model": "m",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "provider reply"}, "finish_reason": "stop"}],
        }

    adapter = SimpleNamespace(chat=chat, stream=stream, capabilities=lambda: {})
    registry = SimpleNamespace(get_adapter=lambda name: adapter, get_audited_call_policy_transport=lambda name: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setattr(gateway, "_get_llm_registry", lambda: registry)
    monkeypatch.setattr(ProviderCredentialRuntime, "close", close)
    return events


def test_the_stream_keeps_the_credential_runtime_open_until_its_body_ends(
    authenticated_client, mock_chacha_db, setup_dependencies, credential_events
):
    response = authenticated_client.post("/api/v1/chat/completions", json={**_BODY, "stream": True})
    assert response.status_code == 200, response.text
    assert _stream_text(response) == "provider reply"
    # the frames are produced after the handler returned; the runtime is closed once, after the last one
    assert credential_events == ["chunk", "chunk", "close"]


def test_a_non_stream_call_closes_the_credential_runtime_once_before_the_response_returns(
    authenticated_client, mock_chacha_db, setup_dependencies, credential_events
):
    response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)
    assert response.status_code == 200, response.text
    assert credential_events == ["chat", "close"]
