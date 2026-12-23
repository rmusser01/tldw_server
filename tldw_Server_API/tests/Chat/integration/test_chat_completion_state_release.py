"""A finished chat request must not stay in memory until the cyclic GC (TASK-13950.26 PR F1).

The handler's nested closures capture its per-call state and the state stores closures, so without a release
step the request body, DB handle and credentials outlive the request. The probe is a weakref to the
``refresh_provider_params`` closure that the handler hands to the executor (a per-call closure over the call
state); with the GC off, only refcounting can free it. The executors are wrapped at their core entry points.
"""

import asyncio
import contextlib
import gc
import json
import weakref
from contextlib import contextmanager
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Chat import call_state, chat_service
from tldw_Server_API.app.core.Chat.chat_metrics import ChatMetricsCollector
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime
from tldw_Server_API.tests.Chat.integration.test_chat_completion_error_ladder import (  # noqa: F401 -- pytest discovers the imported fixtures in this module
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


# Each list is what the base (9936b994af) produced; the head must produce the same.
EXPECTED_EVENTS = {
    # four provider frames drained while priming, the handler returns (released), the server gets the response (the
    # ``body`` messages are left out of the list); the runtime closes once, in the stream's cleanup, and the stream ends
    "ok": ["chunk"] * 4 + ["released", "start", "close", "end"],
    "raise_first": ["raise", "close", "released"],
    "raise_after": ["chunk", "chunk", "chunk", "raise", "released", "close"],
    # the handler's inner finally fails after the stream took ownership: the reset hands the runtime back to the handler
    "span_exit_fails": ["chunk"] * 4 + ["close", "released"],
}


@pytest.fixture
def provider_log(monkeypatch):
    """An ordered event log shared by the provider stub, ``ProviderCredentialRuntime.close`` and ``ChatCompletionCall.release``.

    Events: ``chunk`` (the provider produced a frame), ``released`` (the handler's state was released: the handler has
    returned), ``close`` (a runtime close), ``raise`` (the provider failed). ``mode`` picks the provider: ``ok``,
    ``raise_first`` (fails before any frame) or ``raise_after`` (fails after three frames). The stream layer drains the
    provider eagerly, so the provider's frames say nothing about the handler's lifetime; ``_drive`` adds ``start`` and
    ``body`` events for what the ASGI server receives, which is produced after the handler returned. Everything is
    wrapped on core classes, nothing on an endpoint.
    """
    log = SimpleNamespace(events=[], mode="ok")
    original_close = ProviderCredentialRuntime.close
    original_release = call_state.ChatCompletionCall.release

    async def close(self):
        log.events.append("close")
        await original_close(self)

    def release(self):
        log.events.append("released")
        original_release(self)

    def stream(request, *, timeout=None):
        def frames():
            if log.mode == "raise_first":
                log.events.append("raise")
                raise RuntimeError("provider down")
            for text in ("provider ", "re", "ply"):
                log.events.append("chunk")
                yield 'data: {"choices":[{"index":0,"delta":{"content":"%s"}}]}\n\n' % text
            if log.mode == "raise_after":
                log.events.append("raise")
                raise RuntimeError("provider died")
            log.events.append("chunk")
            yield "data: [DONE]\n\n"

        return frames()

    def chat(request, *, timeout=None):
        log.events.append("chat")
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
    monkeypatch.setattr(call_state.ChatCompletionCall, "release", release)
    return log


_STREAM_BODY = {**_BODY, "stream": True}


def _drive(app, auth_token, log):
    """Post the streaming request to the ASGI app directly and log what the server receives (``start``, ``body``, ``end``).

    A client that disconnects mid-stream cannot be driven this way: after ``http.disconnect`` the response still sends
    every message (the stream is not cancelled by ``receive`` on this ASGI spec), so that case is left out.
    """
    key = "Authorization" if get_settings().AUTH_MODE == "multi_user" else "X-API-KEY"
    payload = json.dumps(_STREAM_BODY).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/api/v1/chat/completions", "raw_path": b"/api/v1/chat/completions", "query_string": b"",
        "root_path": "", "server": ("testserver", 80), "client": ("127.0.0.1", 50000),
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()), (key.lower().encode(), auth_token.encode())],
    }
    status_codes = []

    async def run():
        wake = asyncio.Event()
        asked = False

        async def receive():
            nonlocal asked
            if not asked:
                asked = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await wake.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                status_codes.append(message["status"])
                log.events.append("start")
            elif message.get("body"):
                log.events.append("body")
            elif not message.get("more_body"):
                log.events.append("end")
                wake.set()

        await app(scope, receive, send)

    asyncio.run(run())
    return status_codes[0]


def test_the_stream_keeps_the_credential_runtime_open_until_its_body_ends(
    authenticated_client, mock_chacha_db, setup_dependencies, provider_log, auth_token
):
    assert _drive(authenticated_client.app, auth_token, provider_log) == 200
    # The provider is drained during priming; the handler returns and releases its state; only then does the server get
    # the response, and the runtime is closed once, by the stream's cleanup, while the body is being sent and before it ends.
    events = provider_log.events
    # how many ``body`` messages go out before the cleanup's ``close`` varies from run to run, so only their order is pinned
    assert [e for e in events if e != "body"] == EXPECTED_EVENTS["ok"]
    assert events.index("released") < events.index("start") < events.index("body") < events.index("close")


def test_a_non_stream_call_closes_the_credential_runtime_once_before_the_response_returns(
    authenticated_client, mock_chacha_db, setup_dependencies, provider_log
):
    response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)
    assert response.status_code == 200, response.text
    assert provider_log.events == ["chat", "close", "released"]


def test_a_provider_failure_before_the_first_frame_closes_the_runtime_once(
    authenticated_client, mock_chacha_db, setup_dependencies, provider_log
):
    provider_log.mode = "raise_first"
    response = authenticated_client.post("/api/v1/chat/completions", json=_STREAM_BODY)
    assert response.status_code >= 400, response.text
    assert provider_log.events == EXPECTED_EVENTS["raise_first"]


def test_a_provider_failure_after_the_stream_started_closes_the_runtime_once_after_it(
    authenticated_client, mock_chacha_db, setup_dependencies, provider_log
):
    provider_log.mode = "raise_after"
    response = authenticated_client.post("/api/v1/chat/completions", json=_STREAM_BODY)
    assert response.status_code == 200, response.text
    assert provider_log.events == EXPECTED_EVENTS["raise_after"]


def test_a_failure_in_the_handlers_inner_finally_after_the_stream_took_ownership_closes_the_runtime_once(
    authenticated_client, mock_chacha_db, setup_dependencies, provider_log, monkeypatch
):
    original = ChatMetricsCollector.track_request

    @asynccontextmanager
    async def failing_exit(self, *args, **kwargs):
        async with original(self, *args, **kwargs) as span:
            yield span
        raise RuntimeError("span exit failed")

    monkeypatch.setattr(ChatMetricsCollector, "track_request", failing_exit)
    with pytest.raises(RuntimeError, match="span exit failed"):
        authenticated_client.post("/api/v1/chat/completions", json=_STREAM_BODY)
    assert provider_log.events == EXPECTED_EVENTS["span_exit_fails"]
