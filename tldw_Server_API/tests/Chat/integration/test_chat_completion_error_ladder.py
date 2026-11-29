"""Characterization of ``create_chat_completion`` as it is at TASK-13950.26 PR D.

The exception-to-HTTP ladder, the gateway-policy refusal and stream/non-stream parity are recorded here before
the handler's use cases move (Tasks E-K). Each ``expected`` literal is what dev returned when this file was
written; never edit one to make a move pass. The LLM is stubbed at ``gateway._get_llm_registry``.
"""

import ast
import asyncio
import gc
import inspect
import json
import weakref
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.utils import chat_http_errors
from tldw_Server_API.app.api.v1.utils.chat_http_errors import chat_completion_error_response
from tldw_Server_API.app.core.Audit.unified_audit_service import MandatoryAuditWriteError
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.call_state import ChatCompletionCall
from tldw_Server_API.app.core.Chat.chat_exceptions import ChatErrorCode, ChatModuleException
from tldw_Server_API.app.core.exceptions import (
    ChatAuthenticationError,
    ChatConfigurationError,
    ChatModelNotAvailableError,
    LLMPolicyRefusal,
    LLMQuotaExceededError,
    ProviderCredentialTerminalError,
)
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError

pytestmark = pytest.mark.integration

_PROVIDER = "anthropic"  # outside chat.py's TEST_MODE mock set (openai, groq, mistral)
_BODY = {"model": "claude-3-5-haiku-20241022", "api_provider": _PROVIDER, "messages": [{"role": "user", "content": "hi"}]}
_USAGE = {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42}


def _chat(code):
    """A ``ChatModuleException`` with no ``user_message`` (the constructor defaults one), so the handler's fallback text shows."""
    exc = ChatModuleException(code, "internal detail")
    exc.user_message = None
    return exc


# (case id, exception factory); EXPECTED holds what dev returned for each
_LADDER = [
    ("credential_terminal", lambda: ProviderCredentialTerminalError("provider_configuration_invalid")),
    ("byok_resolution", lambda: ByokResolutionError("invalid_provider_credentials", "anthropic")),
    ("model_not_available", lambda: ChatModelNotAvailableError("anthropic", "claude-x")),
    ("chat_authentication", lambda: ChatAuthenticationError("bad key", provider="anthropic")),
    ("chat_configuration", lambda: ChatConfigurationError("bad config", provider="anthropic")),
    ("http_418", lambda: HTTPException(418, "teapot")),
    ("http_429", lambda: HTTPException(429, "slow")),
    ("policy_refusal", lambda: LLMPolicyRefusal("Input violates moderation policy")),
    ("quota_402", lambda: LLMQuotaExceededError(category="tokens", current=5, limit=3, message="over", retry_after=60)),
    ("module_invalid_request", lambda: _chat(ChatErrorCode.VAL_INVALID_REQUEST)),
    ("module_invalid_token", lambda: _chat(ChatErrorCode.AUTH_INVALID_TOKEN)),
    ("module_forbidden", lambda: _chat(ChatErrorCode.AUTH_INSUFFICIENT_PERMISSIONS)),
    ("module_not_found", lambda: _chat(ChatErrorCode.DB_NOT_FOUND)),
    ("module_rate_limit", lambda: _chat(ChatErrorCode.RATE_LIMIT_EXCEEDED)),
    ("module_too_long", lambda: _chat(ChatErrorCode.VAL_MESSAGE_TOO_LONG)),
    ("module_provider_error", lambda: _chat(ChatErrorCode.EXT_PROVIDER_ERROR)),
    ("module_configuration", lambda: _chat(ChatErrorCode.INT_CONFIGURATION_ERROR)),
    ("module_invalid_request_default", lambda: ChatModuleException(ChatErrorCode.VAL_INVALID_REQUEST, "internal detail")),
    ("module_invalid_token_default", lambda: ChatModuleException(ChatErrorCode.AUTH_INVALID_TOKEN, "internal detail")),
    ("module_forbidden_default", lambda: ChatModuleException(ChatErrorCode.AUTH_INSUFFICIENT_PERMISSIONS, "internal detail")),
    ("module_not_found_default", lambda: ChatModuleException(ChatErrorCode.DB_NOT_FOUND, "internal detail")),
    ("module_rate_limit_default", lambda: ChatModuleException(ChatErrorCode.RATE_LIMIT_EXCEEDED, "internal detail")),
    ("module_too_long_default", lambda: ChatModuleException(ChatErrorCode.VAL_MESSAGE_TOO_LONG, "internal detail")),
    ("module_provider_error_default", lambda: ChatModuleException(ChatErrorCode.EXT_PROVIDER_ERROR, "internal detail")),
    ("module_configuration_default", lambda: ChatModuleException(ChatErrorCode.INT_CONFIGURATION_ERROR, "internal detail")),
    ("mandatory_audit", lambda: MandatoryAuditWriteError("audit down")),
    ("value_error", lambda: ValueError("boom")),
]
_DEFAULT_MESSAGE = "An error occurred processing your request"  # the constructor-default user_message
_SERVER_ERROR = "An unexpected internal server error occurred."
_CREDENTIAL = {"error_code": "provider_configuration_invalid", "message": "The selected provider configuration is invalid."}
EXPECTED = {
    "credential_terminal": (503, _CREDENTIAL),
    "byok_resolution": (503, {"error_code": "invalid_provider_credentials", "message": "The selected provider credentials are invalid."}),
    "model_not_available": (400, {
        "error_code": "model_not_available",
        "message": "Model 'claude-x' is not available for provider 'anthropic'. Set api_provider to the model's provider, or use '<provider>/<model>'.",
        "provider": "anthropic",
        "model": "claude-x",
    }),
    "chat_authentication": (502, {
        "error_code": "provider_authentication_failed",
        "message": "The selected provider credentials could not be authenticated.",
    }),
    "chat_configuration": (503, _CREDENTIAL),
    "http_418": (500, _SERVER_ERROR),
    "http_429": (429, "slow"),
    "policy_refusal": (400, "Input violates moderation policy"),
    "quota_402": (402, {"error": "limit_exceeded", "category": "tokens", "current": 5, "limit": 3, "message": "over"}),
    "module_invalid_request": (400, "Invalid request."),
    "module_invalid_token": (401, "Unauthorized."),
    "module_forbidden": (403, "Forbidden."),
    "module_not_found": (404, "Not found."),
    "module_rate_limit": (429, "Rate limit exceeded. Please retry."),
    "module_too_long": (413, _SERVER_ERROR),
    "module_provider_error": (502, _SERVER_ERROR),
    "module_configuration": (503, _SERVER_ERROR),
    "module_invalid_request_default": (400, _DEFAULT_MESSAGE),
    "module_invalid_token_default": (401, _DEFAULT_MESSAGE),
    "module_forbidden_default": (403, _DEFAULT_MESSAGE),
    "module_not_found_default": (404, _DEFAULT_MESSAGE),
    "module_rate_limit_default": (429, _DEFAULT_MESSAGE),
    "module_too_long_default": (413, _DEFAULT_MESSAGE),
    "module_provider_error_default": (502, _DEFAULT_MESSAGE),
    "module_configuration_default": (503, _DEFAULT_MESSAGE),
    "mandatory_audit": (503, {
        "error_code": "mandatory_audit_unavailable",
        "message": "Mandatory audit persistence is currently unavailable",
    }),
    "value_error": (500, _SERVER_ERROR),
}


@pytest.fixture
def stub_registry(monkeypatch):
    """A provider adapter that replies ``provider reply`` and counts its calls."""
    calls = []

    def chat(request, *, timeout=None):
        calls.append("chat")
        return {"id": "x", "object": "chat.completion", "model": "m", "usage": dict(_USAGE),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "provider reply"}, "finish_reason": "stop"}]}

    def stream(request, *, timeout=None):
        calls.append("stream")
        return iter([
            'data: {"choices":[{"index":0,"delta":{"content":"provider reply"}}]}\n\n',
            'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":12,"total_tokens":42}}\n\n',
            "data: [DONE]\n\n",
        ])

    adapter = SimpleNamespace(chat=chat, stream=stream, capabilities=lambda: {})
    registry = SimpleNamespace(get_adapter=lambda name: adapter, get_audited_call_policy_transport=lambda name: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setattr(gateway, "_get_llm_registry", lambda: registry)
    return calls


@pytest.fixture
def recorded_usage(monkeypatch):
    rows = []

    async def log_llm_usage(**kwargs):
        rows.append((kwargs["prompt_tokens"], kwargs["completion_tokens"]))

    monkeypatch.setattr(chat_service, "log_llm_usage", log_llm_usage)
    return rows


@pytest.mark.parametrize("case", [c[0] for c in _LADDER])
def test_each_exception_maps_to_its_status(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, monkeypatch, case
):
    make = next(c[1] for c in _LADDER if c[0] == case)
    ran = []

    async def raiser(**kwargs):
        ran.append(1)
        raise make()

    monkeypatch.setattr(chat_service, "execute_non_stream_call", raiser)
    response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)

    assert len(ran) == 1
    assert (response.status_code, response.json().get("detail")) == EXPECTED[case]


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_gateway_policy_refusal_is_a_400_and_never_reaches_a_provider(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, stream
):
    def refuse(call):
        raise LLMPolicyRefusal("Input violates moderation policy")

    remove = gateway.add_policy_hooks(pre_call=refuse)
    try:
        response = authenticated_client.post("/api/v1/chat/completions", json={**_BODY, "stream": stream})
    finally:
        remove()

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Input violates moderation policy"}
    assert stub_registry == []


def _stream_text(response):
    out = []
    for line in response.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            for choice in json.loads(line[6:]).get("choices", []):
                out.append((choice.get("delta") or {}).get("content") or "")
    return "".join(out)


def test_stream_and_non_stream_return_the_same_reply_and_persist_once(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, recorded_usage
):
    ids = {}
    texts = {}
    for stream in (False, True):
        cid = mock_chacha_db.add_conversation({"character_id": 1, "title": f"parity {stream}"})
        ids[stream] = cid
        body = {**_BODY, "stream": stream, "save_to_db": True, "conversation_id": cid}
        response = authenticated_client.post("/api/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        texts[stream] = _stream_text(response) if stream else response.json()["choices"][0]["message"]["content"]
        assert len(recorded_usage) == len(texts)  # one usage row per call

    assert texts[False] == texts[True] == "provider reply"
    for cid in ids.values():
        roles = [m["sender"] for m in mock_chacha_db.get_messages_for_conversation(cid)]
        assert roles.count("assistant") == 1


def test_an_unexpected_error_logs_its_conversation_id(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, monkeypatch
):
    logged = []

    async def raiser(**kwargs):
        raise RuntimeError("boom")

    def record_log(self, level="error"):
        logged.append((self.code, level, self.details))

    monkeypatch.setattr(chat_service, "execute_non_stream_call", raiser)
    monkeypatch.setattr(ChatModuleException, "log", record_log)
    cid = mock_chacha_db.add_conversation({"character_id": 1, "title": "unexpected"})
    response = authenticated_client.post(
        "/api/v1/chat/completions", json={**_BODY, "save_to_db": True, "conversation_id": cid}
    )

    assert response.status_code == 500
    (code, level, details), = [entry for entry in logged if entry[0] == ChatErrorCode.INT_UNEXPECTED_ERROR]
    assert level == "critical"
    assert details["conversation_id"] == cid


# ---- the ladder as a function (TASK-13950.26 PR G): what it raises, and what its frames keep ----------

def _state(*, stream=False, admission=None):
    """A call state with just the slots the ladder reads."""
    state = ChatCompletionCall()
    state.request_data = SimpleNamespace(stream=stream)
    state.history_admission = admission
    state.native_stream_failure = None
    state.audit_service = None
    state.context = None
    state.request_id = "req-1"
    state.provider = _PROVIDER
    state.model = "claude-x"
    state.final_conversation_id = None
    return state


def _safe_error(private, state):
    """Run the ladder on ``private`` and return the error it raised (its own frame is skipped by the walkers)."""
    try:
        asyncio.run(chat_completion_error_response(private, state))
    except HTTPException as safe:
        return safe
    raise AssertionError("the ladder returned")


def _unmatched():
    class Unmatched(Exception):
        """No ladder clause and no member of the non-critical tuple names this."""

    err = Unmatched("no clause")
    err.__cause__ = ValueError("explicit cause")  # also sets __suppress_context__
    return err


def _chain(err):
    return (err.__context__, err.__cause__, err.__suppress_context__)


def test_an_unmatched_exception_propagates_unchanged():
    err = _unmatched()
    before = _chain(err)
    with pytest.raises(type(err)) as excinfo:
        asyncio.run(chat_completion_error_response(err, ChatCompletionCall()))
    assert excinfo.value is err
    assert _chain(err) == before
    assert before[1] is not None


def test_an_unmatched_exception_propagates_unchanged_when_awaited_inside_an_except_clause():
    err = _unmatched()
    before = _chain(err)

    async def as_the_handler_does():
        try:
            raise err
        except Exception as exc:  # noqa: BLE001 - the handler's own clause
            return await chat_completion_error_response(exc, ChatCompletionCall())

    with pytest.raises(type(err)) as excinfo:
        asyncio.run(as_the_handler_does())
    assert excinfo.value is err
    assert _chain(err) == before


def test_every_ladder_clause_catches_only_exception_subclasses():
    tree = ast.parse(inspect.getsource(chat_http_errors))
    ladder = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "chat_completion_error_response")
    clauses = [h for t in ast.walk(ladder) if isinstance(t, ast.Try) for h in t.handlers]
    assert len(clauses) == 8

    def types(node):
        found = eval(compile(ast.Expression(node), "<clause>", "eval"), vars(chat_http_errors))  # noqa: S307 (a type name)
        return found if isinstance(found, tuple) else (found,)

    caught = [t for h in clauses for t in types(h.type)]
    assert caught and all(isinstance(t, type) and issubclass(t, Exception) for t in caught)


def _held_private(safe, private):
    """The frames of ``safe``'s traceback (outside this file) whose locals hold ``private``, and its chain links."""
    hits = []
    tb = safe.__traceback__
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_code.co_filename != __file__:
            hits += [(frame.f_code.co_name, k) for k, v in frame.f_locals.items() if v is private]
        tb = tb.tb_next
    return hits, safe.__context__, safe.__cause__


class _UnexpectedError(RuntimeError):
    """A RuntimeError subclass, because a weak reference needs a Python-level class."""


_PRIVATE = {
    "provider_credential": lambda: ProviderCredentialTerminalError("provider_configuration_invalid"),
    "model_not_available": lambda: ChatModelNotAvailableError("anthropic", "claude-x"),
    "chat_module_exception": lambda: _chat(ChatErrorCode.VAL_INVALID_REQUEST),
    "unexpected_runtime_error": lambda: _UnexpectedError("secret provider detail"),
}


@pytest.mark.parametrize("case", list(_PRIVATE))
def test_a_safe_error_holds_no_private_exception_in_its_frames(case):
    private = _PRIVATE[case]()
    safe = _safe_error(private, _state())
    assert _held_private(safe, private) == ([], None, None)


@pytest.mark.parametrize("case", ["provider_credential", "unexpected_runtime_error"])
def test_a_returned_error_response_frees_the_exception(case):
    private = _PRIVATE[case]()
    probe = weakref.ref(private)
    gc.collect()
    gc.disable()
    try:
        response = asyncio.run(chat_completion_error_response(private, _state(stream=True, admission={"id": "adm-1"})))
        assert response.media_type == "text/event-stream"
        del private  # the caller's own reference
        assert probe() is None
    finally:
        gc.enable()


def test_the_handlers_safe_error_holds_no_private_exception_in_its_frames(
    authenticated_client, mock_chacha_db, setup_dependencies, stub_registry, monkeypatch
):
    """The HTTPException the app sees: the handler's own frame is in its traceback too."""
    from starlette.exceptions import HTTPException as StarletteHTTPException

    private = ProviderCredentialTerminalError("provider_configuration_invalid")
    seen = []
    app = authenticated_client.app
    original = app.exception_handlers.get(StarletteHTTPException)

    async def capture(request, exc):
        seen.append(exc)
        if original is not None:
            return await original(request, exc)
        from fastapi.exception_handlers import http_exception_handler

        return await http_exception_handler(request, exc)

    async def raiser(**kwargs):
        raise private

    monkeypatch.setitem(app.exception_handlers, StarletteHTTPException, capture)
    monkeypatch.setattr(app, "middleware_stack", None)  # rebuilt on the next request, so it sees the handler
    monkeypatch.setattr(chat_service, "execute_non_stream_call", raiser)
    response = authenticated_client.post("/api/v1/chat/completions", json=_BODY)

    assert response.status_code == 503
    (safe,) = seen
    assert _held_private(safe, private) == ([], None, None)


def test_mock_provider_detection_compares_the_endpoint_capture(
    authenticated_client, mock_chacha_db, setup_dependencies, monkeypatch
):
    """TEST_MODE answers an openai call with the mock reply unless ``chat_service.perform_chat_api_call`` was replaced.

    The handler decides by comparing that attribute with the function the endpoint captured at import (D2): a
    replaced function must run, once, and its reply must be returned.
    """
    body = {**_BODY, "api_provider": "openai", "model": "gpt-4o-mini"}
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-key-12345")

    unpatched = authenticated_client.post("/api/v1/chat/completions", json=body)
    assert unpatched.status_code == 200, unpatched.text
    assert unpatched.json()["choices"][0]["message"]["content"] == "Mock response: hi"

    ran = []

    def marker_call(**kwargs):
        ran.append(kwargs["api_endpoint"])
        return {
            "id": "marker", "object": "chat.completion", "model": "m", "usage": dict(_USAGE),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "marker reply"}, "finish_reason": "stop"}],
        }

    monkeypatch.setattr(chat_service, "perform_chat_api_call", marker_call)
    patched = authenticated_client.post("/api/v1/chat/completions", json=body)

    assert patched.status_code == 200, patched.text
    assert ran == ["openai"]
    assert patched.json()["choices"][0]["message"]["content"] == "marker reply"
