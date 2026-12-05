import os
import json
import tempfile
import pytest
from typing import Any
from fastapi.testclient import TestClient
from unittest.mock import patch

from tldw_Server_API.app.main import app
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user, DEFAULT_CHARACTER_NAME
from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.Chat.tool_auto_exec import (
    ToolExecutionBatchResult,
    ToolExecutionRecord,
)
from tldw_Server_API.tests.helpers.provider_keys import api_keys_source


def _make_test_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    db = CharactersRAGDB(db_path, "test_client")
    # Minimal default character required by endpoint
    db.add_character_card(
        {
            "name": DEFAULT_CHARACTER_NAME,
            "description": "Default",
            "personality": "Helpful",
            "scenario": "Testing",
            "system_prompt": "You are helpful",
            "first_message": "Hello",
            "creator_notes": "test",
        }
    )
    return db, db_path


from contextlib import contextmanager


def _post_with_csrf(client: TestClient, url: str, **kwargs):
    """Helper to POST with CSRF header from client state.

    Avoids adding dynamic attributes to TestClient to keep type-checkers happy.
    """
    headers = kwargs.pop("headers", {}) or {}
    csrf = getattr(client, "csrf_token", "")
    return client.post(url, headers={"X-CSRF-Token": csrf, **headers}, **kwargs)


def _json_sse_payloads(text: str) -> list[dict[str, Any]]:
    payloads = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[6:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


@contextmanager
def _make_test_client(db):
    try:
        with TestClient(app) as client:
            # CSRF token for POST
            resp = client.get("/api/v1/health")
            csrf = resp.cookies.get("csrf_token", "")
            client.csrf_token = csrf
            yield client
    finally:
        db.close_all_connections()


def _auth_headers(client):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    settings = get_settings()
    api_key = settings.SINGLE_USER_API_KEY or os.getenv("API_BEARER", "test-api-key-12345")
    return {"X-API-KEY": api_key, "X-CSRF-Token": getattr(client, "csrf_token", "")}


@pytest.mark.unit
def test_real_openai_adapter_predispatch_failure_is_sanitized_terminal(monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.core.Chat.Chat_Deps import SanitizedProviderStreamError
    from tldw_Server_API.app.core.LLM_Calls.providers import openai_adapter as adapter_module
    from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter

    sentinel = "adapter-secret-/srv/config-https://adapter.invalid"
    factory_calls = 0

    def fail_before_dispatch(**_kwargs):
        nonlocal factory_calls
        factory_calls += 1
        raise OSError(sentinel)

    monkeypatch.setattr(adapter_module, "http_client_factory", fail_before_dispatch, raising=True)
    request = {
        "messages": [{"role": "user", "content": "hi"}],
        "model": "gpt-4o-mini",
        "api_key": "runtime-key",
    }
    state: dict[str, Any] = {}
    adapter_stream = OpenAIAdapter().stream(request)
    wrapped = chat_endpoint._sanitize_provider_stream_call(lambda: adapter_stream, state)()
    logs: list[str] = []
    sink_id = logger.add(logs.append, format="{message}")
    try:
        with pytest.raises(SanitizedProviderStreamError) as captured:
            next(wrapped)
    finally:
        logger.remove(sink_id)

    assert captured.value.code == "provider_unavailable"
    assert captured.value.upstream_dispatched is True
    assert captured.value.output_emitted is False
    assert captured.value.allow_non_stream_fallback is False
    assert state.get("replay_certified") is False
    assert state.get("code") == "provider_unavailable"
    assert factory_calls == 1
    assert captured.value.__cause__ is None
    assert captured.value.__context__ is None
    assert sentinel not in str(captured.value)
    assert sentinel not in "".join(logs)


@pytest.mark.unit
def test_endpoint_streaming_normalizes_openai_sse_frames():
    db, db_path = _make_test_db()
    try:
        # Cast to Any to avoid static analyzer complaints about dependency_overrides typing
        _app: Any = app
        _app.dependency_overrides[get_chacha_db_for_user] = lambda: db

        with _make_test_client(db) as client:

            # Upstream SSE frames (OpenAI-like)
            chunk1 = {"choices": [{"delta": {"content": "Hello"}}]}
            chunk2 = {"choices": [{"delta": {"content": " world"}}]}

            def upstream_stream():
                yield f"data: {json.dumps(chunk1)}\n\n"
                yield f"data: {json.dumps(chunk2)}\n\n"
                yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                yield "data: [DONE]\n\n"

            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False),
                patch.object(
                    config_llm_providers,
                    "get_api_keys",
                    api_keys_source({"openai": "sk-test"}),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", return_value=upstream_stream()
                ),
            ):
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200, r.text
                assert "text/event-stream" in r.headers.get("content-type", "").lower()

                # TestClient buffers entire SSE; parse normalized lines
                content = r.text.splitlines()
                normalized_chunks = []
                for line in content:
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("choices"):
                        delta = obj["choices"][0].get("delta", {})
                        text = delta.get("content")
                        if text:
                            normalized_chunks.append(text)
                assert normalized_chunks, "Expected at least one normalized chunk"
                assert "".join(normalized_chunks) == "Hello world"

    finally:
        # cleanup db files
        try:
            os.unlink(db_path)
            if os.path.exists(db_path + "-wal"):
                os.unlink(db_path + "-wal")
            if os.path.exists(db_path + "-shm"):
                os.unlink(db_path + "-shm")
        except Exception:
            _ = None

        _app = app  # type: ignore[assignment]
        try:
            getattr(_app, "dependency_overrides", {}).pop(get_chacha_db_for_user, None)
        except Exception:
            _ = None


@pytest.mark.unit
def test_endpoint_streaming_normalizes_multiline_event_and_data_frames():
    db, db_path = _make_test_db()
    try:
        _app: Any = app
        _app.dependency_overrides[get_chacha_db_for_user] = lambda: db

        with _make_test_client(db) as client:

            part_a = {"choices": [{"delta": {"content": "Part"}}]}
            part_b = {"choices": [{"delta": {"content": " A"}}]}
            multiline = (
                "event: chunk\n"
                f"data: {json.dumps(part_a)}\n"
                f"data: {json.dumps(part_b)}\n"
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
                "data: [DONE]\n\n"
            )

            def upstream_stream():

                # A single upstream chunk containing multiple frames
                yield multiline

            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False),
                patch.object(
                    config_llm_providers,
                    "get_api_keys",
                    api_keys_source({"openai": "sk-test"}),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", return_value=upstream_stream()
                ),
            ):
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                assert "text/event-stream" in r.headers.get("content-type", "").lower()

                content = r.text.splitlines()
                normalized_chunks = []
                for line in content:
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("choices"):
                        delta = obj["choices"][0].get("delta", {})
                        text = delta.get("content")
                        if text:
                            normalized_chunks.append(text)
                assert normalized_chunks, "Expected at least one normalized chunk"
                assert "".join(normalized_chunks) == "Part A"

    finally:
        try:
            os.unlink(db_path)
            if os.path.exists(db_path + "-wal"):
                os.unlink(db_path + "-wal")
            if os.path.exists(db_path + "-shm"):
                os.unlink(db_path + "-shm")
        except Exception:
            _ = None
        _app = app  # type: ignore[assignment]
        try:
            getattr(_app, "dependency_overrides", {}).pop(get_chacha_db_for_user, None)
        except Exception:
            _ = None


@pytest.mark.unit
def test_endpoint_streaming_emits_single_terminal_done_frame():
    db, db_path = _make_test_db()
    try:
        _app: Any = app
        _app.dependency_overrides[get_chacha_db_for_user] = lambda: db

        with _make_test_client(db) as client:
            chunk = {"choices": [{"delta": {"content": "Hello"}}]}

            def upstream_stream():
                yield f"data: {json.dumps(chunk)}\n\n"
                yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                yield "data: [DONE]\n\n"
                yield "data: [DONE]\n\n"

            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False),
                patch.object(
                    config_llm_providers,
                    "get_api_keys",
                    api_keys_source({"openai": "sk-test"}),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
                    return_value=upstream_stream(),
                ),
            ):
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
                r = _post_with_csrf(
                    client,
                    "/api/v1/chat/completions",
                    json=body,
                    headers=_auth_headers(client),
                )
                assert r.status_code == 200
                assert "text/event-stream" in r.headers.get("content-type", "").lower()

                non_empty = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
                done_lines = [ln for ln in non_empty if ln.lower() == "data: [done]"]
                assert len(done_lines) == 1
                assert non_empty[-1].lower() == "data: [done]"

    finally:
        try:
            os.unlink(db_path)
            if os.path.exists(db_path + "-wal"):
                os.unlink(db_path + "-wal")
            if os.path.exists(db_path + "-shm"):
                os.unlink(db_path + "-shm")
        except Exception:
            _ = None

        _app = app  # type: ignore[assignment]
        try:
            getattr(_app, "dependency_overrides", {}).pop(get_chacha_db_for_user, None)
        except Exception:
            _ = None


@pytest.mark.unit
def test_endpoint_streaming_emits_tool_results_event_before_stream_end():
    db, db_path = _make_test_db()
    try:
        _app: Any = app
        _app.dependency_overrides[get_chacha_db_for_user] = lambda: db

        with _make_test_client(db) as client:
            tool_delta = {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "notes.search", "arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            }

            def upstream_stream():
                yield f"data: {json.dumps(tool_delta)}\n\n"
                yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                yield "data: [DONE]\n\n"

            async def fake_autoexec(**_kwargs):
                rec = ToolExecutionRecord(
                    tool_call_id="c1",
                    tool_name="notes.search",
                    ok=True,
                    result={"ok": True},
                    module="notes",
                    content='{"ok":true}',
                )
                return ToolExecutionBatchResult(
                    requested_calls=1,
                    processed_calls=1,
                    execution_attempts=1,
                    executed_calls=1,
                    truncated=False,
                    results=[rec],
                )

            with (
                patch.dict(
                    os.environ,
                    {
                        "OPENAI_API_KEY": "sk-test",
                        "CHAT_AUTO_EXECUTE_TOOLS": "1",
                        "CHAT_MAX_TOOL_CALLS": "2",
                        "CHAT_TOOL_TIMEOUT_MS": "4500",
                        "CHAT_TOOL_ALLOW_CATALOG": "notes.*",
                        "CHAT_TOOL_IDEMPOTENCY": "1",
                    },
                    clear=False,
                ),
                patch.object(
                    config_llm_providers,
                    "get_api_keys",
                    api_keys_source({"openai": "sk-test"}),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
                    return_value=upstream_stream(),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.execute_assistant_tool_calls",
                    side_effect=fake_autoexec,
                ),
            ):
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "save_to_db": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                assert "text/event-stream" in r.headers.get("content-type", "").lower()

                events = [evt for evt in r.text.split("\n\n") if evt.strip()]
                payloads = _json_sse_payloads(r.text)
                tool_idx = next(i for i, payload in enumerate(payloads) if "tool_results" in payload)
                end_idx = next(i for i, payload in enumerate(payloads) if payload.get("success") is True)
                done_idx = next(i for i, evt in enumerate(events) if evt.strip() == "data: [DONE]")
                assert tool_idx < end_idx
                assert events[done_idx].strip() == "data: [DONE]"
                assert done_idx == len(events) - 1

                payload = payloads[tool_idx]
                assert payload["tool_results"][0]["tool_call_id"] == "c1"
                assert payload["tool_results"][0]["ok"] is True
                assert payload.get("tldw_conversation_id")

    finally:
        try:
            os.unlink(db_path)
            if os.path.exists(db_path + "-wal"):
                os.unlink(db_path + "-wal")
            if os.path.exists(db_path + "-shm"):
                os.unlink(db_path + "-shm")
        except Exception:
            _ = None
        _app = app  # type: ignore[assignment]
        try:
            getattr(_app, "dependency_overrides", {}).pop(get_chacha_db_for_user, None)
        except Exception:
            _ = None


@pytest.mark.unit
def test_endpoint_non_stream_auto_continue_returns_followup_assistant_content():
    db, db_path = _make_test_db()
    try:
        _app: Any = app
        _app.dependency_overrides[get_chacha_db_for_user] = lambda: db

        with _make_test_client(db) as client:
            first_response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Calling tool",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "notes.search", "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
            followup_response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Final assistant answer",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            }

            async def fake_autoexec(**_kwargs):
                rec = ToolExecutionRecord(
                    tool_call_id="c1",
                    tool_name="notes.search",
                    ok=True,
                    result={"ok": True},
                    module="notes",
                    content='{"ok":true}',
                )
                return ToolExecutionBatchResult(
                    requested_calls=1,
                    processed_calls=1,
                    execution_attempts=1,
                    executed_calls=1,
                    truncated=False,
                    results=[rec],
                )

            continuation_calls: list[dict[str, Any]] = []

            async def fake_followup_call(**kwargs):
                continuation_calls.append(kwargs)
                return followup_response

            with (
                patch.dict(
                    os.environ,
                    {
                        "OPENAI_API_KEY": "sk-test",
                        "CHAT_AUTO_EXECUTE_TOOLS": "1",
                        "CHAT_MAX_TOOL_CALLS": "2",
                        "CHAT_TOOL_TIMEOUT_MS": "4500",
                        "CHAT_TOOL_ALLOW_CATALOG": "notes.*",
                        "CHAT_TOOL_IDEMPOTENCY": "1",
                        "CHAT_TOOL_AUTO_CONTINUE_ONCE": "1",
                    },
                    clear=False,
                ),
                patch.object(
                    config_llm_providers,
                    "get_api_keys",
                    api_keys_source({"openai": "sk-test"}),
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
                    return_value=first_response,
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.execute_assistant_tool_calls",
                    side_effect=fake_autoexec,
                ),
                patch(
                    "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call_async",
                    side_effect=fake_followup_call,
                ),
            ):
                body = {
                    "api_provider": "openai",
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                    "save_to_db": True,
                }
                r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
                assert r.status_code == 200
                payload = r.json()
                assert payload["choices"][0]["message"]["content"] == "Final assistant answer"
                assert payload["tldw_tool_results"][0]["tool_call_id"] == "c1"
                assert payload["tldw_tool_auto_continue"] == {"attempted": True, "succeeded": True}

            assert len(continuation_calls) == 1
            continuation_messages = continuation_calls[0]["messages_payload"]
            assert continuation_messages[-1]["role"] == "tool"
            assert continuation_messages[-1]["tool_call_id"] == "c1"

    finally:
        try:
            os.unlink(db_path)
            if os.path.exists(db_path + "-wal"):
                os.unlink(db_path + "-wal")
            if os.path.exists(db_path + "-shm"):
                os.unlink(db_path + "-shm")
        except Exception:
            _ = None
        _app = app  # type: ignore[assignment]
        try:
            getattr(_app, "dependency_overrides", {}).pop(get_chacha_db_for_user, None)
        except Exception:
            _ = None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("request_fields", "forwarded"),
    [
        ({}, False),
        ({"stream_options": {"include_usage": True}}, True),
        ({"extra_body": {"stream_options": {"include_usage": True}}}, True),
        ({"stream_options": {"include_usage": False}}, False),
        ({"stream_options": "yes"}, False),
    ],
    ids=["not-asked", "asked-top-level", "asked-in-extra-body", "include-usage-false", "malformed-stream-options"],
)
def test_endpoint_forwards_an_empty_choices_usage_chunk_only_to_a_client_that_asked(request_fields, forwarded):
    """OpenAI sends its usage chunk only to a client that asks, so the server forwards it only then (TASK-13951)."""
    db, db_path = _make_test_db()
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    def upstream_stream():
        yield 'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n"
        yield "data: [DONE]\n\n"

    _app: Any = app
    _app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    try:
        with (
            _make_test_client(db) as client,
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False),
            patch.object(config_llm_providers, "get_api_keys", api_keys_source({"openai": "sk-test"})),
            patch("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", return_value=upstream_stream()),
        ):
            body = {
                "api_provider": "openai",
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                **request_fields,
            }
            r = _post_with_csrf(client, "/api/v1/chat/completions", json=body, headers=_auth_headers(client))
        assert r.status_code == 200, r.text
        usage_chunks = [payload for payload in _json_sse_payloads(r.text) if payload.get("choices") == []]
        assert [payload.get("usage") for payload in usage_chunks] == ([usage] if forwarded else [])
    finally:
        _app.dependency_overrides.pop(get_chacha_db_for_user, None)
        for path in (db_path, db_path + "-wal", db_path + "-shm"):
            if os.path.exists(path):
                os.unlink(path)


@pytest.fixture
def _no_listener_client_boundary(monkeypatch):
    """Replace only this module's TestClient with a non-starting lifetime boundary."""
    import secrets
    from types import SimpleNamespace

    state = {
        "events": [],
        "phase": "normal",
        "failure": RuntimeError("controlled client lifetime failure"),
        "csrf": secrets.token_hex(16),
    }

    class NoListenerClient:
        def __init__(self, _app):
            pass

        def __enter__(self):
            state["events"].append("client_enter")
            if state["phase"] == "entry":
                raise state["failure"]
            return self

        def get(self, url):
            assert url == "/api/v1/health"
            state["events"].append("health")
            if state["phase"] == "health":
                raise state["failure"]
            return SimpleNamespace(cookies={"csrf_token": state["csrf"]})

        def __exit__(self, _kind, _value, _trace):
            state["events"].append("client_exit")
            if state["phase"] == "exit":
                raise state["failure"]
            return False

    monkeypatch.setitem(_make_test_client.__wrapped__.__globals__, "TestClient", NoListenerClient)
    return state


@pytest.mark.unit
@pytest.mark.parametrize("phase", ["normal", "entry", "health", "body", "exit", "cleanup"])
def test_owned_client_lifetime_retires_database_after_client_exit(_no_listener_client_boundary, phase):
    """Own cleanup on every client path while preserving the original failure identity."""
    state = _no_listener_client_boundary
    state["phase"] = phase

    class OwnedDatabase:
        def close_all_connections(self):
            state["events"].append("db_close")
            if phase == "cleanup":
                raise state["failure"]

    def exercise():
        with _make_test_client(OwnedDatabase()) as client:
            assert client.csrf_token == state["csrf"]
            state["events"].append("body")
            if phase == "body":
                raise state["failure"]

    if phase == "normal":
        exercise()
    else:
        with pytest.raises(RuntimeError) as captured:
            exercise()
        assert captured.value is state["failure"]

    expected = ["client_enter", "health", "body", "client_exit", "db_close"]
    if phase == "entry":
        expected = ["client_enter", "db_close"]
    elif phase == "health":
        expected = ["client_enter", "health", "client_exit", "db_close"]
    assert state["events"] == expected


@pytest.mark.unit
def test_owned_client_lifetime_closes_real_private_handles_only(tmp_path, _no_listener_client_boundary):
    """Require real SQLite retirement before unlink without draining another private pool."""
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    path = tmp_path / "owned.sqlite"
    other_path = tmp_path / "unrelated.sqlite"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    other_backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(other_path)))
    db = CharactersRAGDB(path, "owned-cleanup", backend=backend)
    other = CharactersRAGDB(other_path, "unrelated-cleanup", backend=other_backend)
    try:
        handle = db.get_connection()
        other_handle = other.get_connection()
        pool = backend.get_pool()
        other_pool = other_backend.get_pool()
        with _make_test_client(db):
            assert handle.execute("SELECT 1").fetchone()[0] == 1

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            handle.execute("SELECT 1")
        assert pool.get_stats()["closed"] is True
        assert other_handle.execute("SELECT 2").fetchone()[0] == 2
        assert other_pool.get_stats()["closed"] is False

        artifacts = [path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]
        for artifact in artifacts:
            if artifact.exists():
                artifact.unlink()
        assert not any(artifact.exists() for artifact in artifacts)
    finally:
        db.close_all_connections()
        other.close_all_connections()
