"""Mounted document streaming, provider cleanup and independent database readback."""

import asyncio
import json
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from tldw_Server_API.app.api.v1.endpoints import chat_documents as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Chat import document_generator
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.LLM_Calls.sse import openai_delta_chunk, sse_data, sse_done
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCredentialRuntime,
)

API = "/api/v1/chat/documents"


def event_data(wire):
    """Decode text events as an SSE client does, including multiline data fields."""
    result = []
    for block in wire.replace("\r\n", "\n").split("\n\n"):
        fields = [line[5:].removeprefix(" ") for line in block.split("\n") if line.startswith("data:")]
        if fields:
            result.append("\n".join(fields))
    return result


@dataclass
class Exchange:
    app: FastAPI
    client: httpx.AsyncClient
    payload: dict
    db: CharactersRAGDB
    lifecycle: list
    monkeypatch: pytest.MonkeyPatch

    def provider(self, chunks, kind):
        def sync_stream():
            try:
                for value in chunks:
                    if isinstance(value, Exception):
                        raise value
                    yield value
            finally:
                self.lifecycle.append("source closed")

        async def async_stream():
            try:
                for value in chunks:
                    if isinstance(value, Exception):
                        raise value
                    yield value
            finally:
                self.lifecycle.append("source closed")

        self.monkeypatch.setattr(
            document_generator, "chat_api_call", lambda **_: sync_stream() if kind == "sync" else async_stream()
        )

    async def request(self):
        async with asyncio.timeout(5):
            response = await self.client.post(f"{API}/generate", json=self.payload)
        response.raise_for_status()
        return event_data(response.text)

    async def history(self):
        reply = await self.client.get(API, params={"conversation_id": self.payload["conversation_id"]})
        reply.raise_for_status()
        return [doc["content"] for doc in reply.json()["documents"]]


@pytest.fixture(params=["classic", "unified"])
async def exchange(request, tmp_path, monkeypatch):
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if request.param == "unified" else "0")
    path = str(tmp_path / "documents.db")
    db = CharactersRAGDB(path, client_id="1")
    reader = CharactersRAGDB(path, client_id="1")
    character = db.add_character_card({"name": "Document test"})
    cid = db.add_conversation({"character_id": character, "title": "Source", "client_id": "1"})
    db.add_message({"conversation_id": cid, "sender": "user", "content": "Summarize this.", "client_id": "1"})
    lifecycle = []

    async def _resolve(_self, provider, *, model=None):
        return SimpleNamespace(provider=provider, api_key=None, app_config={}, credentials_resolved=True)

    async def _mark_used(_self, _handle):
        lifecycle.append("provider used")

    async def _close(_self):
        lifecycle.append("credentials closed")

    monkeypatch.setattr(ProviderCredentialRuntime, "resolve", _resolve)
    monkeypatch.setattr(ProviderCredentialRuntime, "mark_used", _mark_used)
    monkeypatch.setattr(ProviderCredentialRuntime, "close", _close)

    def user_database(req: Request):
        return reader if req.method == "GET" else db

    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1/chat")
    app.dependency_overrides[routes.get_chacha_db_for_user] = user_database
    app.dependency_overrides[routes.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=1)
    payload = {
        "conversation_id": cid,
        "document_type": "summary",
        "provider": "ollama",
        "model": "local-test",
        "stream": True,
    }
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield Exchange(app, client, payload, db, lifecycle, monkeypatch)
    finally:
        reader.close_all_connections()
        db.close_all_connections()


@pytest.mark.parametrize("chunks", [[], ["one", "two"]], ids=["empty", "two"])
async def test_sync_eof_completes_in_both_modes_and_releases_source(exchange, chunks):
    exchange.provider(chunks, "sync")
    data = await exchange.request()
    assert [part for part in data if part != "[DONE]"] == chunks  # nosec B101
    assert data.count("[DONE]") <= 1  # nosec B101
    assert await exchange.history() == (["onetwo"] if chunks else [])  # nosec B101
    assert exchange.lifecycle.count("source closed") == exchange.lifecycle.count("credentials closed") == 1  # nosec B101
    assert exchange.lifecycle.count("provider used") == bool(chunks)  # nosec B101


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("shape", ["framed", "objects", "plain"])
async def test_only_document_text_is_streamed_and_stored_with_exact_whitespace(exchange, kind, shape):
    first, second = "  Heading\n", "\nDetails: the data: stays here.  \n"
    if shape == "plain":
        chunks = [first.encode(), second, "[DONE]"]
    else:
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": first}}]},
            {"choices": [{"delta": {"content": second}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 2}},
        ]
        chunks = [sse_data(e) for e in events] if shape == "framed" else events
        chunks += [sse_done(), sse_done()]
    exchange.provider(chunks, kind)
    assert await exchange.request() == [first, second, "[DONE]"]  # nosec B101
    assert await exchange.history() == [first + second]  # nosec B101
    assert exchange.lifecycle.count("provider used") == 1  # nosec B101


@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_control_only_provider_is_empty_and_does_not_mark_credentials(exchange, kind):
    exchange.provider(
        [
            sse_data({"choices": [{"delta": {"role": "assistant"}}]}),
            sse_data({"choices": [], "usage": {"completion_tokens": 0}}),
            "event: usage\ndata: 0\n\n",
            sse_done(),
        ],
        kind,
    )
    assert await exchange.request() == ["[DONE]"]  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


@pytest.mark.parametrize(
    "failure", [RuntimeError("private fixture detail"), {"error": {"message": "private fixture detail"}}]
)
@pytest.mark.parametrize("prefix", ["prefix", openai_delta_chunk("prefix")], ids=["plain", "framed"])
async def test_failed_provider_never_publishes_an_earlier_prefix(exchange, failure, prefix):
    exchange.provider([prefix, failure], "sync")
    frames = await exchange.request()
    assert frames[0] == "prefix"  # nosec B101
    assert any("error" in part.lower() for part in frames[1:])  # nosec B101
    assert all("private fixture detail" not in part for part in frames)  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert exchange.lifecycle.count("source closed") == exchange.lifecycle.count("credentials closed") == 1  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


async def test_storage_failure_has_a_terminal_error_and_no_completed_document(exchange):
    document_generator.DocumentGeneratorService(exchange.db)
    with exchange.db.transaction() as conn:
        conn.execute("""CREATE TRIGGER reject_document BEFORE INSERT ON generated_documents
                        BEGIN SELECT RAISE(ABORT, 'private fixture storage error'); END""")
    exchange.provider(["generated", "[DONE]"], "sync")
    frames = await exchange.request()
    assert frames[0] == "generated"  # nosec B101
    errors = [frame for frame in frames[1:] if "storage_error" in frame]
    assert len(errors) == 1 and "private fixture" not in errors[0]  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert exchange.lifecycle.count("provider used") == 1  # nosec B101


@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_http_disconnect_after_text_releases_upstream_and_never_publishes_a_prefix(exchange, kind):
    prefix_sent = asyncio.Event()
    disconnected = asyncio.Event()
    draining, release = threading.Event(), threading.Event()

    def sync_stream():
        try:
            yield "prefix"
            draining.set()
            release.wait(3)
            yield "drained"
        finally:
            exchange.lifecycle.append("source closed")

    async def async_stream():
        try:
            yield "prefix"
            draining.set()
            await asyncio.to_thread(release.wait, 3)
            yield "drained"
        finally:
            exchange.lifecycle.append("source closed")

    exchange.monkeypatch.setattr(
        document_generator, "chat_api_call", lambda **_: sync_stream() if kind == "sync" else async_stream()
    )
    path = f"{API}/generate"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "http_version": "1.1",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
        "root_path": "",
    }
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": json.dumps(exchange.payload).encode(), "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(event):
        if event.get("body", b"").startswith(b"data: prefix"):
            prefix_sent.set()

    task = asyncio.create_task(exchange.app(scope, receive, send))
    try:
        async with asyncio.timeout(5):
            await prefix_sent.wait()
            assert await asyncio.to_thread(draining.wait, 2)  # nosec B101
            disconnected.set()
            await asyncio.sleep(0)
            release.set()
            await task
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert exchange.lifecycle.count("source closed") == exchange.lifecycle.count("credentials closed") == 1  # nosec B101
    assert exchange.lifecycle.count("provider used") == 1  # nosec B101
    assert await exchange.history() == []  # nosec B101


async def test_unframed_provider_error_is_sanitized_before_document_or_usage(exchange):
    exchange.provider(["prefix", "provider_unavailable"], "sync")
    frames = await exchange.request()
    assert frames[0] == "prefix"  # nosec B101
    assert any('{"error"' in part and "provider_unavailable" in part for part in frames[1:])  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


async def test_packed_events_and_uppercase_done_stop_at_the_wire_terminal(exchange):
    end = "  DATA:   [Done]\n\n"
    packed = openai_delta_chunk("first ") + openai_delta_chunk("second") + end + openai_delta_chunk("too late")
    exchange.provider([packed, "after completion"], "async")
    assert await exchange.request() == ["first ", "second", "[DONE]"]  # nosec B101
    assert await exchange.history() == ["first second"]  # nosec B101


async def test_plain_assistant_authored_error_shaped_json_is_still_document_text(exchange):
    parts = ['{"error": "an example"}', " Error: message shown in the document. "]
    exchange.provider(parts, "sync")
    data = await exchange.request()
    assert [part for part in data if part != "[DONE]"] == parts  # nosec B101
    assert await exchange.history() == ["".join(parts)]  # nosec B101


def install_openai_stream(exchange, source):
    from tldw_Server_API.app.core.LLM_Calls.providers import openai_adapter

    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=source.encode())

    transport = httpx.MockTransport(respond)

    def client_on_transport(**_kwargs):
        return httpx.Client(transport=transport)

    exchange.monkeypatch.setattr(openai_adapter, "http_client_factory", client_on_transport)
    exchange.monkeypatch.setenv("LLM_ADAPTERS_NATIVE_HTTP_OPENAI", "1")

    def call(**kwargs):
        return openai_adapter.OpenAIAdapter().stream(
            {
                "model": "gpt-4o-mini",
                "messages": kwargs["messages_payload"],
                "stream": True,
                "api_key": "local-test-only",
            }
        )

    exchange.monkeypatch.setattr(document_generator, "chat_api_call", call)
    return requests


async def test_native_openai_adapter_frames_from_http_are_consumed_once(exchange):
    requests = install_openai_stream(
        exchange,
        "".join(
            (
                sse_data({"choices": [{"delta": {"role": "assistant"}}]}),
                openai_delta_chunk("Actual "),
                openai_delta_chunk("adapter  "),
                sse_data({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
                sse_data({"choices": [], "usage": {"completion_tokens": 2}}),
                sse_done(),
            )
        ),
    )
    assert await exchange.request() == ["Actual ", "adapter  ", "[DONE]"]  # nosec B101
    assert await exchange.history() == ["Actual adapter  "]  # nosec B101
    assert len(requests) == 1 and json.loads(requests[0].content)["stream"] is True  # nosec B101


@pytest.mark.parametrize(
    ("choice", "code"),
    [
        ({"delta": {}, "finish_reason": "content_filter"}, "llm_policy_refused"),
        ({"delta": {"refusal": "private refusal from the provider"}}, "llm_policy_refused"),
        ({"delta": {}, "finish_reason": "refusal"}, "llm_policy_refused"),
        ({"delta": {}, "finish_reason": "length"}, "provider_output_limit"),
        ({"delta": {}, "finish_reason": "tool_calls"}, "document_incomplete"),
    ],
    ids=["filtered", "refusal-delta", "normalized-refusal", "length", "tool-call"],
)
async def test_native_partial_document_finishes_preserve_usage_and_never_publish(exchange, choice, code):
    from tldw_Server_API.app.core.Usage import llm_accounting, usage_tracker
    from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context

    rows = []

    async def record(**row):
        rows.append(row)

    exchange.monkeypatch.setattr(usage_tracker, "log_llm_usage", record)
    exchange.monkeypatch.setattr(llm_accounting, "_accounting_loop", asyncio.get_running_loop())
    usage = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    install_openai_stream(
        exchange,
        "".join(
            (
                openai_delta_chunk("early prefix"),
                sse_data({"choices": [choice]}),
                sse_data({"choices": [], "usage": usage}),
                sse_done(),
            )
        ),
    )
    with llm_call_context(user_id=1):
        frames = await exchange.request()
    assert await exchange.history() == []  # nosec B101
    assert frames[0] == "early prefix"  # nosec B101
    assert [json.loads(f)["error"]["code"] for f in frames[1:] if f != "[DONE]"] == [code]  # nosec B101
    assert all("private refusal" not in f for f in frames)  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101
    await llm_accounting.drain_accounting()
    assert [(row["prompt_tokens"], row["completion_tokens"]) for row in rows] == [(11, 7)]  # nosec B101


@pytest.mark.parametrize(
    ("status", "code"), [("incomplete", "document_incomplete"), ("failed", "provider_unavailable")]
)
@pytest.mark.parametrize("include_type", [True, False], ids=["typed-payload", "named-event"])
async def test_explicit_unsuccessful_provider_response_never_commits_the_prefix(exchange, status, code, include_type):
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_event

    name = f"response.{status}"
    outcome = {"response": {"status": status}}
    if status == "incomplete":
        outcome["response"]["incomplete_details"] = {"reason": "provider-specific reason"}
    if include_type:
        outcome["type"] = name
    exchange.provider(["prefix", sse_event(name, outcome), sse_done()], "async")
    frames = await exchange.request()
    assert await exchange.history() == []  # nosec B101
    assert [json.loads(f)["error"]["code"] for f in frames[1:] if f != "[DONE]"] == [code]  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


async def test_sdk_models_sse_event_objects_and_content_parts_only_emit_text(exchange):
    from pydantic import BaseModel

    from tldw_Server_API.app.core.http_client import SSEEvent

    class ProviderChunk(BaseModel):
        choices: list[dict]

    chunk = ProviderChunk(
        choices=[
            {
                "delta": {
                    "content": [
                        {"type": "text", "text": "part"},
                        {"type": "image_url", "image_url": {"url": "ignored"}},
                    ]
                }
            }
        ]
    )
    event = SSEEvent(data=json.dumps({"choices": [{"delta": {"content": " two"}}]}))
    exchange.provider([chunk, event, SSEEvent(data="[DONE]")], "async")
    assert await exchange.request() == ["part", " two", "[DONE]"]  # nosec B101
    assert await exchange.history() == ["part two"]  # nosec B101


async def test_whitespace_only_text_is_delivered_without_publishing_an_empty_document(exchange):
    parts = ["  ", "\n", "\t"]
    exchange.provider(parts, "sync")
    data = await exchange.request()
    assert [part for part in data if part != "[DONE]"] == parts  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


@pytest.mark.parametrize("event_object", [False, True])
async def test_named_provider_error_after_text_never_publishes_its_prefix(exchange, event_object):
    from tldw_Server_API.app.core.http_client import SSEEvent
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_event

    error = {"message": "private fixture detail"}
    failure = SSEEvent(event="error", data=json.dumps(error)) if event_object else sse_event("error", error)
    exchange.provider(["prefix", failure], "async")
    frames = await exchange.request()
    assert frames[0] == "prefix"  # nosec B101
    assert any("provider_unavailable" in f for f in frames[1:])  # nosec B101
    assert all("private fixture detail" not in f for f in frames)  # nosec B101
    assert await exchange.history() == []  # nosec B101
    assert "provider used" not in exchange.lifecycle  # nosec B101


async def test_multiline_sse_normalizes_wire_line_endings_and_preserves_exact_source_in_history(exchange):
    chunk = "  one\r\n\r\ntwo\rthree\r"
    wire = "data:   one\ndata: \ndata: two\ndata: three\ndata: \n\n"
    exchange.provider([chunk, "[DONE]"], "sync")
    response = await exchange.client.post(f"{API}/generate", json=exchange.payload)
    assert response.text == wire + "data: [DONE]\n\n"  # nosec B101
    assert await exchange.history() == [chunk]  # nosec B101
