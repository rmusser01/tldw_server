"""Provider latency must not stall unrelated requests or unified heartbeats."""

import asyncio
import threading
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

from tldw_Server_API.tests.Character_Chat_NEW.integration.character_completion_fixtures import create_character_chat

pytestmark = pytest.mark.integration


def _configure_stream_heartbeat_env(monkeypatch: pytest.MonkeyPatch, unified: bool) -> None:
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if unified else "0")
    monkeypatch.setenv("STREAM_HEARTBEAT_MODE", "data")
    monkeypatch.setenv("STREAM_HEARTBEAT_INTERVAL_S", "0.02")


@pytest.mark.asyncio
@pytest.mark.parametrize(("stream", "unified"), [(False, False), (True, False), (True, True)])
async def test_character_provider_wait_does_not_block_requests(
    monkeypatch: pytest.MonkeyPatch,
    test_client: TestClient,
    auth_headers: dict[str, str],
    stream: bool,
    unified: bool,
) -> None:
    """Hold a synchronous provider or iterator until another operation on the same loop finishes."""
    chat_id = create_character_chat(test_client, auth_headers)
    _configure_stream_heartbeat_env(monkeypatch, unified)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    heartbeat = asyncio.Event()
    release = threading.Event()
    closed = threading.Event()
    options = []

    async def observe(scope: Scope, receive: Receive, send: Send) -> None:
        # HTTPX buffers ASGI streams. Observe heartbeats before releasing the reader.
        async def forward(message: Message) -> None:
            if b"heartbeat" in message.get("body", b""):
                heartbeat.set()
            await send(message)

        await test_client.app(scope, receive, forward)

    def pause() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(8):
            raise TimeoutError("Provider was still blocked when the second request should have finished")

    def chunks() -> Iterator[str]:
        try:
            pause()
            yield 'data: {"choices":[{"delta":{"content":"response"}}]}\n\n'
            yield "data: [DONE]\n\n"
            raise AssertionError("Advanced the iterator past its terminal marker")
        finally:
            closed.set()

    def provider(**kwargs: Any) -> dict[str, Any] | Iterator[str]:
        options.append((kwargs["api_endpoint"], kwargs["model"], kwargs["streaming"], kwargs["max_tokens"]))
        if stream:
            return chunks()
        pause()
        return {"choices": [{"message": {"content": "response"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    body = {
        "provider": "llama",
        "model": "slow-test",
        "stream": stream,
        "save_to_db": False,
        "append_user_message": "Hello",
        "max_tokens": 32,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observe),
        base_url="http://test",
        headers=auth_headers,
    ) as client:
        request = asyncio.create_task(client.post(f"/api/v1/chats/{chat_id}/complete-v2", json=body))
        try:
            await asyncio.wait_for(started.wait(), timeout=8)
            other = await asyncio.wait_for(client.get(f"/api/v1/chats/{chat_id}/messages"), timeout=4)
            assert other.status_code == 200, other.text
            if unified:
                await asyncio.wait_for(heartbeat.wait(), timeout=2)
            assert not request.done()
        finally:
            release.set()
            response = await asyncio.wait_for(request, timeout=8)
    assert response.status_code == 200, response.text
    assert "response" in response.text
    assert options == [("llama.cpp", "slow-test", stream, 32)]
    if stream:
        assert response.text.count("[DONE]") == 1
        assert closed.is_set()


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("prefix", [b"", b"id: 2\r\n"], ids=["plain", "event-id"])
def test_character_stream_stops_at_bundled_done(
    monkeypatch: pytest.MonkeyPatch,
    test_client: TestClient,
    auth_headers: dict[str, str],
    unified: bool,
    prefix: bytes,
) -> None:
    """A final provider read may contain both the last delta and the terminal event."""
    chat_id = create_character_chat(test_client, auth_headers)
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if unified else "0")
    advanced = threading.Event()
    closed = threading.Event()

    def provider(**kwargs: Any) -> Iterator[bytes]:
        try:
            delta = b'data: {"choices":[{"delta":{"content":"last delta"}}]}\r\n\r\n'
            yield delta + prefix + b"data: [DONE]\r\n\r\n"
            advanced.set()
        finally:
            closed.set()

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        json={"provider": "llama", "model": "test", "stream": True, "append_user_message": "Hello"},
        headers=auth_headers,
    )

    assert response.status_code == 200, response.text
    assert response.text.count("last delta") == 1
    assert response.text.count("[DONE]") == 1, response.text
    assert not advanced.is_set()
    assert closed.is_set()
