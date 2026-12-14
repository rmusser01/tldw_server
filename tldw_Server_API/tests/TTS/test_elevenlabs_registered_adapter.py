"""Exercise the registered ElevenLabs adapter with offline HTTP calls."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.TTS import adapter_registry, tts_service_v2
from tldw_Server_API.app.core.TTS.adapters import elevenlabs_adapter as eleven
from tldw_Server_API.app.core.TTS.adapters.base import TTSRequest, VoiceSettings
from tldw_Server_API.app.core.TTS.tts_resource_manager import TTSResourceManager

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]

MODEL = "eleven_turbo_v2"


@pytest.fixture
async def manager(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[TTSResourceManager]:
    """Isolate the actual connection pool and prevent all provider traffic."""
    resources = TTSResourceManager()
    monkeypatch.setattr(resources.memory_monitor, "is_memory_critical", lambda: False)
    for module in (adapter_registry, tts_service_v2, eleven):
        monkeypatch.setattr(module, "get_resource_manager", AsyncMock(return_value=resources))
    monkeypatch.setattr(http_client, "create_async_client", lambda **kwargs: AsyncMock())

    async def fetch(method: str, url: str, client: Any, **kwargs: Any) -> httpx.Response:
        client.aclose.assert_not_awaited()
        request = httpx.Request(method, url)
        if method == "GET":
            return httpx.Response(200, request=request, json={"voices": []})
        return httpx.Response(200, request=request, content=b"complete")

    monkeypatch.setattr(eleven, "afetch", AsyncMock(side_effect=fetch))
    try:
        yield resources
    finally:
        await resources.shutdown()


@pytest.fixture
async def service(manager: TTSResourceManager) -> AsyncIterator[tts_service_v2.TTSServiceV2]:
    factory = adapter_registry.TTSAdapterFactory({"providers": {"elevenlabs": {"api_key": "test"}}})
    try:
        yield tts_service_v2.TTSServiceV2(factory=factory)
    finally:
        await factory.close()


async def test_registered_stream_yields_before_upstream_finishes(
    service: tts_service_v2.TTSServiceV2, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = asyncio.Event()

    async def stream(**kwargs: Any) -> AsyncIterator[bytes]:
        assert kwargs["url"].endswith("/stream")
        assert kwargs["json"]["model_id"] == MODEL
        yield b"first"
        await release.wait()
        yield b"last"

    monkeypatch.setattr(eleven, "astream_bytes", stream)
    request = OpenAISpeechRequest(input="Hello", model=MODEL, voice="rachel", stream=True)
    audio = service.generate_speech(request, fallback=False)
    try:
        assert await asyncio.wait_for(audio.__anext__(), timeout=5) == b"first"
        release.set()
        assert [chunk async for chunk in audio] == [b"last"]
        assert request.stream is True
        assert all(call.kwargs["method"] == "GET" for call in eleven.afetch.await_args_list)
    finally:
        await audio.aclose()


async def test_registered_buffered_request_returns_whole_body(service: tts_service_v2.TTSServiceV2) -> None:
    request = OpenAISpeechRequest(input="Hello", model=MODEL, voice="rachel", stream=False)
    assert [chunk async for chunk in service.generate_speech(request, fallback=False)] == [b"complete"]
    assert request.stream is False


async def test_failed_stream_preserves_mode_and_options_for_fallback(
    service: tts_service_v2.TTSServiceV2, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stream(**kwargs: Any) -> AsyncIterator[bytes]:
        raise ConnectionError
        yield

    async def fallback(request: TTSRequest, *args: Any, **kwargs: Any) -> AsyncIterator[bytes]:
        assert request.stream is True
        assert "model" not in request.extra_params
        yield b"fallback"

    monkeypatch.setattr(eleven, "astream_bytes", stream)
    monkeypatch.setattr(service, "_try_fallback_providers", fallback)
    request = OpenAISpeechRequest(input="Hello", model=MODEL, voice="rachel", stream=True)
    assert [chunk async for chunk in service.generate_speech(request)] == [b"fallback"]
    assert request.stream is True


async def test_cancelled_stream_leaves_caller_request_intact(
    manager: TTSResourceManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = asyncio.Event()
    closed = asyncio.Event()

    async def stream(**kwargs: Any) -> AsyncIterator[bytes]:
        assert kwargs["json"]["voice_settings"]["stability"] == 0.2
        try:
            waiting.set()
            await asyncio.Event().wait()
            yield b"unreachable"
        finally:
            closed.set()

    monkeypatch.setattr(eleven, "astream_bytes", stream)
    adapter = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    request = TTSRequest(text="Hello", model=MODEL.upper(), voice_settings=VoiceSettings(stability=0.2), stream=True)
    response = await adapter.generate(request)
    assert response.audio_stream is not None
    task = asyncio.create_task(response.audio_stream.__anext__())
    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()
        assert request.stream is True
        assert request.extra_params == {}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await adapter.close()


@pytest.mark.parametrize("options", [{}, {"stream": False}])
async def test_direct_buffered_generation_preserves_caller_state(
    manager: TTSResourceManager, options: dict[str, bool]
) -> None:
    adapter = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    request = TTSRequest(text="Hello", model=MODEL, **options)
    original = request.dict()
    response = await adapter.generate(request)
    assert response.audio_data == b"complete"
    assert response.audio_stream is None
    assert request.dict() == original
    await adapter.close()


async def test_pool_survives_unload_and_reload(manager: TTSResourceManager) -> None:
    first = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    second = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    assert await first.initialize()
    assert await second.initialize()
    pooled = first.client
    assert second.client is pooled
    await first.close()
    assert await second.fetch_voices() == []
    assert await first.initialize()
    assert first.client is pooled
    assert await first.fetch_voices() == []
    stats = manager.connection_pool.get_stats()["elevenlabs"]
    assert stats["use_count"] == 3
    assert stats["is_active"]
    await first.close()
    await second.close()
    pooled.aclose.assert_not_awaited()
    await manager.shutdown()
    pooled.aclose.assert_awaited_once()
    assert manager.connection_pool.get_stats() == {}


async def test_initialization_releases_private_client_before_pool_use(manager: TTSResourceManager) -> None:
    adapter = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    await adapter.fetch_voices()
    private = adapter.client
    assert await adapter.initialize()
    pooled = adapter.client
    assert pooled is not private
    await adapter.close()
    await adapter.close()
    private.aclose.assert_awaited_once()
    pooled.aclose.assert_not_awaited()


async def test_convenience_stream_does_not_write_model_to_caller_options(
    manager: TTSResourceManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stream(**kwargs: Any) -> AsyncIterator[bytes]:
        assert kwargs["json"]["model_id"] == MODEL
        yield b"voice"

    monkeypatch.setattr(eleven, "astream_bytes", stream)
    adapter = eleven.ElevenLabsTTSAdapter({"api_key": "test"})
    request = TTSRequest(text="Hello", model=MODEL.upper(), stream=True)
    assert [chunk async for chunk in adapter.generate_stream(request)] == [b"voice"]
    await adapter.close()
    assert request.extra_params == {}
