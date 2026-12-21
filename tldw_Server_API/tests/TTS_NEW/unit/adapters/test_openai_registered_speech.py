"""Exercise the registered OpenAI adapter with only the HTTP boundary replaced."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterFactory
from tldw_Server_API.app.core.TTS.adapters.base import TTSRequest
from tldw_Server_API.app.core.TTS.speech_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSAuthenticationError,
    TTSRateLimitError,
    TTSTimeoutError,
)
from tldw_Server_API.app.core.TTS.tts_resource_manager import TTSResourceManager
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


class DelayedAudio(httpx.AsyncByteStream):
    """Expose read-ahead and disconnects with a provider that holds its last frame."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.closed = False
        self.read_ahead = False
        self.started = False
        self.status = 200

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started = True
        yield b"first"
        self.read_ahead = True
        await self.release.wait()
        yield b"last"

    async def aclose(self) -> None:
        self.closed = True


class SpeechProvider:
    def __init__(self) -> None:
        self.requests = {}
        self.frames = DelayedAudio()
        self.started = {key: asyncio.Event() for key in ("a", "b", "cancel")}
        self.release = {key: asyncio.Event() for key in self.started}

    async def dispatch(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        key = payload["input"]
        self.requests[key] = payload["model"]
        if key == "delayed":
            return httpx.Response(self.frames.status, stream=self.frames)
        if key in self.started:
            self.started[key].set()
            await self.release[key].wait()
        return httpx.Response(401 if key == "error" else 200, content=b"speech")

    def factory(self, **config) -> TTSAdapterFactory:
        settings = {"api_key": "test-key", "enabled": True, **config}
        return TTSAdapterFactory({"providers": {"openai": settings}})


@pytest.fixture
async def provider(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SpeechProvider]:
    mock = SpeechProvider()

    async def allow_mock_transport(*args, **kwargs) -> None:
        pass

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock.dispatch)) as client:

        async def get_client(self, **kwargs) -> httpx.AsyncClient:
            return client

        monkeypatch.setattr(http_client, "_avalidate_egress_or_raise", allow_mock_transport)
        monkeypatch.setattr(TTSResourceManager, "get_http_client", get_client)
        yield mock


@pytest.mark.parametrize("path", ["service", "explicit", "disconnect"])
async def test_first_frame_precedes_eof(provider: SpeechProvider, path: str) -> None:
    factory = provider.factory()
    adapter = await factory.registry.get_adapter("openai")
    if path == "explicit":
        stream = adapter.generate_stream(TTSRequest(text="delayed", voice="alloy"))
    else:
        request = OpenAISpeechRequest(model="tts-1", input="delayed", voice="alloy", stream=True)
        stream = TTSServiceV2(factory=factory).generate_speech(request, fallback=False)

    async with aclosing(stream):
        assert await asyncio.wait_for(stream.__anext__(), 2) == b"first"
        assert not provider.frames.read_ahead
        if path != "disconnect":
            provider.frames.release.set()
            assert [chunk async for chunk in stream] == [b"last"]
    assert provider.frames.closed


@pytest.mark.parametrize("verify", [True, False, "false", None])
@pytest.mark.parametrize("key", ["model", "openai_model", "openai_tts_model"])
async def test_registry_configures_probe_and_default_speech(
    provider: SpeechProvider, key: str, verify: bool | str | None
) -> None:
    config: dict[str, str | bool] = {key: "tts-1-hd"}
    if verify is not None:
        config["verify_api_key_on_init"] = verify
    adapter = await provider.factory(**config).registry.get_adapter("openai")
    assert provider.requests == ({"test": "tts-1-hd"} if verify is True else {})
    response = await adapter.generate(TTSRequest(text="default", voice="alloy", stream=False))
    assert provider.requests["default"] == response.model == "tts-1-hd"
    assert response.audio_data == b"speech"


async def test_placeholder_key_disables_probe(provider: SpeechProvider) -> None:
    factory = provider.factory(api_key="<OPENAI_API_KEY>", verify_api_key_on_init=True)
    assert await factory.registry.get_adapter("openai") is None
    assert not provider.requests


@pytest.mark.parametrize("streaming", [False, True])
async def test_model_is_local_to_each_inflight_request(provider: SpeechProvider, streaming: bool) -> None:
    adapter = await provider.factory().registry.get_adapter("openai")
    assert adapter.model == "tts-1"

    async def complete(key: str, model: str | None = None) -> str:
        request = TTSRequest(text=key, model=model, voice="alloy", stream=streaming)
        response = await adapter.generate(request)
        if streaming:
            assert [chunk async for chunk in response.audio_stream] == [b"speech"]
        return response.model

    pending = []
    try:
        for key, model in [("a", "TTS-1-HD"), ("b", "gpt-4o-mini-tts")]:
            pending.append(asyncio.create_task(complete(key, model)))
            await asyncio.wait_for(provider.started[key].wait(), 2)
        default = await complete("default")
        stream = await adapter.generate(TTSRequest(text="stream", voice="alloy", stream=True))
        assert [chunk async for chunk in stream.audio_stream] == [b"speech"]
        for key, task in zip(("a", "b"), pending, strict=True):
            provider.release[key].set()
            assert await task == provider.requests[key]
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    assert default == stream.model == adapter.model == "tts-1"
    assert provider.requests == {"a": "tts-1-hd", "b": "gpt-4o-mini-tts", "default": "tts-1", "stream": "tts-1"}

    with pytest.raises(TTSAuthenticationError):
        await complete("error", "tts-1-hd")
    assert adapter.model == await complete("after-error") == "tts-1"
    task = asyncio.create_task(complete("cancel", "gpt-4o-mini-tts"))
    await asyncio.wait_for(provider.started["cancel"].wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.model == await complete("after-cancel") == "tts-1"


@pytest.mark.parametrize(
    ("status", "error"),
    [(401, TTSAuthenticationError), (429, TTSRateLimitError), (408, TTSTimeoutError)],
)
async def test_stream_status_closes_without_reading_error_body(
    provider: SpeechProvider, status: int, error: type[Exception]
) -> None:
    provider.frames.status = status
    adapter = await provider.factory().registry.get_adapter("openai")
    response = await adapter.generate(TTSRequest(text="delayed", voice="alloy", stream=True))
    with pytest.raises(error):
        await asyncio.wait_for(response.audio_stream.__anext__(), 2)
    assert provider.frames.closed
    assert not provider.frames.started
