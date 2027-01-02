"""Socket startup must not let native model work stall the audio control loop."""

import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.tests.Audio.test_ws_audio_chat_stream import (
    _DummyTranscriber,
    _strict_chat_config,
    audio_streaming_module,
)
from tldw_Server_API.tests.Audio.test_ws_audio_chat_stream import (
    mock_audio_ws_dependencies as mock_audio_ws_dependencies,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("mock_audio_ws_dependencies")]


def test_chat_stream_initializes_off_loop_and_releases_once(monkeypatch):
    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    events = []

    class Model(_DummyTranscriber):
        def initialize(self):
            started.set()
            events.append("ready" if release.wait(3) else "blocked")

        def cleanup(self):
            events.append("cleanup")
            cleaned.set()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.UnifiedStreamingTranscriber",
        Model,
    )
    app = FastAPI()
    app.include_router(audio_streaming_module.ws_router)
    with TestClient(app) as client, client.websocket_connect("/chat/stream") as ws:
        try:
            ws.send_json(_strict_chat_config())
            assert started.wait(4)
            ws.portal.call(release.set)
        finally:
            release.set()
        ws.send_json({"type": "stop"})
        assert cleaned.wait(3)
    assert events == ["ready", "cleanup"]


@pytest.mark.asyncio
async def test_chat_load_timeout_releases_only_after_worker_exits(monkeypatch):
    import asyncio

    from tldw_Server_API.tests.Audio.test_ws_audio_chat_stream import DummyWebSocket

    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    events = []

    class SlowModel(_DummyTranscriber):
        def initialize(self):
            started.set()
            release.wait(5)
            events.append("loaded")

        def cleanup(self):
            events.append("cleanup")
            cleaned.set()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.UnifiedStreamingTranscriber",
        SlowModel,
    )
    monkeypatch.setattr(audio_streaming_module, "AUDIO_CHAT_SPEECH_LOAD_TIMEOUT_SECONDS", 0.15)
    ws = DummyWebSocket([_strict_chat_config()])
    try:
        await audio_streaming_module.websocket_audio_chat_stream(ws, token=None)
        assert started.is_set()
        assert not cleaned.is_set()
        assert any(frame.get("code") == "model_unavailable" for frame in ws.sent_json)
    finally:
        release.set()
    assert await asyncio.to_thread(cleaned.wait, 2)
    assert events == ["loaded", "cleanup"]
