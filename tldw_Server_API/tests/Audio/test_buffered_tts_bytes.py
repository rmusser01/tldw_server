"""Exercise both TTS response bodies with real PCM and WAV bytes."""

import wave
from collections.abc import AsyncIterator
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from tldw_Server_API.app.api.v1.endpoints import reading
from tldw_Server_API.app.api.v1.endpoints.audio import audio_tts
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.TTS import tts_service_v2
from tldw_Server_API.tests.helpers.tts_frames import EncodedFrame

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

_MARKER = b"--final_boundary_for_non_streamed--"


def _encoded_audio(fmt: str) -> bytes:
    """Put marker bytes at both odd and even offsets in 16-bit mono audio."""
    pcm = b"\xff" + _MARKER + b"\0\x80" + _MARKER + b"\x01"
    if fmt == "pcm":
        return pcm
    output = BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)
    return output.getvalue()


@pytest.fixture(params=["/audio/speech", "/reading/items/1/tts"])
def endpoint(request: pytest.FixtureRequest) -> str:
    return request.param


async def _post(
    endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
    chunks: tuple[bytes, ...],
    *,
    fail: bool = False,
    stream: bool = False,
) -> Response:
    """Run each production handler with the same encoded provider output."""

    class SpeechService:
        async def generate_speech(self, *_args, **_kwargs) -> AsyncIterator[bytes]:
            for chunk in chunks:
                yield chunk
            if fail:
                raise RuntimeError("interrupted provider")

    service = SpeechService()
    app = FastAPI()
    app.post("/audio/speech")(audio_tts.create_speech)
    app.post("/reading/items/{item_id}/tts")(reading.tts_reading_item)
    app.dependency_overrides[audio_tts.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[reading.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[audio_tts.get_tts_service] = lambda: service
    app.dependency_overrides[audio_tts.try_get_media_db_for_user] = lambda: None
    app.dependency_overrides[audio_tts.get_usage_event_logger] = lambda: Mock()
    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", AsyncMock(return_value=service))
    db = Mock(spec=CollectionsDatabase)
    db.get_content_item.return_value = SimpleNamespace(summary="Hello", url=None, canonical_url=None)
    monkeypatch.setattr(CollectionsDatabase, "for_user", Mock(return_value=db))

    payload = {"model": "kokoro", "response_format": fmt, "stream": stream}
    if endpoint == "/audio/speech":
        payload.update(input="Hello", backend="gateway:primary")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(endpoint, json=payload)


@pytest.mark.parametrize("fmt", ["pcm", "wav"])
@pytest.mark.parametrize("stream", [False, True])
async def test_audio_bytes_survive_marker_inside_and_across_chunks(
    endpoint: str, monkeypatch: pytest.MonkeyPatch, fmt: str, stream: bool
) -> None:
    audio = _encoded_audio(fmt)
    split = audio.index(_MARKER) + 5
    response = await _post(endpoint, monkeypatch, fmt, (audio[:split], b"", audio[split:]), stream=stream)
    assert response.status_code == 200, response.text
    assert response.content == audio


async def test_marker_bytes_alone_are_not_eof(endpoint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    response = await _post(endpoint, monkeypatch, "pcm", (_MARKER, _MARKER))
    assert response.status_code == 200
    assert response.content == _MARKER * 2


@pytest.mark.parametrize(("chunks", "fail"), [((), False), ((b"",), False), ((b"partial",), True)])
async def test_empty_or_interrupted_audio_never_returns_a_partial_success(
    endpoint: str, monkeypatch: pytest.MonkeyPatch, chunks: tuple[bytes, ...], fail: bool
) -> None:
    response = await _post(endpoint, monkeypatch, "pcm", chunks, fail=fail)
    assert response.status_code == 500
    assert response.headers["content-type"] == "application/json"


async def test_buffering_does_not_recopy_each_immutable_prefix(endpoint: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Count immutable concatenation work independently of wall-clock timing."""
    chunks = tuple(EncodedFrame(bytes([i, 0])) for i in range(128))
    response = await _post(endpoint, monkeypatch, "pcm", chunks)
    assert response.content == b"".join(chunks)
    assert sum(chunk.recopied_bytes for chunk in chunks) <= len(response.content)
