"""Exercise private voice-conversion uploads through the multipart ASGI route."""

import asyncio
import tempfile
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect

from tldw_Server_API.app.api.v1.endpoints.audio import audio_voice_conversion as voice
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSResponse

PATH = "/api/v1/audio/voice-conversion"
FILES = {
    "source_audio": ("source.wav", b"source-audio", "audio/wav"),
    "target_voice": ("target.wav", b"target-audio", "audio/wav"),
}


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    """Use the real multipart parser and privately stage each request's recordings."""
    app = FastAPI()
    app.include_router(voice.router, prefix="/api/v1/audio")
    for dependency in voice.router.routes[0].dependencies:
        app.dependency_overrides[dependency.dependency] = lambda: None
    app.dependency_overrides[voice.get_request_user] = lambda: SimpleNamespace(id=7)
    convert = AsyncMock()
    app.dependency_overrides[voice.get_tts_service] = lambda: SimpleNamespace(convert_chatterbox_voice=convert)
    orig_ntf = tempfile.NamedTemporaryFile
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", partial(orig_ntf, dir=tmp_path))
    other = tmp_path / "chatterbox_vc_target_other-request.wav"
    other.write_bytes(b"other request")
    return app, convert, other


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["source.wav", "target.wav"])
async def test_cancelled_multipart_read_reclaims_its_partial_recording(mounted, monkeypatch, filename):
    app, convert, other = mounted
    reading = asyncio.Event()
    read = UploadFile.read

    async def pause_mid_read(upload, size):
        if upload.filename == filename and upload.file.tell() == 4:
            reading.set()
            await asyncio.Event().wait()
        return await read(upload, 4 if upload.filename == filename else size)

    monkeypatch.setattr(UploadFile, "read", pause_mid_read)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(PATH, files=FILES))
        await asyncio.wait_for(reading.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    convert.assert_not_awaited()
    assert list(other.parent.iterdir()) == [other]  # nosec B101
    assert other.read_bytes() == b"other request"  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,problem,status",
    [
        ("source_audio", "empty", 400),
        ("target_voice", "oversize", 413),
        ("target_voice", "read_error", 500),
    ],
)
async def test_upload_errors_keep_http_contract_and_reclaim_owned_files(mounted, monkeypatch, role, problem, status):
    app, convert, other = mounted
    files = dict(FILES)
    name, data, mime = files[role]
    if problem == "oversize":
        read = UploadFile.read
        seen = 0

        async def oversize_read(upload, size):
            nonlocal seen
            if upload.filename == name:
                seen += 1
                if seen == 1:
                    return b"x"
                return b"x" * voice._MAX_VOICE_CONVERSION_UPLOAD_BYTES
            return await read(upload, size)

        monkeypatch.setattr(UploadFile, "read", oversize_read)
    elif problem == "empty":
        data = b""
    else:
        read = UploadFile.read

        async def fail_read(upload, size):
            if upload.filename == name:
                raise OSError("read failed")
            return await read(upload, size)

        monkeypatch.setattr(UploadFile, "read", fail_read)
    files[role] = (name, data, mime)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(PATH, files=files)
    assert response.status_code == status  # nosec B101
    convert.assert_not_awaited()
    assert list(other.parent.iterdir()) == [other]  # nosec B101


@pytest.mark.asyncio
async def test_cancellation_while_provider_owns_both_inputs(mounted):
    app, convert, other = mounted
    started = asyncio.Event()

    async def conversion(**kwargs):
        assert Path(kwargs["source_audio_path"]).read_bytes() == FILES["source_audio"][1]  # nosec B101
        assert Path(kwargs["target_voice_path"]).read_bytes() == FILES["target_voice"][1]  # nosec B101
        started.set()
        await asyncio.Event().wait()

    convert.side_effect = conversion
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(PATH, files=FILES))
        await asyncio.wait_for(started.wait(), timeout=5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert list(other.parent.iterdir()) == [other]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_cancel_keeps_files_until_running_chatterbox_model_finishes(mounted, monkeypatch, stream):
    from tldw_Server_API.app.core.TTS.adapters.chatterbox_adapter import ChatterboxAdapter

    app, convert, other = mounted
    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    recordings = []

    def generate(*, audio, target_voice_path):
        loop.call_soon_threadsafe(started.set)
        try:
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release model")
            recordings.append((Path(audio).read_bytes(), Path(target_voice_path).read_bytes()))
            raise ValueError("model stopped after reading its inputs")
        finally:
            loop.call_soon_threadsafe(finished.set)

    adapter = ChatterboxAdapter()
    monkeypatch.setattr(adapter, "_get_vc_model", AsyncMock(return_value=SimpleNamespace(generate=generate)))

    async def conversion(*, source_audio_path, target_voice_path, response_format, stream):
        return await adapter.convert_voice(
            source_audio_path=source_audio_path,
            target_voice_path=target_voice_path,
            format=AudioFormat(response_format),
            stream=stream,
        )

    convert.side_effect = conversion
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post(PATH, data={"stream": str(stream)}, files=FILES))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            request.cancel()
            await asyncio.wait({request}, timeout=0.05)
            request.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await request
    await asyncio.wait_for(finished.wait(), timeout=5)
    assert recordings == [(FILES["source_audio"][1], FILES["target_voice"][1])]  # nosec B101
    assert list(other.parent.iterdir()) == [other]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    [
        "complete",
        "disconnect_at_start",
        "disconnect_sending",
        "disconnect_receiving",
        "cancel_during_close",
        "provider_error",
    ],
)
async def test_response_finalizes_stream_while_recordings_are_available(mounted, ending):
    app, convert, other = mounted
    closed_with = []
    first_body = asyncio.Event()
    closing, release = asyncio.Event(), asyncio.Event()
    chunks = []

    async def conversion(*, source_audio_path, target_voice_path, **_):
        paths = (Path(source_audio_path), Path(target_voice_path))

        async def audio():
            try:
                yield paths[0].read_bytes()
                if ending == "provider_error":
                    raise ValueError("conversion stream interrupted")
                yield paths[1].read_bytes()
            finally:
                # The provider may still read its reference while closing.
                if ending == "cancel_during_close":
                    closing.set()
                    await release.wait()
                closed_with.append(tuple(path.read_bytes() for path in paths))

        return TTSResponse(audio_stream=audio(), format=AudioFormat.WAV, sample_rate=24000)

    convert.side_effect = conversion
    multipart = httpx.Request("POST", "http://test" + PATH, data={"stream": "true"}, files=FILES)
    request_body = await multipart.aread()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": request_body}
        await first_body.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200  # nosec B101
            if ending == "disconnect_at_start":
                raise OSError("client disconnected")
        elif message.get("body"):
            chunks.append(message["body"])
            first_body.set()
            if ending in {"disconnect_sending", "cancel_during_close"}:
                raise OSError("client disconnected")
            if ending == "disconnect_receiving":
                await asyncio.Event().wait()

    scope = {
        "type": "http",
        "method": "POST",
        "path": PATH,
        "query_string": b"",
        "headers": [(name.lower(), value) for name, value in multipart.headers.raw],
        "asgi": {"version": "3.0", "spec_version": "2.3" if ending == "disconnect_receiving" else "2.4"},
    }
    if ending == "cancel_during_close":
        request = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(closing.wait(), timeout=5)
            request.cancel()
            await asyncio.sleep(0)
        finally:
            release.set()
            (result,) = await asyncio.gather(request, return_exceptions=True)
        assert isinstance(result, asyncio.CancelledError)  # nosec B101
    elif ending in {"disconnect_at_start", "disconnect_sending"}:
        with pytest.raises(ClientDisconnect):
            await app(scope, receive, send)
    elif ending == "provider_error":
        with pytest.raises(ValueError, match="conversion stream interrupted"):
            await app(scope, receive, send)
    else:
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
    convert.assert_awaited_once()
    expected = (FILES["source_audio"][1], FILES["target_voice"][1])
    expected_chunks = list(expected[:1])
    if ending == "disconnect_at_start":
        expected_chunks = []
    elif ending == "complete":
        expected_chunks = list(expected)
    assert chunks == expected_chunks  # nosec B101
    assert closed_with == ([] if ending == "disconnect_at_start" else [expected])  # nosec B101
    assert list(other.parent.iterdir()) == [other]  # nosec B101
