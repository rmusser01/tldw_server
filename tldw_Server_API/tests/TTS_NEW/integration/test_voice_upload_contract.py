"""The voice upload route bounds incoming audio and publishes verified mono files."""

from __future__ import annotations

import asyncio
import hashlib
import io
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.audio import audio_voices
from tldw_Server_API.app.core.TTS import voice_manager as voice

pytestmark = pytest.mark.integration


def recording(rate=22050, channels=1, *, size=None):
    """Create an exact-length PCM16 WAV with an optional byte budget."""
    data = io.BytesIO()
    with wave.open(data, "wb") as output:
        output.setparams((channels, 2, rate, 0, "NONE", ""))
        output.writeframes(bytes(size - 44 if size else channels * rate * 4))
    return data.getvalue()


class Storage:
    def __init__(self):
        self.files = []

    async def register_generated_file(self, **kwargs):
        self.files.append(kwargs)
        return {"id": len(self.files)}


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("TTS_VOICE_STRICT_DURATION", "false")
    monkeypatch.setitem(voice.VOICE_RATE_LIMITS, "upload_per_hour", 1)
    manager = voice.VoiceManager()
    storage = Storage()

    async def service():
        return storage

    monkeypatch.setattr(voice, "get_voice_manager", lambda: manager)
    monkeypatch.setattr(voice, "get_storage_service", service)
    return manager, storage.files


async def assert_clean(uploads):
    manager, charges = uploads
    root = manager.get_user_voices_path(1)
    assert charges == []
    assert not list((root / "uploads").iterdir())
    assert not list((root / "processed").iterdir())
    assert await manager.check_rate_limits(1) == (True, "")


class Incoming:
    """A multipart stream recording exactly how much the route asks it to read."""

    filename = "sample.wav"

    def __init__(self, remaining: int):
        self.remaining = remaining
        self.requests = []

    async def read(self, size=-1):
        self.requests.append(size)
        if size < 0:
            raise AssertionError("unbounded read")
        count = min(size, self.remaining)
        self.remaining -= count
        return bytes(count)


async def upload(file, *, name="voice", provider="vibevoice"):
    return await audio_voices.upload_voice(
        request=SimpleNamespace(headers={}, state=SimpleNamespace()),
        file=file,
        name=name,
        description=None,
        provider=provider,
        reference_text=None,
        current_user=SimpleNamespace(id=1),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [*voice.PROVIDER_REQUIREMENTS, " Eleven-Labs "])
async def test_rejects_over_budget_without_probe_or_registration(uploads, provider, monkeypatch):
    canonical = "elevenlabs" if provider == " Eleven-Labs " else provider
    limit = voice.PROVIDER_REQUIREMENTS[canonical]["max_size_mb"] * 1024 * 1024
    incoming = Incoming(limit * 2)

    async def forbidden_probe(*args, **kwargs):
        pytest.fail("An oversized upload reached the media tools")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", forbidden_probe)
    with pytest.raises(HTTPException) as rejected:
        await upload(incoming, provider=provider)
    assert rejected.value.status_code == 400
    assert all(0 < size <= 1024 * 1024 for size in incoming.requests)
    assert limit * 2 - incoming.remaining == limit + 1
    await assert_clean(uploads)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,provider,filename",
    [
        ("../invalid", "higgs", "a.wav"),
        ("  ", "higgs", "a.wav"),
        ("ok", "invalid-provider", "a.wav"),
        ("ok", "higgs", "a.txt"),
    ],
)
async def test_invalid_fields_rejected_before_read(uploads, name, provider, filename):
    incoming = Incoming(1)
    incoming.filename = filename
    with pytest.raises(HTTPException) as rejected:
        await upload(incoming, name=name, provider=provider)
    assert rejected.value.status_code in (400, 422)
    assert not incoming.requests
    await assert_clean(uploads)


@pytest.mark.asyncio
async def test_empty_upload_discarded(uploads):
    with pytest.raises(HTTPException) as rejected:
        await upload(Incoming(0))
    assert rejected.value.status_code == 400
    await assert_clean(uploads)


@pytest.mark.asyncio
async def test_interrupted_upload_discards_partial_file(uploads):
    class Interrupted(Incoming):
        async def read(self, size=-1):
            if self.requests:
                raise asyncio.CancelledError
            return await super().read(size)

    with pytest.raises(asyncio.CancelledError):
        await upload(Interrupted(4096))
    await assert_clean(uploads)


def test_multipart_exact_limit_retains_original_digest_and_metadata(test_client, auth_headers, uploads):
    manager, charges = uploads
    audio = recording(16000, size=10 * 1024 * 1024)
    response = test_client.post(
        "/api/v1/audio/voices/upload",
        data={"name": "test voice", "provider": "higgs"},
        files={"file": ("sample.wav", audio, "audio/wav")},
        headers={"X-API-KEY": auth_headers["X-API-KEY"]},
    )
    assert response.status_code == 200, response.text
    info = asyncio.run(manager.registry.get_voice(1, response.json()["voice_id"]))
    assert info.file_hash == hashlib.sha256(audio).hexdigest()
    assert (info.provider, info.sample_rate, info.name) == ("higgs", 16000, "test voice")
    assert charges[0]["file_size_bytes"] == len(audio)


@pytest.mark.asyncio
async def test_interrupted_probe_reaps_process_before_discarding_file(uploads, monkeypatch):
    manager, _ = uploads
    killed = asyncio.Event()

    class Probe:
        async def communicate(self):
            if not killed.is_set():
                raise asyncio.CancelledError
            return b"", b""

        def kill(self):
            killed.set()

    async def launch(*args, **kwargs):
        return Probe()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    with pytest.raises(asyncio.CancelledError):
        await manager.upload_voice(1, recording(), "voice.wav", voice.VoiceUploadRequest(name="sample"))
    assert killed.is_set()
    await assert_clean(uploads)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["mono", "stereo", "mp3", "transcode", "disguised"])
async def test_registered_audio_matches_provider(uploads, case):
    if case in ("stereo", "transcode", "disguised") and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required for real conversion")
    manager, charges = uploads
    provider = "elevenlabs" if case in ("mp3", "transcode") else "vibevoice"
    req = voice.PROVIDER_REQUIREMENTS[provider]
    audio = recording(channels=2 if case == "stereo" else 1)
    filename = "sample.wav"
    if case in ("mp3", "disguised"):
        data = io.BytesIO()
        sf.write(data, np.zeros(req["sample_rate"] * 2), req["sample_rate"], format="MP3")
        audio = data.getvalue()
        if case == "mp3":
            filename = "sample.mp3"
    result = await manager.upload_voice(1, audio, filename, voice.VoiceUploadRequest(provider=provider, name="voice"))
    path = Path(result.file_path)
    assert path.suffix == "." + req["convert_to"]
    assert result.format == req["convert_to"]
    assert charges[0]["filename"] == path.name
    assert charges[0]["file_size_bytes"] == path.stat().st_size
    with sf.SoundFile(path) as decoded:
        assert decoded.format.lower() == result.format
        assert decoded.samplerate == req["sample_rate"]
        assert decoded.channels == 1
        assert decoded.read().size > 0
    if case in ("mono", "mp3"):
        assert path.read_bytes() == audio


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing", "timeout", "exit", "invalid", "wrong_format", "cancel"])
async def test_failed_conversion_does_not_publish(uploads, monkeypatch, fault):
    manager, _ = uploads
    request = voice.VoiceUploadRequest(provider="elevenlabs", name="voice")
    launch = asyncio.create_subprocess_exec
    killed = []

    class Converter:
        returncode = 1 if fault == "exit" else 0

        async def communicate(self):
            if not killed:
                if fault == "timeout":
                    raise TimeoutError
                if fault == "cancel":
                    raise asyncio.CancelledError
            return b"", b""

        def kill(self):
            killed.append(True)

    async def fake_start(program, *args, **kwargs):
        if program != "ffmpeg":
            return await launch(program, *args, **kwargs)
        if fault == "missing":
            raise FileNotFoundError
        Path(args[-1]).write_bytes(recording(44100) if fault == "wrong_format" else b"broken")
        return Converter()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_start)
    expected = asyncio.CancelledError if fault == "cancel" else voice.VoiceProcessingError
    with pytest.raises(expected):
        await manager.upload_voice(1, recording(), "sample.wav", request)
    if fault in ("timeout", "cancel"):
        assert killed
    await assert_clean(uploads)


@pytest.mark.asyncio
async def test_malformed_input_cannot_be_registered(uploads):
    manager, _ = uploads
    with pytest.raises(voice.VoiceProcessingError):
        await manager.upload_voice(1, b"not audio", "sample.wav", voice.VoiceUploadRequest(name="voice"))
    await assert_clean(uploads)
