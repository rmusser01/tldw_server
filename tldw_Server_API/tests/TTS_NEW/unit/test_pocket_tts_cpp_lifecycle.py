"""Controlled PocketTTS.cpp children and custom reference lifecycle regressions."""

import asyncio
import os
import shutil
import sys
import time
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import voice_manager
from tldw_Server_API.app.core.TTS.adapters import pocket_tts_cpp_runtime as runtime
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.pocket_tts_cpp_adapter import PocketTTSCppAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSGenerationError
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_NOISY = """
import sys, time, struct
sys.stderr.buffer.write(b'private marker' * 100000)
sys.stderr.flush()
sys.stdout.buffer.write(struct.pack('<ff', .5, -.5))
sys.stdout.flush()
time.sleep(.15)
sys.stdout.buffer.write(struct.pack('<f', .25))
sys.stdout.flush()
"""


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Use a real child process while keeping the model and CLI optional."""
    spawn = asyncio.create_subprocess_exec
    children = []
    scripts = []

    async def start(*args, **kwargs):
        child = await spawn(sys.executable, "-c", scripts.pop(0), **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    adapter = PocketTTSCppAdapter({"timeout": 2, "stream_probe_timeout": 2})
    voice = tmp_path / "reference.wav"
    voice.write_bytes(b"reference")
    return adapter, voice, scripts, children


async def test_noisy_process_probe_and_stream_keep_every_sample(cli):
    adapter, voice, scripts, children = cli
    scripts.extend([_NOISY, _NOISY])
    assert await adapter._get_cli_streaming_support(voice)
    request = TTSRequest(text="example", format=AudioFormat.PCM, stream=True)
    frames = [chunk async for chunk in adapter._stream_via_cli_stdout(request, voice)]
    np.testing.assert_array_equal(np.frombuffer(b"".join(frames), dtype="<i2"), [16383, -16383, 8191])
    assert [p.returncode for p in children] == [0, 0]


async def test_diagnostic_retention_is_bounded():
    stream = asyncio.StreamReader()
    stream.feed_data(b"x" * (1024 * 1024) + b"most recent")
    stream.feed_eof()
    tail = await runtime._read_diagnostic_tail(stream)
    assert len(tail) <= 4096
    assert tail.endswith(b"most recent")


@pytest.mark.parametrize("failure", ["import sys;sys.exit(1)", "import time;time.sleep(8)"])
async def test_transient_probe_retries(cli, failure):
    adapter, voice, scripts, children = cli
    scripts.extend([failure, _NOISY.replace("100000", "1")])
    adapter.stream_probe_timeout = 0.2
    assert not await adapter._get_cli_streaming_support(voice)
    assert children[0].returncode is not None
    adapter.stream_probe_timeout = 2
    assert await adapter._get_cli_streaming_support(voice)


@pytest.mark.parametrize("phase", ["probe", "pcm", "file", "midstream"])
async def test_cancelled_process_is_reaped(cli, phase, tmp_path):
    adapter, voice, scripts, children = cli
    ready = tmp_path / "started"
    scripts.append(
        "import sys,time,pathlib\n"
        + ("sys.stdout.buffer.write(bytes(2048));sys.stdout.flush()\n" if phase == "midstream" else "")
        + f"pathlib.Path({str(ready)!r}).touch()\ntime.sleep(20)"
    )
    fmt = AudioFormat.WAV if phase == "file" else AudioFormat.PCM
    request = TTSRequest(text="example", format=fmt, stream=phase == "midstream")
    first = asyncio.Event()

    async def call():
        if phase == "probe":
            await adapter._get_cli_streaming_support(voice)
        elif phase == "midstream":
            async for _ in adapter._stream_via_cli_stdout(request, voice):
                first.set()
        else:
            await adapter._generate_non_streaming(request, voice)

    task = asyncio.create_task(call())
    try:
        async with asyncio.timeout(4):
            while not ready.exists():
                await asyncio.sleep(0.01)
            if phase == "midstream":
                await first.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert children[0].returncode is not None
        assert children[0].stderr.at_eof()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for child in children:
            if child.returncode is None:
                child.kill()
                await child.communicate()


class Voices:
    def __init__(self, root: Path):
        self.root = root
        self.source = b"v1"

    def get_user_voices_path(self, user_id):
        return self.root / str(user_id) / "voices"

    async def load_reference_metadata(self, user_id, voice_id):
        return None

    async def load_voice_reference_audio(self, user_id, voice_id):
        return self.source


@pytest.fixture
def cache(tmp_path, monkeypatch):
    voices = Voices(tmp_path)
    conversions = []

    async def normalize(payload, *, sample_rate=24000, channels=1):
        await asyncio.sleep(0.02)
        conversions.append((payload, sample_rate, channels))
        return b"RIFF0000WAVE" + payload + str(sample_rate).encode()

    monkeypatch.setattr(runtime, "normalize_reference_audio_to_wav", normalize)

    async def get(user=1, **kwargs):
        return await runtime.materialize_custom_voice_reference(
            voice_manager=voices, user_id=user, voice_id="example", **kwargs
        )

    return voices, conversions, get


async def test_voice_cache_deduplicates_and_checks_integrity(cache):
    voices, conversions, get = cache
    paths = await asyncio.gather(*(get() for _ in range(6)))
    first = paths[0]
    assert paths == [first] * 6
    original = first.read_bytes()
    before = first.stat().st_mtime_ns
    assert await get() == first
    assert first.stat().st_mtime_ns == before
    assert len(conversions) == 1
    other = await get(user=2)
    assert first != other and other.read_bytes() == original
    assert len(conversions) == 2
    first.write_bytes(b"x" * len(original))
    assert (await get()).read_bytes() == original
    first.unlink()
    assert (await get()).read_bytes() == original
    old = time.time() - 7200
    os.utime(first, (old, old))
    assert (await get(cache_ttl_hours=1)).read_bytes() == original
    assert len(conversions) == 5


async def test_revision_keeps_a_leased_reference_and_settings_invalidate(cache):
    voices, conversions, get = cache
    leased = await get()
    original = leased.read_bytes()
    token = runtime.register_provider_managed_voice_path(leased)
    try:
        voices.source = b"v2"
        edited = await get()
        assert edited != leased and edited.read_bytes() != original
        assert await get() == edited
        runtime.prune_materialized_voice_cache(
            leased.parent, cache_ttl_hours=None, cache_max_bytes=1, protected_paths={edited}
        )
        assert leased.read_bytes() == original
        assert len(conversions) == 2
    finally:
        runtime.revoke_provider_managed_voice_token(token)
    changed = await get(sample_rate=16000)
    assert changed.read_bytes().endswith(b"16000")
    assert len(conversions) == 3


async def test_early_stream_close_reaps_producer(cli):
    adapter, voice, scripts, children = cli
    scripts.append("import sys,time;sys.stdout.buffer.write(bytes(4096));sys.stdout.flush();time.sleep(10)")
    request = TTSRequest(text="example", format=AudioFormat.PCM, stream=True)
    stream = adapter._stream_via_cli_stdout(request, voice)
    async with asyncio.timeout(4):
        assert await stream.__anext__()
        await stream.aclose()
    assert children[0].returncode is not None
    assert children[0].stderr.at_eof()


async def test_diagnostics_do_not_reach_generation_errors(cli):
    adapter, voice, scripts, _ = cli
    scripts.append("import sys;sys.stderr.write('private marker' * 100000);sys.exit(3)")
    request = TTSRequest(text="private input", format=AudioFormat.PCM)
    with pytest.raises(TTSGenerationError) as error:
        await adapter._generate_non_streaming(request, voice)
    assert error.value.details == {"returncode": 3}
    assert "private" not in str(error.value)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires local ffmpeg")
async def test_service_leases_one_real_normalized_upload_per_owner(tmp_path, monkeypatch):
    voices = Voices(tmp_path)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3200))
    voices.source = buffer.getvalue()
    monkeypatch.setattr(voice_manager, "get_voice_manager", lambda: voices)
    convert = AsyncMock(wraps=runtime.AudioConverter.convert_to_wav)
    monkeypatch.setattr(runtime.AudioConverter, "convert_to_wav", convert)
    service = TTSServiceV2()
    requests = [
        TTSRequest(text="one", voice="custom:voice-1", format=AudioFormat.PCM, voice_reference=b"inline")
        for _ in range(3)
    ]
    try:
        await asyncio.gather(*(service._apply_custom_voice_reference(r, 1, "pocket_tts_cpp") for r in requests))
        assert all(r.voice_reference == voices.source for r in requests)
        assert convert.await_count == 1
        paths = {r.extra_params["pocket_tts_cpp_voice_path"] for r in requests}
        assert len(paths) == 1
        assert len({r.extra_params[runtime.PROVIDER_MANAGED_VOICE_TOKEN_KEY] for r in requests}) == 3
        with wave.open(paths.pop(), "rb") as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
    finally:
        for request in requests:
            service._cleanup_transient_pocket_tts_cpp_voice_path(request)


async def test_failed_voice_cache_pruning_releases_unpublished_lease(cache, monkeypatch):
    """Failed request setup cannot leave the cached file protected from pruning."""
    voices, _, _ = cache
    monkeypatch.setattr(voice_manager, "get_voice_manager", lambda: voices)

    def fail_pruning(*args, **kwargs):
        raise OSError("Cannot inspect cache")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.prune_materialized_voice_cache", fail_pruning
    )
    service = TTSServiceV2()
    request = TTSRequest(text="one", voice="custom:voice-1", format=AudioFormat.PCM)
    with pytest.raises(TTSGenerationError):
        await service._apply_custom_voice_reference(request, 1, "pocket_tts_cpp")
    service._cleanup_transient_pocket_tts_cpp_voice_path(request)
    directory = runtime.get_runtime_dir(voice_manager=voices, user_id=1)
    assert not runtime.get_active_provider_managed_voice_paths(directory)
