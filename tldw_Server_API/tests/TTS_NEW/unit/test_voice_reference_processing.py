"""Voice-reference conversion and validation across synchronous and async callers."""

import asyncio
import base64
import io
import sys
import threading
import wave
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import audio_utils as audio
from tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter import EchoTTSAdapter
from tldw_Server_API.app.core.TTS.adapters.luxtts_adapter import LuxTTSAdapter
from tldw_Server_API.app.core.TTS.adapters.pocket_tts_adapter import PocketTTSOnnxAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidVoiceReferenceError

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def fresh_tools():
    """Make codec availability independent across tests."""
    audio._reference_processor.cache_clear()
    yield
    audio._reference_processor.cache_clear()


def reference(rate: int = 24000, seconds: int = 4, level: int = 8000) -> bytes:
    """Return a mono PCM reference without requiring an installed codec."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", ""))
        output.writeframes(np.full(rate * seconds, level, dtype="<i2").tobytes())
    return buf.getvalue()


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Isolate optional codec discovery and temporary files."""
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(audio.AudioProcessor, "_check_librosa", lambda self: False)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    return tmp_path


@pytest.fixture
def decoder(monkeypatch, tmp_path):
    """Record every source load, using a small stand-in for optional librosa."""
    loads = []

    def load(path, *, sr):
        loads.append(threading.get_ident())
        with wave.open(str(path), "rb") as source:
            samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
            return samples.astype(np.float32) / 32768, source.getframerate()

    def resample(data, *, orig_sr, target_sr):
        return np.repeat(data, target_sr // orig_sr)

    lib = SimpleNamespace(load=load, resample=resample, __spec__=ModuleSpec("librosa", None))
    monkeypatch.setitem(sys.modules, "librosa", lib)
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))
    return loads


@pytest.mark.asyncio
async def test_single_source_decode_and_worker_heartbeat(decoder, monkeypatch, tmp_path):
    loop = asyncio.get_running_loop()
    heartbeat = threading.Event()
    original = sys.modules["librosa"].load
    observations = []

    def observe():
        heartbeat.clear()
        loop.call_soon_threadsafe(heartbeat.set)
        observations.append(heartbeat.wait(timeout=1))

    def probe(name):
        observe()
        return None

    def delayed_load(path, **kwargs):
        observe()
        return original(path, **kwargs)

    monkeypatch.setattr(audio.shutil, "which", probe)
    monkeypatch.setattr(sys.modules["librosa"], "load", delayed_load)
    data, error = await audio.process_voice_reference_async(encoded(reference(12000)), "higgs")
    assert error is None
    assert len(decoder) == 1 and decoder[0] != threading.get_ident()
    assert observations == [True, True]
    assert await audio.process_voice_reference_async(encoded(reference(12000)), "higgs") == (data, None)
    assert len(decoder) == 2 and observations == [True, True, True]
    with wave.open(io.BytesIO(data), "rb") as converted:
        assert (converted.getframerate(), converted.getnframes()) == (24000, 96000)
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seconds,level,message", [(2, 500, "too short"), (11, 500, "too long"), (4, 0, "silent"), (4, 32767, None)]
)
async def test_duration_quality_and_cleanup_match_sync_and_async(decoder, tmp_path, seconds, level, message):
    data = reference(seconds=seconds, level=level)
    sync = audio.process_voice_reference(encoded(data), "higgs")
    assert await audio.process_voice_reference_async(encoded(data), "higgs") == sync
    if message:
        assert sync[0] is None and message in sync[1]
    else:
        assert sync == (data, None)
        assert audio.AudioProcessor().validate_audio(data, "higgs", check_quality=True)[2]["has_clipping"]
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_compatible_wav_needs_no_encoder_and_passthrough_is_explicit(offline):
    data = reference()
    assert await audio.process_voice_reference_async(data, "higgs") == (data, None)
    raw = encoded(reference(12000))
    assert audio.process_voice_reference(raw, "higgs", convert=False) == (reference(12000), None)
    result, error = audio.process_voice_reference(raw, "higgs")
    assert result is None and "conversion failed" in error
    assert not list(offline.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [EchoTTSAdapter, PocketTTSOnnxAdapter, LuxTTSAdapter])
async def test_adapter_rejects_missing_converter_and_honors_opt_out(offline, adapter):
    voice = adapter({})
    source = reference(12000)
    assert await voice._prepare_voice_reference(source, {"convert_reference": False}) == source
    with pytest.raises(TTSInvalidVoiceReferenceError):
        await voice._prepare_voice_reference(source, {"convert_reference": True})
    assert not list(offline.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result_code,kind", [(1, "valid"), (0, "invalid"), (0, "wrong_rate"), (0, "short_file"), (0, "empty"), (0, "valid")]
)
async def test_ffmpeg_needs_successful_exit_and_verified_output(offline, monkeypatch, result_code, kind):
    outputs = {
        "invalid": b"not audio",
        "wrong_rate": reference(12000),
        "short_file": reference()[:-50],
        "empty": reference(seconds=0),
        "valid": reference(),
    }

    def run(command, **kwargs):
        Path(command[-1]).write_bytes(outputs[kind])
        return SimpleNamespace(returncode=result_code, stderr="ffmpeg failed")

    monkeypatch.setattr(audio.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(audio.subprocess, "run", run)
    data, error = await audio.process_voice_reference_async(encoded(reference(12000)), "higgs")
    if result_code == 0 and kind == "valid":
        assert (data, error) == (outputs[kind], None)
    else:
        assert data is None and error
    assert not list(offline.iterdir())


@pytest.mark.asyncio
async def test_decoder_failure_without_alternative_propagates_and_cleans_files(decoder, monkeypatch, tmp_path):
    def fail(path, **kwargs):
        raise RuntimeError("decoder unavailable")

    monkeypatch.setattr(sys.modules["librosa"], "load", fail)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    data, error = await audio.process_voice_reference_async(reference(12000), "higgs")
    assert data is None and error
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_vibevoice_converts_once_and_trims_only_after_duration_validation(decoder, tmp_path):
    from tldw_Server_API.app.core.TTS.adapters.vibevoice_adapter import VibeVoiceAdapter

    adapter = VibeVoiceAdapter({})
    path = await adapter._prepare_voice_reference(reference(rate=12000, seconds=11))
    assert path
    try:
        with wave.open(path) as wav:
            assert (wav.getframerate(), wav.getnframes()) == (24000, 240000)
    finally:
        Path(path).unlink()
    assert len(decoder) == 1 and decoder[0] != threading.get_ident()
    assert await adapter._prepare_voice_reference(reference(rate=12000, seconds=31)) is None
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["higgs", "vibevoice", "chatterbox"])
async def test_required_reference_failure_never_generates_a_default_voice(offline, monkeypatch, provider):
    from tldw_Server_API.app.core.TTS.adapters.base import TTSRequest
    from tldw_Server_API.app.core.TTS.adapters.chatterbox_adapter import ChatterboxAdapter
    from tldw_Server_API.app.core.TTS.adapters.higgs_adapter import HiggsAdapter
    from tldw_Server_API.app.core.TTS.adapters.vibevoice_adapter import VibeVoiceAdapter

    async def initialized(*args, **kwargs):
        return True

    adapter = {"higgs": HiggsAdapter, "chatterbox": ChatterboxAdapter, "vibevoice": VibeVoiceAdapter}[provider]({})
    monkeypatch.setattr(adapter, "ensure_initialized", initialized)
    if provider == "chatterbox":

        async def valid(request):
            return True, None

        monkeypatch.setattr(adapter, "validate_request", valid)
        monkeypatch.setattr(adapter, "_get_model", initialized)
    request = TTSRequest(text="Sample voice", voice="clone", voice_reference=reference(12000, 5), stream=True)
    with pytest.raises(TTSInvalidVoiceReferenceError, match="prepar"):
        await adapter.generate(request)
