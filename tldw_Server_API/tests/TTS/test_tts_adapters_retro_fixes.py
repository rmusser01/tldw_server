"""Regression tests for TTS adapter retroactive review fixes (TASK-17888)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from tldw_Server_API.app.core.Infrastructure.provider_registry import (
    ProviderStatus as RegistryProviderStatus,
)
from tldw_Server_API.app.core.TTS.adapter_registry import (
    TTSAdapterRegistry,
    TTSProvider,
)
from tldw_Server_API.app.core.TTS.adapters.base import (
    AudioFormat,
    ProviderStatus,
    TTSAdapter,
    TTSCapabilities,
    TTSRequest,
)
from tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter import EchoTTSAdapter
from tldw_Server_API.app.core.TTS.adapters.pocket_tts_cpp_runtime import (
    _publish_custom_voice,
    cached_custom_voice,
    supervise_cli,
)
from tldw_Server_API.app.core.TTS.adapters.supertonic2_adapter import Supertonic2OnnxAdapter
from tldw_Server_API.app.core.TTS.adapters.supertonic_adapter import SupertonicOnnxAdapter
from tldw_Server_API.app.core.TTS.phoneme_overrides import (
    PhonemeOverrideEntry,
    apply_overrides_to_text,
)

pytestmark = pytest.mark.asyncio


async def test_override_adapter_disables_verify_api_key_on_init_when_credentials_resolved(monkeypatch):
    """#4944: credentials_resolved=True override adapters default verify_api_key_on_init=False."""
    captured_configs: list[dict] = []

    class DummyAdapter(TTSAdapter):
        def __init__(self, config=None):
            super().__init__(config)
            captured_configs.append(dict(config or {}))

        async def initialize(self) -> bool:
            self._status = ProviderStatus.AVAILABLE
            self._capabilities = TTSCapabilities(
                provider_name="openai",
                supported_languages={"en"},
                supported_voices=[],
                supported_formats={AudioFormat.MP3},
                max_text_length=4096,
                supports_streaming=True,
            )
            return True

        async def get_capabilities(self) -> TTSCapabilities:
            assert self._capabilities is not None
            return self._capabilities

        async def generate(self, request: TTSRequest):
            raise NotImplementedError

        async def close(self) -> None:
            return None

    registry = TTSAdapterRegistry(
        config={"tts_config": {"openai": {"api_key": "base-key", "verify_api_key_on_init": True}}}
    )
    monkeypatch.setattr(registry, "_resolve_adapter_class", lambda _spec: DummyAdapter)

    adapter = await registry.create_adapter_with_overrides(
        TTSProvider.OPENAI,
        overrides={"api_key": "req-key", "credentials_resolved": True},
    )
    assert adapter is not None
    assert adapter.status == ProviderStatus.AVAILABLE
    assert captured_configs[-1]["verify_api_key_on_init"] is False
    assert captured_configs[-1]["api_key"] == "req-key"

    # Explicit override is still honored.
    await registry.create_adapter_with_overrides(
        TTSProvider.OPENAI,
        overrides={
            "api_key": "req-key",
            "credentials_resolved": True,
            "verify_api_key_on_init": True,
        },
    )
    assert captured_configs[-1]["verify_api_key_on_init"] is True


async def test_snapshot_capabilities_keeps_evicted_enabled_and_prioritizes_initializing(monkeypatch):
    """#4990: EVICTED cached adapters remain 'enabled' and active re-init reports 'initializing'."""
    registry = TTSAdapterRegistry(config={})
    provider_key = TTSProvider.KOKORO.value
    caps = TTSCapabilities(
        provider_name="kokoro",
        supported_languages={"en"},
        supported_voices=[],
        supported_formats={AudioFormat.WAV},
        max_text_length=4096,
        supports_streaming=True,
    )
    evicted_adapter = SimpleNamespace(status=ProviderStatus.EVICTED, capabilities=caps)
    monkeypatch.setattr(
        registry._base,
        "get_status_map",
        lambda: {provider_key: RegistryProviderStatus.ENABLED},
    )
    monkeypatch.setattr(
        registry._base,
        "get_cached_adapters",
        lambda: {provider_key: evicted_adapter},
    )

    snap = registry.snapshot_capabilities()
    kokoro_entry = next(entry for entry in snap if entry["provider"] == provider_key)
    assert kokoro_entry["availability"] == RegistryProviderStatus.ENABLED.value
    assert kokoro_entry["capabilities"] is caps

    # Active in-flight re-initialization takes precedence over cached adapter status.
    gen = registry._adapter_generations.get(provider_key, 0)
    fut = asyncio.get_running_loop().create_future()
    registry._initializations[(provider_key, gen)] = (fut, 0.0)
    try:
        snap_init = registry.snapshot_capabilities()
        kokoro_init = next(entry for entry in snap_init if entry["provider"] == provider_key)
        assert kokoro_init["availability"] == ProviderStatus.INITIALIZING.value
    finally:
        registry._initializations.pop((provider_key, gen), None)


async def test_echo_tts_stream_closes_inner_encode_generator_on_early_aclose(monkeypatch):
    """#4921: Closing EchoTTSAdapter's returned stream immediately closes its inner encode() generator."""
    adapter = EchoTTSAdapter({})
    adapter._fish_ae = object()
    adapter._pca_state = object()

    closed_writer = False

    class FakeWriter:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            nonlocal closed_writer
            closed_writer = True

    inner_finally_ran = False

    async def fake_stream_audio_chunks(writer, samples=None, finalize=False):
        nonlocal inner_finally_ran
        try:
            yield b"chunk-1"
            yield b"chunk-2"
        finally:
            inner_finally_ran = True

    class FakeTensor:
        shape = (1, 1)

        def __getitem__(self, idx):
            return self

        def __setitem__(self, idx, val):
            return None

        def __mul__(self, other):
            return self

        def to(self, *args, **kwargs):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.zeros(240, dtype=np.float32)

    class FakeGenerator:
        def manual_seed(self, _seed):
            return self

    class FakeTorch:
        float32 = "float32"

        def Generator(self, device=None):
            return FakeGenerator()

        def linspace(self, *args, **kwargs):
            return FakeTensor()

        def zeros_like(self, _tensor):
            return FakeTensor()

        def zeros(self, *args, **kwargs):
            return FakeTensor()

        def cat(self, *args, **kwargs):
            return FakeTensor()

        def randn(self, *args, **kwargs):
            return FakeTensor()

    adapter._import_torch = lambda: FakeTorch()
    adapter._echo_blockwise = SimpleNamespace(
        _concat_kv_caches=lambda a, b, c: (a, b, c),
    )
    adapter._model = SimpleNamespace(
        device="cpu",
        dtype="float32",
        speaker_patch_size=1,
        get_kv_cache_text=lambda *a, **kw: None,
        get_kv_cache_speaker=lambda *a, **kw: None,
        get_kv_cache_latent=lambda *a, **kw: [],
    )
    inference = SimpleNamespace(ae_decode=lambda *a, **kw: FakeTensor())

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter.StreamingAudioWriter",
        FakeWriter,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter.stream_audio_chunks",
        fake_stream_audio_chunks,
    )

    req = TTSRequest(text="hello", voice="default", format=AudioFormat.PCM, stream=True)
    stream = adapter._stream_audio(
        request=req,
        extras={"num_steps": 0, "sequence_length": 2},
        inference=inference,
        text_input_ids=FakeTensor(),
        text_mask=FakeTensor(),
        speaker_latent=FakeTensor(),
        speaker_mask=FakeTensor(),
    )

    first = await stream.__anext__()
    assert first == b"chunk-1"
    await stream.aclose()
    assert closed_writer is True
    assert inner_finally_ran is True


async def test_supertonic_cleanup_offloads_clear_styles_off_event_loop():
    """#4917: Supertonic/Supertonic2 _cleanup_resources detaches cache synchronously and clears off-loop."""
    loop_thread = threading.get_ident()

    for adapter_cls in (SupertonicOnnxAdapter, Supertonic2OnnxAdapter):
        adapter = adapter_cls({})
        clear_threads: list[int] = []

        def _record_clear(threads: list[int] = clear_threads) -> None:
            threads.append(threading.get_ident())

        adapter._engine = object()
        adapter._load_voice_style = SimpleNamespace(clear=_record_clear)
        await adapter._cleanup_resources()
        assert adapter._load_voice_style is None
        assert adapter._engine is None
        assert len(clear_threads) == 1
        assert clear_threads[0] != loop_thread


async def test_eviction_marks_uninitialized_before_offloop_style_clear_finishes():
    """#4917: _release_evicted_model transitions state before awaiting contended off-loop clear()."""
    adapter = SupertonicOnnxAdapter({})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter._engine = object()
    entered_clear = threading.Event()
    release_clear = threading.Event()

    def _blocking_clear() -> None:
        entered_clear.set()
        release_clear.wait(timeout=5.0)

    adapter._load_voice_style = SimpleNamespace(clear=_blocking_clear)
    evict_task = asyncio.create_task(adapter._release_evicted_model())
    await asyncio.to_thread(entered_clear.wait, 5.0)
    try:
        # While off-loop cache.clear() is blocked on a worker thread, the adapter must
        # already be marked EVICTED & uninitialized so concurrent callers trigger reload.
        assert adapter._initialized is False
        assert adapter._status == ProviderStatus.EVICTED
        assert adapter._engine is None
        assert adapter._load_voice_style is None
    finally:
        release_clear.set()
        await evict_task


def test_phoneme_overrides_dedup_and_claimed_skip():
    """#4919: Duplicate case/lang subtag entries do not rescan claimed text and preserve output."""
    entries = [
        PhonemeOverrideEntry(term="alpha", phonemes="/a1/", lang="en-us", boundary=False),
        PhonemeOverrideEntry(term="ALPHA", phonemes="/a2/", lang="en-gb", boundary=True),
        PhonemeOverrideEntry(term="alpha", phonemes="/a3/", lang="en-au", boundary=False),
        PhonemeOverrideEntry(term="beta", phonemes="/b1/", lang="en", boundary=True),
    ]
    out = apply_overrides_to_text("alpha beta", entries, lang_hint="en")
    assert out == "[[/a1/]] [[/b1/]]"

    # Fully claimed early-exit path.
    out_full = apply_overrides_to_text("alpha", entries, lang_hint="en")
    assert out_full == "[[/a1/]]"


async def test_pocket_tts_cpp_supervise_cli_bounds_hanging_pipe_and_reaps_child(monkeypatch):
    """#4996: supervise_cli reaps child first and bounds stdout/stderr drain on inherited pipe hang."""
    events: list[str] = []
    stderr_cancelled = False

    class HangingStream:
        def __init__(self, name: str):
            self.name = name

        async def read(self, n: int = -1) -> bytes:
            nonlocal stderr_cancelled
            try:
                await asyncio.sleep(60)
                return b""
            except asyncio.CancelledError:
                if self.name == "stderr":
                    stderr_cancelled = True
                raise

    class FakeProcess:
        returncode = None
        stdout = HangingStream("stdout")
        stderr = HangingStream("stderr")

        def kill(self):
            events.append("kill")
            self.returncode = -9

        async def wait(self):
            events.append("wait")
            return -9

    async def fake_create_subprocess_exec(*args, **kwargs):
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    real_timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda _secs: real_timeout(0.05))

    async with supervise_cli(["fake-cli"]) as (proc, _stdout):
        assert proc.returncode is None

    assert events == ["kill", "wait"]
    assert stderr_cancelled is True


async def test_pocket_tts_cpp_cached_custom_voice_handles_dual_active_leases(tmp_path, monkeypatch):
    """#4996: When both stable and alternate are actively leased after TTL expiry, reuse intact or allocate unique."""
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    voice_bytes = b"RIFF0000WAVEfmt-data"
    source_digest = hashlib.sha256(voice_bytes).hexdigest()
    recipe = (7, "voice_1", source_digest, 24000, "mono-pcm16-v1")
    revision = hashlib.sha256(json.dumps(recipe).encode()).hexdigest()

    stable = runtime_dir / "custom_voice_1.wav"
    alternate = runtime_dir / f"revision_{revision}.wav"

    # Case 1: Both stable and alternate are actively leased; alternate is intact for same revision but past TTL.
    _publish_custom_voice(stable, "other-rev", b"RIFFoldWAVE")
    _publish_custom_voice(alternate, revision, b"RIFFnewWAVE")
    old_mtime = time.time() - 7200
    os.utime(stable, (old_mtime, old_mtime))
    os.utime(alternate, (old_mtime, old_mtime))

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.pocket_tts_cpp_runtime.get_active_provider_managed_voice_paths",
        lambda _d: {stable.resolve(), alternate.resolve()},
    )
    norm_mock = AsyncMock(return_value=b"RIFFnormWAVE")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.pocket_tts_cpp_runtime.normalize_reference_audio_to_wav",
        norm_mock,
    )

    async with cached_custom_voice(
        runtime_dir=runtime_dir,
        user_id=7,
        voice_id="voice_1",
        voice_bytes=voice_bytes,
        cache_ttl_hours=1,
    ) as reused_path:
        assert reused_path == alternate
    assert norm_mock.await_count == 0

    # Case 2: Both stable and alternate are leased by OTHER revisions -> allocates unique path instead of RuntimeError.
    _publish_custom_voice(alternate, "another-rev", b"RIFFotherWAVE")
    os.utime(alternate, (old_mtime, old_mtime))

    async with cached_custom_voice(
        runtime_dir=runtime_dir,
        user_id=7,
        voice_id="voice_1",
        voice_bytes=voice_bytes,
        cache_ttl_hours=1,
    ) as unique_path:
        assert unique_path not in (stable, alternate)
        assert unique_path.name.startswith(f"revision_{revision}_")
        assert unique_path.is_file()
    assert norm_mock.await_count == 1


async def test_pocket_tts_stream_unlinks_temp_voice_ref_and_preserves_invalid_voice_error(monkeypatch):
    """#4923: PocketTTS unlinks temp voice WAV on aclose/completion and re-raises TTSInvalidVoiceReferenceError."""
    from pathlib import Path

    from tldw_Server_API.app.core.TTS.adapters.pocket_tts_adapter import PocketTTSOnnxAdapter
    from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidVoiceReferenceError

    adapter = PocketTTSOnnxAdapter({})
    adapter._initialized = True
    seen_paths: list[Path] = []

    def _stream_chunks(_text: str, voice_path: str | None, **_kwargs):
        assert voice_path is not None
        p = Path(voice_path)
        assert p.is_file()
        seen_paths.append(p)
        yield np.zeros(240, dtype=np.float32)
        yield np.zeros(240, dtype=np.float32)

    engine = SimpleNamespace(stream=_stream_chunks, sample_rate=24000)
    req = TTSRequest(text="hello", voice="custom", format=AudioFormat.PCM, voice_reference=b"RIFFfake")
    gen = adapter._stream_audio(engine, req, b"RIFFfake", {})
    # No temp file created until iteration begins.
    assert seen_paths == []
    first = await anext(gen)
    assert first
    assert len(seen_paths) == 1
    assert seen_paths[0].is_file()
    await gen.aclose()
    assert not seen_paths[0].exists()

    # Invalid voice reference error from _write_temp_audio must propagate unwrapped.
    def _bad_voice(_voice_bytes, _cleanup=None):
        raise TTSInvalidVoiceReferenceError("bad voice", provider="pocket_tts")

    monkeypatch.setattr(adapter, "_write_temp_audio", _bad_voice)
    gen_err = adapter._stream_audio(engine, req, b"bad", {})
    with pytest.raises(TTSInvalidVoiceReferenceError):
        await anext(gen_err)
