"""Stored voice references share NeuTTS model ownership with synthesis."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import adapter_registry, tts_resource_manager
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.neutts_adapter import NeuTTSAdapter
from tldw_Server_API.app.core.TTS.voice_manager import VoiceManager, VoiceProcessingError


@pytest.fixture
def managed_neutts(monkeypatch, tmp_path):
    """Use the production factory and registry with a local fake model."""
    factory = adapter_registry.TTSAdapterFactory(
        {"providers": {"neutts": {"enabled": True, "codec_repo": "configured-codec"}}}
    )
    monkeypatch.setattr(adapter_registry, "_factory_instance", factory)
    resources = Mock()
    resources.memory_monitor.is_memory_critical.return_value = False
    for module in (adapter_registry, tts_resource_manager):
        monkeypatch.setattr(module, "get_resource_manager", AsyncMock(return_value=resources))

    engine = Mock()
    loads = []

    def load(adapter):
        loads.append(adapter.codec_repo)
        return engine

    monkeypatch.setattr(NeuTTSAdapter, "_load_engine", load)
    manager = VoiceManager()
    monkeypatch.setattr(manager, "get_user_voices_path", lambda user_id: tmp_path / str(user_id))
    monkeypatch.setattr(
        manager, "_get_voice_info", AsyncMock(return_value=SimpleNamespace(file_path="processed/same.wav"))
    )
    for user_id in (1, 2):
        root = manager.get_user_voices_path(user_id) / "processed"
        root.mkdir(parents=True)
        (root / "same.wav").write_bytes(bytes([user_id]))
    return manager, factory, engine, loads


@pytest.mark.asyncio
async def test_stored_references_share_one_model_but_cache_codes_per_owner(managed_neutts):
    manager, _, engine, loads = managed_neutts
    engine.encode_reference.side_effect = lambda path: np.array([Path(path).read_bytes()[0], 3])

    results = await asyncio.gather(
        *(manager.encode_voice_reference(uid, "same", "neutts", f"text {uid}") for uid in (1, 2))
    )
    assert all(not result.cached and result.ref_codes_len == 2 for result in results)
    for uid in (1, 2):
        cached = await manager.encode_voice_reference(uid, "same", "neutts")
        assert cached.cached and cached.reference_text == f"text {uid}"
        metadata = await manager.load_reference_metadata(uid, "same")
        assert metadata.provider_artifacts["neutts"]["ref_codes"] == [uid, 3]
    assert loads == ["configured-codec"]
    assert engine.encode_reference.call_count == 2


@pytest.mark.asyncio
async def test_cancelled_reference_keeps_synthesis_waiting_for_worker(managed_neutts):
    manager, factory, engine, loads = managed_neutts
    started = threading.Event()
    resume = threading.Event()
    finished = threading.Event()

    def encode(path):
        started.set()
        resume.wait(5)
        finished.set()
        return [1]

    def infer(*args):
        assert finished.is_set(), "synthesis overlapped a cancelled encoder"
        return np.ones(128, dtype=np.float32)

    engine.encode_reference.side_effect = encode
    engine.infer.side_effect = infer
    adapter = await factory.get_adapter_by_model("neutts")
    request = TTSRequest(
        text="hello", stream=False, format=AudioFormat.PCM, extra_params={"reference_text": "ref", "ref_codes": [1]}
    )
    task = asyncio.create_task(manager.encode_voice_reference(1, "same", "neutts", "ref"))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        await asyncio.sleep(0)
        assert not finished.is_set(), "event loop blocked by the encoder"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        synthesis = asyncio.create_task(adapter.generate(request))
        await asyncio.sleep(0)
        assert adapter._engine_lock.locked()
        engine.infer.assert_not_called()
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
    assert (await synthesis).audio_data
    assert finished.is_set()
    assert loads == ["configured-codec"]
    assert await manager.load_reference_metadata(1, "same") is None


@pytest.mark.asyncio
async def test_disabled_provider_does_not_load_an_unmanaged_encoder(managed_neutts):
    manager, factory, _, loads = managed_neutts
    factory.registry.config["providers"]["neutts"]["enabled"] = False
    with pytest.raises(VoiceProcessingError, match="NeuTTS.*available"):
        await manager.encode_voice_reference(1, "same", "neutts", "ref")
    assert not loads
    assert await manager.load_reference_metadata(1, "same") is None


@pytest.mark.asyncio
async def test_invalid_forced_encoding_preserves_previous_artifact(managed_neutts):
    manager, _, engine, loads = managed_neutts
    engine.encode_reference.side_effect = [(2, 4), None]
    await manager.encode_voice_reference(1, "same", "neutts", "first")
    with pytest.raises(VoiceProcessingError, match="Failed to encode NeuTTS reference"):
        await manager.encode_voice_reference(1, "same", "neutts", "invalid", force=True)
    metadata = await manager.load_reference_metadata(1, "same")
    assert metadata.provider_artifacts["neutts"] == {"ref_codes": [2, 4], "reference_text": "first"}
    assert loads == ["configured-codec"]
