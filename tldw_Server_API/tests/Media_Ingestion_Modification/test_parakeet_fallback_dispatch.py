"""Legacy Parakeet routing through the configured audio transcription sink."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Nemo as nemo
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_ONNX as onnx


@pytest.fixture
def backends(monkeypatch, tmp_path):
    from nemo.collections.asr.models import EncDecRNNTBPEModel

    settings = {"default_transcriber": "parakeet", "nemo_model_variant": "mlx", "nemo_cache_dir": str(tmp_path)}
    monkeypatch.setattr(audio, "get_stt_config", lambda: settings)
    monkeypatch.setattr(nemo, "get_stt_config", lambda: settings)
    monkeypatch.setattr(nemo, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(nemo, "_model_cache", {})
    monkeypatch.setattr(nemo, "_torch_cuda_available", lambda **_: False)
    monkeypatch.setenv("NEMO_CACHE_DIR", str(tmp_path))
    cpu = Mock()
    cpu.cpu.return_value = cpu
    # NeMo's RNNT transcribe accepts the audio, without the MLX/ONNX chunk keywords.
    cpu.transcribe.side_effect = lambda source: [SimpleNamespace(text="CPU transcript")]
    factory = Mock(return_value=cpu)
    monkeypatch.setattr(EncDecRNNTBPEModel, "from_pretrained", factory)
    available = Mock(return_value=False)
    real_native_load = mlx.load_parakeet_mlx_model
    native_load = Mock(return_value=object())
    native_transcribe = Mock(return_value="MLX transcript")
    monkeypatch.setattr(mlx, "check_mlx_available", available)
    monkeypatch.setattr(mlx, "load_parakeet_mlx_model", native_load)
    monkeypatch.setattr(mlx, "transcribe_with_parakeet_mlx", native_transcribe)
    return SimpleNamespace(
        cpu=cpu,
        factory=factory,
        available=available,
        native_load=native_load,
        real_native_load=real_native_load,
        native_transcribe=native_transcribe,
        settings=settings,
        audio=np.zeros(160, dtype=np.float32),
    )


@pytest.mark.parametrize("cause", ["linux", "unavailable", "load_returns_none", "load_raises"])
def test_mlx_request_uses_real_cpu_loader_once_across_requests(backends, cause):
    if cause == "linux":
        nemo.sys.platform = "linux"
    elif cause.startswith("load_"):
        backends.available.return_value = True
        backends.native_load.return_value = None
        if cause == "load_raises":
            backends.native_load.side_effect = RuntimeError("fixture model load failed")

    transcripts = [audio.transcribe_audio(backends.audio, None) for _ in range(2)]
    assert transcripts == ["CPU transcript"] * 2  # nosec B101
    assert nemo.load_parakeet_model("mlx") is backends.cpu  # nosec B101
    assert nemo.load_parakeet_model("standard") is backends.cpu  # nosec B101
    backends.factory.assert_called_once()
    assert backends.cpu.transcribe.call_count == 2  # nosec B101
    backends.native_transcribe.assert_not_called()


def test_cold_parallel_mlx_fallbacks_share_the_standard_model(backends):
    with ThreadPoolExecutor(max_workers=4) as workers:
        transcripts = list(workers.map(lambda _: audio.transcribe_audio(backends.audio, None), range(4)))
    assert transcripts == ["CPU transcript"] * 4  # nosec B101
    backends.factory.assert_called_once()


def test_warm_native_mlx_is_available_during_an_unrelated_nemo_load(backends):
    backends.available.return_value = True
    model = nemo.load_parakeet_model("mlx")
    with ThreadPoolExecutor(max_workers=1) as pool, nemo._model_cache_lock:
        assert pool.submit(nemo.load_parakeet_model, "mlx").result(timeout=3) is model  # nosec B101


def test_temporary_mlx_failure_can_recover_without_evicting_the_cpu_model(backends):
    backends.available.return_value = True
    backends.native_load.side_effect = [None, object()]
    assert audio.transcribe_audio(backends.audio, None) == "CPU transcript"  # nosec B101
    assert audio.transcribe_audio(backends.audio, None) == "MLX transcript"  # nosec B101
    assert nemo.load_parakeet_model("standard") is backends.cpu  # nosec B101
    backends.factory.assert_called_once()
    backends.native_transcribe.assert_called_once()


def test_cached_cuda_and_cpu_fallback_keep_their_own_devices(backends, monkeypatch):
    gpu = Mock()
    gpu.cuda.return_value = gpu
    backends.factory.side_effect = [gpu, backends.cpu]
    backends.settings["nemo_device"] = "cuda"
    monkeypatch.setattr(nemo, "_torch_cuda_available", lambda **_: True)
    assert nemo.load_parakeet_model("standard") is gpu  # nosec B101
    assert audio.transcribe_audio(backends.audio, None) == "CPU transcript"  # nosec B101
    assert nemo.load_parakeet_model("standard") is gpu  # nosec B101
    assert audio.transcribe_audio(backends.audio, None) == "CPU transcript"  # nosec B101
    assert backends.factory.call_count == 2  # nosec B101
    gpu.cpu.assert_not_called()


def test_default_standard_uses_native_nemo_transcribe_signature(backends):
    backends.settings["nemo_model_variant"] = "standard"
    assert audio.transcribe_audio(backends.audio, None) == "CPU transcript"  # nosec B101
    backends.cpu.transcribe.assert_called_once()


def test_native_mlx_preserves_raw_model_cache_identity_and_chunk_parameters(backends, monkeypatch):
    from tldw_Server_API.app.core import config

    first, second = object(), object()
    factory = Mock(side_effect=[first, second])
    monkeypatch.setitem(sys.modules, "parakeet_mlx", SimpleNamespace(from_pretrained=factory))
    monkeypatch.setattr(mlx, "load_parakeet_mlx_model", backends.real_native_load)
    monkeypatch.setattr(mlx, "check_parakeet_mlx_installed", lambda: True)
    monkeypatch.setattr(mlx, "IS_MACOS", True)
    monkeypatch.setattr(mlx, "_mlx_model_cache", None)
    monkeypatch.setattr(mlx, "_mlx_model_cache_key", None)
    monkeypatch.setattr(config, "get_stt_config", lambda: backends.settings)
    backends.settings["mlx_model_id"] = "local-first"
    backends.available.return_value = True
    callback = Mock()
    assert nemo.load_parakeet_model("mlx") is first  # nosec B101
    text = nemo.transcribe_with_nemo(
        backends.audio, 8000, variant="mlx", chunk_duration=10, overlap_duration=2, chunk_callback=callback
    )
    assert text == "MLX transcript"  # nosec B101
    factory.assert_called_once()
    backends.native_transcribe.assert_called_once_with(
        backends.audio,
        sample_rate=8000,
        chunk_duration=10,
        overlap_duration=2,
        chunk_callback=callback,
    )
    backends.factory.assert_not_called()
    backends.settings["mlx_model_id"] = "local-second"
    assert nemo.load_parakeet_model("mlx") is second  # nosec B101
    assert factory.call_count == 2  # nosec B101


def test_onnx_keeps_its_own_backend_and_plain_text_result(backends, monkeypatch):
    load = Mock(return_value=(object(), object()))
    transcribe = Mock(return_value="ONNX transcript")
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", load)
    monkeypatch.setattr(onnx, "transcribe_with_parakeet_onnx", transcribe)
    backends.settings["nemo_model_variant"] = "onnx"
    assert [audio.transcribe_audio(backends.audio, None) for _ in range(2)] == ["ONNX transcript"] * 2  # nosec B101
    load.assert_called_once()
    assert transcribe.call_count == 2  # nosec B101
    backends.factory.assert_not_called()


def test_true_backend_failure_keeps_requested_variant_diagnostic_and_retries(backends):
    backends.factory.side_effect = RuntimeError("private fixture diagnostic")
    assert audio.transcribe_audio(backends.audio, None) == "[Error: Parakeet model (mlx) could not be loaded]"  # nosec B101
    backends.factory.assert_called_once()
    backends.factory.side_effect = None
    assert audio.transcribe_audio(backends.audio, None) == "CPU transcript"  # nosec B101
