"""Unit tests for Audio_Transcription_Qwen3ASR module."""

import sys
import types

import pytest


def _import_module():
    """Import the module lazily to avoid heavy dependencies in test collection."""
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Qwen3ASR as qwen3

    return qwen3


@pytest.mark.unit
def test_planned_local_model_log_does_not_expose_absolute_path(
    tmp_path,
    monkeypatch,
):
    qwen3 = _import_module()
    model_path = tmp_path / "private-user" / "model"
    model_path.mkdir(parents=True)
    captured = []

    class FakeModel:
        def to(self, _device):
            return self

        def eval(self):
            return None

    fake_loader = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: FakeModel(),
    )
    fake_torch = types.SimpleNamespace(
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=fake_loader,
            AutoProcessor=fake_loader,
        ),
    )
    monkeypatch.setattr(
        qwen3.logger,
        "info",
        lambda message, *args: captured.append(message.format(*args)),
    )
    qwen3._MODEL_CACHE.clear()

    qwen3._load_qwen3_asr_model(
        {
            "model_path": str(model_path),
            "device": "cpu",
            "dtype": "float32",
            "allow_download": False,
            "model_revision": None,
            "planned_device": "cpu",
        }
    )

    assert captured
    assert str(model_path) not in "\n".join(captured)


@pytest.mark.unit
def test_resolve_settings_defaults(monkeypatch):
    """Test that settings resolve with sensible defaults."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {}

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    settings = qwen3._resolve_settings()

    assert settings["enabled"] is False
    assert settings["model_path"] == "./models/qwen3_asr/1.7B"
    assert settings["device"] == "cuda"
    assert settings["dtype"] == "bfloat16"
    assert settings["max_batch_size"] == 32
    assert settings["max_new_tokens"] == 4096
    assert settings["allow_download"] is False
    assert settings["sample_rate"] == 16000
    assert settings["aligner_enabled"] is False
    assert settings["aligner_path"] == "./models/qwen3_asr/aligner"
    assert settings["backend"] == "transformers"
    assert settings["vllm_base_url"] == ""


@pytest.mark.unit
def test_resolve_settings_from_config(monkeypatch):
    """Test that settings are properly read from config."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_model_path": "/custom/path/0.6B",
            "qwen3_asr_device": "cpu",
            "qwen3_asr_dtype": "float16",
            "qwen3_asr_max_batch_size": 16,
            "qwen3_asr_max_new_tokens": 2048,
            "qwen3_asr_allow_download": True,
            "qwen3_asr_sample_rate": 22050,
            "qwen3_asr_aligner_enabled": True,
            "qwen3_asr_aligner_path": "/custom/aligner",
            "qwen3_asr_backend": "vllm",
            "qwen3_asr_vllm_gpu_memory_utilization": 0.8,
            "qwen3_asr_vllm_base_url": "http://localhost:8000",
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    settings = qwen3._resolve_settings()

    assert settings["enabled"] is True
    assert settings["model_path"] == "/custom/path/0.6B"
    assert settings["device"] == "cpu"
    assert settings["dtype"] == "float16"
    assert settings["max_batch_size"] == 16
    assert settings["max_new_tokens"] == 2048
    assert settings["allow_download"] is True
    assert settings["sample_rate"] == 22050
    assert settings["aligner_enabled"] is True
    assert settings["aligner_path"] == "/custom/aligner"
    assert settings["backend"] == "vllm"
    assert settings["vllm_gpu_memory_utilization"] == 0.8
    assert settings["vllm_base_url"] == "http://localhost:8000"


@pytest.mark.unit
def test_as_bool_helper():
    """Test boolean conversion helper."""
    qwen3 = _import_module()

    # True values
    assert qwen3._as_bool("true", False) is True
    assert qwen3._as_bool("True", False) is True
    assert qwen3._as_bool("1", False) is True
    assert qwen3._as_bool("yes", False) is True
    assert qwen3._as_bool("on", False) is True
    assert qwen3._as_bool(True, False) is True

    # False values
    assert qwen3._as_bool("false", True) is False
    assert qwen3._as_bool("False", True) is False
    assert qwen3._as_bool("0", True) is False
    assert qwen3._as_bool("no", True) is False
    assert qwen3._as_bool("off", True) is False
    assert qwen3._as_bool(False, True) is False

    # Default values
    assert qwen3._as_bool(None, True) is True
    assert qwen3._as_bool(None, False) is False
    assert qwen3._as_bool("invalid", True) is True


@pytest.mark.unit
def test_as_int_helper():
    """Test integer conversion helper."""
    qwen3 = _import_module()

    assert qwen3._as_int("42", 0) == 42
    assert qwen3._as_int(42, 0) == 42
    assert qwen3._as_int("  100  ", 0) == 100
    assert qwen3._as_int(None, 99) == 99
    assert qwen3._as_int("invalid", 50) == 50


@pytest.mark.unit
def test_as_str_helper():
    """Test string conversion helper."""
    qwen3 = _import_module()

    assert qwen3._as_str("hello", "default") == "hello"
    assert qwen3._as_str("  trimmed  ", "default") == "trimmed"
    assert qwen3._as_str(None, "default") == "default"
    assert qwen3._as_str("", "default") == "default"
    assert qwen3._as_str(123, "default") == "123"


@pytest.mark.unit
def test_as_float_helper():
    """Test float conversion helper."""
    qwen3 = _import_module()

    assert qwen3._as_float("3.14", 0.0) == 3.14
    assert qwen3._as_float(2.5, 0.0) == 2.5
    assert qwen3._as_float("  0.7  ", 0.0) == 0.7
    assert qwen3._as_float(None, 1.0) == 1.0
    assert qwen3._as_float("invalid", 0.5) == 0.5


@pytest.mark.unit
def test_is_qwen3_asr_available_disabled(monkeypatch):
    """Test availability check when disabled."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {"qwen3_asr_enabled": False}

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    assert qwen3.is_qwen3_asr_available() is False


@pytest.mark.unit
def test_is_qwen3_asr_available_missing_model(monkeypatch, tmp_path):
    """Test availability check when model path doesn't exist."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_model_path": str(tmp_path / "nonexistent"),
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    assert qwen3.is_qwen3_asr_available() is False


@pytest.mark.unit
def test_is_qwen3_asr_aligner_available_disabled(monkeypatch):
    """Test aligner availability when disabled."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {"qwen3_asr_aligner_enabled": False}

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    assert qwen3.is_qwen3_asr_aligner_available() is False


@pytest.mark.unit
def test_is_qwen3_asr_aligner_available_missing_path(monkeypatch, tmp_path):
    """Test aligner availability when path doesn't exist."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {
            "qwen3_asr_aligner_enabled": True,
            "qwen3_asr_aligner_path": str(tmp_path / "nonexistent"),
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    assert qwen3.is_qwen3_asr_aligner_available() is False


@pytest.mark.unit
def test_get_qwen3_asr_capabilities(monkeypatch, tmp_path):
    """Test capabilities reporting."""
    qwen3 = _import_module()

    model_path = tmp_path / "model"
    model_path.mkdir()

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_model_path": str(model_path),
            "qwen3_asr_device": "cuda",
            "qwen3_asr_aligner_enabled": False,
            "qwen3_asr_backend": "transformers",
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    caps = qwen3.get_qwen3_asr_capabilities()

    assert caps["enabled"] is True
    assert caps["model_path"] == str(model_path)
    assert caps["device"] == "cuda"
    assert caps["word_timestamps"] is False
    assert caps["streaming"] is False
    assert caps["backend"] == "transformers"


@pytest.mark.unit
def test_normalize_artifact():
    """Test artifact normalization."""
    qwen3 = _import_module()

    artifact = qwen3._normalize_artifact(
        text="Hello world",
        duration_seconds=2.5,
        language_hint="en",
        detected_language="en",
        model_path="./models/qwen3_asr/1.7B",
        words=[
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.6, "end": 1.0},
        ],
    )

    assert artifact["text"] == "Hello world"
    assert artifact["language"] == "en"
    assert len(artifact["segments"]) == 1
    assert artifact["segments"][0]["Text"] == "Hello world"
    assert artifact["segments"][0]["start_seconds"] == 0.0
    assert artifact["segments"][0]["end_seconds"] == 2.5
    assert artifact["diarization"]["enabled"] is False
    assert artifact["usage"]["duration_ms"] == 2500
    assert artifact["metadata"]["provider"] == "qwen3-asr"
    assert artifact["metadata"]["model"] == "./models/qwen3_asr/1.7B"
    assert artifact["metadata"]["source"] == "local"
    assert "words" in artifact
    assert len(artifact["words"]) == 2


@pytest.mark.unit
def test_normalize_artifact_without_words():
    """Test artifact normalization without word timestamps."""
    qwen3 = _import_module()

    artifact = qwen3._normalize_artifact(
        text="Test transcription",
        duration_seconds=1.0,
        language_hint=None,
        detected_language="zh",
        model_path="./models/qwen3_asr/0.6B",
        words=None,
    )

    assert artifact["text"] == "Test transcription"
    assert artifact["language"] == "zh"
    assert "words" not in artifact


@pytest.mark.unit
def test_transcribe_disabled_raises_error(monkeypatch):
    """Test that transcription raises error when disabled."""
    qwen3 = _import_module()

    def fake_get_stt_config():
        return {"qwen3_asr_enabled": False}

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    from tldw_Server_API.app.core.exceptions import BadRequestError

    with pytest.raises(BadRequestError) as exc_info:
        qwen3.transcribe_with_qwen3_asr("/path/to/audio.wav")

    assert "disabled" in str(exc_info.value).lower()


@pytest.mark.unit
def test_check_cancel_raises_on_cancellation(monkeypatch):
    """Test that cancellation check raises TranscriptionCancelled."""
    qwen3 = _import_module()

    from tldw_Server_API.app.core.exceptions import TranscriptionCancelled

    def cancel_check():
        return True

    with pytest.raises(TranscriptionCancelled):
        qwen3._check_cancel(cancel_check, label="test")


@pytest.mark.unit
def test_check_cancel_passes_when_not_cancelled():
    """Test that cancellation check passes when not cancelled."""
    qwen3 = _import_module()

    def cancel_check():
        return False

    # Should not raise
    qwen3._check_cancel(cancel_check, label="test")


@pytest.mark.unit
def test_check_cancel_passes_when_none():
    """Test that cancellation check passes when callback is None."""
    qwen3 = _import_module()

    # Should not raise
    qwen3._check_cancel(None, label="test")


@pytest.mark.unit
def test_validate_model_path_exists(tmp_path):
    """Test model path validation when path exists."""
    qwen3 = _import_module()

    model_path = tmp_path / "model"
    model_path.mkdir()

    result = qwen3._validate_model_path(str(model_path), allow_download=False)
    assert result == model_path


@pytest.mark.unit
def test_validate_model_path_missing_no_download(tmp_path):
    """Test model path validation when path missing and download disabled."""
    qwen3 = _import_module()

    from tldw_Server_API.app.core.exceptions import BadRequestError

    missing_path = str(tmp_path / "nonexistent")

    with pytest.raises(BadRequestError) as exc_info:
        qwen3._validate_model_path(missing_path, allow_download=False)

    assert "does not exist" in str(exc_info.value)
    assert "hf download" in str(exc_info.value)


@pytest.mark.unit
def test_validate_model_path_missing_with_download(tmp_path):
    """Test model path validation when path missing but download allowed."""
    qwen3 = _import_module()

    from pathlib import Path

    missing_path = str(tmp_path / "nonexistent")

    result = qwen3._validate_model_path(missing_path, allow_download=True)
    assert result == Path(missing_path)


@pytest.mark.unit
def test_get_torch_dtype(monkeypatch):
    """Test torch dtype mapping."""
    qwen3 = _import_module()

    torch = types.ModuleType("torch")
    torch.float32 = object()
    torch.float16 = object()
    torch.bfloat16 = object()
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert qwen3._get_torch_dtype("float32") == torch.float32
    assert qwen3._get_torch_dtype("fp32") == torch.float32
    assert qwen3._get_torch_dtype("float16") == torch.float16
    assert qwen3._get_torch_dtype("fp16") == torch.float16
    assert qwen3._get_torch_dtype("bfloat16") == torch.bfloat16
    assert qwen3._get_torch_dtype("bf16") == torch.bfloat16
    # Default to bfloat16 for unknown
    assert qwen3._get_torch_dtype("unknown") == torch.bfloat16


@pytest.mark.unit
def test_resolve_device_cpu():
    """Test device resolution for CPU."""
    qwen3 = _import_module()

    assert qwen3._resolve_device("cpu") == "cpu"
    assert qwen3._resolve_device("CPU") == "cpu"
    assert qwen3._resolve_device("  cpu  ") == "cpu"


@pytest.mark.unit
def test_resolve_audio_path_valid(tmp_path):
    """Test audio path resolution for valid path."""
    qwen3 = _import_module()

    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"\x00" * 100)

    result = qwen3._resolve_audio_path(str(audio_file), tmp_path)
    assert result == audio_file


@pytest.mark.unit
def test_resolve_audio_path_outside_base_dir(tmp_path):
    """Test audio path resolution rejects paths outside base_dir."""
    qwen3 = _import_module()

    from tldw_Server_API.app.core.exceptions import BadRequestError

    base_dir = tmp_path / "allowed"
    base_dir.mkdir()

    outside_file = tmp_path / "outside" / "test.wav"

    with pytest.raises(BadRequestError) as exc_info:
        qwen3._resolve_audio_path(str(outside_file), base_dir)

    assert "rejected" in str(exc_info.value).lower()


@pytest.mark.unit
def test_transcribe_vllm_http_missing_url(monkeypatch, tmp_path):
    """Test vLLM HTTP transcription fails when base_url is empty."""
    qwen3 = _import_module()

    from tldw_Server_API.app.core.exceptions import BadRequestError

    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"\x00" * 100)

    settings = {
        "vllm_base_url": "",
        "sample_rate": 16000,
    }

    with pytest.raises(BadRequestError) as exc_info:
        qwen3._transcribe_vllm_http(audio_file, settings, None, None)

    assert "vllm base url not configured" in str(exc_info.value).lower()


@pytest.fixture
def vllm_egress(monkeypatch):
    """Run the vLLM upload under the production egress policy, without a network.

    Traffic goes through the real core.http_client helpers over an httpx.MockTransport; returns
    ``(seen, connects, dns)``: the requests the transport received, every attempted socket
    connect (a client that bypasses the helpers reaches one), and a mutable DNS table.
    """
    import socket

    import httpx

    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Security import egress

    seen: list[httpx.Request] = []
    connects: list[object] = []
    dns: dict[str, str] = {}
    responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if responses:
            return responses.pop(0)
        return httpx.Response(200, json={"text": "Hello world", "language": "en", "duration": 2.5})

    def no_connect(address, *_args, **_kwargs):
        connects.append(address)
        raise OSError("network disabled in this test")

    real_create_client = http_client.create_client
    monkeypatch.setattr(socket, "create_connection", no_connect)
    monkeypatch.setattr(
        http_client,
        "create_client",
        lambda **kwargs: real_create_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda host, **_kwargs: [dns[host]] if host in dns else [])
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    return seen, connects, dns, responses


def _vllm_settings(base_url: str) -> dict:
    return {"vllm_base_url": base_url, "request_model": "Qwen/Qwen3-ASR-1.7B", "sample_rate": 16000}


@pytest.mark.parametrize("channels,extension,configured,override,reported", [
    (1, "wav", "", None, None),
    (2, "flac", "served-stereo", None, None),
    (1, "wav", "served-mono", "qwen3-asr", 0.75),
    (2, "flac", "served-stereo", "Qwen/override", 0.875),
])
def test_remote_adapter_uploads_original_file_with_resolved_model_and_duration(
    tmp_path, monkeypatch, vllm_egress, channels, extension, configured, override, reported,
):
    import httpx
    import numpy as np
    import soundfile as sf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    qwen = _import_module()
    seen, _, dns, responses = vllm_egress
    dns["localhost"] = "127.0.0.1"
    config = {
        "qwen3_asr_enabled": True, "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000/private-base",
        "qwen3_asr_vllm_model_id": configured, "qwen3_asr_model_path": "/local/weights",
    }
    monkeypatch.setattr(qwen, "get_stt_config", lambda: config)
    monkeypatch.setattr(spa, "get_stt_config", lambda: config)
    registry = spa.SttProviderRegistry()
    alias = registry.resolve_provider_for_model("qwen3-asr")
    assert alias == ("qwen3-asr", configured or "qwen3-asr", None)
    if configured:
        assert registry.resolve_provider_for_model(f"qwen3-asr:{configured}") == ("qwen3-asr", configured, None)
    path = tmp_path / f"original.{extension}"
    sf.write(path, np.zeros((6000, channels), dtype="int16"), 12000)
    original = path.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("remote upload decoded, resampled or converted the source")

    monkeypatch.setattr(qwen, "_load_audio", forbidden)
    monkeypatch.setattr(qwen, "_maybe_resample", forbidden)
    monkeypatch.setattr(spa, "_canonicalize_wav_for_soundfile_adapter", forbidden)
    if reported is not None:
        monkeypatch.setattr(sf, "info", forbidden)
    body = {"text": "hello"}
    if reported is not None:
        body["duration"] = reported
    responses.append(httpx.Response(200, json=body))
    result = spa.Qwen3ASRAdapter().transcribe_batch(str(path), model=override, base_dir=tmp_path)
    model = "Qwen/override" if override == "Qwen/override" else configured or "qwen3-asr"
    assert result["metadata"] == {"provider": "qwen3-asr", "model": model, "source": "vllm_http"}
    assert result["usage"]["duration_ms"] == int((reported or 0.5) * 1000)
    request, = seen
    assert f'name="model"\r\n\r\n{model}\r\n'.encode() in request.content
    assert f'filename="{path.name}"'.encode() in request.content
    assert original in request.content


@pytest.mark.parametrize("frames,reported,expected_ms", [
    (None, "unavailable", None),
    (48_000 * 3600 * 24, 1e308, 86_400_000),
])
def test_remote_duration_fallback_reads_only_header(monkeypatch, tmp_path, vllm_egress, frames, reported, expected_ms):
    import httpx

    qwen = _import_module()
    _, _, dns, responses = vllm_egress
    dns["localhost"] = "127.0.0.1"
    path = tmp_path / "opaque.flac"
    path.write_bytes(b"provider-recognized input")

    def header(source):
        assert str(source) == str(path)
        if frames is None:
            raise RuntimeError("unsupported local header")
        return types.SimpleNamespace(frames=frames, samplerate=48000)

    monkeypatch.setattr(qwen.sf, "info", header)
    monkeypatch.setattr(qwen, "_load_audio", lambda *a, **kw: pytest.fail("decoded upload"))
    responses.append(httpx.Response(200, json={"text": "ok", "duration": reported}))
    result = qwen._transcribe_vllm_http(path, _vllm_settings("http://localhost:8000"), None, None)
    assert result["text"] == "ok"
    assert result["usage"]["duration_ms"] == expected_ms


@pytest.mark.parametrize("selector,expected", [
    (None, "deployment"), ("qwen3-asr", "deployment"),
    ("qwen3-asr:qwen3-asr", "qwen3-asr"), ("qwen3-asr:vendor/custom", "vendor/custom"),
])
def test_planned_qwen_upload_uses_frozen_served_model(monkeypatch, tmp_path, vllm_egress, selector, expected):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    qwen = _import_module()
    cfg = {"qwen3_asr_enabled": True, "qwen3_asr_backend": "vllm",
           "qwen3_asr_vllm_base_url": "http://localhost:8000", "qwen3_asr_vllm_model_id": "deployment"}
    monkeypatch.setattr(qwen, "get_stt_config", lambda: cfg)
    adapter = spa.Qwen3ASRAdapter()
    plan = adapter.plan_batch_execution(model=selector, language="en", task="transcribe", word_timestamps=False,
                                        prompt=None, hotwords=(), diarization=False, mode="production-v1")
    cfg.update(qwen3_asr_vllm_model_id="changed", qwen3_asr_vllm_base_url="http://changed.invalid")
    seen, _, dns, _ = vllm_egress
    dns["localhost"] = "127.0.0.1"
    source = tmp_path / "audio.wav"
    source.write_bytes(b"original content")

    result = adapter.transcribe_batch(str(source), model=selector, language="en", base_dir=tmp_path, execution_plan=plan)
    assert result["actual_execution"]["model_label"] == expected
    assert result["actual_execution"]["source"] == "vllm_http"
    assert "localhost" not in str(result)
    request, = seen
    assert f'name="model"\r\n\r\n{expected}\r\n'.encode() in request.content
    assert source.read_bytes() in request.content


@pytest.mark.unit
@pytest.mark.parametrize(
    ("planned_selector", "request_selector", "configured_model"),
    [
        ("qwen3-asr", "qwen3-asr:qwen3-asr", "deployment"),
        ("qwen3_asr", "qwen3-asr:qwen3-asr", "deployment"),
        ("qwen3-asr:", "qwen3-asr:qwen3-asr", "deployment"),
        ("qwen3-asr", "qwen3-asr:qwen3-asr", "qwen3-asr"),
        ("qwen3-asr:qwen3-asr", "qwen3-asr", "deployment"),
        ("qwen3-asr:qwen3-asr", "qwen3_asr", "deployment"),
        ("qwen3-asr:qwen3-asr", "qwen3-asr:", "deployment"),
        ("qwen3-asr:qwen3-asr", "qwen3-asr", "qwen3-asr"),
    ],
)
def test_planned_qwen_rejects_default_vs_explicit_selector_mismatch(
    monkeypatch, tmp_path, vllm_egress, planned_selector, request_selector, configured_model,
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    qwen = _import_module()
    cfg = {
        "qwen3_asr_enabled": True,
        "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": configured_model,
    }
    monkeypatch.setattr(qwen, "get_stt_config", lambda: cfg)
    adapter = spa.Qwen3ASRAdapter()
    plan = adapter.plan_batch_execution(
        model=planned_selector,
        language="en",
        task="transcribe",
        word_timestamps=False,
        prompt=None,
        hotwords=(),
        diarization=False,
        mode="production-v1",
    )
    seen, _, dns, _ = vllm_egress
    dns["localhost"] = "127.0.0.1"
    source = tmp_path / "audio.wav"
    source.write_bytes(b"original content")

    with pytest.raises(spa.STTExecutionPlanError, match="model"):
        adapter.transcribe_batch(
            str(source),
            model=request_selector,
            language="en",
            base_dir=tmp_path,
            execution_plan=plan,
        )
    assert seen == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("selector", "expected_model"),
    [
        ("qwen3-asr", "deployed-asr"),
        ("qwen3_asr", "deployed-asr"),
        ("qwen3-asr:", "deployed-asr"),
        ("qwen3-asr:alternate", "alternate"),
        ("qwen3-asr:qwen3-asr", "qwen3-asr"),
        ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-1.7B"),
    ],
)
def test_parse_transcription_model_qwen3_vllm_returns_served_model(monkeypatch, selector, expected_model):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    cfg = {
        "qwen3_asr_enabled": True,
        "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": "deployed-asr",
        "qwen3_asr_model_path": "./models/qwen3_asr/1.7B",
    }
    monkeypatch.setattr(atlib, "get_stt_config", lambda: cfg)
    monkeypatch.setattr(spa, "get_stt_config", lambda: cfg)
    registry = spa.SttProviderRegistry()

    assert atlib.parse_transcription_model(selector) == ("qwen3-asr", expected_model, None)
    assert spa._fallback_parse_transcription_model(selector) == ("qwen3-asr", expected_model, None)
    assert registry.resolve_provider_for_model(selector) == ("qwen3-asr", expected_model, None)
    assert registry.resolve_provider_for_model("external:qwen3-asr") == ("external", "external:qwen3-asr", None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("selector", "expected_model"),
    [
        ("qwen3-asr", "deployed-asr"),
        ("qwen3-asr:alternate", "alternate"),
        ("qwen3-asr:qwen3-asr", "qwen3-asr"),
        ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ASR-1.7B"),
    ],
)
def test_speech_to_text_qwen3_vllm_dispatches_served_model(
    monkeypatch, tmp_path, vllm_egress, selector, expected_model,
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    qwen = _import_module()
    cfg = {
        "qwen3_asr_enabled": True,
        "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": "deployed-asr",
        "qwen3_asr_model_path": "./models/qwen3_asr/1.7B",
    }
    seen, _, dns, _ = vllm_egress
    dns["localhost"] = "127.0.0.1"
    monkeypatch.setattr(qwen, "get_stt_config", lambda: cfg)
    monkeypatch.setattr(atlib, "get_stt_config", lambda: cfg)
    monkeypatch.setattr(spa, "get_stt_config", lambda: cfg)
    source = tmp_path / "sample.wav"
    source.write_bytes(b"RIFF-audio")

    segments = atlib.speech_to_text(str(source), whisper_model=selector, base_dir=tmp_path)

    assert len(segments) == 1
    assert segments[0]["Text"] == "Hello world"
    request, = seen
    assert f'name="model"\r\n\r\n{expected_model}\r\n'.encode() in request.content


@pytest.mark.unit
@pytest.mark.parametrize(
    ("configured_model", "expected_selector", "expected_served"),
    [
        ("deployed-asr", "qwen3-asr:deployed-asr", "deployed-asr"),
        ("", "qwen3-asr", "qwen3-asr"),
    ],
)
def test_resolve_default_transcription_model_qwen3_vllm_preserves_provider_round_trip(
    monkeypatch, configured_model, expected_selector, expected_served,
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    cfg = {
        "default_stt_provider": "qwen3-asr",
        "default_transcriber": "qwen3-asr",
        "qwen3_asr_enabled": True,
        "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": configured_model,
    }
    monkeypatch.setattr(atlib, "get_stt_config", lambda: cfg)
    monkeypatch.setattr(spa, "get_stt_config", lambda: cfg)
    registry = spa.SttProviderRegistry()

    default_model = spa.resolve_default_transcription_model("whisper-1")
    assert default_model == expected_selector
    assert atlib.parse_transcription_model(default_model) == ("qwen3-asr", expected_served, None)
    assert spa._fallback_parse_transcription_model(default_model) == ("qwen3-asr", expected_served, None)
    assert registry.resolve_provider_for_model(default_model) == ("qwen3-asr", expected_served, None)
    assert registry.resolve_provider_for_model(None) == ("qwen3-asr", expected_served, None)


def test_configured_qwen_uses_real_stt_export(monkeypatch):
    from copy import deepcopy

    from tldw_Server_API.app.core import config

    parser = deepcopy(config.load_comprehensive_config())
    parser.set("STT-Settings", "qwen3_asr_enabled", "true")
    parser.set("STT-Settings", "qwen3_asr_backend", "vllm")
    parser.set("STT-Settings", "qwen3_asr_vllm_base_url", "http://localhost:8000")
    parser.set("STT-Settings", "qwen3_asr_vllm_model_id", "reader-production")
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    loaded = config.load_and_log_configs()
    monkeypatch.setattr(config, "loaded_config_data", loaded)
    settings = _import_module()._resolve_settings()
    assert settings["enabled"] is True
    assert settings["backend"] == "vllm"
    assert settings["vllm_base_url"] == "http://localhost:8000"
    assert settings["request_model"] == "reader-production"
    assert loaded["STT-Settings"]["qwen3_asr_vllm_model_id"] == "reader-production"


@pytest.mark.parametrize(
    "selector,expected",
    [(None, "deployed-asr"), ("qwen3-asr", "deployed-asr"), ("qwen3-asr:alternate", "alternate")],
)
def test_mounted_qwen_selector_dispatches_to_served_model(monkeypatch, vllm_egress, bypass_api_limits, selector, expected):
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.audio.audio import router
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa
    from tldw_Server_API.app.core.Usage import audio_quota
    from tldw_Server_API.tests.Audio.test_audio_transcriptions_adapter_path import TEST_API_KEY, _make_wav_bytes

    cfg = {
        "default_stt_provider": "qwen3-asr",
        "default_transcriber": "qwen3-asr",
        "qwen3_asr_enabled": True,
        "qwen3_asr_backend": "vllm",
        "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": "deployed-asr",
    }
    seen, _, dns, _ = vllm_egress
    dns["localhost"] = "127.0.0.1"
    monkeypatch.setattr(_import_module(), "get_stt_config", lambda: cfg)
    monkeypatch.setattr(atlib, "get_stt_config", lambda: cfg)
    monkeypatch.setattr(spa, "get_stt_config", lambda: cfg)
    for name in ("can_start_job", "consume_daily_minutes"):
        monkeypatch.setattr(audio_quota, name, AsyncMock(return_value=(True, None)))
    for name in ("increment_jobs_started", "finish_job"):
        monkeypatch.setattr(audio_quota, name, AsyncMock())
    app = FastAPI()
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="reader")
    app.include_router(router, prefix="/api/v1/audio")
    form_data = {"response_format": "json"}
    if selector is not None:
        form_data["model"] = selector
    with bypass_api_limits(app), TestClient(app) as client:
        response = client.post("/api/v1/audio/transcriptions", headers={"X-API-KEY": TEST_API_KEY},
                               files={"file": ("recording.wav", _make_wav_bytes(), "audio/wav")},
                               data=form_data)
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "Hello world"
    request, = seen
    assert f'name="model"\r\n\r\n{expected}\r\n'.encode() in request.content


def test_qwen_served_alias_does_not_redirect_other_providers(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as spa

    def unavailable():
        raise RuntimeError("unavailable STT config")

    registry = spa.SttProviderRegistry()
    monkeypatch.setattr(spa, "get_stt_config", unavailable)
    assert registry.resolve_provider_for_model("external:fixture") == ("external", "external:fixture", None)
    assert registry.resolve_provider_for_model("qwen3-asr")[0] == "qwen3-asr"
    monkeypatch.setattr(spa, "get_stt_config", lambda: {
        "qwen3_asr_backend": "vllm", "qwen3_asr_vllm_base_url": "http://localhost:8000",
        "qwen3_asr_vllm_model_id": "external:fixture",
    })
    assert registry.resolve_provider_for_model("external:fixture") == ("external", "external:fixture", None)


def _no_duration(monkeypatch, qwen3) -> None:
    monkeypatch.setattr(qwen3, "_load_audio", lambda *a, **kw: pytest.fail("remote upload decoded locally"))


@pytest.mark.unit
def test_transcribe_vllm_http_success(monkeypatch, tmp_path, vllm_egress):
    """The configured vLLM server gets the same multipart upload through core.http_client."""
    qwen3 = _import_module()
    seen, connects, dns, _responses = vllm_egress
    dns["localhost"] = "127.0.0.1"
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFF-audio")
    _no_duration(monkeypatch, qwen3)

    result = qwen3._transcribe_vllm_http(
        audio_file, _vllm_settings("http://localhost:8000/proxy?legacy=value"), "en", None
    )

    assert result["text"] == "Hello world"
    assert result["language"] == "en"
    assert result["metadata"] == {"provider": "qwen3-asr", "model": "Qwen/Qwen3-ASR-1.7B", "source": "vllm_http"}
    assert result["usage"]["duration_ms"] == 2500
    [request] = seen
    assert request.method == "POST"
    assert request.headers["host"] == "localhost:8000"
    assert (request.url.path, request.url.query) == ("/proxy", b"legacy=value/v1/audio/transcriptions")
    assert request.extensions["timeout"] == {"connect": 300.0, "read": 300.0, "write": 300.0, "pool": 300.0}
    body = request.content
    assert b'name="model"\r\n\r\nQwen/Qwen3-ASR-1.7B\r\n' in body
    assert b'name="language"\r\n\r\nen\r\n' in body
    assert b'name="file"; filename="test.wav"\r\nContent-Type: audio/wav\r\n\r\nRIFF-audio\r\n' in body
    assert connects == []


@pytest.mark.unit
def test_vllm_host_resolving_to_cloud_metadata_is_refused_before_sending(monkeypatch, tmp_path, vllm_egress):
    from tldw_Server_API.app.core.exceptions import BadRequestError

    qwen3 = _import_module()
    seen, connects, dns, _responses = vllm_egress
    dns["vllm.internal"] = "169.254.169.254"
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFF-audio")
    _no_duration(monkeypatch, qwen3)

    with pytest.raises(BadRequestError):
        qwen3._transcribe_vllm_http(audio_file, _vllm_settings("http://vllm.internal:8000"), None, None)

    assert seen == []
    assert connects == []


@pytest.mark.unit
def test_vllm_redirect_to_another_private_address_is_not_followed(monkeypatch, tmp_path, vllm_egress):
    import httpx

    from tldw_Server_API.app.core.exceptions import BadRequestError

    qwen3 = _import_module()
    seen, connects, _dns, responses = vllm_egress
    responses.append(httpx.Response(307, headers={"location": "http://10.0.0.9:8000/v1/audio/transcriptions"}))
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFF-audio")
    _no_duration(monkeypatch, qwen3)

    with pytest.raises(BadRequestError, match="307"):
        qwen3._transcribe_vllm_http(audio_file, _vllm_settings("http://127.0.0.1:8000"), None, None)

    assert [str(request.url) for request in seen] == ["http://127.0.0.1:8000/v1/audio/transcriptions"]
    assert connects == []


@pytest.mark.unit
def test_transcribe_routes_to_vllm(monkeypatch, tmp_path):
    """Test that transcribe_with_qwen3_asr routes to vLLM when configured."""
    qwen3 = _import_module()

    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"\x00" * 100)

    # Track if _transcribe_vllm_http was called
    vllm_called = {"value": False}

    def fake_transcribe_vllm_http(path, settings, language, cancel_check):
        vllm_called["value"] = True
        return {
            "text": "vllm result",
            "language": "en",
            "segments": [],
            "diarization": {"enabled": False, "speakers": None},
            "usage": {"duration_ms": 1000, "tokens": None},
            "metadata": {"provider": "qwen3-asr", "model": "vllm:http://localhost:8000", "source": "vllm"},
        }

    monkeypatch.setattr(qwen3, "_transcribe_vllm_http", fake_transcribe_vllm_http)

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_backend": "vllm",
            "qwen3_asr_vllm_base_url": "http://localhost:8000",
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    result = qwen3.transcribe_with_qwen3_asr(str(audio_file), base_dir=tmp_path)

    assert vllm_called["value"] is True
    assert result["text"] == "vllm result"


@pytest.mark.unit
def test_get_capabilities_streaming_disabled_by_default(monkeypatch, tmp_path):
    """Test capabilities show streaming=False when vLLM not configured."""
    qwen3 = _import_module()

    model_path = tmp_path / "model"
    model_path.mkdir()

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_model_path": str(model_path),
            "qwen3_asr_backend": "transformers",
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    caps = qwen3.get_qwen3_asr_capabilities()

    assert caps["streaming"] is False
    assert caps["vllm_base_url"] is None


@pytest.mark.unit
def test_get_capabilities_streaming_enabled_with_vllm(monkeypatch, tmp_path):
    """Test capabilities show streaming=True when vLLM is configured."""
    qwen3 = _import_module()

    model_path = tmp_path / "model"
    model_path.mkdir()

    def fake_get_stt_config():
        return {
            "qwen3_asr_enabled": True,
            "qwen3_asr_model_path": str(model_path),
            "qwen3_asr_backend": "vllm",
            "qwen3_asr_vllm_base_url": "http://localhost:8000",
        }

    monkeypatch.setattr(qwen3, "get_stt_config", fake_get_stt_config)

    caps = qwen3.get_qwen3_asr_capabilities()

    assert caps["streaming"] is True
    assert caps["vllm_base_url"] == "http://localhost:8000"
    assert caps["backend"] == "vllm"
