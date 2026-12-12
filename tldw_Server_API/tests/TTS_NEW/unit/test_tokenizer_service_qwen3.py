import io
import sys
import types

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Audio import tokenizer_service


def _install_fake_tokenizer_module(monkeypatch):
    module = types.ModuleType("qwen_tts")

    class FakeTokenizer:
        total_upsample = 2

        def __init__(self, model=None, **_kwargs):
            self.model = model

        def __call__(self, codes):
            return codes

        def chunked_decode(self, codes, chunk_size=300, left_context_size=25):
            context_size = left_context_size
            return codes[..., context_size * self.total_upsample:]

    module.Qwen3TTSTokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)
    return FakeTokenizer


def test_serialize_audio_output_wav_wraps_numpy_audio():
    pcm = np.array([0, 1000, -1000, 0], dtype=np.int16)
    wav_bytes = tokenizer_service._serialize_audio_output(pcm, 24000, "wav")
    assert wav_bytes[:4] == b"RIFF"
    decoded, sample_rate = sf.read(io.BytesIO(wav_bytes), dtype="int16")
    assert sample_rate == 24000
    assert decoded.size > 0


@pytest.mark.parametrize("empty", [[], np.array([], dtype=np.int32)])
def test_empty_primary_tokens_take_precedence_over_alias(empty):
    tokens, _ = tokenizer_service._normalize_tokens({"tokens": empty, "codes": [1]})
    assert tokens == []  # nosec B101


@pytest.mark.parametrize(
    ("stereo", "expected"),
    [
        (np.array([[100, 200], [-300, -100], [32000, 32000]], dtype=np.int16), [150, -200, 32000]),
        (np.array([[0.25, 0.75], [-0.5, 0.0]], dtype=np.float32), [16383, -8191]),
    ],
)
def test_serialize_stereo_averages_samples_in_their_original_units(stereo, expected):
    output = tokenizer_service._serialize_audio_output(stereo, 24000, "pcm")
    np.testing.assert_array_equal(np.frombuffer(output, dtype=np.int16), expected)


def test_serialize_audio_output_wav_passthrough():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(240, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()
    output = tokenizer_service._serialize_audio_output(wav_bytes, 24000, "wav")
    assert output == wav_bytes


def test_load_qwen3_tokenizer_instantiates_fake_backend(monkeypatch):
    tokenizer_cls = _install_fake_tokenizer_module(monkeypatch)

    tokenizer = tokenizer_service._load_qwen3_tokenizer(
        "Qwen/Qwen3-TTS-Tokenizer-12Hz/",
        allow_download=False,
    )
    assert isinstance(tokenizer, tokenizer_cls)
    assert tokenizer.model == "Qwen/Qwen3-TTS-Tokenizer-12Hz/"


def test_load_qwen3_tokenizer_uses_from_pretrained_when_available(monkeypatch):
    module = types.ModuleType("qwen_tts")

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_id, local_files_only=False):
            instance = cls()
            instance.model = model_id
            instance.local_files_only = local_files_only
            return instance

    module.Qwen3TTSTokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=False)
    assert tokenizer.model == "Qwen/Qwen3-TTS-Tokenizer-12Hz"
    assert tokenizer.local_files_only is True

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=True)
    assert tokenizer.model == "Qwen/Qwen3-TTS-Tokenizer-12Hz"
    assert tokenizer.local_files_only is False


def test_load_qwen3_tokenizer_fails_closed_when_local_only_not_supported(monkeypatch):
    module = types.ModuleType("qwen_tts")

    class DownloadOnlyTokenizer:
        @classmethod
        def from_pretrained(cls, model_id):
            instance = cls()
            instance.model = model_id
            return instance

    module.Qwen3TTSTokenizer = DownloadOnlyTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=False)

    assert exc_info.value.status_code == 501
    assert "local-only" in str(exc_info.value.detail)

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=True)
    assert tokenizer.model == "Qwen/Qwen3-TTS-Tokenizer-12Hz"


def test_load_qwen3_tokenizer_loader_function_fails_closed_without_download_permission(monkeypatch):
    module = types.ModuleType("qwen_tts")

    def load_tokenizer(model_id):
        return {"model": model_id}

    module.load_tokenizer = load_tokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=False)

    assert exc_info.value.status_code == 501
    assert "local-only" in str(exc_info.value.detail)

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=True)
    assert tokenizer == {"model": "Qwen/Qwen3-TTS-Tokenizer-12Hz"}


def test_load_qwen3_tokenizer_loader_function_honors_local_files_only(monkeypatch):
    module = types.ModuleType("qwen_tts")

    def load_tokenizer(model_id, local_files_only=False):
        return {"model": model_id, "local_files_only": local_files_only}

    module.load_tokenizer = load_tokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=False)
    assert tokenizer == {"model": "Qwen/Qwen3-TTS-Tokenizer-12Hz", "local_files_only": True}

    tokenizer = tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=True)
    assert tokenizer == {"model": "Qwen/Qwen3-TTS-Tokenizer-12Hz", "local_files_only": False}


def test_decode_base64_payload_rejects_invalid_input():
    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._decode_base64_payload("not valid base64", request_id="req-tokenizer")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["request_id"] == "req-tokenizer"


def test_read_audio_from_raw_pcm_rejects_invalid_sample_rate():
    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._read_audio_from_bytes(b"\x00\x00", sample_rate_hint=0, request_id="req-tokenizer")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["request_id"] == "req-tokenizer"


def test_read_audio_from_raw_pcm_rejects_odd_byte_length():
    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._read_audio_from_bytes(b"\x00", sample_rate_hint=24000, request_id="req-tokenizer")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["request_id"] == "req-tokenizer"


def test_load_qwen3_tokenizer_sanitizes_missing_package_detail(monkeypatch):
    def _raise_missing_package(name):
        assert name == "qwen_tts"
        raise ModuleNotFoundError("qwen_tts unavailable at /private/qwen/token")

    monkeypatch.setattr(tokenizer_service.importlib, "import_module", _raise_missing_package)

    with pytest.raises(HTTPException) as exc_info:
        tokenizer_service._load_qwen3_tokenizer("Qwen/Qwen3-TTS-Tokenizer-12Hz", allow_download=False)

    assert exc_info.value.status_code == 501
    assert exc_info.value.detail == "qwen-tts package not available"
    assert "/private/qwen/token" not in str(exc_info.value.detail)


def test_load_qwen3_tokenizer_maps_model_path_error(monkeypatch):
    module = types.ModuleType("qwen_tts")

    class BadTokenizer:
        def __init__(self, *args, **kwargs):
            _ = args, kwargs
            raise RuntimeError("HFValidationError: Repo id must be in the form 'repo_name'")

    module.Qwen3TTSTokenizer = BadTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    with pytest.raises(RuntimeError, match="Repo id must be in the form 'repo_name'"):
        tokenizer_service._load_qwen3_tokenizer("Qwen/Bad-Tokenizer/", allow_download=False)


def test_load_qwen3_tokenizer_maps_rope_compat_error(monkeypatch):
    module = types.ModuleType("qwen_tts")

    class BadTokenizer:
        def __init__(self, *args, **kwargs):
            _ = args, kwargs
            raise RuntimeError("KeyError: 'default' while setting rope")

    module.Qwen3TTSTokenizer = BadTokenizer
    monkeypatch.setitem(sys.modules, "qwen_tts", module)

    with pytest.raises(RuntimeError, match="KeyError: 'default' while setting rope"):
        tokenizer_service._load_qwen3_tokenizer("Qwen/Tokenizer", allow_download=False)


@pytest.mark.asyncio
async def test_inference_capacity_remains_bounded_through_cancellation():
    import asyncio
    import threading

    entered, release = threading.Event(), threading.Event()

    def slow(request_id):
        assert request_id == "capacity-check"
        entered.set()
        assert release.wait(10)

    def submit(call):
        return asyncio.create_task(tokenizer_service.run_tokenizer_work(call, request_id="capacity-check"))

    first = submit(slow)
    queued = []
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        first.cancel()
        queued = [submit(lambda _request_id: 42) for _ in range(3)]
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as exc:
            await submit(lambda _request_id: 99)
        assert exc.value.status_code == 503
        assert exc.value.detail["request_id"] == "capacity-check"
    finally:
        release.set()
        await asyncio.gather(first, *queued, return_exceptions=True)
    assert first.cancelled()
    assert [job.result() for job in queued] == [42, 42, 42]
    assert await submit(lambda _request_id: 1) == 1


@given(st.lists(st.integers(min_value=-(2**31), max_value=2**31 - 1), max_size=64))
def test_int32_tokens_round_trip_through_either_representation(tokens):
    for representation in ("list", "base64"):
        encoded = tokenizer_service._serialize_tokens(tokens, representation)
        decoded = tokenizer_service._coerce_tokens_payload(
            encoded, max_tokens=len(tokens), max_payload_mb=1, request_id="round-trip",
        )
        assert decoded == tokens


@pytest.mark.parametrize("binary", [True, False])
def test_byte_limit_still_applies_with_token_limit_disabled(binary):
    count = 1024 * 1024 // 4 + 1
    # List conversion would fail on the first item if the byte check ran too late.
    payload = tokenizer_service._serialize_tokens([1] * count, "base64") if binary else [None] * count
    with pytest.raises(HTTPException) as rejection:
        tokenizer_service._coerce_tokens_payload(
            payload, max_tokens=0, max_payload_mb=1, request_id="byte-limit",
        )
    assert rejection.value.status_code == 413
    assert rejection.value.detail["request_id"] == "byte-limit"
