import base64
import io
import os
import sys
import threading
import types
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
import soundfile as sf
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.endpoints import audio as audio_endpoints
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.Audio import tokenizer_service
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-1234567890")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", "1")
    reset_settings()
    app = FastAPI()
    app.include_router(audio_router, prefix="/api/v1/audio")
    tokenizer_service._cached_qwen3_tokenizer.cache_clear()
    try:
        with TestClient(app) as c:
            yield c
    finally:
        tokenizer_service._cached_qwen3_tokenizer.cache_clear()


class _FakeTokenizer:
    def __init__(self):
        self.sample_rate = 24000
        self.frame_rate = 12

    def encode(self, audio, sample_rate=None):
        return [1, 2, 3]

    def decode(self, tokens):
        return np.array([0, 1000, -1000, 0], dtype=np.int16)


def _make_wav_base64():
    buf = io.BytesIO()
    audio = np.zeros(240, dtype=np.float32)
    sf.write(buf, audio, 24000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize("key", ["tokens", "codes", "ids"])
def test_encode_accepts_array_under_each_adapter_key(client, monkeypatch, key):
    values = np.array([0, 5, 9], dtype=np.int32)
    result = {"tokens": None, key: values, "frame_rate": 0, "tps": 12}
    monkeypatch.setattr(_FakeTokenizer, "encode", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer",
        lambda *_: _FakeTokenizer(),
    )
    response = client.post(
        "/api/v1/audio/tokenizer/encode",
        json={"audio_base64": _make_wav_base64()},
        headers={"X-API-KEY": os.environ["SINGLE_USER_API_KEY"]},
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["tokens"] == values.tolist()  # nosec B101
    assert response.json()["frame_rate"] == 0  # nosec B101


@pytest.mark.parametrize(
    ("key", "values"),
    [(key, [-32768, 0, 1000, 32767]) for key in ("audio", "samples", "pcm")] + [("audio", [])],
)
@pytest.mark.parametrize("fmt", ["pcm", "wav"])
def test_decode_returns_array_samples_under_each_adapter_key(client, monkeypatch, key, values, fmt):
    samples = np.asarray(values, dtype=np.int16)
    result = {"audio": None, "pcm": [0.5], key: samples, "sample_rate": 16000}
    monkeypatch.setattr(_FakeTokenizer, "decode", lambda *_: result)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer",
        lambda *_: _FakeTokenizer(),
    )
    response = client.post(
        "/api/v1/audio/tokenizer/decode",
        json={"tokens": [1], "response_format": fmt},
        headers={"X-API-KEY": os.environ["SINGLE_USER_API_KEY"]},
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert response.headers["X-Audio-Sample-Rate"] == "16000"  # nosec B101
    if fmt == "wav":
        actual, rate = sf.read(io.BytesIO(response.content), dtype="int16")
        assert rate == 16000  # nosec B101
    else:
        actual = np.frombuffer(response.content, dtype=np.int16)
    np.testing.assert_array_equal(actual, samples)


def test_tokenizer_encode_decode_round_trip(client, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer", lambda *_: _FakeTokenizer())

    payload = {"audio_base64": _make_wav_base64()}
    r = client.post(
        "/api/v1/audio/tokenizer/encode",
        json=payload,
        headers={"X-API-KEY": os.environ["SINGLE_USER_API_KEY"]},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tokens"] == [1, 2, 3]
    assert body["token_format"] == "list"

    decode_payload = {"tokens": body["tokens"], "response_format": "wav"}
    r2 = client.post(
        "/api/v1/audio/tokenizer/decode",
        json=decode_payload,
        headers={"X-API-KEY": os.environ["SINGLE_USER_API_KEY"]},
    )
    assert r2.status_code == 200, r2.text
    assert r2.content[:4] == b"RIFF"


def test_tokenizer_encode_enforces_max_tokens(client, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer", lambda *_: _FakeTokenizer())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._get_qwen3_tokenizer_settings",
        lambda: {
            "tokenizer_model": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "tokenizer_max_audio_seconds": 300,
            "tokenizer_max_tokens": 1,
            "tokenizer_max_payload_mb": 20,
            "auto_download": False,
        },
    )

    payload = {"audio_base64": _make_wav_base64()}
    r = client.post(
        "/api/v1/audio/tokenizer/encode",
        json=payload,
        headers=_headers(),
    )
    assert r.status_code == 413, r.text
    assert r.json()["detail"]["request_id"] == "tokenizer-test"


def test_tokenizer_encode_enforces_max_payload(client, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer", lambda *_: _FakeTokenizer())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._get_qwen3_tokenizer_settings",
        lambda: {
            "tokenizer_model": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "tokenizer_max_audio_seconds": 300,
            "tokenizer_max_tokens": 20000,
            "tokenizer_max_payload_mb": 1,
            "auto_download": False,
        },
    )

    oversized_bytes = b"x" * (1024 * 1024 + 1)
    payload = {"audio_base64": base64.b64encode(oversized_bytes).decode("ascii")}
    r = client.post(
        "/api/v1/audio/tokenizer/encode",
        json=payload,
        headers=_headers(),
    )
    assert r.status_code == 413, r.text
    assert r.json()["detail"]["request_id"] == "tokenizer-test"


def test_tokenizer_encode_enforces_max_audio_seconds(client, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer", lambda *_: _FakeTokenizer())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._get_qwen3_tokenizer_settings",
        lambda: {
            "tokenizer_model": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "tokenizer_max_audio_seconds": 0.001,
            "tokenizer_max_tokens": 20000,
            "tokenizer_max_payload_mb": 20,
            "auto_download": False,
        },
    )

    payload = {"audio_base64": _make_wav_base64()}
    r = client.post(
        "/api/v1/audio/tokenizer/encode",
        json=payload,
        headers=_headers(),
    )
    assert r.status_code == 413, r.text
    assert r.json()["detail"]["request_id"] == "tokenizer-test"


_BASE64_FORMAT = "base64"


def _headers():
    return {"X-API-KEY": os.environ["SINGLE_USER_API_KEY"], "X-Request-Id": "tokenizer-test"}


@pytest.fixture
def upload_io(monkeypatch):
    """Record bounded reads and the closure of each real parsed multipart file."""
    reads, closed = [], []
    original_read, original_close = UploadFile.read, UploadFile.close

    async def read(upload, size=-1):
        reads.append((upload.filename, size))
        return await original_read(upload, size)

    async def close(upload):
        await original_close(upload)
        assert upload.file.closed
        closed.append(upload.filename)

    monkeypatch.setattr(UploadFile, "read", read)
    monkeypatch.setattr(UploadFile, "close", close)
    return reads, closed


@pytest.mark.parametrize("alias", ["file", "audio"])
def test_multipart_alias_encodes_like_json_and_closes_all_uploads(client, monkeypatch, upload_io, alias):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.tokenizer_service._load_qwen3_tokenizer",
        lambda *_: _FakeTokenizer(),
    )
    encoded = _make_wav_base64()
    body = {"tokenizer_model": "multipart-model", "token_format": _BASE64_FORMAT}
    url = "/api/v1/audio/tokenizer/encode"
    expected = client.post(url, json={"audio_base64": encoded, **body}, headers=_headers())
    response = client.post(
        url,
        files={alias: ("sample.wav", base64.b64decode(encoded), "audio/wav"), "extra": ("extra.dat", b"x")},
        data=body,
        headers=_headers(),
    )
    assert response.status_code == expected.status_code == 200
    assert response.json() == expected.json()
    assert response.headers["X-Request-Id"] == "tokenizer-test"
    reads, closed = upload_io
    assert all(size > 0 for _, size in reads)
    assert sorted(closed) == ["extra.dat", "sample.wav"]


@pytest.mark.parametrize("mode", ["missing", "text", "oversize"])
def test_multipart_errors_close_uploads_and_retain_request_id(client, monkeypatch, upload_io, mode):
    settings = {**tokenizer_service._get_qwen3_tokenizer_settings(), "tokenizer_max_payload_mb": 1}
    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", lambda: settings)
    parts = {"other": ("other.bin", b"x")}
    if mode == "text":
        parts["audio"] = (None, "ordinary text")
    elif mode == "oversize":
        parts["file"] = ("large.wav", b"x" * (1024 * 1024 + 1), "audio/wav")
    response = client.post("/api/v1/audio/tokenizer/encode", files=parts, headers=_headers())
    assert response.status_code == (413 if mode == "oversize" else 400)
    assert response.json()["detail"]["request_id"] == "tokenizer-test"
    reads, closed = upload_io
    assert reads == []
    assert set(closed) == ({"other.bin", "large.wav"} if mode == "oversize" else {"other.bin"})


def _install_backend(monkeypatch, factory):
    module = types.ModuleType("qwen_tts")
    module.Qwen3TTSTokenizer = type("Tokenizer", (), {"from_pretrained": staticmethod(factory)})
    monkeypatch.setitem(sys.modules, "qwen_tts", module)


def _decode(client, model, tokens=(1, 2)):
    return client.post(
        "/api/v1/audio/tokenizer/decode",
        json={"tokenizer_model": model, "tokens": tokens, "response_format": "pcm"},
        headers=_headers(),
    )


def test_model_cache_reuse_keys_eviction_and_failed_load_retry(client, monkeypatch):
    from fastapi import HTTPException

    settings = {**tokenizer_service._get_qwen3_tokenizer_settings(), "auto_download": False}
    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", lambda: settings)
    constructed = []
    instances = {}

    def construct(model_id, local_files_only):
        constructed.append((model_id, local_files_only))
        if model_id == "retry" and constructed.count(("retry", True)) == 1:
            raise HTTPException(status_code=501, detail="Tokenizer backend unavailable")
        model = _FakeTokenizer()
        instances[(model_id, local_files_only)] = weakref.ref(model)
        return model

    _install_backend(monkeypatch, construct)
    encoded = client.post(
        "/api/v1/audio/tokenizer/encode",
        json={"audio_base64": _make_wav_base64(), "tokenizer_model": "m1", "token_format": _BASE64_FORMAT},
        headers=_headers(),
    )
    assert encoded.status_code == 200 and encoded.json()["token_format"] == "base64"
    decoded = _decode(client, "m1", tokens=encoded.json()["tokens"])
    assert decoded.status_code == 200 and decoded.content == _FakeTokenizer().decode([]).tobytes()
    assert _decode(client, "m2").status_code == 200
    assert _decode(client, "m1").status_code == 200
    assert constructed == [("m1", True), ("m2", True)]
    settings["auto_download"] = True
    assert _decode(client, "m1").status_code == 200
    assert instances[("m2", True)]() is None
    settings["auto_download"] = False
    assert _decode(client, "m2").status_code == 200
    assert constructed[-2:] == [("m1", False), ("m2", True)]
    assert _decode(client, "retry").status_code == 501
    assert _decode(client, "retry").status_code == 200
    assert constructed.count(("retry", True)) == 2


@pytest.mark.parametrize("blocked_stage", ["construct", "encode", "decode"])
def test_concurrent_cold_requests_serialize_adapter_and_leave_asgi_responsive(client, monkeypatch, blocked_stage):
    entered, release, second_arrived = threading.Event(), threading.Event(), threading.Event()
    constructed, thread_ids, requests = [], [], []
    settings = tokenizer_service._get_qwen3_tokenizer_settings()

    def read_settings():
        requests.append(True)
        if len(requests) == 2:
            second_arrived.set()
        return settings

    def visit(stage):
        thread_ids.append(threading.get_ident())
        if stage == blocked_stage:
            entered.set()
            assert release.wait(10)

    @client.app.get("/tokenizer-test-ping")
    async def ping():
        return "pong"

    class BlockingTokenizer(_FakeTokenizer):
        def encode(self, audio, sample_rate=None):
            visit("encode")
            return super().encode(audio, sample_rate)

        def decode(self, tokens):
            visit("decode")
            return super().decode(tokens)

    def construct(model_id, local_files_only):
        constructed.append((model_id, local_files_only))
        visit("construct")
        return BlockingTokenizer()

    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", read_settings)
    _install_backend(monkeypatch, construct)
    with ThreadPoolExecutor(max_workers=3) as callers:
        if blocked_stage == "encode":
            first = callers.submit(
                client.post, "/api/v1/audio/tokenizer/encode",
                json={"audio_base64": _make_wav_base64(), "tokenizer_model": "cold"}, headers=_headers(),
            )
        else:
            first = callers.submit(_decode, client, "cold")
        try:
            assert entered.wait(5)
            visits_before_second = list(thread_ids)
            second = callers.submit(_decode, client, "cold")
            assert second_arrived.wait(5)
            assert callers.submit(client.get, "/tokenizer-test-ping").result(timeout=3).json() == "pong"
            assert thread_ids == visits_before_second
        finally:
            release.set()
        assert first.result(timeout=5).status_code == second.result(timeout=5).status_code == 200
    assert constructed == [("cold", True)]
    assert len(set(thread_ids)) == 1


def test_multipart_with_unknown_size_uses_bounded_read(client, monkeypatch, upload_io):
    from starlette.formparsers import MultiPartParser

    parse = MultiPartParser.parse

    async def parse_without_size(parser):
        form = await parse(parser)
        form["audio"].size = None
        return form

    monkeypatch.setattr(MultiPartParser, "parse", parse_without_size)
    settings = {**tokenizer_service._get_qwen3_tokenizer_settings(), "tokenizer_max_payload_mb": 1}
    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", lambda: settings)
    response = client.post(
        "/api/v1/audio/tokenizer/encode", headers=_headers(),
        files={"audio": ("unknown.wav", b"x" * (1024 * 1024 + 100))},
    )
    assert response.status_code == 413
    assert response.json()["detail"]["request_id"] == "tokenizer-test"
    assert upload_io == ([("unknown.wav", 1024 * 1024 + 1)], ["unknown.wav"])


def test_missing_package_from_worker_keeps_existing_http_error(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    result = _decode(client, "missing-package")
    assert result.status_code == 501
    assert result.json() == {"detail": "qwen-tts package not available"}


def _no_model(model_id, local_files_only):
    raise AssertionError(f"Unexpected tokenizer construction for {model_id}")


@pytest.mark.parametrize(
    ("operation", "payload"),
    [
        ("decode", {"tokens": "not base64!"}),
        ("decode", {"tokens": {"ids": [1]}}),
        ("decode", {"tokens": "data:audio/wav,AQAAAA=="}),
        ("decode", {"tokens": "bogus,AQAAAA=="}),
        ("decode", {"tokens": "data:application/octet-stream;base64,AQID"}),
        ("decode", {"tokens": [1, "private-value"]}),
        ("decode", {"tokens": [None]}),
        ("decode", {"tokens": [[1]]}),
        ("decode", {"tokens": [True]}),
        ("decode", {"tokens": [2.5]}),
        ("decode", {"tokens": [2**31]}),
        ("encode", {"audio_base64": "not base64!"}),
        ("encode", {"audio_base64": "bogus,AAA=", "sample_rate": 8000}),
        ("encode", {"audio_base64": "AA==", "sample_rate": 8000}),
        ("encode", {"audio_base64": "AAA=", "sample_rate": 0}),
        ("encode", {"audio_base64": "AAA=", "sample_rate": -1}),
        ("encode", {"audio_base64": "AAA=", "sample_rate": True}),
        ("encode", {"audio_base64": "AAA=", "sample_rate": 10**350}),
    ],
)
def test_invalid_input_is_a_correlated_client_error_before_model_load(client, monkeypatch, operation, payload):
    _install_backend(monkeypatch, _no_model)
    response = client.post(f"/api/v1/audio/tokenizer/{operation}", json=payload, headers=_headers())
    assert response.status_code == 400, response.text
    assert response.json()["detail"]["request_id"] == "tokenizer-test"
    assert "private-value" not in response.text


def test_raw_pcm_keeps_actionable_sample_rate_hint(client, monkeypatch):
    _install_backend(monkeypatch, _no_model)
    response = client.post("/api/v1/audio/tokenizer/encode", json={"audio_base64": "AAA="}, headers=_headers())
    assert response.status_code == 400
    assert response.json()["detail"]["request_id"] == "tokenizer-test"
    assert "provide sample_rate for raw PCM" in response.json()["detail"]["message"]


@pytest.mark.parametrize("binary", [True, False])
def test_oversized_decode_rejects_before_converting_tokens(client, monkeypatch, binary):
    _install_backend(monkeypatch, _no_model)
    settings = {**tokenizer_service._get_qwen3_tokenizer_settings(), "tokenizer_max_tokens": 2}
    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", lambda: settings)
    raw = np.array([1, 2, 3], dtype=np.int32).tobytes()
    original = np.frombuffer

    def guarded_buffer(data, *args, **kwargs):
        if isinstance(data, bytes) and data == raw:
            raise AssertionError("Out-of-budget token bytes reached NumPy")
        return original(data, *args, **kwargs)

    monkeypatch.setattr(np, "frombuffer", guarded_buffer)
    # The count check must also precede int() on the first list element.
    tokens = base64.b64encode(raw).decode("ascii") if binary else ["non-numeric", 2, 3]
    response = _decode(client, "no-load", tokens)
    assert response.status_code == 413
    assert response.json()["detail"]["request_id"] == "tokenizer-test"


@pytest.mark.parametrize("limit", [2, 0, -1])
@pytest.mark.parametrize("binary", [True, False])
def test_decode_accepts_boundary_and_disabled_limits(client, monkeypatch, limit, binary):
    settings = {
        **tokenizer_service._get_qwen3_tokenizer_settings(),
        "tokenizer_max_tokens": limit,
        "tokenizer_max_payload_mb": limit,
    }
    monkeypatch.setattr(tokenizer_service, "_get_qwen3_tokenizer_settings", lambda: settings)
    expected = [-2**31, 2**31 - 1]
    seen = []

    class RecordingTokenizer(_FakeTokenizer):
        def decode(self, tokens):
            seen.append(tokens)
            return super().decode(tokens)

    _install_backend(monkeypatch, lambda model_id, local_files_only: RecordingTokenizer())
    raw = np.asarray(expected, dtype=np.int32).tobytes()
    uri = "data:application/octet-stream;base64," + base64.b64encode(raw).decode("ascii")
    response = _decode(client, "boundary", uri if binary else [str(expected[0]), expected[1]])
    assert response.status_code == 200
    assert seen == [expected]


@pytest.mark.parametrize("multipart", [True, False])
def test_raw_pcm_valid_hint_reaches_adapter(client, monkeypatch, multipart):
    seen = []

    class RecordingTokenizer(_FakeTokenizer):
        def encode(self, audio, sample_rate=None):
            seen.append((audio.tolist(), sample_rate))
            return super().encode(audio, sample_rate)

    _install_backend(monkeypatch, lambda model_id, local_files_only: RecordingTokenizer())
    raw = np.array([0, -16384], dtype=np.int16).tobytes()
    uri = "data:audio/pcm;base64," + base64.b64encode(raw).decode("ascii")
    if multipart:
        body = {"files": {"audio": ("samples.pcm", raw)}, "data": {"sample_rate": "8000"}}
    else:
        body = {"json": {"audio_base64": uri, "sample_rate": 8000}}
    response = client.post("/api/v1/audio/tokenizer/encode", headers=_headers(), **body)
    assert response.status_code == 200
    assert seen == [([0.0, -0.5], 8000)]
