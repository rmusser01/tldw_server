"""Certify OpenRouter speech through tldw; offline tests never use a real provider."""

import asyncio
import base64
import json
import os
import shutil
import subprocess  # nosec B404
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
import pytest

_CATALOG_PATH = "/api/v1/audio/tts/providers/openrouter/model-info"
_SPEECH_PATH = "/api/v1/audio/speech"
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_HTTP_TIMEOUT = 40.0
_DECODE_TIMEOUT = 10.0
_ENV_PREFIX = "TLDW_OPENROUTER_TTS_SMOKE"
_MP3_BITRATES_V1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MP3_BITRATES_LSF = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)


@dataclass(frozen=True)
class CertificationReceipt:
    """Operator-safe evidence about this single run, not OpenRouter's internal route."""

    timestamp: str
    requested_model: str | None = None
    requested_voice: str | None = None
    requested_backend: str = "openrouter"
    observed_backend: str | None = None
    fallback_used: bool | None = None
    native_format: str | None = None
    byte_count: int = 0
    status: Literal["passed", "failed"] = "failed"
    failure_category: str | None = None
    http_status: int | None = None


class _CertificationFailure(Exception):
    """Only fixed failure categories may reach the receipt."""


def _valid_operator_id(value: str) -> bool:
    return 0 < len(value) <= 512 and value == value.strip() and value.isprintable()


async def _bounded_body(response: httpx.Response, phase: str) -> bytearray:
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise _CertificationFailure(f"{phase}_response_encoding")
    declared = response.headers.get("content-length")
    if declared is not None and (not declared.isascii() or not declared.isdecimal() or len(declared) > 7):
        raise _CertificationFailure(f"{phase}_response_size")
    expected_size = int(declared) if declared is not None else None
    if expected_size is not None and expected_size > _MAX_RESPONSE_BYTES:
        raise _CertificationFailure(f"{phase}_response_size")
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
            raise _CertificationFailure(f"{phase}_response_size")
        body.extend(chunk)
    if expected_size is not None and len(body) != expected_size:
        raise _CertificationFailure(f"{phase}_response_size")
    return body


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _listed(value: Any, item: str) -> bool:
    return isinstance(value, list) and item in value


def _verify_discovery(raw: bytearray, *, model: str, voice: str, started_at: float, ended_at: float) -> None:
    try:
        data = _object(json.loads(raw))
    except (ValueError, RecursionError):
        raise _CertificationFailure("discovery_body") from None
    if data.get("provider") != "openrouter" or data.get("status") != "available":
        raise _CertificationFailure("discovery_body")
    discovery = _object(data.get("discovery"))
    fetched_at = discovery.get("fetched_at")
    if (
        discovery.get("status") != "fresh"
        or isinstance(fetched_at, bool)
        or not isinstance(fetched_at, (int, float))
        or not started_at <= fetched_at <= ended_at
    ):
        raise _CertificationFailure("discovery_not_fresh")
    capabilities = _object(data.get("capabilities"))
    models = _object(capabilities.get("model_capabilities"))
    if data.get("model_ids") != [model] or not isinstance(models.get(model), dict):
        raise _CertificationFailure("model_not_allowed")
    selected = models[model]
    voice_catalog = _object(selected.get("voice_catalog"))
    if (
        voice_catalog.get("source") != "openrouter"
        or voice_catalog.get("freshness") != "fresh"
        or voice_catalog.get("fetched_at") != fetched_at
        or not _listed(selected.get("suggested_voices"), voice)
    ):
        raise _CertificationFailure("voice_not_discovered")
    if not _listed(selected.get("native_formats"), "mp3"):
        raise _CertificationFailure("non_native_mp3")


def _verify_mp3_frames(audio: bytearray) -> None:
    """Reject a partial final frame even when the decoder can play the prefix."""
    offset, end = 0, len(audio)
    if audio.startswith(b"ID3"):
        if end < 10 or audio[3] not in (2, 3, 4) or any(part >= 128 for part in audio[6:10]):
            raise _CertificationFailure("speech_signature")
        # The ID3v2 length is a 28-bit synchsafe integer, excluding header/footer.
        offset = 10 + sum(part << shift for part, shift in zip(audio[6:10], (21, 14, 7, 0), strict=True))
        if audio[3] == 4 and audio[5] & 0x10:
            offset += 10
    if end >= 128 and audio[end - 128 : end - 125] == b"TAG":
        end -= 128
    if end - offset < 4:
        raise _CertificationFailure("speech_signature")

    while offset < end:
        if end - offset < 4:
            raise _CertificationFailure("speech_truncated")
        sync, header, rates = audio[offset : offset + 3]
        version = (header >> 3) & 3
        sample_index = (rates >> 2) & 3
        if sync != 0xFF or header & 0xE6 != 0xE2 or version == 1 or sample_index == 3:
            raise _CertificationFailure("speech_signature")
        bitrate = (_MP3_BITRATES_V1 if version == 3 else _MP3_BITRATES_LSF)[rates >> 4]
        if not bitrate:
            raise _CertificationFailure("speech_signature")
        sample_rate = (44100, 48000, 32000)[sample_index] >> {0: 2, 2: 1, 3: 0}[version]
        offset += (144000 if version == 3 else 72000) * bitrate // sample_rate + ((rates >> 1) & 1)
    if offset != end:
        raise _CertificationFailure("speech_truncated")


def _decode_mp3(audio: bytearray, ffmpeg: str) -> None:
    _verify_mp3_frames(audio)
    try:
        # Resolved FFmpeg executable and fixed argv; the audio goes only to stdin.
        result = subprocess.run(  # nosec B603
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-abort_on",
                "empty_output",
                "-protocol_whitelist",
                "pipe",
                "-xerror",
                "-f",
                "mp3",
                "-i",
                "pipe:0",
                "-f",
                "null",
                "-",
            ],
            input=audio,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_DECODE_TIMEOUT,
            env={},
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise _CertificationFailure("decode_timeout") from None
    except OSError:
        raise _CertificationFailure("decode_failed") from None
    if result.returncode != 0:
        raise _CertificationFailure("decode_failed")


async def certify_openrouter_tts(client: httpx.AsyncClient, *, model: str, voice: str) -> CertificationReceipt:
    """Make one local model-info GET, then at most one speech POST if it qualifies."""
    receipt = CertificationReceipt(datetime.now(UTC).isoformat())
    url = client.base_url
    if url.scheme != "http" or url.host != "127.0.0.1" or url.userinfo or url.query or url.fragment or url.path != "/":
        return replace(receipt, failure_category="invalid_target")
    if not (_valid_operator_id(model) and _valid_operator_id(voice)):
        return replace(receipt, failure_category="invalid_selection")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return replace(receipt, failure_category="decoder_unavailable")

    phase = "discovery"
    http_status = None
    headers = {"Accept-Encoding": "identity"}
    try:
        started_at = time.time()
        async with (
            asyncio.timeout(_HTTP_TIMEOUT),
            client.stream("GET", _CATALOG_PATH, follow_redirects=False, headers=headers) as response,
        ):
            http_status = response.status_code
            if http_status != 200:
                raise _CertificationFailure("discovery_http")
            raw = await _bounded_body(response, phase)
        _verify_discovery(raw, model=model, voice=voice, started_at=started_at, ended_at=time.time())

        phase = "speech"
        http_status = None
        receipt = replace(receipt, requested_model=model, requested_voice=voice)
        body = {
            "backend": "openrouter",
            "model": model,
            "voice": voice,
            "input": "This is a tldw speech check.",
            "response_format": "mp3",
            "stream": False,
            "allow_fallback": False,
        }
        async with (
            asyncio.timeout(_HTTP_TIMEOUT),
            client.stream("POST", _SPEECH_PATH, json=body, follow_redirects=False, headers=headers) as response,
        ):
            http_status = response.status_code
            if http_status != 200:
                raise _CertificationFailure("speech_http")
            if response.headers.get("X-TLDW-TTS-Backend") != "openrouter":
                raise _CertificationFailure("speech_backend")
            receipt = replace(receipt, observed_backend="openrouter")
            fallback = response.headers.get("X-TLDW-TTS-Fallback-Used")
            if fallback != "false":
                if fallback == "true":
                    receipt = replace(receipt, fallback_used=True)
                raise _CertificationFailure("speech_fallback")
            receipt = replace(receipt, fallback_used=False)
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "audio/mpeg":
                raise _CertificationFailure("speech_content_type")
            audio = await _bounded_body(response, phase)
        _decode_mp3(audio, ffmpeg)
        return replace(receipt, status="passed", http_status=http_status, native_format="mp3", byte_count=len(audio))
    except _CertificationFailure as exc:
        return replace(receipt, failure_category=str(exc), http_status=http_status)
    except (httpx.RequestError, TimeoutError):
        return replace(receipt, failure_category=f"{phase}_network", http_status=http_status)


@pytest.mark.external_api
async def test_openrouter_tts_live() -> None:
    """Run only on the designated isolated, approved tldw server."""
    if os.environ.get(_ENV_PREFIX) != "1":
        pytest.skip(f"Set {_ENV_PREFIX}=1 only after test credential and spend approval.")
    names = ("PORT", "SERVER_KEY", "MODEL", "VOICE")
    settings = {name: os.environ.get(f"{_ENV_PREFIX}_{name}", "") for name in names}
    missing = [f"{_ENV_PREFIX}_{name}" for name, value in settings.items() if not value]
    if missing:
        pytest.fail(f"Missing required settings: {', '.join(missing)}", pytrace=False)
    port = settings["PORT"]
    if not (1 <= len(port) <= 5 and port.isascii() and port.isdecimal() and 1 <= int(port) <= 65535):
        pytest.fail("The smoke-test port must be a decimal TCP port from 1 to 65535.", pytrace=False)
    server_key = settings["SERVER_KEY"]
    if not server_key.isascii() or not server_key.isprintable() or " " in server_key:
        pytest.fail("Invalid local server key; provide the isolated server's single-user API key.", pytrace=False)
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{int(port)}",
        headers={"X-API-KEY": server_key},
        timeout=httpx.Timeout(_HTTP_TIMEOUT, connect=5.0),
        follow_redirects=False,
        trust_env=False,
    ) as client:
        receipt = await certify_openrouter_tts(client, model=settings["MODEL"], voice=settings["VOICE"])
    record = json.dumps(asdict(receipt), sort_keys=True)
    if receipt.status != "passed":
        pytest.fail(record, pytrace=False)
    print(record)


_MODEL = "Vendor/Exact"
_VOICE = "Guide"
_LOOPBACK = "http://127.0.0.1:18341"
# Four 8 kbps MPEG-2.5 Layer III frames of synthetic silence (no provider audio).
_SILENCE_MP3 = base64.b64decode(
    "/+MYxAAAAANIAAAAAExBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
    "/+MYxDsAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
    "/+MYxHYAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
    "/+MYxLEAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV"
)
_SPEECH_HEADERS = {
    "Content-Type": "audio/mpeg",
    "X-TLDW-TTS-Backend": "openrouter",
    "X-TLDW-TTS-Fallback-Used": "false",
}


def _fresh_metadata() -> dict:
    """Mirror the focused gateway model-info response, not upstream metadata."""
    fetched_at = time.time()
    discovery = {"status": "fresh", "fetched_at": fetched_at}
    return {
        "provider": "openrouter",
        "status": "available",
        "model_ids": [_MODEL],
        "discovery": discovery,
        "capabilities": {
            "models": [_MODEL],
            "discovery": discovery,
            "model_capabilities": {
                _MODEL: {
                    "formats": ["mp3"],
                    "native_formats": ["mp3"],
                    "converted_formats": [],
                    "voices": [_VOICE],
                    "default_voice": _VOICE,
                    "suggested_voices": [_VOICE],
                    "voice_catalog": {"source": "openrouter", "freshness": "fresh", "fetched_at": fetched_at},
                }
            },
        },
    }


def _local_client(handler, *, base_url: str = _LOOPBACK) -> httpx.AsyncClient:
    # Set this true so a regression in the probe would follow a redirect.
    return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler), follow_redirects=True)


@pytest.fixture
def successful_decoder(monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("shutil.which", lambda _: "/test/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)
    return calls


async def test_certifies_one_discovery_and_one_exact_buffered_speech_request(successful_decoder):
    requests = []

    def handle(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=_fresh_metadata())
        return httpx.Response(200, headers=_SPEECH_HEADERS, content=_SILENCE_MP3)

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", _CATALOG_PATH),
        ("POST", _SPEECH_PATH),
    ]
    assert json.loads(requests[1].content) == {
        "backend": "openrouter",
        "model": "Vendor/Exact",
        "voice": "Guide",
        "input": "This is a tldw speech check.",
        "response_format": "mp3",
        "stream": False,
        "allow_fallback": False,
    }
    assert receipt.status == "passed"
    assert (receipt.requested_backend, receipt.observed_backend, receipt.fallback_used) == (
        "openrouter",
        "openrouter",
        False,
    )
    assert (receipt.requested_model, receipt.requested_voice, receipt.native_format, receipt.byte_count) == (
        "Vendor/Exact",
        "Guide",
        "mp3",
        len(_SILENCE_MP3),
    )
    assert len(successful_decoder) == 1
    argv, options = successful_decoder[0]
    assert argv[0] == "/test/bin/ffmpeg"
    assert argv[-8:] == ["-xerror", "-f", "mp3", "-i", "pipe:0", "-f", "null", "-"]
    assert options["input"] == _SILENCE_MP3
    assert options["timeout"] > 0
    assert options["stdout"] == options["stderr"] == subprocess.DEVNULL


@pytest.mark.parametrize(
    ("path", "value", "category"),
    [
        (("discovery", "status"), "stale", "discovery_not_fresh"),
        (("discovery", "status"), "unavailable", "discovery_not_fresh"),
        (("discovery", "fetched_at"), 1.0, "discovery_not_fresh"),  # fresh flag on a warm cache
        (("discovery", "fetched_at"), float("inf"), "discovery_not_fresh"),
        (("discovery", "fetched_at"), True, "discovery_not_fresh"),
        (("model_ids",), ["Vendor/Other"], "model_not_allowed"),
        (("model_ids",), [_MODEL, "Vendor/Other"], "model_not_allowed"),
        (("capabilities", "model_capabilities", _MODEL, "suggested_voices"), ["guide"], "voice_not_discovered"),
        (("capabilities", "model_capabilities", _MODEL, "suggested_voices"), [], "voice_not_discovered"),
        (
            ("capabilities", "model_capabilities", _MODEL, "voice_catalog", "source"),
            "configuration",
            "voice_not_discovered",
        ),
        (("capabilities", "model_capabilities", _MODEL, "voice_catalog", "freshness"), "stale", "voice_not_discovered"),
        (("capabilities", "model_capabilities", _MODEL, "voice_catalog", "fetched_at"), 1.0, "voice_not_discovered"),
        (("capabilities", "model_capabilities", _MODEL, "native_formats"), ["pcm"], "non_native_mp3"),
    ],
)
async def test_discovery_precondition_failures_never_send_speech(path, value, category, successful_decoder):
    methods = []

    def handle(request):
        methods.append(request.method)
        data = _fresh_metadata()
        cursor = data
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = value
        # Raw bytes permit a non-finite timestamp on the wire.
        return httpx.Response(200, content=json.dumps(data).encode())

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert methods == ["GET"]
    assert receipt.status == "failed"
    assert receipt.failure_category == category
    assert successful_decoder == []


@pytest.mark.parametrize(
    ("method", "status", "category"),
    [
        ("GET", 302, "discovery_http"),
        ("GET", 503, "discovery_http"),
        ("POST", 307, "speech_http"),
        ("POST", 502, "speech_http"),
    ],
)
async def test_refusals_are_not_retried_and_do_not_report_raw_error_bodies(
    method, status, category, successful_decoder
):
    calls = []
    redaction_marker = "do-not-record-this-error-body"

    def handle(request):
        calls.append(request.method)
        if request.method == method:
            return httpx.Response(
                status,
                headers={"Location": "https://elsewhere.invalid/", "X-Secret": redaction_marker},
                text=redaction_marker,
            )
        return httpx.Response(200, json=_fresh_metadata())

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert calls == (["GET"] if method == "GET" else ["GET", "POST"])
    assert (receipt.failure_category, receipt.http_status) == (category, status)
    assert redaction_marker not in json.dumps(asdict(receipt))
    assert successful_decoder == []


@pytest.mark.parametrize(
    ("headers", "audio", "category"),
    [
        ({"X-TLDW-TTS-Backend": "gateway:other-secret"}, _SILENCE_MP3, "speech_backend"),
        ({"X-TLDW-TTS-Fallback-Used": "true"}, _SILENCE_MP3, "speech_fallback"),
        ({"X-TLDW-TTS-Fallback-Used": ""}, _SILENCE_MP3, "speech_fallback"),
        ({"Content-Type": "application/json"}, _SILENCE_MP3, "speech_content_type"),
        ({}, b"RIFF\x08\x00\x00\x00WAVE", "speech_signature"),
        ({}, b"ID", "speech_signature"),
        ({}, b"x" * (2 * 1024 * 1024 + 1), "speech_response_size"),
        ({"Content-Length": "2048"}, _SILENCE_MP3, "speech_response_size"),
        ({"Content-Encoding": "gzip"}, _SILENCE_MP3, "speech_response_encoding"),
    ],
    ids=[
        "backend",
        "fallback",
        "missing-fallback",
        "mime",
        "not-mp3",
        "short-signature",
        "oversized-chunk",
        "size-mismatch",
        "encoding",
    ],
)
async def test_rejects_unverified_speech_before_decode(headers, audio, category, successful_decoder):
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=_fresh_metadata())
        return httpx.Response(200, headers={**_SPEECH_HEADERS, **headers}, stream=httpx.ByteStream(audio))

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert receipt.failure_category == category
    assert "other-secret" not in json.dumps(asdict(receipt))
    assert successful_decoder == []


@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_network_errors_are_redacted_and_do_not_retry(method, successful_decoder):
    calls = []
    redaction_marker = "do-not-record-this-network-error"

    def handle(request):
        calls.append(request.method)
        if request.method == method:
            raise httpx.ReadTimeout(redaction_marker, request=request)
        return httpx.Response(200, json=_fresh_metadata())

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert calls == (["GET"] if method == "GET" else ["GET", "POST"])
    assert receipt.failure_category == ("discovery_network" if method == "GET" else "speech_network")
    assert receipt.http_status is None
    assert redaction_marker not in json.dumps(asdict(receipt))


async def test_receipt_omits_operator_values_that_discovery_did_not_verify(successful_decoder):
    unverified = "unqualified-value-might-be-a-pasted-credential"

    def handle(_request):
        return httpx.Response(200, json=_fresh_metadata())

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=unverified)

    assert receipt.failure_category == "voice_not_discovered"
    assert unverified not in json.dumps(asdict(receipt))


async def test_slow_headers_are_interrupted_before_completion(monkeypatch, successful_decoder):
    monkeypatch.setattr(sys.modules[__name__], "_HTTP_TIMEOUT", 0.05)
    finished_headers = False

    async def handle(_request):
        nonlocal finished_headers
        await asyncio.sleep(0.20)
        finished_headers = True
        return httpx.Response(200, json=_fresh_metadata())

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert receipt.failure_category == "discovery_network"
    assert not finished_headers


@pytest.mark.parametrize("raised", [False, True])
async def test_ffmpeg_errors_and_timeouts_do_not_report_diagnostics(raised, monkeypatch):
    redaction_marker = b"do-not-record-this-decoder-error"

    def run(argv, **_kwargs):
        if raised:
            raise subprocess.TimeoutExpired(argv, 1, stderr=redaction_marker)
        return subprocess.CompletedProcess(argv, 1, stderr=redaction_marker)

    monkeypatch.setattr("shutil.which", lambda _: "/test/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=_fresh_metadata())
        return httpx.Response(200, headers=_SPEECH_HEADERS, content=_SILENCE_MP3)

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert receipt.failure_category == ("decode_timeout" if raised else "decode_failed")
    assert redaction_marker.decode() not in json.dumps(asdict(receipt))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional real FFmpeg decoder check")
@pytest.mark.parametrize("with_id3", [False, True])
async def test_decodes_real_native_mp3_offline(with_id3):
    audio = (b"ID3\x04\x00\x00\x00\x00\x00\x00" if with_id3 else b"") + _SILENCE_MP3

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=_fresh_metadata())
        return httpx.Response(200, headers=_SPEECH_HEADERS, content=audio)

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert (receipt.status, receipt.native_format, receipt.byte_count) == ("passed", "mp3", len(audio))


async def test_rejects_a_truncated_final_mp3_frame_before_decode(successful_decoder):
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=_fresh_metadata())
        # The Content-Length matches the damaged body and earlier frames decode.
        return httpx.Response(200, headers=_SPEECH_HEADERS, content=_SILENCE_MP3[:-1])

    async with _local_client(handle) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert receipt.failure_category == "speech_truncated"
    assert successful_decoder == []


@pytest.mark.parametrize(
    "target", ["https://example.invalid:443", "http://127.0.0.1:18341/prefix", "http://user:password@127.0.0.1:18341"]
)
async def test_refuses_unapproved_targets_without_network(target, successful_decoder):
    def unexpected(_request):
        pytest.fail("Invalid target must not receive a request")

    async with _local_client(unexpected, base_url=target) as client:
        receipt = await certify_openrouter_tts(client, model=_MODEL, voice=_VOICE)

    assert receipt.failure_category == "invalid_target"


async def test_live_gate_rejects_invalid_local_credentials_without_echoing_them(monkeypatch):
    monkeypatch.setenv("TLDW_OPENROUTER_TTS_SMOKE", "1")
    monkeypatch.setenv("TLDW_OPENROUTER_TTS_SMOKE_PORT", "18341")
    monkeypatch.setenv("TLDW_OPENROUTER_TTS_SMOKE_SERVER_KEY", "do-not-log-this-key-é")
    monkeypatch.setenv("TLDW_OPENROUTER_TTS_SMOKE_MODEL", _MODEL)
    monkeypatch.setenv("TLDW_OPENROUTER_TTS_SMOKE_VOICE", _VOICE)

    with pytest.raises(pytest.fail.Exception, match="Invalid local server key") as caught:
        await test_openrouter_tts_live()

    assert "do-not-log" not in str(caught.value)
