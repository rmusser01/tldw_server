import asyncio
import inspect
import json
import tempfile
import threading
import wave
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints

import httpx
import pytest
from anyio import CancelScope

from tldw_Server_API.app.core.TTS.adapters import omnivoice_adapter as omnivoice_adapter_module
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter import OmniVoiceAdapter
from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_protocol import OmniVoiceSynthesizeRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSGenerationError,
    TTSProviderNotConfiguredError,
    TTSValidationError,
)

pytestmark = pytest.mark.unit


def _make_wav_bytes(
    payload: bytes = b"\x00\x01" * 16,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(payload)
    return buffer.getvalue()


def _make_reference_wav(duration_seconds: float, *, sample_rate: int = 24000) -> bytes:
    frame_count = max(1, int(duration_seconds * sample_rate))
    return _make_wav_bytes(payload=b"\x00\x01" * frame_count, sample_rate=sample_rate)


class _FakeSupervisor:
    def __init__(self, base_url: str = "http://127.0.0.1:8039") -> None:
        self.base_url = base_url
        self.ensure_started_calls = 0

    async def ensure_started(self) -> str:
        self.ensure_started_calls += 1
        return self.base_url


class _FakeClient:
    def __init__(self, recorded: dict[str, object], response: httpx.Response) -> None:
        self.recorded = recorded
        self.response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, *, json=None, headers=None):
        self.recorded["url"] = url
        self.recorded["json"] = json
        self.recorded["headers"] = dict(headers or {})
        return self.response


def test_omnivoice_adapter_documents_module_and_init_contract() -> None:
    assert omnivoice_adapter_module.__doc__
    assert inspect.signature(OmniVoiceAdapter.__init__).return_annotation != inspect.Signature.empty
    assert get_type_hints(OmniVoiceAdapter.__init__)["return"] is type(None)


@pytest.mark.asyncio
async def test_omnivoice_capabilities_do_not_advertise_streaming(tmp_path):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})

    capabilities = await adapter.get_capabilities()

    assert capabilities.supports_streaming is False
    assert capabilities.supports_voice_cloning is True
    assert AudioFormat.WAV in capabilities.supported_formats
    assert AudioFormat.PCM in capabilities.supported_formats


@pytest.mark.asyncio
async def test_omnivoice_initialize_requires_attached_supervisor():
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})

    success = await adapter.initialize()

    assert success is False
    assert adapter.status == ProviderStatus.NOT_CONFIGURED


@pytest.mark.asyncio
async def test_omnivoice_generate_posts_narrow_internal_payload_and_returns_wav(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    wav_bytes = _make_reference_wav(3.5)
    recorded: dict[str, object] = {}

    def _fake_client_factory(*, timeout: float):
        assert timeout == pytest.approx(5.0)  # nosec B101
        return _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=wav_bytes,
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )

    request = TTSRequest(
        text="hello world",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"reference_text": "ignored for auto mode", "temperature": 0.3},
    )

    response = await adapter.generate(request)

    assert response.audio_data == wav_bytes
    assert response.format == AudioFormat.WAV
    assert recorded["url"] == "http://127.0.0.1:8039/v1/synthesize"
    parsed_payload = OmniVoiceSynthesizeRequest(**recorded["json"])
    assert recorded["json"] == {
        "text": "hello world",
        "mode": "auto",
        "voice": "auto",
        "requested_sample_rate": 24000,
        "generation": {},
    }
    assert parsed_payload.requested_sample_rate == 24000  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_adapter_sends_generation_object_and_design_mode(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    recorded: dict[str, object] = {}

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=_make_reference_wav(3.5),
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        ),
        raising=True,
    )

    await adapter.generate(
        TTSRequest(
            text="hello",
            voice="auto",
            format=AudioFormat.WAV,
            stream=False,
            language="es",
            extra_params={"instruct": "calm teacher", "num_step": 8, "guidance_scale": 4.0},
        )
    )

    parsed_payload = OmniVoiceSynthesizeRequest(**recorded["json"])
    assert recorded["json"] == {
        "text": "hello",
        "mode": "design",
        "voice": "auto",
        "instruct": "calm teacher",
        "language_id": "es",
        "requested_sample_rate": 24000,
        "generation": {"num_step": 8, "guidance_scale": 4.0},
    }
    assert parsed_payload.mode == "design"  # nosec B101
    assert "sample_rate" not in recorded["json"]  # nosec B101


def test_omnivoice_adapter_rejects_conflicting_instruct_aliases():
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"instruct": "warm", "voice_design": "cold"},
    )

    with pytest.raises(TTSValidationError, match="instruct"):
        OmniVoiceAdapter({})._build_sidecar_payload(
            request,
            mode="auto",
            sample_rate=24000,
            reference_audio_path=None,
        )


def test_omnivoice_adapter_rejects_invalid_bool_generation_param():
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"denoise": "maybe"},
    )

    with pytest.raises(TTSValidationError, match="denoise"):
        OmniVoiceAdapter({})._build_sidecar_payload(
            request,
            mode="auto",
            sample_rate=24000,
            reference_audio_path=None,
        )


@pytest.mark.parametrize("value", [True, 1.5, "1.5"])
def test_omnivoice_adapter_rejects_invalid_integer_generation_values(value):
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"num_step": value},
    )

    with pytest.raises(TTSValidationError, match="num_step"):
        OmniVoiceAdapter({})._build_sidecar_payload(
            request,
            mode="auto",
            sample_rate=24000,
            reference_audio_path=None,
        )


@pytest.mark.parametrize("value", [True, False, "nan", float("nan"), "inf", float("inf")])
def test_omnivoice_adapter_rejects_invalid_float_generation_values(value):
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"guidance_scale": value},
    )

    with pytest.raises(TTSValidationError, match="guidance_scale"):
        OmniVoiceAdapter({})._build_sidecar_payload(
            request,
            mode="auto",
            sample_rate=24000,
            reference_audio_path=None,
        )


def test_omnivoice_adapter_accepts_finite_float_generation_string():
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"guidance_scale": "4.5"},
    )

    payload = OmniVoiceAdapter({})._build_sidecar_payload(
        request,
        mode="auto",
        sample_rate=24000,
        reference_audio_path=None,
    )

    assert payload["generation"]["guidance_scale"] == pytest.approx(4.5)


def test_omnivoice_adapter_forwards_public_speed_to_generation_params():
    request = TTSRequest(
        text="hello",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
        speed=1.5,
        extra_params={"num_step": 8},
    )

    payload = OmniVoiceAdapter({})._build_sidecar_payload(
        request,
        mode="auto",
        sample_rate=24000,
        reference_audio_path=None,
    )

    assert payload["generation"] == {"num_step": 8, "speed": pytest.approx(1.5)}


@pytest.mark.asyncio
async def test_omnivoice_empty_direct_voice_reference_is_rejected():
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    with pytest.raises(TTSValidationError, match="voice_reference|reference"):
        await adapter.generate(
            TTSRequest(
                text="clone me",
                voice="clone",
                format=AudioFormat.WAV,
                stream=False,
                voice_reference=b"",
                extra_params={"reference_text": "reference transcript"},
            )
        )


@pytest.mark.asyncio
async def test_omnivoice_reference_audio_materializes_under_configured_scratch_dir(tmp_path, monkeypatch):
    scratch_dir = tmp_path / "runtime" / "scratch"
    adapter = OmniVoiceAdapter(
        {
            "sample_rate": 24000,
            "timeout": 5,
            "extra_params": {"scratch_dir": str(scratch_dir)},
        }
    )
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    recorded: dict[str, object] = {}

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=_make_reference_wav(3.5),
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        ),
        raising=True,
    )

    await adapter.generate(
        TTSRequest(
            text="clone me",
            voice="clone",
            format=AudioFormat.WAV,
            stream=False,
            voice_reference=_make_reference_wav(3.5),
            extra_params={"reference_text": "reference transcript"},
        )
    )

    reference_path = Path(recorded["json"]["reference_audio_path"])
    assert reference_path.parent == scratch_dir  # nosec B101


def _clone_request(**extra_params):
    return TTSRequest(
        text="read this",
        voice="auto",
        voice_reference=_make_reference_wav(3.5),
        format=AudioFormat.WAV,
        stream=False,
        extra_params={"reference_text": "reference transcript", **extra_params},
    )


@pytest.mark.asyncio
async def test_implicit_clone_and_design_conflict_precedes_reference_creation(tmp_path):
    scratch = tmp_path / "managed"
    supervisor = _FakeSupervisor()
    adapter = OmniVoiceAdapter({"scratch_dir": str(scratch), "_supervisor": supervisor})
    with pytest.raises(TTSValidationError, match="instruct.*clone"):
        await adapter.generate(_clone_request(voice_design="calm narrator"))
    assert supervisor.ensure_started_calls == 0  # nosec B101
    assert not scratch.exists()  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["write_error", "cancel", "scope_cancel", "cancel_and_error", "scope_cancel_and_error", "cancel_before_open"]
)
async def test_failed_or_cancelled_reference_write_reclaims_only_its_file(tmp_path, monkeypatch, ending):
    scratch = tmp_path / "managed"
    scratch.mkdir()
    other = scratch / "omnivoice_ref_other.wav"
    other.write_bytes(b"independent")
    supervisor = _FakeSupervisor()
    adapter = OmniVoiceAdapter({"scratch_dir": str(scratch), "_supervisor": supervisor})
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()

    def pause_writer():
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(timeout=5):
            raise TimeoutError("writer was not released")

    def create(**kwargs):
        assert threading.get_ident() != main_thread  # nosec B101
        if ending == "cancel_before_open":
            pause_writer()
        handle = tempfile.NamedTemporaryFile(**kwargs)
        write = handle.write

        def write_part(data):
            try:
                write(data[:80])
                handle.flush()
                if ending != "cancel_before_open":
                    pause_writer()
                if ending in {"write_error", "cancel_and_error", "scope_cancel_and_error"}:
                    raise OSError("reference write interrupted")
                return 80 + write(data[80:])
            finally:
                finished.set()

        handle.write = write_part
        return handle

    main_thread = threading.get_ident()
    monkeypatch.setattr(omnivoice_adapter_module, "tempfile", SimpleNamespace(NamedTemporaryFile=create))
    scope = CancelScope()
    cancelled = asyncio.Event()

    async def generate():
        with scope:
            try:
                return await adapter.generate(_clone_request())
            except asyncio.CancelledError:
                cancelled.set()
                raise

    task = asyncio.create_task(generate())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if ending.startswith("scope_cancel"):
            scope.cancel()
        elif ending != "write_error":
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
    finally:
        release.set()
    if ending == "write_error":
        with pytest.raises(OSError, match="write interrupted"):
            await task
    elif ending.startswith("scope_cancel"):
        await task
    else:
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.to_thread(finished.wait, 5)  # nosec B101
    assert cancelled.is_set() == (ending != "write_error")  # nosec B101
    assert supervisor.ensure_started_calls == 0  # nosec B101
    assert list(scratch.iterdir()) == [other]  # nosec B101
    assert other.read_bytes() == b"independent"  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("scratch_setting", [None, "references/private"])
async def test_managed_clone_uses_the_sidecar_directory_from_another_cwd(tmp_path, monkeypatch, scratch_setting):
    """Run adapter serialization and sidecar path validation with a local model double."""
    import numpy as np

    from tldw_Server_API.app.core.TTS.adapters.omnivoice_runtime import OmniVoiceRuntime, OmniVoiceRuntimeError
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_server import create_app, load_runtime_config_from_env
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_supervisor import OmniVoiceSidecarSupervisor

    repo = tmp_path / "repo"
    repo.mkdir()
    launch = tmp_path / "service"
    launch.mkdir()
    monkeypatch.chdir(launch)
    extras = {"runtime_path": "runtime"}
    if scratch_setting is not None:
        extras["scratch_dir"] = scratch_setting
    expected = repo / (scratch_setting or "runtime/scratch")
    config = {"extra_params": extras}

    class InProcessSupervisor(OmniVoiceSidecarSupervisor):
        async def ensure_started(self):
            return "http://127.0.0.1:8039"

        async def get_http_client(self):
            return client

    supervisor = InProcessSupervisor(config, repo_root=repo)
    env = supervisor._build_subprocess_env(port=8039)
    for key in ("OMNIVOICE_RUNTIME_PATH", "OMNIVOICE_SCRATCH_DIR"):
        monkeypatch.setenv(key, env[key])
    runtime = OmniVoiceRuntime({**load_runtime_config_from_env(), "model_path": str(repo)})
    reads = []

    def synthesize(*, ref_audio, **_):
        path = Path(ref_audio)
        reads.append((path.parent, path.read_bytes()))
        return np.array([0.0, 0.25, -0.25], dtype=np.float32)

    runtime.model = SimpleNamespace(generate=synthesize)
    sidecar = create_app(runtime=runtime, sidecar_token=supervisor.sidecar_token)
    adapter = OmniVoiceAdapter(config)
    adapter.set_supervisor(supervisor)
    request = _clone_request()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar)) as client:
        response = await adapter.generate(request)
    assert response.audio_data.startswith(b"RIFF")
    assert reads == [(expected, request.voice_reference)]
    assert not list(expected.iterdir())
    assert not (launch / (scratch_setting or "runtime/scratch")).exists()

    outside = launch / "outside.wav"
    outside.write_bytes(request.voice_reference)
    with pytest.raises(OmniVoiceRuntimeError) as rejected:
        await runtime.synthesize(
            OmniVoiceSynthesizeRequest(
                text="test", mode="clone", reference_audio_path=str(outside), reference_text="test"
            )
        )
    assert rejected.value.code == "REFERENCE_PATH_NOT_ALLOWED"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "sidecar_error", "cancel_during_synthesis"])
async def test_managed_reference_survives_authenticated_sidecar_synthesis(tmp_path, ending):
    import numpy as np

    from tldw_Server_API.app.core.TTS.adapters.omnivoice_runtime import OmniVoiceRuntime
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_server import create_app

    scratch = tmp_path / "shared"
    scratch.mkdir()
    model_path = tmp_path / "local-model"
    model_path.mkdir()
    runtime = OmniVoiceRuntime({"scratch_dir": str(scratch), "model_path": str(model_path)})
    loop = asyncio.get_running_loop()
    entered, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    reads = []

    def synthesize(*, ref_audio, ref_text, **_):
        loop.call_soon_threadsafe(entered.set)
        try:
            if not release.wait(timeout=5):
                raise TimeoutError("sidecar model was not released")
            path = Path(ref_audio)
            reads.append((path.parent, path.read_bytes(), ref_text))
            if ending == "sidecar_error":
                raise ValueError("synthetic failed generation")
            return np.array([0.0, 0.25, -0.25], dtype=np.float32)
        finally:
            loop.call_soon_threadsafe(finished.set)

    runtime.model = SimpleNamespace(generate=synthesize)
    supervisor = _FakeSupervisor()
    supervisor.sidecar_token = "local-test-token"  # nosec B105
    sidecar = create_app(runtime=runtime, sidecar_token=supervisor.sidecar_token)
    request = _clone_request()
    adapter = OmniVoiceAdapter({"scratch_dir": str(scratch), "temp_dir": str(tmp_path / "output"), "_supervisor": supervisor})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar)) as client:
        async def pooled_client():
            return client

        supervisor.get_http_client = pooled_client
        task = asyncio.create_task(adapter.generate(request))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            if ending == "cancel_during_synthesis":
                task.cancel()
                await asyncio.wait({task}, timeout=0.05)
        finally:
            release.set()
        if ending == "sidecar_error":
            with pytest.raises(TTSGenerationError):
                await task
        elif ending == "cancel_during_synthesis":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            result = await task
            assert result.audio_data.startswith(b"RIFF")  # nosec B101
            assert result.metadata["sidecar_mode"] == "clone"  # nosec B101
    await asyncio.wait_for(finished.wait(), timeout=5)
    assert reads == [(scratch, request.voice_reference, "reference transcript")]  # nosec B101
    assert not list(scratch.iterdir())  # nosec B101
    assert not (tmp_path / "output").exists()  # nosec B101


@pytest.mark.asyncio
async def test_failed_sidecar_transport_releases_reference_and_owned_client(tmp_path, monkeypatch):
    supervisor = _FakeSupervisor()
    adapter = OmniVoiceAdapter({"temp_dir": str(tmp_path), "_supervisor": supervisor})
    request = _clone_request()
    seen = []

    def fail(transport_request):
        path = Path(json.loads(transport_request.content)["reference_audio_path"])
        seen.append((path.parent, path.read_bytes()))
        raise httpx.ReadError("synthetic disconnected sidecar", request=transport_request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    monkeypatch.setattr(omnivoice_adapter_module, "create_sidecar_async_client", lambda **_: client)
    with pytest.raises(httpx.ReadError, match="disconnected sidecar"):
        await adapter.generate(request)
    assert seen == [(tmp_path, request.voice_reference)]  # nosec B101
    assert client.is_closed  # nosec B101
    assert not list(tmp_path.iterdir())  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_params", [{}, {"instruct": "calm narrator"}], ids=["auto", "design"])
async def test_request_without_reference_can_cancel_the_sidecar_call(tmp_path, monkeypatch, extra_params):
    adapter = OmniVoiceAdapter({"scratch_dir": str(tmp_path), "_supervisor": _FakeSupervisor()})
    started, release = asyncio.Event(), asyncio.Event()

    async def wait_for_release(_):
        started.set()
        await release.wait()
        return httpx.Response(200, content=_make_wav_bytes())

    client = httpx.AsyncClient(transport=httpx.MockTransport(wait_for_release))
    monkeypatch.setattr(omnivoice_adapter_module, "create_sidecar_async_client", lambda **_: client)
    request = TTSRequest(text="read this", voice="auto", format=AudioFormat.WAV, stream=False, extra_params=extra_params)
    task = asyncio.create_task(adapter.generate(request))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        completed, _ = await asyncio.wait({task}, timeout=1)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task in completed and task.cancelled()  # nosec B101
    assert client.is_closed  # nosec B101
    assert not list(tmp_path.iterdir())  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_clone_request_materializes_reference_audio_but_sends_narrow_payload(
    tmp_path, monkeypatch
):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5, "temp_dir": str(tmp_path)})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    wav_bytes = _make_reference_wav(3.5)
    recorded: dict[str, object] = {}

    def _fake_client_factory(*, timeout: float):
        return _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=wav_bytes,
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )

    request = TTSRequest(
        text="clone me",
        voice="clone",
        format=AudioFormat.PCM,
        stream=False,
        voice_reference=wav_bytes,
        extra_params={"reference_text": "reference transcript"},
    )

    response = await adapter.generate(request)

    transient_path = Path(recorded["json"]["reference_audio_path"])
    assert response.audio_data is not None
    assert response.format == AudioFormat.PCM
    assert response.metadata["used_reference_audio"] is True
    assert "reference_audio_path" not in response.metadata
    parsed_payload = OmniVoiceSynthesizeRequest(**recorded["json"])
    assert recorded["json"] == {
        "text": "clone me",
        "mode": "clone",
        "reference_audio_path": str(transient_path),
        "reference_text": "reference transcript",
        "requested_sample_rate": 24000,
        "generation": {},
    }
    assert parsed_payload.reference_audio_path == str(transient_path)  # nosec B101
    assert parsed_payload.requested_sample_rate == 24000  # nosec B101
    assert transient_path.parent == tmp_path
    assert transient_path.exists() is False


@pytest.mark.asyncio
async def test_omnivoice_clone_request_offloads_reference_audio_materialization_to_thread(
    tmp_path, monkeypatch
):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5, "temp_dir": str(tmp_path)})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    wav_bytes = _make_reference_wav(3.5)
    recorded: dict[str, object] = {}
    to_thread_calls: list[str] = []

    async def _fake_to_thread(func, *args, **kwargs):
        to_thread_calls.append(getattr(func, "__name__", repr(func)))
        return func(*args, **kwargs)

    def _fake_client_factory(*, timeout: float):
        return _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=wav_bytes,
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        )

    monkeypatch.setattr(asyncio, "to_thread", _fake_to_thread)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )

    request = TTSRequest(
        text="clone me",
        voice="clone",
        format=AudioFormat.WAV,
        stream=False,
        voice_reference=wav_bytes,
        extra_params={"reference_text": "reference transcript"},
    )

    await adapter.generate(request)

    assert to_thread_calls  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_pcm_sidecar_response_preserves_reported_channel_count_when_wrapped_as_wav(
    monkeypatch,
):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    stereo_pcm = b"\x00\x01\x02\x03" * 32
    recorded: dict[str, object] = {}

    def _fake_client_factory(*, timeout: float):
        return _FakeClient(
            recorded,
            httpx.Response(
                200,
                content=stereo_pcm,
                headers={
                    "X-OmniVoice-Audio-Format": "pcm",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "2",
                },
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )

    request = TTSRequest(
        text="stereo please",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
    )

    response = await adapter.generate(request)

    with wave.open(BytesIO(response.audio_data), "rb") as wav_file:
        assert wav_file.getnchannels() == 2  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_pcm_sidecar_response_uses_native_sample_rate_header(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    pcm = b"\x00\x01" * 64

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient(
            {},
            httpx.Response(
                200,
                content=pcm,
                headers={
                    "X-OmniVoice-Audio-Format": "pcm",
                    "X-OmniVoice-Sample-Rate": "16000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        ),
        raising=True,
    )

    response = await adapter.generate(
        TTSRequest(
            text="native rate",
            voice="auto",
            format=AudioFormat.WAV,
            target_sample_rate=24000,
            stream=False,
        )
    )

    assert response.sample_rate == 16000  # nosec B101
    with wave.open(BytesIO(response.audio_data), "rb") as wav_file:
        assert wav_file.getframerate() == 16000  # nosec B101


@pytest.mark.parametrize("sample_rate_header", [None, "not-a-rate"])
@pytest.mark.asyncio
async def test_omnivoice_pcm_sidecar_response_falls_back_to_requested_sample_rate(
    monkeypatch,
    sample_rate_header,
):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    pcm = b"\x00\x01" * 64
    headers = {
        "X-OmniVoice-Audio-Format": "pcm",
        "X-OmniVoice-Channels": "1",
    }
    if sample_rate_header is not None:
        headers["X-OmniVoice-Sample-Rate"] = sample_rate_header

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient(
            {},
            httpx.Response(200, content=pcm, headers=headers),
        ),
        raising=True,
    )

    response = await adapter.generate(
        TTSRequest(
            text="fallback rate",
            voice="auto",
            format=AudioFormat.WAV,
            target_sample_rate=22050,
            stream=False,
        )
    )

    assert response.sample_rate == 22050  # nosec B101
    with wave.open(BytesIO(response.audio_data), "rb") as wav_file:
        assert wav_file.getframerate() == 22050  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_generate_transcodes_wav_to_requested_mp3(monkeypatch, tmp_path):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5, "temp_dir": str(tmp_path)})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    wav_bytes = _make_reference_wav(3.5)
    converted_bytes = b"ID3-mock-mp3"

    async def _fake_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    async def _fake_convert_format(input_path, output_path, target_format, **kwargs):  # noqa: ARG001
        output_path.with_suffix(f".{target_format}").write_bytes(converted_bytes)
        return True

    def _fake_client_factory(*, timeout: float):
        return _FakeClient(
            {},
            httpx.Response(
                200,
                content=wav_bytes,
                headers={
                    "X-OmniVoice-Audio-Format": "wav",
                    "X-OmniVoice-Sample-Rate": "24000",
                    "X-OmniVoice-Channels": "1",
                },
            ),
        )

    monkeypatch.setattr(asyncio, "to_thread", _fake_to_thread)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.AudioConverter.convert_format",
        _fake_convert_format,
        raising=True,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )

    request = TTSRequest(
        text="convert me",
        voice="auto",
        format=AudioFormat.MP3,
        stream=False,
    )

    response = await adapter.generate(request)

    assert response.format == AudioFormat.MP3
    assert response.audio_data == converted_bytes


@pytest.mark.asyncio
async def test_omnivoice_sidecar_error_sanitizes_response_text(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    warnings: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_warning(*args, **kwargs):
        warnings.append((args, kwargs))

    def _fake_client_factory(*, timeout: float):
        return _FakeClient(
            {},
            httpx.Response(
                500,
                text="Traceback: /Users/private/omnivoice_sidecar.py\nRuntimeError: boom",
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        _fake_client_factory,
        raising=True,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.logger.warning",
        _fake_warning,
        raising=True,
    )

    request = TTSRequest(
        text="fail please",
        voice="auto",
        format=AudioFormat.WAV,
        stream=False,
    )

    with pytest.raises(TTSGenerationError) as exc_info:
        await adapter.generate(request)

    assert exc_info.value.details["response_text"] == (
        "OmniVoice sidecar reported an internal error; see server logs."
    )
    assert warnings


@pytest.mark.asyncio
async def test_omnivoice_structured_sidecar_errors_map_to_typed_exceptions(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    response = httpx.Response(
        503,
        json={
            "error": {
                "code": "MODEL_NOT_AVAILABLE",
                "message": "Model weights are not installed",
                "retryable": False,
            }
        },
        headers={"content-type": "application/json"},
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient({}, response),
        raising=True,
    )

    with pytest.raises(TTSProviderNotConfiguredError) as exc_info:
        await adapter.generate(
            TTSRequest(
                text="fail please",
                voice="auto",
                format=AudioFormat.WAV,
                stream=False,
            )
        )

    assert exc_info.value.error_code == "MODEL_NOT_AVAILABLE"  # nosec B101
    assert exc_info.value.details["sidecar_error_message"] == "Model weights are not installed"  # nosec B101


@pytest.mark.asyncio
async def test_omnivoice_structured_sidecar_error_message_redacts_sensitive_details(monkeypatch):
    adapter = OmniVoiceAdapter({"sample_rate": 24000, "timeout": 5})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter.set_supervisor(_FakeSupervisor())

    response = httpx.Response(
        400,
        json={
            "error": {
                "code": "INVALID_GENERATION_PARAMETER",
                "message": "local path /secret/model is missing",
                "retryable": False,
            }
        },
        headers={"content-type": "application/json"},
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.omnivoice_adapter.create_sidecar_async_client",
        lambda *, timeout: _FakeClient({}, response),
        raising=True,
    )

    with pytest.raises(TTSValidationError) as exc_info:
        await adapter.generate(
            TTSRequest(
                text="fail please",
                voice="auto",
                format=AudioFormat.WAV,
                stream=False,
            )
        )

    assert exc_info.value.error_code == "INVALID_GENERATION_PARAMETER"  # nosec B101
    assert exc_info.value.details["sidecar_error_message"] == "local path [redacted-path] is missing"  # nosec B101
    assert "secret" not in str(exc_info.value.details)  # nosec B101
