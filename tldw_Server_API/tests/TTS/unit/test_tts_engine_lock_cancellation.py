"""A cancelled request keeps a local TTS engine until its thread call returns (TASK-13856).

asyncio.to_thread cannot stop a thread, so an adapter that guards its engine with a lock must not
hand the engine to the next request while a cancelled request's call still runs. Starlette cancels
a disconnected request through an anyio cancel scope, which re-cancels on every await, so each
site is checked with a plain task cancel and with an anyio scope.
"""

from __future__ import annotations

import asyncio
import gc
import platform
import sys
import threading
import types
from collections.abc import Awaitable, Callable

import anyio
import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import utils as tts_utils
from tldw_Server_API.app.core.TTS.adapters import supertonic2_adapter, supertonic_adapter
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest

pytestmark = pytest.mark.unit

CANCEL_MODES = pytest.mark.parametrize("via_anyio_scope", [False, True], ids=["task-cancel", "anyio-scope"])


@pytest.mark.asyncio
async def test_engine_failure_completed_before_cancel_unwinds_is_retrieved(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed call can finish after cancellation but before the holder's finally block."""
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    unhandled: list[dict] = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))
    failed_call = loop.create_future()
    pending_calls = [failed_call]
    monkeypatch.setattr(tts_utils, "run_tts_blocking_call", lambda *_args: pending_calls.pop())
    lock = asyncio.Lock()

    async def request() -> None:
        """Hold the engine lock while the controlled call is pending."""
        async with tts_utils.hold_tts_engine(lock) as run:
            await run(lambda: None)

    caller = asyncio.create_task(request())
    try:
        await asyncio.sleep(0)
        assert lock.locked()
        caller.cancel()
        failed_call.set_exception(RuntimeError("raw-engine-race-secret"))
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert not lock.locked()
        caller = None
        failed_call = None
        await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        if caller is not None:
            caller.cancel()
            await asyncio.gather(caller, return_exceptions=True)
        if failed_call is not None:
            failed_call.cancel()
            if not failed_call.cancelled():
                failed_call.exception()
        loop.set_exception_handler(previous_handler)

    assert unhandled == []


class _Gate:
    """Engine calls record that they started, then block until released, so a caller can be cancelled mid-call."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.release = threading.Event()

    def enter(self, name: str) -> None:
        self.started.append(name)
        if not self.release.wait(5):
            raise RuntimeError("the test never released the engine call")


async def _until(condition: Callable[[], object], what: str) -> None:
    """Poll ``condition``; fail after 5 s rather than hang the run."""
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    pytest.fail(f"timed out waiting for {what}")


def _queued_on(lock: asyncio.Lock) -> bool:
    """Whether a caller is queued on ``lock``: asyncio.Lock keeps each queued acquire's future in _waiters."""
    return any(not waiter.done() for waiter in lock._waiters or ())


def _model_load_lock() -> asyncio.Lock:
    """The one model-load lock (tts_model_load_lock) held on this test's loop."""
    loop = asyncio.get_running_loop()
    (lock,) = [lock for (owner, _provider, _model), lock in tts_utils._MODEL_LOAD_LOCKS.items() if owner is loop]
    return lock


async def _assert_cancelled_call_keeps_the_engine(
    call: Callable[[], Awaitable[object]],
    gate: _Gate,
    *,
    lock: Callable[[], asyncio.Lock],
    via_anyio_scope: bool,
) -> None:
    """Cancel one call mid-engine-call while a second waits; the second must not start until the first returns.

    Checked by state, not by elapsed time (TASK-13893): once the cancel has unwound, the second call must
    end up queued on ``lock`` (the lock the first call holds), not running its own engine call.
    """
    scopes: list[anyio.CancelScope] = []

    async def _first() -> None:
        if not via_anyio_scope:
            await call()
            return
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            await call()

    first = asyncio.create_task(_first())
    try:
        await _until(lambda: gate.started, "the first call to reach the engine")
        held = lock()
        # Ready callbacks run in FIFO order, so the second call takes its first step before the cancel lands.
        second = asyncio.create_task(call())
        if via_anyio_scope:
            scopes[0].cancel()
        else:
            first.cancel()
        await asyncio.wait({first}, timeout=5)
        assert first.done(), "the cancelled call never unwound"
        await _until(lambda: _queued_on(held) or len(gate.started) > 1, "the second call to queue on the lock")
        # The cancelled call's engine thread still runs, so the lock is still held and the second call queued on it.
        assert len(gate.started) == 1
        assert _queued_on(held)
    finally:
        gate.release.set()
    # Bounded waits: a lock-leak regression must fail here, not hang the run until pytest-timeout kills it (Review M1).
    await asyncio.wait_for(second, 5)
    assert len(gate.started) == 2
    if via_anyio_scope:
        await asyncio.wait_for(first, 5)
    else:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 5)


_WAV_HEADER = b"RIFF\x24\x00\x00\x00WAVEfmt "


def _pocket_adapter(gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters.pocket_tts_adapter import PocketTTSOnnxAdapter

    class _Engine:
        def generate(self, text, voice, max_frames=500):
            gate.enter("generate")
            return np.zeros(240, dtype=np.float32)

        def stream(self, text, voice, **_kwargs):
            gate.enter("stream")
            yield np.zeros(240, dtype=np.float32)

    adapter = PocketTTSOnnxAdapter({})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter._engine = _Engine()
    return adapter


def _pocket_request(*, stream: bool) -> TTSRequest:
    return TTSRequest(
        text="hello",
        voice="clone",
        format=AudioFormat.PCM,
        stream=stream,
        voice_reference=_WAV_HEADER,
        extra_params={"validate_reference": False, "convert_reference": False},
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_pocket_tts_generate_keeps_the_engine_until_its_call_returns(via_anyio_scope):
    gate = _Gate()
    adapter = _pocket_adapter(gate)

    async def call():
        return await adapter.generate(_pocket_request(stream=False))

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: adapter._engine_lock, via_anyio_scope=via_anyio_scope
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_pocket_tts_stream_keeps_the_engine_until_its_call_returns(via_anyio_scope):
    gate = _Gate()
    adapter = _pocket_adapter(gate)

    async def call():
        response = await adapter.generate(_pocket_request(stream=True))
        return [chunk async for chunk in response.audio_stream]

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: adapter._engine_lock, via_anyio_scope=via_anyio_scope
    )


def _luxtts_adapter(gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters.luxtts_adapter import LuxTTSAdapter

    class _Engine:
        def encode_prompt(self, prompt_audio, duration=5, rms=0.001):
            return {"prompt_tokens": [1]}

        def generate_speech(self, text, encode_dict, **_kwargs):
            # The lock spans encode_prompt and generate_speech, so this is the holder's last call.
            gate.enter("generate_speech")
            return np.zeros((1, 3200), dtype=np.float32)

    adapter = LuxTTSAdapter({"validate_reference": False, "convert_reference": False})
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter._engine = _Engine()
    return adapter


@pytest.mark.asyncio
@CANCEL_MODES
async def test_luxtts_keeps_the_engine_until_its_call_returns(via_anyio_scope):
    gate = _Gate()
    adapter = _luxtts_adapter(gate)

    async def call():
        return await adapter.generate(
            TTSRequest(text="hello", format=AudioFormat.PCM, voice_reference=_WAV_HEADER, stream=False)
        )

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: adapter._engine_lock, via_anyio_scope=via_anyio_scope
    )


def _supertonic_adapter(monkeypatch, tmp_path, gate: _Gate, *, version: int, gate_load: bool = False):
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir(exist_ok=True)
    (voices_dir / "M1.json").write_text("{}")

    def _engine(*_args):
        gate.enter("synthesize")
        return np.zeros((1, 2400), dtype=np.float32), np.array([0.1])

    def _load_text_to_speech(_onnx_dir, _use_gpu=False):
        if gate_load:
            gate.enter("load")
        return _engine

    vendor = types.SimpleNamespace(
        load_text_to_speech=_load_text_to_speech,
        load_voice_style=lambda _paths, _verbose=False: {"style": "dummy"},
    )
    if version == 1:
        adapter_cls = supertonic_adapter.SupertonicOnnxAdapter
        module_name, voice = "tldw_Server_API.app.core.TTS.vendors.supertonic", "supertonic_m1"
    else:
        adapter_cls = supertonic2_adapter.Supertonic2OnnxAdapter
        module_name, voice = "tldw_Server_API.app.core.TTS.vendors.supertonic2", "supertonic2_m1"
    monkeypatch.setitem(sys.modules, module_name, vendor)
    adapter = adapter_cls(
        {
            "model_path": str(onnx_dir),
            "extra_params": {
                "voice_styles_dir": str(voices_dir),
                "default_voice": voice,
                "voice_files": {voice: "M1.json"},
            },
        }
    )
    return adapter, voice


@pytest.mark.asyncio
@CANCEL_MODES
@pytest.mark.parametrize("version", [1, 2], ids=["supertonic", "supertonic2"])
async def test_supertonic_keeps_the_engine_until_its_call_returns(monkeypatch, tmp_path, version, via_anyio_scope):
    gate = _Gate()
    adapter, voice = _supertonic_adapter(monkeypatch, tmp_path, gate, version=version)

    async def call():
        # WAV, not PCM: Supertonic accepts only MP3 and WAV, and MP3 needs PyAV.
        return await adapter.generate(TTSRequest(text="hello", voice=voice, format=AudioFormat.WAV, stream=False))

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: adapter._engine_lock, via_anyio_scope=via_anyio_scope
    )


def _omnivoice_runtime(monkeypatch, tmp_path, gate: _Gate, *, gate_load: bool):
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_runtime import OmniVoiceRuntime

    class _OmniVoice:
        @classmethod
        def from_pretrained(cls, _model_path, **_kwargs):
            if gate_load:
                gate.enter("load")
            return cls()

        def generate(self, **_kwargs):
            if not gate_load:
                gate.enter("generate")
            return np.zeros(2400, dtype=np.float32)

    monkeypatch.setitem(sys.modules, "omnivoice", types.SimpleNamespace(OmniVoice=_OmniVoice))
    (tmp_path / "model").mkdir()
    return OmniVoiceRuntime({"model_path": str(tmp_path / "model")})


@pytest.mark.asyncio
@CANCEL_MODES
async def test_omnivoice_runtime_synthesis_keeps_the_model_until_its_call_returns(monkeypatch, tmp_path, via_anyio_scope):
    from tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_protocol import OmniVoiceSynthesizeRequest

    gate = _Gate()
    runtime = _omnivoice_runtime(monkeypatch, tmp_path, gate, gate_load=False)

    async def call():
        return await runtime.synthesize(OmniVoiceSynthesizeRequest(text="hello", mode="auto", language_id="en"))

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: runtime._generate_lock, via_anyio_scope=via_anyio_scope
    )


def _vibevoice_adapter(monkeypatch, gate: _Gate):
    import contextlib

    from tldw_Server_API.app.core.TTS.adapters import vibevoice_adapter as vibevoice_mod

    class _Tensor:
        def cpu(self):
            return self

        def numpy(self):
            return np.zeros(2400, dtype=np.float32)

    class _Model:
        def set_ddpm_inference_steps(self, *, num_steps):
            pass

        def generate(self, **_kwargs):
            gate.enter("generate")
            return types.SimpleNamespace(speech_outputs=[_Tensor()])

    class _Processor:
        tokenizer = object()

        def __call__(self, **_kwargs):
            return {}

    fake_torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, is_tensor=lambda _value: False)
    monkeypatch.setattr(vibevoice_mod, "_get_torch", lambda **_kwargs: fake_torch)
    adapter = vibevoice_mod.VibeVoiceAdapter({"device": "cpu"})
    adapter.model = _Model()
    adapter.processor = _Processor()
    return adapter


@pytest.mark.asyncio
@CANCEL_MODES
async def test_vibevoice_keeps_the_model_until_its_call_returns(monkeypatch, via_anyio_scope):
    """A cancelled generate must keep a second generate from running on the model until the first thread returns.

    The variant reload path (`_ensure_model_variant`) is not exercised here; it is covered only
    because it shares `_model_state_lock` with generate.
    """
    gate = _Gate()
    adapter = _vibevoice_adapter(monkeypatch, gate)

    async def call():
        request = TTSRequest(text="Speaker 1: hello", format=AudioFormat.PCM, stream=True)
        return [chunk async for chunk in adapter._stream_audio_vibevoice(request, "speaker_1", 1)]

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: adapter._model_state_lock, via_anyio_scope=via_anyio_scope
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_omnivoice_runtime_load_keeps_the_lock_until_the_load_returns(monkeypatch, tmp_path, via_anyio_scope):
    gate = _Gate()
    runtime = _omnivoice_runtime(monkeypatch, tmp_path, gate, gate_load=True)

    await _assert_cancelled_call_keeps_the_engine(
        runtime.load, gate, lock=lambda: runtime._load_lock, via_anyio_scope=via_anyio_scope
    )


def _echo_adapter(gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter import EchoTTSAdapter

    def load_model_from_hf(**_kwargs):
        gate.enter("load_model_from_hf")
        return object()

    adapter = EchoTTSAdapter({})
    adapter.device = "cuda"  # initialize() resolves it; these tests skip initialize()
    adapter._echo_modules_loaded = True
    adapter._echo_inference = types.SimpleNamespace(
        load_model_from_hf=load_model_from_hf,
        load_fish_ae_from_hf=lambda **_kwargs: object(),
        load_pca_state_from_hf=lambda **_kwargs: object(),
    )
    adapter._import_torch = lambda: types.SimpleNamespace(bfloat16="bf16", float16="f16", float32="f32")
    return adapter


def _kitten_adapter(monkeypatch, gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters import kitten_tts_adapter as kitten_mod

    def kitten_runtime(assets):
        gate.enter("KittenRuntime")
        return types.SimpleNamespace(sample_rate=24000)

    monkeypatch.setattr(kitten_mod, "resolve_model_revision", lambda _model, revision: revision)
    monkeypatch.setattr(kitten_mod, "download_model_assets", lambda model, **_kwargs: types.SimpleNamespace(repo_id=model))
    monkeypatch.setattr(kitten_mod, "KittenRuntime", kitten_runtime)
    return kitten_mod.KittenTTSAdapter({})


def _qwen3_pipeline_adapter(gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter

    def build_pipeline(_model_id):
        gate.enter("build_pipeline")
        return object()

    adapter = Qwen3TTSAdapter({})
    adapter._pipeline_builders = [("fake", build_pipeline)]
    return adapter


async def _qwen3_mlx_runtime(monkeypatch, gate: _Gate):
    from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter

    def load_model(_model_id):
        gate.enter("load_model")
        return object()

    utils_module = types.ModuleType("mlx_audio.tts.utils")
    utils_module.load_model = load_model
    monkeypatch.setitem(sys.modules, "mlx_audio", types.ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts", types.ModuleType("mlx_audio.tts"))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.utils", utils_module)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    adapter = Qwen3TTSAdapter({"runtime": "mlx", "device": "mps"})
    await adapter.ensure_initialized()
    return adapter._get_runtime()


@pytest.mark.asyncio
@CANCEL_MODES
async def test_qwen3_mlx_generation_keeps_model_until_worker_returns(monkeypatch, via_anyio_scope):
    gate = _Gate()
    runtime = await _qwen3_mlx_runtime(monkeypatch, gate)
    runtime._model = object()
    runtime._model_id = runtime._resolve_backend_model_id("auto")

    def generate(model, **kwargs):
        gate.enter("mlx")
        return np.zeros(128, dtype=np.int16), 24000

    monkeypatch.setattr(runtime, "_run_generation", generate)

    async def call():
        request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=False)
        return await runtime.generate(request, "auto", "custom_voice")

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: tts_utils.tts_generation_lock(runtime._model), via_anyio_scope=via_anyio_scope,
    )


@pytest.mark.asyncio
@CANCEL_MODES
@pytest.mark.parametrize("fallback", [False, True], ids=["pipeline", "module"])
async def test_qwen3_generation_locks_actual_backend_across_aliases(fallback, via_anyio_scope):
    from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter

    gate = _Gate()

    def generate(text, **kwargs):
        gate.enter("generate")
        return np.zeros(128, dtype=np.int16)

    owner = types.SimpleNamespace(generate_custom_voice=generate)
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    adapter._backend_module = owner if fallback else None
    adapter._pipeline_builders = [("unused", lambda _: pytest.fail("expected cached pipeline"))]
    models = (adapter.MODEL_CUSTOMVOICE_06B, adapter.MODEL_CUSTOMVOICE_17B)
    adapter._pipelines = {key: object() if fallback else owner for key in models}
    aliases = iter(models)

    async def call():
        request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=False)
        return await adapter._generate_pcm_for_text(request, next(aliases), request.text)

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: tts_utils.tts_generation_lock(owner), via_anyio_scope=via_anyio_scope,
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_qwen3_mlx_model_load_keeps_the_lock_until_the_load_returns(monkeypatch, via_anyio_scope):
    gate = _Gate()
    runtime = await _qwen3_mlx_runtime(monkeypatch, gate)

    async def call():
        return await runtime._get_model("auto")

    await _assert_cancelled_call_keeps_the_engine(call, gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope)


@pytest.mark.asyncio
@CANCEL_MODES
async def test_qwen3_pipeline_load_keeps_the_lock_until_the_load_returns(via_anyio_scope):
    gate = _Gate()
    adapter = _qwen3_pipeline_adapter(gate)

    async def call():
        return await adapter._get_pipeline("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")

    await _assert_cancelled_call_keeps_the_engine(call, gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope)


@pytest.mark.asyncio
@CANCEL_MODES
async def test_echo_tts_model_load_keeps_the_lock_until_the_load_returns(via_anyio_scope):
    gate = _Gate()
    adapter = _echo_adapter(gate)

    await _assert_cancelled_call_keeps_the_engine(
        adapter._ensure_models_loaded, gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_kitten_tts_runtime_load_keeps_the_lock_until_the_load_returns(monkeypatch, via_anyio_scope):
    gate = _Gate()
    adapter = _kitten_adapter(monkeypatch, gate)

    async def call():
        return await adapter._load_runtime_for_model("KittenML/kitten-tts-nano-0.8")

    await _assert_cancelled_call_keeps_the_engine(call, gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope)


def _kokoro_adapter(monkeypatch, tmp_path, gate: _Gate, *, backend: str, init_timeout_sec: float | None = None):
    """A Kokoro adapter whose model load (the ONNX constructor or KModel) blocks on the gate."""
    from tldw_Server_API.app.core.TTS.adapters import kokoro_adapter as kokoro_mod

    async def _resource_manager():
        return types.SimpleNamespace(register_model=lambda **_kwargs: None)

    monkeypatch.setattr(kokoro_mod, "get_resource_manager", _resource_manager)
    # The adapter falls back to this env var; a shell that sets it would bound the "unbounded" cases.
    monkeypatch.delenv("KOKORO_INIT_TIMEOUT_SEC", raising=False)
    config: dict[str, object] = {"kokoro_device": "cpu", "kokoro_lazy_init": False}
    if init_timeout_sec is not None:
        config["kokoro_init_timeout_sec"] = init_timeout_sec
    if backend == "onnx":

        class _Kokoro:
            def __init__(self, *_args, **_kwargs):
                gate.enter("load")

        monkeypatch.setitem(
            sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=_Kokoro, EspeakConfig=lambda **_kwargs: None)
        )
        model, voices = tmp_path / "model.onnx", tmp_path / "voices.bin"
        model.touch()
        voices.touch()
        config.update(kokoro_use_onnx=True, kokoro_model_path=str(model), kokoro_voices_json=str(voices))
    else:

        class _KModel:
            def __init__(self, **_kwargs):
                gate.enter("load")

            def eval(self):
                return self

            def cpu(self):
                return self

        model_module = types.ModuleType("kokoro.model")
        model_module.KModel = _KModel
        monkeypatch.setitem(sys.modules, "kokoro", types.ModuleType("kokoro"))
        monkeypatch.setitem(sys.modules, "kokoro.model", model_module)
        monkeypatch.setattr(kokoro_mod, "safe_import_torch", lambda: types.SimpleNamespace())
        model = tmp_path / "kokoro-v1_0.pth"
        model.touch()
        (tmp_path / "config.json").write_text("{}")
        config.update(kokoro_use_onnx=False, kokoro_model_path=str(model))
    return kokoro_mod.KokoroAdapter(config)


# ensure_initialized() is the production entry (the registry and generate()); initialize() is what it runs.
_KOKORO_ENTRIES = pytest.mark.parametrize("entry", ["ensure_initialized", "initialize", "_ensure_model_loaded"])


@pytest.mark.asyncio
@CANCEL_MODES
@_KOKORO_ENTRIES
@pytest.mark.parametrize(
    ("backend", "init_timeout_sec"),
    [("onnx", None), ("pytorch", None), ("pytorch", 30.0)],
    ids=["onnx", "pytorch-unbounded", "pytorch-bounded"],
)
async def test_kokoro_model_load_keeps_the_lock_until_the_load_returns(
    monkeypatch, tmp_path, backend, init_timeout_sec, entry, via_anyio_scope
):
    """A cancelled Kokoro load keeps the next load waiting for its thread.

    "pytorch-bounded" cancels the caller while it waits inside init_timeout_sec.
    """
    gate = _Gate()
    adapter = _kokoro_adapter(monkeypatch, tmp_path, gate, backend=backend, init_timeout_sec=init_timeout_sec)

    await _assert_cancelled_call_keeps_the_engine(
        getattr(adapter, entry), gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope
    )


@pytest.mark.asyncio
@_KOKORO_ENTRIES
async def test_kokoro_load_past_init_timeout_keeps_the_lock_until_the_load_returns(monkeypatch, tmp_path, entry):
    """init_timeout_sec bounds each caller's wait; the lock stays with the load until its thread returns."""
    gate = _Gate()
    adapter = _kokoro_adapter(monkeypatch, tmp_path, gate, backend="pytorch", init_timeout_sec=0.1)
    call = getattr(adapter, entry)
    try:
        # The first load outlasts the timeout; its thread keeps running.
        assert await asyncio.wait_for(call(), 5) is False
        # The next caller waits behind that thread, up to its own timeout, and starts no load.
        assert await asyncio.wait_for(call(), 5) is False
        assert gate.started == ["load"]
    finally:
        gate.release.set()
    # Only the stuck load had to outlast the bound; give the reload room on a slow runner.
    adapter.init_timeout_sec = 5.0
    # The timed-out load's model was discarded, so once its thread returns the next caller loads again.
    assert await asyncio.wait_for(call(), 5) is True
    assert gate.started == ["load", "load"]


@pytest.mark.asyncio
async def test_kokoro_onnx_load_honours_init_timeout_sec(monkeypatch, tmp_path):
    """init_timeout_sec bounds an ONNX load's caller as it does a PyTorch one: a hung constructor returns False."""
    gate = _Gate()
    adapter = _kokoro_adapter(monkeypatch, tmp_path, gate, backend="onnx", init_timeout_sec=0.1)
    try:
        assert await asyncio.wait_for(adapter._ensure_model_loaded(), 2) is False
        assert gate.started == ["load"]
    finally:
        gate.release.set()


@pytest.mark.asyncio
async def test_kokoro_load_timeout_error_is_not_reported_as_the_bound(monkeypatch, tmp_path):
    """A TimeoutError raised by the load itself (a hub download, say) propagates; only the bound's expiry returns False."""
    adapter = _kokoro_adapter(monkeypatch, tmp_path, _Gate(), backend="pytorch", init_timeout_sec=30.0)

    class _TimingOutKModel:
        def __init__(self, **_kwargs):
            raise TimeoutError("hub download timed out")

    monkeypatch.setattr(sys.modules["kokoro.model"], "KModel", _TimingOutKModel)
    with pytest.raises(TimeoutError, match="hub download"):
        await asyncio.wait_for(adapter._ensure_model_loaded(), 5)


@pytest.mark.asyncio
async def test_kokoro_failed_pytorch_load_is_not_retried_on_the_event_loop(monkeypatch, tmp_path):
    """A KModel load that fails on its worker thread is not run again on the event loop."""
    loop_thread = threading.get_ident()
    attempts = []

    class _FailingKModel:
        def __init__(self, **_kwargs):
            attempts.append(threading.get_ident())
            raise RuntimeError("corrupt checkpoint")

    adapter = _kokoro_adapter(monkeypatch, tmp_path, _Gate(), backend="pytorch")
    monkeypatch.setattr(sys.modules["kokoro.model"], "KModel", _FailingKModel)
    with pytest.raises(RuntimeError, match="corrupt checkpoint"):
        await asyncio.wait_for(adapter._ensure_model_loaded(), 5)
    assert len(attempts) == 1
    assert loop_thread not in attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("kokoro_package", [True, False], ids=["kmodel", "generic-torch"])
async def test_kokoro_pytorch_load_runs_off_the_event_loop(monkeypatch, tmp_path, kokoro_package):
    """The whole PyTorch load runs on the worker thread: KModel with its device move, or the generic torch.jit.load."""
    from tldw_Server_API.app.core.TTS.adapters import kokoro_adapter as kokoro_mod

    loop_thread = threading.get_ident()
    threads = []

    class _Model:
        def __init__(self, **_kwargs):
            threads.append(threading.get_ident())

        def eval(self):
            threads.append(threading.get_ident())
            return self

        def cpu(self):
            threads.append(threading.get_ident())
            return self

    adapter = _kokoro_adapter(monkeypatch, tmp_path, _Gate(), backend="pytorch")
    if kokoro_package:
        monkeypatch.setattr(sys.modules["kokoro.model"], "KModel", _Model)
    else:
        monkeypatch.setitem(sys.modules, "kokoro.model", None)  # `from kokoro.model import KModel` raises ImportError
        jit = types.SimpleNamespace(load=lambda *_args, **_kwargs: _Model())
        monkeypatch.setattr(kokoro_mod, "safe_import_torch", lambda: types.SimpleNamespace(jit=jit))
    assert await asyncio.wait_for(adapter._ensure_model_loaded(), 5) is True
    assert threads and loop_thread not in threads


@pytest.mark.asyncio
async def test_kokoro_close_releases_the_pytorch_model(monkeypatch, tmp_path):
    """close() drops the PyTorch model and pipelines, so the next ensure_initialized() loads the model again."""
    gate = _Gate()
    gate.release.set()
    adapter = _kokoro_adapter(monkeypatch, tmp_path, gate, backend="pytorch")
    assert await adapter.ensure_initialized()
    adapter.kokoro_pt_pipelines["a"] = object()

    await adapter.close()

    assert (adapter.kokoro_pt_model, adapter.kokoro_pt_pipelines) == (None, {})
    assert await adapter.ensure_initialized()
    assert gate.started == ["load", "load"]


# TASK-13893: the load lock is shared by every adapter instance that loads the same model, so a load on a
# new instance (a request-owned override adapter, a re-registration, a registry retry) waits for another
# instance's load thread, even one whose caller was cancelled. Each factory returns a call that builds a
# NEW adapter for the same model and runs its load.


def _gated_engine_class(gate: _Gate):
    class _Engine:
        SAMPLE_RATE = 24000

        def __init__(self, *_args, **_kwargs):
            gate.enter("load")

    return _Engine


def _new_kokoro_load(monkeypatch, tmp_path, gate, backend):
    return lambda: _kokoro_adapter(monkeypatch, tmp_path, gate, backend=backend).ensure_initialized()


def _new_echo_load(monkeypatch, tmp_path, gate):
    return lambda: _echo_adapter(gate)._ensure_models_loaded()


def _new_kitten_load(monkeypatch, tmp_path, gate):
    return lambda: _kitten_adapter(monkeypatch, gate)._load_runtime_for_model("KittenML/kitten-tts-nano-0.8")


def _new_qwen3_pipeline_load(monkeypatch, tmp_path, gate):
    return lambda: _qwen3_pipeline_adapter(gate)._get_pipeline("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")


def _new_qwen3_mlx_load(monkeypatch, tmp_path, gate):
    async def call():
        return await (await _qwen3_mlx_runtime(monkeypatch, gate))._get_model("auto")

    return call


def _new_luxtts_load(monkeypatch, tmp_path, gate):
    from tldw_Server_API.app.core.TTS.adapters.luxtts_adapter import LuxTTSAdapter

    monkeypatch.setattr(LuxTTSAdapter, "_load_engine_class", lambda _self: _gated_engine_class(gate))
    return lambda: LuxTTSAdapter({}).ensure_initialized()


def _new_pocket_load(monkeypatch, tmp_path, gate):
    from tldw_Server_API.app.core.TTS.adapters.pocket_tts_adapter import PocketTTSOnnxAdapter

    monkeypatch.setattr(PocketTTSOnnxAdapter, "_validate_assets", lambda _self: None)
    monkeypatch.setattr(PocketTTSOnnxAdapter, "_load_engine_class", lambda _self: _gated_engine_class(gate))
    return lambda: PocketTTSOnnxAdapter({}).ensure_initialized()


def _new_neutts_load(monkeypatch, tmp_path, gate):
    from tldw_Server_API.app.core.TTS.adapters.neutts_adapter import NeuTTSAdapter

    def load_engine(_self):
        gate.enter("load")
        return types.SimpleNamespace(_is_quantized_model=False)

    monkeypatch.setattr(NeuTTSAdapter, "_load_engine", load_engine)
    return lambda: NeuTTSAdapter({}).ensure_initialized()


@pytest.mark.asyncio
@CANCEL_MODES
@pytest.mark.parametrize("first_stream", [False, True], ids=["buffered", "stream"])
@pytest.mark.parametrize("second_stream", [False, True], ids=["to-buffered", "to-stream"])
async def test_index_tts_generation_keeps_engine_until_worker_returns(first_stream, second_stream, via_anyio_scope):
    """A second adapter sharing the same engine must wait even after disconnect."""
    from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter

    gate = _Gate()

    def infer(speaker, text, output, *, stream_return, **kwargs):
        gate.enter("stream" if stream_return else "buffered")
        samples = np.zeros(128, dtype=np.int16)
        return iter([samples]) if stream_return else (22050, samples)

    engine = types.SimpleNamespace(infer=infer)
    modes = iter([first_stream, second_stream])

    async def call():
        adapter = IndexTTS2Adapter({})
        adapter._initialized = True
        adapter._engine = engine
        request = TTSRequest(
            text="Read a sentence", voice="demo", format=AudioFormat.WAV,
            voice_reference=_WAV_HEADER, stream=next(modes),
        )
        response = await adapter.generate(request)
        if request.stream:
            return b"".join([chunk async for chunk in response.audio_stream])
        return response.audio_data

    await _assert_cancelled_call_keeps_the_engine(
        call, gate, lock=lambda: tts_utils.tts_generation_lock(engine), via_anyio_scope=via_anyio_scope,
    )


@pytest.mark.asyncio
@CANCEL_MODES
async def test_index_tts_late_pull_failure_after_disconnect_is_observed(monkeypatch, via_anyio_scope):
    """A late next() error cannot escape the disconnected request or strand the next stream."""
    from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter

    gate = _Gate()
    adapter = IndexTTS2Adapter({})
    adapter._initialized = True

    def infer(*args, **kwargs):
        yield np.zeros(64, dtype=np.int16)
        gate.enter("second pull")
        if len(gate.started) == 1:
            raise RuntimeError("late worker failure")

    adapter._engine = types.SimpleNamespace(infer=infer)
    monkeypatch.setattr(adapter, "_convert_stream_chunk", lambda *args: b"pcm")

    async def call():
        response = await adapter.generate(TTSRequest(
            text="Read", voice="demo", format=AudioFormat.WAV, voice_reference=_WAV_HEADER, stream=True,
        ))
        async for _ in response.audio_stream:
            pass

    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    errors = []
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    try:
        await _assert_cancelled_call_keeps_the_engine(
            call, gate, lock=lambda: tts_utils.tts_generation_lock(adapter._engine),
            via_anyio_scope=via_anyio_scope,
        )
        gc.collect()
        await asyncio.sleep(0)
        assert not errors
    finally:
        loop.set_exception_handler(previous)


def _new_index_tts_load(monkeypatch, tmp_path, gate):
    from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter

    def create_engine(_self):
        gate.enter("load")
        return object()

    (tmp_path / "config.yaml").write_text("{}")
    monkeypatch.setattr(IndexTTS2Adapter, "_create_engine", create_engine)
    config = {"index_tts_model_dir": str(tmp_path), "index_tts_cfg_path": str(tmp_path / "config.yaml")}
    return lambda: IndexTTS2Adapter(config).ensure_initialized()


def _new_supertonic_load(monkeypatch, tmp_path, gate, version):
    def call():
        adapter, _voice = _supertonic_adapter(monkeypatch, tmp_path, gate, version=version, gate_load=True)
        return adapter.ensure_initialized()

    return call


def _stub_cold_start(monkeypatch, stage, on_load, registrations):
    """Use real initialization and registration, gating only the selected native operation."""
    from tldw_Server_API.app.core.TTS.adapters import dia_adapter, higgs_adapter

    loop_thread = threading.get_ident()

    def register_model(**kwargs):
        assert threading.get_ident() == loop_thread
        registrations.append(kwargs)

    async def manager():
        return types.SimpleNamespace(
            memory_monitor=types.SimpleNamespace(is_memory_critical=lambda: False),
            register_model=register_model,
        )

    if stage.startswith("dia"):
        module = dia_adapter
        adapter_cls = module.DiaAdapter
        device = "cpu"

        def processor(path, **kwargs):
            if stage == "dia-processor":
                on_load(path)
            return object()

        def weights(path, **kwargs):
            if stage == "dia-weights":
                on_load(path)
            model = types.SimpleNamespace(to=lambda device: model, eval=lambda: None)
            return model

        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
            AutoProcessor=types.SimpleNamespace(from_pretrained=processor),
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=weights),
        ))
    else:
        module = higgs_adapter
        adapter_cls = module.HiggsAdapter
        device = "mps" if stage == "higgs-mps-tokenizer" else "cpu"

        def engine(model_name_or_path, **kwargs):
            if stage == "higgs-engine":
                on_load(model_name_or_path)
            return types.SimpleNamespace(audio_num_codebooks=4)

        def tokenizer(path, *, device):
            assert device == "cpu"
            on_load(path)
            return types.SimpleNamespace(tps=25, sampling_rate=24000)

        monkeypatch.setitem(sys.modules, "boson_multimodal.serve.serve_engine",
                            types.SimpleNamespace(HiggsAudioServeEngine=engine))
        monkeypatch.setitem(sys.modules, "boson_multimodal.audio_processing.higgs_audio_tokenizer",
                            types.SimpleNamespace(load_higgs_audio_tokenizer=tokenizer))

    monkeypatch.setattr(module, "get_resource_manager", manager)
    monkeypatch.setattr(module, "_get_torch", lambda **kwargs: object())
    monkeypatch.setattr(module, "_torch_cuda_available", lambda **kwargs: False)
    provider = stage.split("-")[0]

    def create(path):
        return adapter_cls({
            f"{provider}_model_path": str(path), f"{provider}_device": device,
            f"{provider}_auto_download": False, "higgs_tokenizer_path": str(path),
        })

    return create


def _new_cold_start(monkeypatch, tmp_path, gate, stage):
    registrations = []
    adapters = []
    create = _stub_cold_start(monkeypatch, stage, gate.enter, registrations)

    async def call():
        adapter = create(tmp_path)
        adapters.append(adapter)
        assert await adapter.ensure_initialized()
        abandoned, current = adapters
        assert abandoned.model is None and getattr(abandoned, "processor", None) is None
        assert getattr(abandoned, "serve_engine", None) is None
        assert not abandoned._initialized
        assert len(registrations) == 1
        assert registrations[0]["model_instance"] is getattr(current, "serve_engine", current.model)
        if stage == "higgs-mps-tokenizer":
            assert current.serve_engine.hamming_window_len == 7680

    return call


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dia-processor", "dia-weights", "higgs-engine", "higgs-mps-tokenizer"])
async def test_cold_start_leaves_loop_and_other_models_free(monkeypatch, tmp_path, stage):
    loop_thread = threading.get_ident()
    threads = []
    gate = _Gate()

    def load(path):
        threads.append(threading.get_ident())
        if path == str(tmp_path) and threads[-1] != loop_thread:
            gate.enter(path)

    other = tmp_path / "other"
    other.mkdir()
    create = _stub_cold_start(monkeypatch, stage, load, [])
    first = asyncio.create_task(create(tmp_path).ensure_initialized())
    try:
        await _until(lambda: gate.started or first.done(), "the first native load")
        assert threads and loop_thread not in threads
        assert await asyncio.wait_for(create(other).ensure_initialized(), 2)
        assert len(threads) == 2 and loop_thread not in threads
        assert not first.done()
    finally:
        gate.release.set()
        assert await asyncio.wait_for(first, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dia-weights", "higgs-engine"])
async def test_cold_start_failure_does_not_publish_partial_model(monkeypatch, tmp_path, stage):
    registrations = []
    attempts = iter([False, True])

    def fail_once(path):
        if not next(attempts):
            raise RuntimeError("load failed")

    adapter = _stub_cold_start(monkeypatch, stage, fail_once, registrations)(tmp_path)
    assert not await adapter.ensure_initialized()
    assert not registrations
    assert adapter.model is None and getattr(adapter, "processor", None) is None
    assert getattr(adapter, "serve_engine", None) is None
    assert await adapter.ensure_initialized()
    assert len(registrations) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dia-weights", "higgs-engine"])
async def test_cold_start_eviction_during_registration_keeps_adapter_unready(monkeypatch, tmp_path, stage):
    adapter = _stub_cold_start(monkeypatch, stage, lambda path: None, [])(tmp_path)

    async def evict(manager, **kwargs):
        assert not tts_utils.tts_model_load_lock(adapter.provider_key, str(tmp_path)).locked()
        await kwargs["cleanup_callback"]()

    monkeypatch.setattr(adapter, "_register_managed_model", evict)
    assert not await adapter.ensure_initialized()
    assert not adapter._initialized
    assert adapter.status is ProviderStatus.EVICTED


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dia-weights", "higgs-engine"])
async def test_cold_start_close_invalidates_pending_result(monkeypatch, tmp_path, stage):
    gate = _Gate()
    registrations = []
    adapter = _stub_cold_start(monkeypatch, stage, gate.enter, registrations)(tmp_path)
    pending = asyncio.create_task(adapter.ensure_initialized())
    try:
        await _until(lambda: gate.started, "model construction")
        await asyncio.wait_for(adapter.close(), 2)
    finally:
        gate.release.set()
    assert not await asyncio.wait_for(pending, 5)
    assert not registrations and not adapter._initialized
    assert adapter.model is None and getattr(adapter, "serve_engine", None) is None
    assert await adapter.ensure_initialized()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["dia-weights", "higgs-engine"])
async def test_cold_start_late_failure_does_not_poison_retry(monkeypatch, tmp_path, stage):
    gate = _Gate()
    registrations = []

    def load(path):
        gate.enter(path)
        if len(gate.started) == 1:
            raise RuntimeError("abandoned load")

    adapter = _stub_cold_start(monkeypatch, stage, load, registrations)(tmp_path)
    first = asyncio.create_task(adapter.ensure_initialized())
    try:
        await _until(lambda: gate.started, "model construction")
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 2)
        assert not registrations
    finally:
        gate.release.set()
    assert await asyncio.wait_for(adapter.ensure_initialized(), 5)
    assert len(registrations) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["dia", "higgs"])
async def test_cold_start_torch_preflight_off_loop(monkeypatch, provider):
    from tldw_Server_API.app.core.TTS.adapters import dia_adapter, higgs_adapter

    module, cls = (dia_adapter, dia_adapter.DiaAdapter) if provider == "dia" else (higgs_adapter, higgs_adapter.HiggsAdapter)
    adapter = cls({f"{provider}_device": "cpu"})
    threads = []

    def missing_torch(*, allow_import):
        threads.append(threading.get_ident())
        return None

    monkeypatch.setattr(module, "_get_torch", missing_torch)
    assert not await adapter.initialize()
    assert adapter.status is ProviderStatus.NOT_CONFIGURED
    assert threads and threading.get_ident() not in threads


_CHAT_FAMILIES = {
    "multi": ("mtl_tts", "ChatterboxMultilingualTTS", "multilingual"),
    "en": ("tts", "ChatterboxTTS", "standard"),
    "turbo": ("tts_turbo", "ChatterboxTurboTTS", "turbo"),
    "vc": ("vc", "ChatterboxVC", None),
}


def _stub_manager(monkeypatch, module, registrations):
    async def register_model(**kwargs):
        registrations.append(kwargs)

    async def manager():
        return types.SimpleNamespace(
            memory_monitor=types.SimpleNamespace(is_memory_critical=lambda: False),
            register_model=register_model,
        )

    monkeypatch.setattr(module, "get_resource_manager", manager)


def _chat_loader(monkeypatch, tag, enter, registrations):
    from tldw_Server_API.app.core.TTS import tts_resource_manager
    from tldw_Server_API.app.core.TTS.adapters.chatterbox_adapter import ChatterboxAdapter

    _stub_manager(monkeypatch, tts_resource_manager, registrations)
    module, name, family = _CHAT_FAMILIES[tag]

    def load(*, device):
        enter(tag)
        return types.SimpleNamespace(sr=22050, watermarker=None)

    runtime = types.SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules, f"chatterbox.{module}", types.SimpleNamespace(**{name: runtime}))

    def create():
        adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_auto_download": True})
        adapter._initialized = True
        return adapter, adapter._get_vc_model if not family else lambda: adapter._get_model("en", family)

    return create


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", _CHAT_FAMILIES)
async def test_chatterbox_concurrent_getters_share_one_registration(monkeypatch, tag):
    registrations, threads, keys = [], [], []
    from tldw_Server_API.app.core.TTS.adapters import chatterbox_adapter

    def lock(provider, key):
        keys.append(key)
        return tts_utils.tts_model_load_lock(provider, key)

    monkeypatch.setattr(chatterbox_adapter, "tts_model_load_lock", lock, raising=False)
    adapter, get = _chat_loader(monkeypatch, tag, lambda _: threads.append(threading.get_ident()), registrations)()
    a, b = await asyncio.wait_for(asyncio.gather(get(), get()), 3)
    assert len(threads) == 1 and threading.get_ident() not in threads
    assert a is b is await get()
    assert adapter.sample_rate == 22050
    assert set(keys) == {f"{tag}:{adapter.device}"}
    assert [entry["model_key"] for entry in registrations] == [keys[0]]
    await registrations[0]["cleanup_callback"]()
    assert getattr(adapter, f"model_{tag}") is None


def _vibe_files(path):
    path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "model.safetensors", "tokenizer_config.json", "vibe_encoder.pt"):
        (path / name).write_bytes(b"fixture")


def _vibe_loader(monkeypatch, root, stage, enter, registrations):
    import contextlib
    from pathlib import Path

    from tldw_Server_API.app.core.TTS.adapters import vibevoice_adapter as mod

    _stub_manager(monkeypatch, mod, registrations)
    torch = types.SimpleNamespace(no_grad=contextlib.nullcontext, is_tensor=lambda _: False,
                                  float32="float32", bfloat16="bf16")
    def get_torch(*, allow_import):
        if stage == "torch" and allow_import:
            enter("torch")
        return torch

    monkeypatch.setattr(mod, "_get_torch", get_torch)
    monkeypatch.setattr(mod, "_torch_cuda_available", lambda **kwargs: False)

    class Processor:
        tokenizer = object()

        @classmethod
        def from_pretrained(cls, path):
            assert Path(path).is_dir()
            if stage == "processor":
                enter(path)
            return cls()

        def __call__(self, **kwargs):
            return {}

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            if "quantization_config" in kwargs and stage == "fallback":
                raise ImportError("no bitsandbytes")
            if stage in ("weights", "quantized", "fallback"):
                assert ("quantization_config" in kwargs) == (stage == "quantized")
                enter(path)
            return cls()

        def eval(self):
            self.evaluated = True

        def set_ddpm_inference_steps(self, *, num_steps):
            self.steps = num_steps

        def generate(self, **kwargs):
            if stage == "warmup":
                enter("warmup")
            return types.SimpleNamespace(speech_outputs=[types.SimpleNamespace(
                cpu=lambda: types.SimpleNamespace(numpy=lambda: np.zeros(2400, dtype=np.float32))
            )])

    def snapshot(*, local_dir, **kwargs):
        enter(local_dir)
        _vibe_files(Path(local_dir))
        return local_dir

    for module, attr, obj in [
        ("vibevoice.processor.vibevoice_processor", "VibeVoiceProcessor", Processor),
        ("vibevoice.modular.modeling_vibevoice_inference", "VibeVoiceForConditionalGenerationInference", Model),
        ("transformers", "BitsAndBytesConfig", types.SimpleNamespace),
        ("huggingface_hub", "snapshot_download", snapshot),
    ]:
        monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(**{attr: obj}))

    config = {
        "vibevoice_device": "cuda" if stage in ("quantized", "fallback") else "cpu",
        "vibevoice_use_quantization": True,
        "vibevoice_enable_warmup_forward": stage == "warmup",
        "vibevoice_model_dir": str(root),
        "vibevoice_cache_dir": str(root / "cache"),
        "vibevoice_attention_type": "eager",
        "vibevoice_auto_download": True,
    }
    if stage != "snapshot":
        _vibe_files(root / "local")
        config["vibevoice_model_path"] = str(root / "local")
    return lambda **kwargs: mod.VibeVoiceAdapter({**config, **kwargs})


def _new_lazy_load(monkeypatch, tmp_path, gate, stage):
    adapters, registrations = [], []
    loop_thread = threading.get_ident()

    def enter(path):
        if threading.get_ident() == loop_thread:
            gate.started.append("blocked loop")
            return
        gate.enter(path)
        if stage == "snapshot" and len(gate.started) == 1:
            raise OSError("interrupted snapshot")

    chat = stage in _CHAT_FAMILIES
    create = (_chat_loader(monkeypatch, stage, enter, registrations) if chat else
              _vibe_loader(monkeypatch, tmp_path, stage, enter, registrations))

    async def call():
        if chat:
            adapter, get = create()
        else:
            adapter = create()
            get = adapter.ensure_initialized
        adapters.append(adapter)
        assert await get()
        assert "blocked loop" not in gate.started
        assert len(registrations) == 1
        if chat:
            assert getattr(adapters[0], f"model_{stage}") is None
        else:
            assert adapters[0].model is adapters[0].processor is None
            assert adapter.model.evaluated and adapter.model.steps == 20
            assert adapter.use_quantization == (stage == "quantized")

    return call


@pytest.mark.asyncio
async def test_vibevoice_snapshot_identity_and_offline_policy(monkeypatch, tmp_path):
    from pathlib import Path

    downloads = []
    create = _vibe_loader(monkeypatch, tmp_path, "snapshot", downloads.append, [])
    _vibe_files(tmp_path)  # ambiguous legacy root
    assert not await create(vibevoice_auto_download=False).initialize()
    local = create(vibevoice_auto_download=False, vibevoice_model_path=str(tmp_path))
    assert await local.initialize()
    first = create(vibevoice_model_revision="one")
    assert await first.initialize()
    assert Path(first.model_path).parent == tmp_path
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    cached = create(vibevoice_model_dir=str(alias), vibevoice_model_revision="one", vibevoice_auto_download=False)
    source = cached.model_path
    assert cached._check_model_files() and cached.model_path == source
    assert await cached.initialize() and cached.model_path == first.model_path
    assert len(downloads) == 1
    for options in (
        {"vibevoice_model_revision": "two"},
        {"vibevoice_variant": "7B", "vibevoice_model_revision": "one", "vibevoice_model_path": source},
    ):
        assert not await create(**options, vibevoice_auto_download=False).initialize()
        assert await create(**options).initialize()
    assert len(set(downloads)) == 3
    (Path(first.model_path) / "config.json").unlink()
    assert not await create(vibevoice_model_revision="one", vibevoice_auto_download=False).initialize()
    assert not await create(vibevoice_model_path=str(tmp_path / "missing")).initialize()
    assert len(downloads) == 3


@pytest.mark.asyncio
async def test_vibevoice_incomplete_snapshot_never_becomes_loadable(monkeypatch, tmp_path):
    def fail(path):
        from pathlib import Path
        _vibe_files(Path(path))
        raise OSError("interrupted")

    registrations = []
    create = _vibe_loader(monkeypatch, tmp_path, "snapshot", fail, registrations)
    assert not await create().initialize()
    assert not await create(vibevoice_auto_download=False).initialize()
    assert not registrations


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["detach", "load", "register"])
async def test_vibevoice_cancelled_switch_is_retryable(monkeypatch, tmp_path, phase):
    gate = _Gate()
    loop_thread = threading.get_ident()
    registrations = []

    def load(path):
        if phase == "load" and path == str(tmp_path / "large") and threading.get_ident() != loop_thread:
            gate.enter(path)

    adapter = _vibe_loader(monkeypatch, tmp_path, "weights", load, registrations)()
    _vibe_files(tmp_path / "large")
    monkeypatch.setitem(adapter.MODEL_VARIANTS["7B"], "path", str(tmp_path / "large"))
    assert await adapter.ensure_initialized()
    method = "_unregister_managed_model" if phase == "detach" else "_register_managed_model"
    original = getattr(adapter, method)

    async def block(*args, **kwargs):
        await original(*args, **kwargs)
        gate.started.append(phase)
        await asyncio.Event().wait()

    if phase != "load":
        monkeypatch.setattr(adapter, method, block)
    switch = asyncio.create_task(adapter._ensure_model_variant("7B"))
    try:
        await _until(lambda: gate.started or switch.done(), "switch")
        assert gate.started
        switch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(switch, 2)
        assert adapter.model is adapter.processor is None
        assert not adapter._initialized and not adapter._managed_model_registrations
        monkeypatch.setattr(adapter, method, original)
        await asyncio.wait_for(adapter._ensure_model_variant("1.5B"), 3)
        current = adapter.model
        assert current is not None and adapter.processor is not None
    finally:
        gate.release.set()
    if phase == "load":
        lock = tts_utils.tts_model_load_lock(adapter.provider_key, f"7B:{tmp_path / 'large'}")
        await _until(lambda: not lock.locked(), "abandoned variant")
    assert adapter.model is current and adapter.variant == "1.5B"
    request = TTSRequest(text="Speaker 1: hello", format=AudioFormat.PCM, stream=True)
    async def generate():
        return [chunk async for chunk in adapter._stream_audio_vibevoice(
            request, "speaker_1", 1, gen_config={"model_variant": "7B"})]

    assert await asyncio.wait_for(generate(), 4)
    assert adapter.variant == "7B" and adapter.model is not current
    adapter.processor = None
    assert await asyncio.wait_for(generate(), 4)
    assert adapter.processor is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["chatterbox", "vibevoice", "dia", "higgs"])
@pytest.mark.parametrize("event", ["evict", "cancel"])
async def test_lazy_load_registration_interruption(monkeypatch, tmp_path, provider, event):
    from tldw_Server_API.app.core.TTS.tts_exceptions import TTSModelLoadError

    registrations = []
    if provider == "chatterbox":
        adapter, load = _chat_loader(monkeypatch, "en", lambda _: None, registrations)()
        slot = "model_en"
    elif provider in ("dia", "higgs"):
        stage = "dia-weights" if provider == "dia" else "higgs-engine"
        adapter = _stub_cold_start(monkeypatch, stage, lambda _: None, registrations)(tmp_path)
        load = adapter.ensure_initialized
        slot = "model" if provider == "dia" else "serve_engine"
    else:
        adapter = _vibe_loader(monkeypatch, tmp_path, "weights", lambda _: None, registrations)()
        load, slot = adapter.ensure_initialized, "model"

    register = adapter._register_managed_model

    async def interrupt(*args, **kwargs):
        await register(*args, **kwargs)
        if event == "cancel":
            raise asyncio.CancelledError
        await kwargs["cleanup_callback"]()

    monkeypatch.setattr(adapter, "_register_managed_model", interrupt)
    if event == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await load()
    elif provider == "chatterbox":
        with pytest.raises(TTSModelLoadError):
            await load()
    else:
        assert not await load()
    assert getattr(adapter, slot) is None
    assert getattr(adapter, "processor", None) is None
    assert not adapter._managed_model_registrations
    monkeypatch.setattr(adapter, "_register_managed_model", register)
    assert await asyncio.wait_for(load(), 3)
    assert len(registrations) == 2


_NEW_INSTANCE_LOADS = {
    **{f"chatterbox-{tag}": lambda m, t, g, s=tag: _new_lazy_load(m, t, g, s) for tag in _CHAT_FAMILIES},
    **{f"vibevoice-{stage}": lambda m, t, g, s=stage: _new_lazy_load(m, t, g, s)
       for stage in ("torch", "processor", "weights", "quantized", "fallback", "warmup", "snapshot")},
    "dia-processor": lambda m, t, g: _new_cold_start(m, t, g, "dia-processor"),
    "dia-weights": lambda m, t, g: _new_cold_start(m, t, g, "dia-weights"),
    "higgs-engine": lambda m, t, g: _new_cold_start(m, t, g, "higgs-engine"),
    "higgs-mps-tokenizer": lambda m, t, g: _new_cold_start(m, t, g, "higgs-mps-tokenizer"),
    "kokoro-onnx": lambda m, t, g: _new_kokoro_load(m, t, g, "onnx"),
    "kokoro-pytorch": lambda m, t, g: _new_kokoro_load(m, t, g, "pytorch"),
    "echo_tts": _new_echo_load,
    "kitten_tts": _new_kitten_load,
    "qwen3-pipeline": _new_qwen3_pipeline_load,
    "qwen3-mlx": _new_qwen3_mlx_load,
    "lux_tts": _new_luxtts_load,
    "pocket_tts": _new_pocket_load,
    "neutts": _new_neutts_load,
    "index_tts": _new_index_tts_load,
    "supertonic": lambda m, t, g: _new_supertonic_load(m, t, g, 1),
    "supertonic2": lambda m, t, g: _new_supertonic_load(m, t, g, 2),
}


@pytest.mark.asyncio
@CANCEL_MODES
@pytest.mark.parametrize("case", sorted(_NEW_INSTANCE_LOADS))
async def test_a_new_adapter_instance_waits_for_another_instances_load_of_the_same_model(
    monkeypatch, tmp_path, case, via_anyio_scope
):
    """Two adapter instances never load the same model at once, even after the first load's caller is cancelled."""
    gate = _Gate()
    call = _NEW_INSTANCE_LOADS[case](monkeypatch, tmp_path, gate)

    await _assert_cancelled_call_keeps_the_engine(call, gate, lock=_model_load_lock, via_anyio_scope=via_anyio_scope)


@pytest.mark.asyncio
async def test_kokoro_load_on_a_new_adapter_waits_for_a_timed_out_load(monkeypatch, tmp_path):
    """A registry retry builds a new adapter: its load waits, up to its own bound, for a timed-out load's thread."""
    gate = _Gate()

    def new_adapter(init_timeout_sec):
        return _kokoro_adapter(monkeypatch, tmp_path, gate, backend="pytorch", init_timeout_sec=init_timeout_sec)

    try:
        assert await asyncio.wait_for(new_adapter(0.1).ensure_initialized(), 5) is False
        assert await asyncio.wait_for(new_adapter(0.1).ensure_initialized(), 5) is False
        assert gate.started == ["load"]
    finally:
        gate.release.set()
    assert await asyncio.wait_for(new_adapter(5.0).ensure_initialized(), 5) is True
    assert gate.started == ["load", "load"]
