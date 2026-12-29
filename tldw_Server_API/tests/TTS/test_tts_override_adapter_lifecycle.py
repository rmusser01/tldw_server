"""Speech requests own adapters created for credential/config overrides."""

import asyncio
import io
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core.TTS import tts_service_v2
from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterFactory, TTSProvider
from tldw_Server_API.app.core.TTS.adapters.base import (
    AudioFormat,
    TTSAdapter,
    TTSCapabilities,
    TTSRequest,
    TTSResponse,
)
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSGenerationError, TTSValidationError

pytestmark = pytest.mark.unit


@pytest.fixture
def speech_runtime(monkeypatch: pytest.MonkeyPatch) -> Any:
    adapters = []
    events = []
    waiting = asyncio.Event()
    initialized = asyncio.Event()

    class Adapter(TTSAdapter):
        PROVIDER_KEY = "mock"

        def __init__(self, config: dict[str, Any] | None = None) -> None:
            super().__init__(config)
            self.resource = io.BytesIO()
            self.mode = (config or {}).get("mode", "complete")
            adapters.append(self)

        async def initialize(self) -> bool:
            initialized.set()
            if self.mode == "init_wait":
                await asyncio.Event().wait()
            return self.mode != "init_false"

        async def ensure_initialized(self) -> bool:
            if self.mode == "init_raise":
                raise RuntimeError("Initialization failed")
            return await super().ensure_initialized()

        async def get_capabilities(self) -> TTSCapabilities:
            return TTSCapabilities(
                provider_name="mock",
                supported_languages={"en"},
                supported_voices=[],
                supported_formats={AudioFormat.MP3},
                max_text_length=500,
                supports_streaming=True,
            )

        async def generate(self, request: TTSRequest) -> TTSResponse:
            if self.mode == "failure":
                raise TTSGenerationError("Synthesis failed", provider="mock")

            async def stream():
                try:
                    yield b"speech"
                    if self.mode == "stream_failure":
                        raise TTSGenerationError("Synthesis interrupted", provider="mock")
                    if self.mode == "two_frames":
                        yield self.config["label"].encode()
                    if self.mode == "wait":
                        waiting.set()
                        await asyncio.Event().wait()
                finally:
                    events.append("stream_closed")

            return TTSResponse(audio_stream=stream(), format=AudioFormat.MP3, provider="mock")

        async def _cleanup_resources(self) -> None:
            events.append("adapter_closed")
            self.resource.close()

    async def resource_manager():
        return SimpleNamespace(touch_model=lambda *args: None)

    monkeypatch.setattr(tts_service_v2, "get_resource_manager", resource_manager)
    factory = TTSAdapterFactory({"providers": {"mock": {"enabled": True}}})
    factory.registry.register_adapter(TTSProvider.MOCK, Adapter)
    service = tts_service_v2.TTSServiceV2(factory=factory)
    return SimpleNamespace(
        service=service,
        adapters=adapters,
        events=events,
        waiting=waiting,
        initialized=initialized,
        adapter_type=Adapter,
    )


def speech(service: tts_service_v2.TTSServiceV2, overrides: dict[str, Any] | None, provider: str = "mock"):
    return service.generate_speech(
        OpenAISpeechRequest(input="Hello", model="mock", voice="voice", response_format="mp3", stream=True),
        provider=provider,
        provider_overrides=overrides,
        fallback=False,
    )


@pytest.mark.asyncio
async def test_override_adapter_closes_after_complete_stream(speech_runtime: Any) -> None:
    chunks = [chunk async for chunk in speech(speech_runtime.service, {"mode": "complete"})]
    assert chunks == [b"speech"]
    assert speech_runtime.adapters[0].resource.closed
    assert speech_runtime.events == ["stream_closed", "adapter_closed"]


@pytest.mark.asyncio
async def test_service_created_omnivoice_overrides_close_without_caller_overrides(
    speech_runtime: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = speech_runtime.service
    monkeypatch.setattr(speech_runtime.adapter_type, "PROVIDER_KEY", "omnivoice")
    service.factory.registry.config["providers"]["omnivoice"] = {"enabled": True}
    service.factory.registry.register_adapter(TTSProvider.OMNIVOICE, speech_runtime.adapter_type)
    monkeypatch.setattr(service, "_get_or_create_omnivoice_supervisor", lambda: object())
    assert [chunk async for chunk in speech(service, None, provider="omnivoice")] == [b"speech"]
    assert speech_runtime.adapters[0].resource.closed


@pytest.mark.asyncio
async def test_override_adapter_closes_on_generation_failure(speech_runtime: Any) -> None:
    with pytest.raises(TTSGenerationError):
        [chunk async for chunk in speech(speech_runtime.service, {"mode": "failure"})]
    assert speech_runtime.adapters[0].resource.closed
    assert speech_runtime.events == ["adapter_closed"]


@pytest.mark.asyncio
async def test_override_adapter_closes_when_consumer_stops_stream(speech_runtime: Any) -> None:
    stream = speech(speech_runtime.service, {"mode": "wait"})
    assert await stream.__anext__() == b"speech"
    await stream.aclose()
    assert speech_runtime.adapters[0].resource.closed
    assert speech_runtime.events == ["stream_closed", "adapter_closed"]


@pytest.mark.asyncio
async def test_override_adapter_closes_on_cancelled_generation(speech_runtime: Any) -> None:
    async def consume() -> None:
        [chunk async for chunk in speech(speech_runtime.service, {"mode": "wait"})]

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(speech_runtime.waiting.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert speech_runtime.adapters[0].resource.closed
        assert speech_runtime.events == ["stream_closed", "adapter_closed"]
        assert speech_runtime.service._active_request_counts == {}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_override_adapter_closes_when_provider_validation_rejects(
    speech_runtime: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    validate = tts_service_v2.validate_tts_request

    def provider_validation(request: Any, *, provider: str | None, config: Any) -> None:
        if provider == "mock":
            raise TTSValidationError("Provider-specific rejection", provider="mock")
        validate(request, provider=provider, config=config)

    monkeypatch.setattr(tts_service_v2, "validate_tts_request", provider_validation)
    with pytest.raises(TTSValidationError):
        [chunk async for chunk in speech(speech_runtime.service, {"mode": "complete"})]
    assert speech_runtime.adapters[0].resource.closed


@pytest.mark.asyncio
async def test_override_adapter_closes_when_cancelled_waiting_for_active_slot(speech_runtime: Any) -> None:
    service = speech_runtime.service
    service._active_request_counts["mock"] = 1
    await service._active_requests_lock.acquire()

    async def consume() -> None:
        [chunk async for chunk in speech(service, {"mode": "complete"})]

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(speech_runtime.initialized.wait(), 2)
        task.cancel()
    finally:
        service._active_requests_lock.release()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert speech_runtime.adapters[0].resource.closed
    assert service._active_request_counts == {"mock": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["init_false", "init_raise"])
async def test_registry_closes_override_adapter_when_initialization_fails(speech_runtime: Any, mode: str) -> None:
    adapter = await speech_runtime.service.factory.registry.create_adapter_with_overrides(
        TTSProvider.MOCK, {"mode": mode}
    )
    assert adapter is None
    assert speech_runtime.adapters[0].resource.closed
    assert speech_runtime.events == ["adapter_closed"]


@pytest.mark.asyncio
async def test_registry_closes_override_adapter_when_initialization_is_cancelled(speech_runtime: Any) -> None:
    task = asyncio.create_task(
        speech_runtime.service.factory.registry.create_adapter_with_overrides(TTSProvider.MOCK, {"mode": "init_wait"})
    )
    try:
        await asyncio.wait_for(speech_runtime.initialized.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert speech_runtime.adapters[0].resource.closed
        assert speech_runtime.events == ["adapter_closed"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cached_adapter_remains_open_after_generation(
    speech_runtime: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = speech_runtime.adapter_type({})
    await cached.ensure_initialized()

    async def get_cached(provider: TTSProvider) -> TTSAdapter:
        assert provider == TTSProvider.MOCK
        return cached

    monkeypatch.setattr(speech_runtime.service.factory.registry, "get_adapter", get_cached)
    try:
        assert [chunk async for chunk in speech(speech_runtime.service, None)] == [b"speech"]
        assert not cached.resource.closed
        assert speech_runtime.events == ["stream_closed"]
    finally:
        await cached.close()


@pytest.mark.asyncio
async def test_cached_omnivoice_fallback_remains_open(speech_runtime: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    service = speech_runtime.service
    monkeypatch.setattr(speech_runtime.adapter_type, "PROVIDER_KEY", "omnivoice")
    cached = speech_runtime.adapter_type({})
    await cached.ensure_initialized()
    service.factory.registry._adapters["omnivoice"] = cached

    async def missing_adapter(*args: Any, **kwargs: Any) -> None:
        return None

    async def fallback_adapter(*args: Any, **kwargs: Any) -> TTSAdapter:
        return cached

    monkeypatch.setattr(service, "_get_adapter", missing_adapter)
    monkeypatch.setattr(service, "_get_fallback_adapter", fallback_adapter)
    try:
        chunks = [
            chunk
            async for chunk in service.generate_speech(
                OpenAISpeechRequest(input="Hello", model="mock", voice="voice", stream=True), fallback=True
            )
        ]
        assert chunks == [b"speech"]
        assert not cached.resource.closed
    finally:
        await cached.close()


@pytest.mark.asyncio
async def test_overlapping_override_streams_keep_independent_settings_and_lifetimes(speech_runtime: Any) -> None:
    """Caller reuse of the settings mapping must not change either adapter's ownership."""
    options = {"mode": "two_frames", "label": "first"}
    first = speech(speech_runtime.service, options)
    assert await first.__anext__() == b"speech"  # nosec B101
    options["label"] = "second"
    second = speech(speech_runtime.service, options)
    try:
        assert await second.__anext__() == b"speech"  # nosec B101
        options.clear()
        left, right = speech_runtime.adapters
        assert await first.__anext__() == b"first"  # nosec B101
        assert not left.resource.closed and not right.resource.closed  # nosec B101
        await first.aclose()
        assert left.resource.closed and not right.resource.closed  # nosec B101
        assert [chunk async for chunk in second] == [b"second"]  # nosec B101
        assert right.resource.closed  # nosec B101
    finally:
        await first.aclose()
        await second.aclose()
    assert speech_runtime.events == ["stream_closed", "adapter_closed"] * 2  # nosec B101


@pytest.mark.asyncio
async def test_override_adapter_closes_after_midstream_failure(speech_runtime: Any) -> None:
    """A failing iterator still releases its adapter after its own cleanup."""
    stream = speech(speech_runtime.service, {"mode": "stream_failure"})
    assert await stream.__anext__() == b"speech"  # nosec B101
    with pytest.raises(TTSGenerationError):
        await stream.__anext__()
    assert speech_runtime.events == ["stream_closed", "adapter_closed"]  # nosec B101


@pytest.mark.asyncio
async def test_metadata_only_closes_unread_source_once_before_adapter(
    speech_runtime: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata requests never start the source, but still own its close operation."""

    async def close_source() -> None:
        speech_runtime.events.append("source_closed")

    async def generate(self: TTSAdapter, request: TTSRequest) -> TTSResponse:
        return TTSResponse(audio_stream=SimpleNamespace(aclose=close_source), provider="mock")

    monkeypatch.setattr(speech_runtime.adapter_type, "generate", generate)
    stream = speech_runtime.service.generate_speech(
        OpenAISpeechRequest(input="Hello", model="mock", voice="voice", stream=True),
        provider="mock",
        provider_overrides={"mode": "complete"},
        metadata_only=True,
    )
    assert [chunk async for chunk in stream] == []  # nosec B101
    assert speech_runtime.events == ["source_closed", "adapter_closed"]  # nosec B101


async def _open_realtime(runtime: Any, options: dict[str, Any] | None) -> Any:
    return await runtime.service.open_realtime_session(
        config=tts_service_v2.RealtimeSessionConfig(
            model="mock", voice="voice", response_format="mp3", provider="mock"
        ),
        provider_overrides=options,
    )


@pytest.fixture
def realtime(speech_runtime: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Expose a native duck-typed session whose last audio can arrive after finish."""
    runtime = speech_runtime

    async def create_session(adapter: Any, config: Any) -> Any:
        if adapter.mode == "failure":
            raise RuntimeError("cannot start")
        if adapter.mode == "wait":
            runtime.waiting.set()
            await asyncio.Event().wait()

        async def finish() -> None:
            adapter.resource.write(b"end")
            runtime.events.append("finish")
            if adapter.mode == "finish_error":
                raise RuntimeError("finish failed")

        async def close() -> None:
            runtime.events.append("abort")

        async def push_text(text: str) -> None:
            adapter.resource.write(text.encode())

        async def commit() -> None:
            runtime.events.append("commit")

        async def audio_stream():
            try:
                yield b"first"
                if adapter.mode == "stream_wait":
                    runtime.waiting.set()
                    await asyncio.Event().wait()
                yield adapter.resource.getvalue()
            finally:
                runtime.events.append("stream_closed")

        return SimpleNamespace(
            push_text=push_text, commit=commit, audio_stream=audio_stream, finish=finish, close=close, error=None
        )

    monkeypatch.setattr(runtime.adapter_type, "create_realtime_session", create_session, raising=False)
    return runtime


@pytest.mark.asyncio
async def test_realtime_finishes_input_before_releasing_last_frame(realtime: Any) -> None:
    options = {"mode": "complete"}
    session = (await _open_realtime(realtime, options)).session
    options.clear()
    await session.push_text("one")
    await session.commit()
    frames = session.audio_stream()
    assert await frames.__anext__() == b"first"
    await session.finish()
    assert await frames.__anext__() == b"oneend"
    assert not realtime.adapters[0].resource.closed
    assert [chunk async for chunk in frames] == []
    await session.finish()
    assert realtime.events == ["commit", "finish", "stream_closed", "adapter_closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["finish", "close", "finish_error", "shared"])
async def test_realtime_without_audio_reader(realtime: Any, action: str) -> None:
    handle = await _open_realtime(realtime, None if action == "shared" else {"mode": action})
    session = handle.session
    if action == "finish_error":
        with pytest.raises(RuntimeError, match="finish failed"):
            await session.finish()
    elif action == "finish":
        await session.finish()
        await session.close()
    elif action == "close":
        await session.close()
        await session.close()
    else:
        await session.finish()
    if action == "shared":
        assert not realtime.adapters[0].resource.closed
        await realtime.adapters[0].close()
    assert realtime.events == ["abort" if action == "close" else "finish", "adapter_closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["wait", "stream_wait"])
async def test_cancelled_realtime_acquisition_or_audio(realtime: Any, phase: str) -> None:
    async def consume() -> None:
        handle = await _open_realtime(realtime, {"mode": phase})
        async for _ in handle.session.audio_stream():
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(realtime.waiting.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert realtime.events == (["stream_closed", "abort"] if phase == "stream_wait" else []) + ["adapter_closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["realtime", "speech_runtime"])
async def test_realtime_fallback_releases_probe_and_keeps_private_settings(request: Any, provider: str) -> None:
    runtime = request.getfixturevalue(provider)
    options = {"mode": "failure" if provider == "realtime" else "two_frames", "label": "original"}
    handle = await _open_realtime(runtime, options)
    try:
        assert handle.warning
        assert runtime.events == ["adapter_closed"]
        options.clear()
        if provider == "speech_runtime":
            await handle.session.push_text("hello")
            await handle.session.finish()
            assert [chunk async for chunk in handle.session.audio_stream()] == [b"speech", b"original"]
            assert runtime.events == ["adapter_closed", "stream_closed", "adapter_closed"]
    finally:
        await handle.session.close()


@pytest.fixture
def conversion(speech_runtime: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Use the real override registry without loading a voice model."""
    registry = speech_runtime.service.factory.registry
    registry.config["providers"]["chatterbox"] = {"enabled": True}
    registry.register_adapter(TTSProvider.CHATTERBOX, speech_runtime.adapter_type)

    async def convert(adapter: Any, *, stream: bool, **kwargs: Any) -> TTSResponse:
        if adapter.mode == "wait_convert":
            speech_runtime.waiting.set()
            await asyncio.Event().wait()
        if stream or adapter.mode == "failure":
            return await adapter.generate(None)
        return TTSResponse(audio_data=b"complete")

    monkeypatch.setattr(speech_runtime.adapter_type, "convert_voice", convert, raising=False)
    return speech_runtime


async def _convert(runtime: Any, options: dict[str, Any] | None, *, stream: bool = False) -> TTSResponse:
    return await runtime.service.convert_chatterbox_voice(
        source_audio_path="source.wav",
        target_voice_path=None,
        stream=stream,
        provider_overrides=options,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "failure", "shared", "unsupported"])
async def test_conversion_releases_only_private_adapter(
    conversion: Any, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if mode == "unsupported":
        monkeypatch.delattr(conversion.adapter_type, "convert_voice")
        with pytest.raises(tts_service_v2.TTSProviderNotConfiguredError):
            await _convert(conversion, {"mode": mode})
    elif mode == "failure":
        with pytest.raises(TTSGenerationError):
            await _convert(conversion, {"mode": mode})
    else:
        response = await _convert(conversion, None if mode == "shared" else {"mode": mode})
        assert response.audio_data == b"complete"
    if mode == "shared":
        assert not conversion.adapters[0].resource.closed
        await conversion.adapters[0].close()
    assert conversion.events == ["adapter_closed"]
    assert conversion.service._active_request_counts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["two_frames", "stream_failure", "unread", "early"])
async def test_conversion_owns_adapter_through_audio_stream(conversion: Any, mode: str) -> None:
    options = {"mode": mode, "label": "last"}
    source = (await _convert(conversion, options, stream=True)).audio_stream
    options.clear()
    assert not conversion.adapters[0].resource.closed
    if mode != "unread":
        assert await source.__anext__() == b"speech"
    if mode == "two_frames":
        assert await source.__anext__() == b"last"
        assert not conversion.adapters[0].resource.closed
        assert [chunk async for chunk in source] == []
    elif mode == "stream_failure":
        with pytest.raises(TTSGenerationError):
            await source.__anext__()
    await source.aclose()
    await source.aclose()
    assert conversion.events == ([] if mode == "unread" else ["stream_closed"]) + ["adapter_closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["wait", "wait_convert"])
async def test_cancelled_conversion_releases_adapter(conversion: Any, mode: str) -> None:
    async def consume() -> None:
        response = await _convert(conversion, {"mode": mode}, stream=True)
        async for _ in response.audio_stream:
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(conversion.waiting.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert conversion.events == (["stream_closed"] if mode == "wait" else []) + ["adapter_closed"]
    assert conversion.service._active_request_counts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("scheduled", [False, True])
async def test_realtime_finish_allows_late_audio_reader(realtime: Any, scheduled: bool) -> None:
    session = (await _open_realtime(realtime, {"mode": "complete"})).session
    await session.push_text("text")
    start = asyncio.Event()

    async def drain() -> list[bytes]:
        await start.wait()
        return [chunk async for chunk in session.audio_stream()]

    reader = asyncio.create_task(drain()) if scheduled else None
    try:
        await session.finish()
        await session.finish()
        start.set()
        assert (await reader if reader else await drain()) == [b"first", b"textend"]
        await session.close()
        assert realtime.events == ["finish", "stream_closed", "adapter_closed"]
    finally:
        if reader and not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


@pytest.mark.asyncio
async def test_realtime_closing_reader_aborts_session_once(realtime: Any) -> None:
    session = (await _open_realtime(realtime, {"mode": "complete"})).session
    frames = session.audio_stream()
    assert await frames.__anext__() == b"first"
    await frames.aclose()
    await session.close()
    assert realtime.events == ["stream_closed", "abort", "adapter_closed"]


@pytest.mark.asyncio
async def test_realtime_self_hosted_session_has_one_owner(speech_runtime: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    finish_calls = 0

    async def finish(_self: Any) -> None:
        nonlocal finish_calls
        finish_calls += 1

    monkeypatch.setattr(speech_runtime.adapter_type, "finish", finish, raising=False)
    monkeypatch.setattr(
        speech_runtime.adapter_type, "create_realtime_session", lambda adapter, _: adapter, raising=False
    )
    session = (await _open_realtime(speech_runtime, {"mode": "complete"})).session
    await session.close()
    await session.finish()
    assert finish_calls == 0
    assert speech_runtime.events == ["adapter_closed"]


@pytest.mark.asyncio
async def test_realtime_close_cancelled_while_waiting_on_finish_still_releases_adapter() -> None:
    """Cancelling close() while finish() holds the lock must still release the owned adapter."""
    from tldw_Server_API.app.core.TTS.realtime_session import AdapterOwnedRealtimeSession

    finish_started = asyncio.Event()
    release_finish = asyncio.Event()
    released = asyncio.Event()

    class SlowFinishSession:
        async def push_text(self, delta: str) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def finish(self) -> None:
            finish_started.set()
            await release_finish.wait()

        async def audio_stream(self):
            if False:
                yield b""

    async def release() -> None:
        released.set()

    owned = AdapterOwnedRealtimeSession(SlowFinishSession(), release)
    finish_task = asyncio.create_task(owned.finish())
    await asyncio.wait_for(finish_started.wait(), 2)
    close_task = asyncio.create_task(owned.close())
    await asyncio.sleep(0)
    close_task.cancel()
    release_finish.set()
    await asyncio.wait_for(finish_task, 2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(close_task, 2)
    assert released.is_set()


@pytest.mark.asyncio
async def test_realtime_cleanup_errors_do_not_mask_primary_exception_or_skip_release() -> None:
    """Errors in source.aclose() or session.close() must not mask primary errors or leak the adapter."""
    from tldw_Server_API.app.core.TTS.realtime_session import AdapterOwnedRealtimeSession

    events: list[str] = []

    class _BrokenSource:
        def __init__(self) -> None:
            self._yielded = False

        def __aiter__(self):
            return self

        async def __anext__(self) -> bytes:
            if not self._yielded:
                self._yielded = True
                return b"frame"
            raise TTSGenerationError("primary stream failure", provider="mock")

        async def aclose(self) -> None:
            events.append("source_close_error")
            raise RuntimeError("source aclose failed")

    class BrokenCleanupSession:
        async def push_text(self, delta: str) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def finish(self) -> None:
            return None

        async def close(self) -> None:
            events.append("abort_error")
            raise RuntimeError("abort failed")

        def audio_stream(self):
            return _BrokenSource()

    async def release() -> None:
        events.append("adapter_closed")

    owned = AdapterOwnedRealtimeSession(BrokenCleanupSession(), release)
    stream = owned.audio_stream()
    assert await stream.__anext__() == b"frame"
    with pytest.raises(TTSGenerationError, match="primary stream failure"):
        await stream.__anext__()
    assert events == ["source_close_error", "abort_error", "adapter_closed"]


@pytest.mark.asyncio
async def test_realtime_close_releases_reader_suspended_at_frame(realtime: Any) -> None:
    """A failed downstream send can leave the sender paused immediately after a frame."""
    session = (await _open_realtime(realtime, {"mode": "complete"})).session
    frames = session.audio_stream()
    assert await frames.__anext__() == b"first"
    await session.close()
    assert realtime.events == ["stream_closed", "abort", "adapter_closed"]
    assert [chunk async for chunk in frames] == []
    await session.close()
    assert realtime.events == ["stream_closed", "abort", "adapter_closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [False, True])
async def test_realtime_close_drains_blocked_read(realtime: Any, finished: bool) -> None:
    """Closing a stalled stream releases its private adapter before returning."""
    session = (await _open_realtime(realtime, {"mode": "stream_wait"})).session

    async def drain() -> list[bytes]:
        return [chunk async for chunk in session.audio_stream()]

    reader = asyncio.create_task(drain())
    try:
        await asyncio.wait_for(realtime.waiting.wait(), 2)
        if finished:
            await session.finish()
        await asyncio.wait_for(session.close(), 2)
        expected = ["finish", "stream_closed"] if finished else ["stream_closed", "abort"]
        assert realtime.events == [*expected, "adapter_closed"]
        assert await asyncio.wait_for(reader, 2) == [b"first"]
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
