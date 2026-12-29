import asyncio
import importlib.machinery
import json
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest

# Keep module imports deterministic in environments where torch-backed deps abort.
if "torch" not in sys.modules:
    _fake_torch = types.ModuleType("torch")
    _fake_torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
    _fake_torch.Tensor = object
    _fake_torch.nn = SimpleNamespace(Module=object)
    sys.modules["torch"] = _fake_torch

if "faster_whisper" not in sys.modules:
    _fake_fw = types.ModuleType("faster_whisper")
    _fake_fw.__spec__ = importlib.machinery.ModuleSpec("faster_whisper", loader=None)

    class _StubWhisperModel:
        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
            return None

    _fake_fw.WhisperModel = _StubWhisperModel
    _fake_fw.BatchedInferencePipeline = _StubWhisperModel
    sys.modules["faster_whisper"] = _fake_fw

if "transformers" not in sys.modules:
    _fake_tf = types.ModuleType("transformers")
    _fake_tf.__spec__ = importlib.machinery.ModuleSpec("transformers", loader=None)

    class _StubProcessor:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any):  # noqa: ANN206, ARG002
            return cls()

    class _StubModel:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any):  # noqa: ANN206, ARG002
            return cls()

    _fake_tf.AutoProcessor = _StubProcessor
    _fake_tf.Qwen2AudioForConditionalGeneration = _StubModel
    sys.modules["transformers"] = _fake_tf

from tldw_Server_API.app.api.v1.endpoints import audio
from tldw_Server_API.app.api.v1.endpoints.audio import (
    audio_streaming as audio_streaming_module,
)
from tldw_Server_API.app.core.TTS.realtime_session import RealtimeSessionHandle, RealtimeTTSSession


class DummyWebSocket:
    def __init__(self, payloads, *, headers=None, query_params=None):
        self.headers = dict(headers or {})
        self.query_params = dict(query_params or {})
        self.client = SimpleNamespace(host="127.0.0.1")
        self.state = SimpleNamespace()
        self._messages = [json.dumps(p) for p in payloads]
        self.sent_bytes = []
        self.sent_json = []
        self.sent_events = []
        self.accepted = False
        self.closed = False
        self.close_code = None

    async def accept(self):
        self.accepted = True

    async def receive_text(self):
        if not self._messages:
            raise RuntimeError("No more messages")  # noqa: TRY003
        return self._messages.pop(0)

    async def receive(self):
        # Keep the connection open while the server drains its final output.
        await asyncio.Event().wait()

    async def send_bytes(self, data: bytes):
        self.sent_bytes.append(data)
        self.sent_events.append(("bytes", data))

    async def send_json(self, payload):
        self.sent_json.append(payload)
        self.sent_events.append(("json", dict(payload)))

    async def close(self, code=1000, reason=None):  # noqa: ARG002
        self.closed = True
        self.close_code = code


class DummyRealtimeSession(RealtimeTTSSession):
    def __init__(self, chunks):
        self._queue: asyncio.Queue = asyncio.Queue()
        self._chunks = chunks
        self._closed = False
        self.finish_count = 0

    async def push_text(self, delta: str) -> None:  # noqa: ARG002
        return None

    async def commit(self) -> None:
        for chunk in self._chunks:
            await self._queue.put(chunk)

    async def finish(self) -> None:
        if self._closed:
            self.finish_count += 1
            return
        self._closed = True
        self.finish_count += 1
        await self._queue.put(None)

    async def audio_stream(self):
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


class DummyRealtimeService:
    async def open_realtime_session(self, *_args, **_kwargs):
        session = DummyRealtimeSession([b"aa", b"bb"])
        return RealtimeSessionHandle(
            session=session,
            provider="vibevoice_realtime",
            warning="fallback to buffered session",
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_streams_audio(monkeypatch: pytest.MonkeyPatch):
    payloads = [
        {"type": "config", "model": "vibevoice-realtime-0.5b", "format": "pcm"},
        {"type": "text", "delta": "hello"},
        {"type": "commit"},
        {"type": "final"},
    ]
    ws = DummyWebSocket(payloads)

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return DummyRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)

    await audio.websocket_tts_realtime(ws, token=None)

    assert ws.sent_bytes == [b"aa", b"bb"]
    assert any(msg.get("type") == "warning" for msg in ws.sent_json)
    assert any(msg.get("type") == "done" for msg in ws.sent_json)
    assert ws.closed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_interrupt_cancels_without_close(monkeypatch: pytest.MonkeyPatch):
    payloads = [
        {"type": "config", "model": "vibevoice-realtime-0.5b", "format": "pcm"},
        {"type": "text", "delta": "hello"},
        {"type": "commit"},
        {"type": "interrupt", "reason": "barge_in"},
        {"type": "ping"},
        {"type": "final"},
    ]
    ws = DummyWebSocket(payloads)

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return DummyRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)

    await audio.websocket_tts_realtime(ws, token=None)

    assert any(msg.get("type") == "interrupted" for msg in ws.sent_json)
    assert any(msg.get("type") == "pong" for msg in ws.sent_json)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_accepts_text_after_interrupt(monkeypatch: pytest.MonkeyPatch):
    payloads = [
        {"type": "config", "model": "vibevoice-realtime-0.5b", "format": "pcm"},
        {"type": "text", "delta": "hello"},
        {"type": "commit"},
        {"type": "interrupt", "reason": "barge_in"},
        {"type": "text", "delta": "after interrupt"},
        {"type": "commit"},
        {"type": "final"},
    ]
    ws = DummyWebSocket(payloads)

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return DummyRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)

    await audio.websocket_tts_realtime(ws, token=None)

    assert any(msg.get("type") == "interrupted" for msg in ws.sent_json)
    interrupted_idx = next(
        i for i, event in enumerate(ws.sent_events)
        if event[0] == "json" and event[1].get("type") == "interrupted"
    )
    bytes_after_interrupt = [
        event for event in ws.sent_events[interrupted_idx + 1:]
        if event[0] == "bytes"
    ]
    assert bytes_after_interrupt
    assert any(msg.get("type") == "done" for msg in ws.sent_json)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_error_frame_shape(monkeypatch: pytest.MonkeyPatch):
    request_id = "req-error-shape"
    payloads = [
        {"type": "config", "model": "vibevoice-realtime-0.5b", "format": "aac"},
    ]
    ws = DummyWebSocket(payloads, headers={"x-request-id": request_id})

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return DummyRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)

    await audio.websocket_tts_realtime(ws, token=None)

    err = next((msg for msg in ws.sent_json if msg.get("type") == "error"), None)
    assert err is not None
    assert err.get("request_id") == request_id
    assert err.get("error_type") == "bad_request"
    assert ws.close_code == 4400


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_provider_format_mismatch(monkeypatch: pytest.MonkeyPatch):
    request_id = "req-provider-mismatch"
    payloads = [
        {"type": "config", "model": "vibevoice-realtime-0.5b", "format": "flac"},
    ]
    ws = DummyWebSocket(payloads, headers={"x-request-id": request_id})
    session = DummyRealtimeSession([b"aa"])

    class MismatchRealtimeService:
        async def open_realtime_session(self, *_args, **_kwargs):
            return RealtimeSessionHandle(session=session, provider="elevenlabs")

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return MismatchRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)

    await audio.websocket_tts_realtime(ws, token=None)

    err = next((msg for msg in ws.sent_json if msg.get("type") == "error"), None)
    assert err is not None
    assert err.get("request_id") == request_id
    assert err.get("error_type") == "bad_request"
    assert ws.close_code == 4400
    assert session.finish_count >= 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_error_without_compat_alias(monkeypatch: pytest.MonkeyPatch):
    request_id = "req-no-compat-alias"
    payloads = [{"type": "config", "model": "vibevoice-realtime-0.5b", "format": "aac"}]
    ws = DummyWebSocket(payloads, headers={"x-request-id": request_id})

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):
        return None

    async def _get_tts_service_stub():
        return DummyRealtimeService()

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", _get_tts_service_stub)
    monkeypatch.setenv("AUDIO_WS_COMPAT_ERROR_TYPE", "0")

    await audio.websocket_tts_realtime(ws, token=None)

    err = next((msg for msg in ws.sent_json if msg.get("type") == "error"), None)
    assert err is not None
    assert err.get("request_id") == request_id
    assert err.get("code") == "bad_request"
    assert err.get("error_type") is None
    assert ws.close_code == 4400


@pytest.mark.unit
@pytest.mark.asyncio
async def test_websocket_tts_realtime_keeps_two_user_snapshots_across_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial and reopened realtime sessions retain only their connection snapshot."""
    from tldw_Server_API.app.core.Audio import tts_service as credential_service
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    def payloads() -> list[dict[str, Any]]:
        return [
            {
                "type": "config",
                "provider": "openai",
                "model": "tts-1",
                "voice": "alloy",
                "format": "pcm",
            },
            {"type": "text", "delta": "before interrupt"},
            {"type": "commit"},
            {"type": "interrupt", "reason": "test"},
            {"type": "text", "delta": "after interrupt"},
            {"type": "commit"},
            {"type": "final"},
        ]

    first_ws = DummyWebSocket(payloads())
    second_ws = DummyWebSocket(payloads())
    user_ids = {id(first_ws): 101, id(second_ws): 202}
    first_commit_entered = {
        user_id: asyncio.Event() for user_id in user_ids.values()
    }
    first_commit_release = {
        user_id: asyncio.Event() for user_id in user_ids.values()
    }
    open_calls: list[tuple[int, dict[str, Any]]] = []
    runtimes: list[Any] = []

    class Runtime:
        def __init__(self, **kwargs: Any) -> None:
            self.user_id = int(kwargs["user_id"])
            self.handles: list[Any] = []
            self.marked: list[Any] = []
            self.closed = False
            runtimes.append(self)

        async def resolve(self, provider: str, *, model: str | None = None) -> Any:
            handle = SimpleNamespace(
                provider=provider,
                api_key=f"realtime-user-{self.user_id}-key",
                app_config={
                    "openai_api": {
                        "api_base_url": f"https://realtime-user-{self.user_id}.example/v1",
                        "model": model,
                    }
                },
                credentials_resolved=True,
            )
            self.handles.append(handle)
            return handle

        async def mark_used(self, handle: object) -> None:
            self.marked.append(handle)

        async def close(self) -> None:
            self.closed = True

    class Session(RealtimeTTSSession):
        def __init__(self, user_id: int, generation: int) -> None:
            self.user_id = user_id
            self.generation = generation
            self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
            self.closed = False

        async def push_text(self, _delta: str) -> None:
            return None

        async def commit(self) -> None:
            if self.generation == 1:
                first_commit_entered[self.user_id].set()
                await first_commit_release[self.user_id].wait()
            await self.queue.put(
                f"audio-{self.user_id}-{self.generation}".encode()
            )

        async def finish(self) -> None:
            if self.closed:
                return
            self.closed = True
            await self.queue.put(None)

        async def audio_stream(self):  # noqa: ANN202
            while True:
                item = await self.queue.get()
                if item is None:
                    break
                yield item

    class Service:
        async def open_realtime_session(self, **kwargs: Any) -> RealtimeSessionHandle:
            user_id = int(kwargs["user_id"])
            open_calls.append((user_id, dict(kwargs)))
            generation = sum(1 for called_user, _call in open_calls if called_user == user_id)
            return RealtimeSessionHandle(
                session=Session(user_id, generation),
                provider="openai",
            )

    async def auth_stub(websocket: Any, *_args: Any, **_kwargs: Any) -> tuple[bool, int]:
        user_id = user_ids[id(websocket)]
        websocket.state.auth_principal = AuthPrincipal(
            kind="user",
            user_id=user_id,
            subject=f"user:{user_id}",
        )
        return True, user_id

    async def can_start_stream_stub(_user_id: int) -> tuple[bool, None]:
        return True, None

    async def finish_stream_stub(_user_id: int) -> None:
        return None

    async def get_service() -> Service:
        return Service()

    monkeypatch.setenv("OPENAI_API_KEY", "global-realtime-key-must-not-dispatch")
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.is_multi_user_mode", lambda: True)
    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.endpoints.audio.audio_tts.get_tts_service", get_service)
    monkeypatch.setattr(credential_service, "ProviderCredentialRuntime", Runtime)
    monkeypatch.setattr(
        credential_service,
        "load_server_config_snapshot",
        lambda: {"openai_api": {"api_key": "global-realtime-key-must-not-dispatch"}},
    )
    monkeypatch.setattr(
        credential_service,
        "_capture_tts_provider_config",
        lambda _provider: {"enabled": True},
    )

    first = asyncio.create_task(audio.websocket_tts_realtime(first_ws, token=None))
    second = asyncio.create_task(audio.websocket_tts_realtime(second_ws, token=None))
    try:
        await asyncio.wait_for(
            asyncio.gather(
                *(event.wait() for event in first_commit_entered.values())
            ),
            timeout=1.0,
        )
        first_commit_release[202].set()
        await asyncio.wait_for(second, timeout=1.0)
        first_commit_release[101].set()
        await asyncio.wait_for(first, timeout=1.0)
    finally:
        for event in first_commit_release.values():
            event.set()
        await asyncio.gather(first, second, return_exceptions=True)

    assert len(open_calls) == 4
    for user_id in (101, 202):
        calls = [kwargs for called_user, kwargs in open_calls if called_user == user_id]
        assert len(calls) == 2
        assert calls[0]["provider_overrides"] is calls[1]["provider_overrides"]
        assert calls[0]["provider_overrides"]["openai_api_key"] == (
            f"realtime-user-{user_id}-key"
        )
        assert all(call["user_id"] == user_id for call in calls)

    assert "global-realtime-key-must-not-dispatch" not in repr(open_calls)
    assert "global-realtime-key-must-not-dispatch" not in repr(
        first_ws.sent_json + second_ws.sent_json
    )
    assert len(runtimes) == 2
    assert all(runtime.marked == runtime.handles for runtime in runtimes)
    assert all(runtime.closed for runtime in runtimes)


@pytest.mark.unit
def test_a_cancelled_cleanup_reraises_the_hosts_own_cancellation(monkeypatch: pytest.MonkeyPatch):
    """A host (the TestClient's teardown, a server's shutdown) cancels the handler through its cancel
    scope. The route caught that cancellation during cleanup and raised a new, bare CancelledError
    afterwards, which the scope does not recognise as its own, so it escaped the host as
    concurrent.futures.CancelledError: the auth matrix's teardown flake (TASK-13950.7)."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    async def _auth_stub(*_args, **_kwargs):
        return True, 1

    async def _can_start_stream_stub(_user_id):
        return True, None

    async def _finish_stream_stub(_user_id):  # returns without suspending, as a fast quota store does
        return None

    from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

    owned_worker = await_owned_worker
    cancelled_in_cleanup: list[bool] = []

    async def _slow_owned_worker(awaitable, **kwargs):
        try:
            await asyncio.sleep(0.5)  # the host's cancellation lands in cleanup
        except asyncio.CancelledError:
            cancelled_in_cleanup.append(True)
            awaitable.close()
            raise
        return await owned_worker(awaitable, **kwargs)

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.bounded_daemon.await_owned_worker", _slow_owned_worker)
    app = FastAPI()
    app.include_router(audio_streaming_module.ws_router, prefix="/api/v1/audio")

    with TestClient(app) as client, client.websocket_connect("/api/v1/audio/stream/tts/realtime") as ws:
        ws.send_json({"type": "config", "format": "not-a-format"})
        error = ws.receive_json()
        closed = ws.receive()  # the route closed and is in its cleanup when we leave and cancel it

    assert (error["code"], closed["code"]) == ("bad_request", 4400)
    assert cancelled_in_cleanup == [True]  # the cancellation did land in cleanup, and left quietly


class _VibeVoicePeer:
    """Scripted aiohttp peer which offers frames only on commit or final."""

    def __init__(self, frames, terminal="done", trigger="final"):
        self.frames = frames
        self.terminal = terminal
        self.trigger = trigger
        self.sent = []
        self.triggered = asyncio.Event()
        self.closed = asyncio.Event()
        self.read = 0
        self.session_closes = 0
        self.socket_closes = 0

    async def ws_connect(self, _url, **options):
        self.options = options
        return self

    async def send_json(self, payload):
        self.sent.append(payload["type"])
        if payload["type"] == self.trigger:
            self.triggered.set()

    async def __aiter__(self):
        import aiohttp

        await self.triggered.wait()
        await asyncio.sleep(0)
        for chunk in self.frames:
            if self.closed.is_set():
                return
            self.read += 1
            yield SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=chunk)
        if self.terminal == "eof":
            return
        if self.terminal == "transport":
            yield SimpleNamespace(type=aiohttp.WSMsgType.ERROR, data=OSError())
        elif self.terminal:
            yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": self.terminal}))
        await self.closed.wait()

    async def close(self):
        self.socket_closes += 1
        self.closed.set()


@pytest.fixture
def vibevoice_service(monkeypatch):
    """Use the real relay and route with network and credential dependencies stubbed."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.TTS.adapters import vibevoice_realtime_adapter as adapter

    peers = []
    sessions = []

    async def open_realtime_session(*, config, **_kwargs):
        peer = peers[len(sessions)]

        async def close_client():
            peer.session_closes += 1

        client = SimpleNamespace(ws_connect=peer.ws_connect, close=close_client)
        session = adapter._VibeVoiceRealtimeWebSocketSession(
            ws_url="wss://voice.example.test",
            ws_headers=None,
            ws_timeout=0.05 if peer.terminal is None else 10,
            config=config,
        )
        sessions.append(session)
        monkeypatch.setattr(session, "_create_client", lambda _validation: client)
        await session.start()
        return RealtimeSessionHandle(session=session, provider="vibevoice_realtime")

    service = SimpleNamespace(open_realtime_session=open_realtime_session)
    monkeypatch.setattr(adapter, "_validate_websocket_egress", lambda _url: SimpleNamespace(resolved_ips=()))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate",
        AsyncMock(return_value=(True, 1)),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Usage.audio_quota.can_start_stream",
        AsyncMock(return_value=(True, None)),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", AsyncMock(return_value=None))
    monkeypatch.setattr("tldw_Server_API.app.core.TTS.tts_service_v2._service_instance", service)
    return peers, sessions


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("terminal", ["done", "eof", "error", "transport", None])
async def test_vibevoice_relay_drains_final_before_done(vibevoice_service, terminal):
    peers, sessions = vibevoice_service
    peer = _VibeVoicePeer([b"one", b"two", b"three"], terminal)
    peers.append(peer)

    class SlowSocket(DummyWebSocket):
        async def send_bytes(self, data):
            await asyncio.sleep(0)
            await super().send_bytes(data)

    ws = SlowSocket(
        [
            {"type": "config", "format": "pcm"},
            {"type": "text", "delta": "before"},
            {"type": "commit"},
            {"type": "text", "delta": "after"},
            {"type": "final"},
        ]
    )
    await asyncio.wait_for(audio.websocket_tts_realtime(ws, token=None), 2)
    assert ws.sent_bytes == peer.frames
    expected = "done" if terminal in {"done", "eof"} else "error"
    assert ws.sent_events[-1][1]["type"] == expected
    assert [m["type"] for m in ws.sent_json if m["type"] in {"done", "error"}] == [expected]
    await sessions[0].finish()
    await sessions[0].close()
    assert peer.sent == ["config", "text", "commit", "text", "final"]
    assert peer.session_closes == peer.socket_closes == 1
    assert sessions[0]._recv_task.done()


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("action", ["final", "interrupt", "disconnect"])
async def test_vibevoice_relay_backpressures_stalled_client(vibevoice_service, action):
    from starlette.websockets import WebSocketDisconnect

    peers, sessions = vibevoice_service
    peer = _VibeVoicePeer([bytes([i]) * 16384 for i in range(100)], trigger="commit")
    peers.append(peer)
    if action == "interrupt":
        peers.append(_VibeVoicePeer([b"new"]))
    sending = asyncio.Event()
    release = asyncio.Event()
    stalled_at = []
    send_stopped = asyncio.Event()

    class StalledSocket(DummyWebSocket):
        async def send_bytes(self, data):
            if data != b"new":
                sending.set()
                try:
                    await release.wait()
                finally:
                    send_stopped.set()
            await super().send_bytes(data)

        async def receive_text(self):
            if peer.triggered.is_set() and not stalled_at:
                await sending.wait()
                await asyncio.sleep(0)
                stalled_at.append(peer.read)
                if action == "disconnect":
                    raise WebSocketDisconnect()
                if action == "interrupt":
                    return json.dumps({"type": "interrupt"})
                release.set()
            return await super().receive_text()

    ws = StalledSocket(
        [
            {"type": "config", "format": "pcm"},
            {"type": "text", "delta": "hello"},
            {"type": "commit"},
            {"type": "final"},
        ]
    )
    await asyncio.wait_for(audio.websocket_tts_realtime(ws, token=None), 2)
    assert stalled_at == [2]  # one in delivery and one queued
    assert peer.options["max_msg_size"] == 4 * 1024 * 1024
    assert ws.sent_bytes == {"final": peer.frames, "interrupt": [b"new"], "disconnect": []}[action]
    assert ("final" in peer.sent) == (action == "final")
    assert send_stopped.is_set()
    assert all(p.session_closes == p.socket_closes == 1 for p in peers)
    assert all(s._recv_task.done() for s in sessions)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["backend", "send", "timeout", "oversize"])
async def test_vibevoice_relay_does_not_wait_for_dead_peers(vibevoice_service, failure):
    peers, sessions = vibevoice_service
    if failure == "timeout":
        peer = _VibeVoicePeer([b"blocked"], terminal=None)
    elif failure == "oversize":
        peer = _VibeVoicePeer([bytes(4 * 1024 * 1024 + 1)])
    elif failure == "backend":
        peer = _VibeVoicePeer([], terminal="error", trigger="commit")
    else:
        peer = _VibeVoicePeer([b"blocked"] * 100, trigger="commit")
    peers.append(peer)
    idle = asyncio.Event()
    send_stopped = asyncio.Event()
    stopped_before_error = True

    class IdleSocket(DummyWebSocket):
        async def receive_text(self):
            if not self._messages:
                await idle.wait()
            return await super().receive_text()

        async def send_bytes(self, data):
            if failure == "timeout":
                try:
                    await idle.wait()
                finally:
                    send_stopped.set()
            if failure == "send":
                send_stopped.set()
                raise RuntimeError("write failed")
            await super().send_bytes(data)

        async def send_json(self, data):
            nonlocal stopped_before_error
            if failure == "timeout" and data.get("type") == "error":
                stopped_before_error = send_stopped.is_set()
            await super().send_json(data)

    ws = IdleSocket(
        [
            {"type": "config", "format": "pcm"},
            {"type": "text", "delta": "hello"},
            {"type": peer.trigger},
        ]
    )
    await asyncio.wait_for(audio.websocket_tts_realtime(ws, token=None), 1)
    assert not ws.sent_bytes
    assert stopped_before_error
    assert ws.sent_events[-1][1]["type"] == "error"
    assert sessions[0]._recv_task.done()
    assert peer.session_closes == peer.socket_closes == 1


@pytest.mark.integration
def test_vibevoice_interrupt_during_final_reopens_socket_session(vibevoice_service):
    """A mounted client can stop a waiting drain and speak again without reconnecting."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    peers, _ = vibevoice_service
    peers.extend([_VibeVoicePeer([b"first"], terminal="pending"), _VibeVoicePeer([b"second"])])
    app = FastAPI()
    app.include_router(audio_streaming_module.ws_router, prefix="/api/v1/audio")
    with TestClient(app) as client, client.websocket_connect("/api/v1/audio/stream/tts/realtime") as ws:
        ws.send_json({"type": "config"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type": "final"})
        assert ws.receive_bytes() == b"first"
        ws.send_json({"type": "interrupt", "reason": "restart"})
        ack = ws.receive_json()
        assert (ack["type"], ack["reason"]) == ("interrupted", "restart")
        ws.send_json({"type": "text", "delta": "speak again"})
        ws.send_json({"type": "final"})
        assert ws.receive_bytes() == b"second"
        assert ws.receive_json()["type"] == "done"
    assert all(peer.session_closes == peer.socket_closes == 1 for peer in peers)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["disconnect", "interrupt", "send"])
async def test_vibevoice_final_drain_stops_on_client_abort(vibevoice_service, action):
    """Abort even when the output client stalls and the provider queue fills."""
    peers, sessions = vibevoice_service
    writing = asyncio.Event()
    stopped = asyncio.Event()

    class ClosingPeer(_VibeVoicePeer):
        async def close(self):
            self.stopped_at_close = stopped.is_set()
            await super().close()

    peer = ClosingPeer([b"blocked"] * 3)
    peers.append(peer)
    if action == "interrupt":
        peers.append(_VibeVoicePeer([b"new"]))

    class LostClient(DummyWebSocket):
        async def send_bytes(self, data):
            if data == b"new":
                await super().send_bytes(data)
                return
            writing.set()
            try:
                if action == "send":
                    raise RuntimeError("client write failed")
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def receive(self):
            await writing.wait()
            if action == "disconnect":
                return {"type": "websocket.disconnect", "code": 1001}
            if action == "interrupt" and not stopped.is_set():
                return {"type": "websocket.receive", "text": json.dumps({"type": "interrupt"})}
            await asyncio.Event().wait()

    messages = [{"type": "config"}, {"type": "final"}]
    if action == "interrupt":
        messages.extend([{"type": "text", "delta": "new"}, {"type": "final"}])
    ws = LostClient(messages)
    await asyncio.wait_for(audio.websocket_tts_realtime(ws, token=None), 1)
    assert peer.stopped_at_close
    assert all(session._recv_task.done() for session in sessions)
    assert all(p.session_closes == p.socket_closes == 1 for p in peers)
    assert ws.sent_bytes == ([b"new"] if action == "interrupt" else [])
    terminal = [frame["type"] for frame in ws.sent_json if frame["type"] in {"done", "interrupted", "error"}]
    assert terminal == {"interrupt": ["interrupted", "done"], "disconnect": [], "send": ["error"]}[action]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_vibevoice_relay_cancel_during_drain(vibevoice_service):
    peers, sessions = vibevoice_service
    writing = asyncio.Event()
    stopped = asyncio.Event()

    class ClosingPeer(_VibeVoicePeer):
        async def close(self):
            self.stopped_at_close = stopped.is_set()
            await super().close()

    peer = ClosingPeer([b"blocked"] * 3)
    peers.append(peer)

    class BlockedSocket(DummyWebSocket):
        async def send_bytes(self, data):
            writing.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    ws = BlockedSocket([{"type": "config"}, {"type": "final"}])
    route = asyncio.create_task(audio.websocket_tts_realtime(ws, token=None))
    try:
        await asyncio.wait_for(writing.wait(), 1)
    finally:
        route.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(route, 1)
    assert stopped.is_set()
    assert peer.stopped_at_close
    assert sessions[0]._recv_task.done()
    assert peer.session_closes == peer.socket_closes == 1
    assert all(frame["type"] != "done" for frame in ws.sent_json)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_abort_discards_already_buffered_speech(monkeypatch) -> None:
    """A frame buffered before abort must not reach the next read."""
    from tldw_Server_API.app.core.TTS import realtime_session
    from tldw_Server_API.app.core.TTS.adapters import vibevoice_realtime_adapter as adapter

    peer = _VibeVoicePeer([b"sent", b"pending"], trigger="commit")
    session = adapter._VibeVoiceRealtimeWebSocketSession(
        ws_url="wss://voice.example.test", ws_headers=None, ws_timeout=1,
        config=realtime_session.RealtimeSessionConfig(model="fixture", voice="alloy", response_format="pcm"),
    )
    monkeypatch.setattr(adapter, "_validate_websocket_egress", lambda _url: SimpleNamespace(resolved_ips=()))
    monkeypatch.setattr(session, "_create_client", lambda _validation: peer)
    await session.start()
    try:
        await session.commit()
        stream = session.audio_stream()
        assert await asyncio.wait_for(stream.__anext__(), timeout=1) == b"sent"
        async with asyncio.timeout(1):
            while peer.read < 2:
                await asyncio.sleep(0)
    finally:
        await session.close()
    assert [frame async for frame in stream] == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_abort_realtime_session_stops_sender_and_suppresses_close_errors() -> None:
    """Overlap finish timeouts/failures abort the sender before tts_done and ignore close errors."""
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming

    sender_stopped = asyncio.Event()
    close_calls = 0

    class FailingSession:
        drain_timeout = 0.01

        async def finish(self):
            await asyncio.sleep(5)

        async def close(self):
            nonlocal close_calls
            close_calls += 1
            raise RuntimeError("backend already disconnected")

    async def sender_loop():
        try:
            await asyncio.Event().wait()
        finally:
            sender_stopped.set()

    session = FailingSession()
    sender_task = asyncio.create_task(sender_loop())
    await asyncio.sleep(0)

    with pytest.raises(TimeoutError):
        await audio_streaming._finish_realtime_session(session, sender_task)
    assert not sender_task.done()

    await audio_streaming._abort_realtime_session(session, sender_task)
    assert close_calls == 1
    assert sender_stopped.is_set()
    assert sender_task.done()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_finish_realtime_session_aborts_finish_immediately_on_sender_failure() -> None:
    """Writer failure during final drain cancels session.finish() immediately without GC."""
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming

    finish_cancelled = asyncio.Event()

    class BlockingFinishSession:
        drain_timeout = 10.0

        async def finish(self):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                finish_cancelled.set()
                raise

    async def failing_sender():
        await asyncio.sleep(0)
        raise RuntimeError("client write failed")

    sender_task = asyncio.create_task(failing_sender())
    with pytest.raises(RuntimeError, match="client write failed"):
        await asyncio.wait_for(
            audio_streaming._finish_realtime_session(BlockingFinishSession(), sender_task),
            timeout=1.0,
        )
    assert finish_cancelled.is_set()


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("case", ["done_on_commit", "abnormal_close_on_final", "premature_eof_on_commit"])
async def test_vibevoice_recv_loop_terminal_and_close_code_branches(vibevoice_service, case):
    """Ignore early done before final, and flag abnormal close codes or premature EOF."""
    import aiohttp

    peers, sessions = vibevoice_service

    class BranchPeer(_VibeVoicePeer):
        def __init__(self):
            super().__init__([], terminal="done")
            self.close_code = 1006 if case == "abnormal_close_on_final" else 1000
            self._commit_seen = asyncio.Event()

        async def send_json(self, payload):
            await super().send_json(payload)
            if payload.get("type") == "commit":
                self._commit_seen.set()

        def __aiter__(self):
            return self._stream()

        async def _stream(self):
            await self._commit_seen.wait()
            if case == "done_on_commit":
                yield SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=b"part1")
                yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "done"}))
                await self.triggered.wait()
                yield SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=b"part2")
                yield SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "done"}))
                await self.closed.wait()
            elif case == "abnormal_close_on_final":
                await self.triggered.wait()
                yield SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=b"partial")
                return
            else:
                yield SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=b"partial")
                return

    peer = BranchPeer()
    peers.append(peer)
    ws = DummyWebSocket(
        [
            {"type": "config", "format": "pcm"},
            {"type": "text", "delta": "first"},
            {"type": "commit"},
            {"type": "text", "delta": "second"},
            {"type": "final"},
        ]
    )
    await asyncio.wait_for(audio.websocket_tts_realtime(ws, token=None), 2)
    if case == "done_on_commit":
        assert ws.sent_bytes == [b"part1", b"part2"]
        assert ws.sent_events[-1][1]["type"] == "done"
        assert sessions[0].error is None
    else:
        assert ws.sent_events[-1][1]["type"] == "error"
        assert sessions[0].error is not None
    assert peer.session_closes == peer.socket_closes == 1
