# realtime_session.py
# Description: Realtime TTS session primitives and fallback session implementation.
#
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.TTS.speech_schemas import OpenAISpeechRequest


@dataclass
class RealtimeSessionConfig:
    """Configuration for realtime TTS sessions."""
    model: str
    voice: str
    response_format: str
    speed: float = 1.0
    lang_code: str | None = None
    extra_params: dict[str, Any] | None = None
    provider: str | None = None


@dataclass
class RealtimeSessionHandle:
    """Handle returned by TTSServiceV2.open_realtime_session."""
    session: RealtimeTTSSession
    provider: str | None = None
    warning: str | None = None


class RealtimeTTSSession:
    """Base interface for realtime TTS sessions."""

    async def push_text(self, delta: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def commit(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def finish(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def audio_stream(self) -> AsyncGenerator[bytes, None]:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def error(self) -> Exception | None:
        return None


class RealtimeBackpressureError(BufferError):
    """Text admission exceeded the session budget. The client may retry later."""


class RealtimeAudioBuffer:
    """Bound output by both bytes and frame count, with out-of-band termination."""

    MAX_BYTES = 512 * 1024
    MAX_FRAMES = 32

    def __init__(self) -> None:
        self._frames: deque[bytes] = deque()
        self._size = 0
        self._closed = False
        self._changed = asyncio.Condition()

    async def put(self, audio: bytes) -> None:
        """Backpressure the provider, splitting only frames larger than the entire budget."""
        for start in range(0, len(audio), self.MAX_BYTES):
            frame = audio[start:start + self.MAX_BYTES]

            def can_accept(size: int = len(frame)) -> bool:
                """Wake this producer on close or when both frame budgets allow the write."""
                return self._closed or (len(self._frames) < self.MAX_FRAMES and self._size + size <= self.MAX_BYTES)

            async with self._changed:
                await self._changed.wait_for(can_accept)
                if self._closed:
                    return
                self._frames.append(frame)
                self._size += len(frame)
                self._changed.notify_all()

    async def end(self, *, discard: bool = False) -> None:
        """Wake blocked writers and readers even if all audio slots are occupied."""
        async with self._changed:
            self._closed = True
            if discard:
                self._frames.clear()
                self._size = 0
            self._changed.notify_all()

    async def stream(self) -> AsyncGenerator[bytes, None]:
        """Deliver admitted frames in order until drained or aborted."""
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: self._frames or self._closed)
                if not self._frames:
                    return
                frame = self._frames.popleft()
                self._size -= len(frame)
                self._changed.notify_all()
            yield frame


class BufferedRealtimeSession(RealtimeTTSSession):
    """Keep text admission nonblocking so the socket can still process control frames."""

    MAX_TEXT_BYTES = 64 * 1024
    MAX_UTTERANCES = 8

    def __init__(
        self,
        *,
        tts_service: Any,
        config: RealtimeSessionConfig,
        provider_hint: str | None = None,
        provider_overrides: dict[str, Any] | None = None,
        route: str = "audio.stream.tts.realtime",
        user_id: int | None = None,
    ) -> None:
        self._tts_service = tts_service
        self._config = config
        self._provider_hint = provider_hint
        self._provider_overrides = provider_overrides
        self._route = route
        self._user_id = user_id
        self._buffer = ""
        # Reserve space for the pending tail and terminal marker on a normal final.
        self._text_queue: asyncio.Queue[str | None] = asyncio.Queue(self.MAX_UTTERANCES + 2)
        self._pending_bytes = 0
        self._audio = RealtimeAudioBuffer()
        self._aborted = False
        self._closed = False
        self._error: Exception | None = None
        self._worker_task = asyncio.create_task(self._worker())

    @property
    def error(self) -> Exception | None:
        return self._error

    async def push_text(self, delta: str) -> None:
        if self._closed:
            return
        if not isinstance(delta, str):
            return
        remaining = self.MAX_TEXT_BYTES - self._pending_bytes
        if len(delta) > remaining or (size := len(delta.encode("utf-8", "surrogatepass"))) > remaining:
            raise RealtimeBackpressureError("Realtime text byte limit reached")
        self._pending_bytes += size
        self._buffer += delta

    async def commit(self) -> None:
        if self._closed or not self._buffer.strip():
            return
        if self._text_queue.qsize() >= self.MAX_UTTERANCES:
            raise RealtimeBackpressureError("Realtime utterance queue full")
        self._text_queue.put_nowait(self._buffer)
        self._buffer = ""

    async def finish(self) -> None:
        """Flush all accepted input while the listener drains output."""
        if not self._closed:
            self._closed = True
            if self._buffer.strip():
                self._text_queue.put_nowait(self._buffer)
            self._buffer = ""
            self._text_queue.put_nowait(None)
        try:
            await asyncio.shield(self._worker_task)
        except asyncio.CancelledError:
            await await_owned_worker(self.close())
            raise

    async def close(self) -> None:
        """Abort pending input and join generation before releasing credentials."""
        if not self._aborted:
            self._aborted = self._closed = True
            self._buffer = ""
            self._pending_bytes = 0
            while not self._text_queue.empty():
                self._text_queue.get_nowait()
            self._worker_task.cancel()
        await self._audio.end(discard=True)
        await await_owned_worker(asyncio.gather(self._worker_task, return_exceptions=True))

    async def audio_stream(self) -> AsyncGenerator[bytes, None]:
        async for chunk in self._audio.stream():
            yield chunk

    async def _worker(self) -> None:
        try:
            while not self._aborted:
                text = await self._text_queue.get()
                if text is None:
                    break
                self._pending_bytes -= len(text.encode("utf-8", "surrogatepass"))
                if not text.strip():
                    continue
                extra_params = dict(self._config.extra_params or {})
                target_sample_rate = _pop_target_sample_rate(extra_params)
                request = OpenAISpeechRequest(
                    model=self._config.model,
                    input=text,
                    voice=self._config.voice,
                    response_format=self._config.response_format,
                    speed=self._config.speed,
                    stream=True,
                    target_sample_rate=target_sample_rate,
                    lang_code=self._config.lang_code,
                    extra_params=extra_params or None,
                )
                speech_stream = self._tts_service.generate_speech(
                    request,
                    provider=self._provider_hint,
                    fallback=self._provider_overrides is None,
                    provider_overrides=self._provider_overrides,
                    voice_to_voice_route=self._route,
                    user_id=self._user_id,
                )
                try:
                    async for chunk in speech_stream:
                        if self._aborted:
                            break
                        if chunk:
                            await self._audio.put(chunk)
                finally:
                    close_stream = getattr(speech_stream, "aclose", None)
                    if callable(close_stream):
                        await await_owned_worker(close_stream())
        except Exception as exc:
            self._error = exc
            logger.error(
                "Buffered realtime TTS session failed ({})",
                type(exc).__name__,
            )
        finally:
            await self._audio.end()


def _pop_target_sample_rate(extra_params: dict[str, Any]) -> int | None:
    """Move sample-rate aliases from realtime config extras to the OpenAI request field."""

    raw_value = extra_params.pop("target_sample_rate", None)
    if raw_value is None:
        raw_value = extra_params.pop("sample_rate", None)
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None
