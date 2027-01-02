# realtime_session.py
# Description: Realtime TTS session primitives and fallback session implementation.
#
from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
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

    def audio_stream(self) -> AsyncGenerator[bytes, None]:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def error(self) -> Exception | None:
        return None


class AdapterOwnedRealtimeSession(RealtimeTTSSession):
    """Keep a private adapter through late audio reads.

    finish() ends text input. Drain audio_stream() or call close() when
    abandoning the session, even if no reader has started yet.
    """

    def __init__(
        self, session: RealtimeTTSSession, release: Callable[[], Awaitable[None]], *, session_is_adapter: bool = False
    ) -> None:
        self._session = session
        self._session_is_adapter = session_is_adapter
        self._cleanup = contextlib.AsyncExitStack()
        self._cleanup.push_async_callback(release)
        self._cleanup.push_async_callback(self._abort)
        self._closed = False
        self._pending_reads: set[asyncio.Future[bytes]] = set()
        self._ended = False
        self._lock = asyncio.Lock()

    @property
    def error(self) -> Exception | None:
        return getattr(self._session, "error", None)

    async def push_text(self, delta: str) -> None:
        await self._session.push_text(delta)

    async def commit(self) -> None:
        await self._session.commit()

    async def finish(self) -> None:
        """End input once. A scheduled audio reader may not have run yet."""
        async with self._lock:
            if self._ended or self._closed:
                return
            self._ended = True
            try:
                await self._session.finish()
            except BaseException:
                await self._close_locked()
                raise

    async def _abort(self) -> None:
        """Use the provider's abort hook or finish once if it has no abort hook."""
        if self._ended or self._session_is_adapter:
            return
        self._ended = True
        for name in ("close", "aclose", "abort", "cancel", "finish"):
            method = getattr(self._session, name, None)
            if callable(method):
                try:
                    result = method()
                    if inspect.isawaitable(result):
                        await result
                except Exception as exc:
                    logger.debug(
                        "Realtime TTS session abort hook '{}' failed ({})",
                        name,
                        type(exc).__name__,
                    )
                break

    async def close(self) -> None:
        """Abort an unused or interrupted session, including a paused audio stream."""
        async def _run() -> None:
            async with self._lock:
                await self._close_locked()

        await await_owned_worker(_run())

    async def _close_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._ended = True if self._session_is_adapter else self._ended
        if self._pending_reads:
            # An abort hook need not wake a blocked read, especially after finish().
            # Drain the provider calls before aclose() touches the running iterators.
            reads = tuple(self._pending_reads)
            for read in reads:
                read.cancel()
            self._cleanup.push_async_callback(asyncio.wait, reads)
        await await_owned_worker(self._cleanup.aclose())

    async def audio_stream(self) -> AsyncGenerator[bytes, None]:
        """Allow late reads after finish, retaining the adapter until the last frame."""
        if self._closed:
            return
        try:
            source = self._session.audio_stream()
            close = getattr(source, "aclose", None)
            if callable(close):
                async def _close_source() -> None:
                    try:
                        await close()
                    except Exception as exc:
                        logger.debug(
                            "Realtime TTS source audio stream close failed ({})",
                            type(exc).__name__,
                        )

                self._cleanup.push_async_callback(_close_source)
            iterator = source.__aiter__()
            while not self._closed:
                read = asyncio.ensure_future(iterator.__anext__())
                self._pending_reads.add(read)
                try:
                    chunk = await read
                except StopAsyncIteration:
                    return
                except asyncio.CancelledError:
                    # Closing a session ends the stream. Preserve caller cancellation.
                    caller = asyncio.current_task()
                    if self._closed and caller is not None and not caller.cancelling():
                        return
                    raise
                finally:
                    self._pending_reads.discard(read)
                if not self._closed:
                    yield chunk
        finally:
            await self.close()


class BufferedRealtimeSession(RealtimeTTSSession):
    """Fallback realtime session that buffers text and uses generate_speech on commit."""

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
        self._text_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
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
        self._buffer += delta

    async def commit(self) -> None:
        if self._closed:
            return
        if self._buffer.strip():
            await self._text_queue.put(self._buffer)
            self._buffer = ""

    async def finish(self) -> None:
        if not self._closed:
            self._closed = True
            if self._buffer.strip():
                await self._text_queue.put(self._buffer)
                self._buffer = ""
            await self._text_queue.put(None)
        await await_owned_worker(self._worker_task)

    async def close(self) -> None:
        """Abort the buffered session without synthesizing uncommitted text."""

        self._buffer = ""
        self._closed = True
        if not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        await self._audio_queue.put(None)

    async def audio_stream(self) -> AsyncGenerator[bytes, None]:
        while True:
            chunk = await self._audio_queue.get()
            if chunk is None:
                break
            if chunk:
                yield chunk

    async def _worker(self) -> None:
        try:
            while True:
                text = await self._text_queue.get()
                if text is None:
                    break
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
                        if chunk:
                            await self._audio_queue.put(chunk)
                finally:
                    close_stream = getattr(speech_stream, "aclose", None)
                    if callable(close_stream):
                        await close_stream()
        except Exception as exc:
            self._error = exc
            logger.error(
                "Buffered realtime TTS session failed ({})",
                type(exc).__name__,
            )
        finally:
            await self._audio_queue.put(None)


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
