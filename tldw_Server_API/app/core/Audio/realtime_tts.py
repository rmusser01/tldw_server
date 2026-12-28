"""Own the provider and socket tasks for one realtime synthesis window."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from tldw_Server_API.app.core.Audio.Realtime.default_pipeline import _close_tts_session_safely
from tldw_Server_API.app.core.Audio.streaming_service import receive_audio_websocket_text
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.TTS.realtime_session import RealtimeBackpressureError


async def _cancel_and_join(*tasks: asyncio.Task) -> None:
    """Retrieve child failures without turning a cancelled child into host cancellation."""
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def abort(session: Any, sender: asyncio.Task | None) -> None:
    """Discard output before closing the provider, including legacy finish-only sessions."""
    if sender is not None and not sender.done():
        sender.cancel()
    try:
        if session is not None:
            await _close_tts_session_safely(session)
    finally:
        if sender is not None:
            await asyncio.gather(sender, return_exceptions=True)


async def receive_text(websocket: WebSocket, sender: asyncio.Task, timeout: float | None) -> str:
    """Stop waiting for input when an output failure has ended the stream."""
    reader = asyncio.create_task(receive_audio_websocket_text(websocket))
    try:
        done, _ = await asyncio.wait({reader, sender}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if sender in done:
            sender.result()
            raise RuntimeError("Realtime provider stopped before final")
        if reader in done:
            return reader.result()
        raise asyncio.TimeoutError
    finally:
        if not reader.done():
            await _cancel_and_join(reader)
        elif not reader.cancelled():
            reader.exception()  # The sender and reader can fail in the same turn.


async def _watch_disconnect(websocket: WebSocket) -> None:
    """Final ends the input protocol, but the listener can still disconnect."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))


async def drain(session: Any, sender: asyncio.Task, websocket: WebSocket | None = None) -> None:
    """Join final synthesis and delivery together, racing disconnect when we own input."""
    finish = asyncio.create_task(session.finish())
    pending = {sender, finish}
    watcher = None
    if websocket is not None and callable(getattr(websocket, "receive", None)):
        watcher = asyncio.create_task(_watch_disconnect(websocket))
    try:
        while pending:
            watched = pending | {watcher} if watcher else pending
            done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            pending.difference_update(done)
    finally:
        if watcher is not None:
            pending.add(watcher)
        if pending:
            await await_owned_worker(_cancel_and_join(*pending))


class OverlapSpeechFeeder:
    """Coalesce overlap TTS phrases under backpressure and drain only active turns."""

    def __init__(self, session: Any, chunker: Any) -> None:
        self._session = session
        self._chunker = chunker
        self._uncommitted = False
        self._text_exhausted = False

    async def _push_phrase(self, phrase: str) -> None:
        text_to_push = f" {phrase}" if self._uncommitted else phrase
        try:
            await self._session.push_text(text_to_push)
        except RealtimeBackpressureError:
            if not self._text_exhausted:
                logger.debug("audio.chat.stream overlap text byte limit reached; dropping remaining overlap text")
            self._text_exhausted = True
            return
        try:
            await self._session.commit()
            self._uncommitted = False
        except RealtimeBackpressureError:
            self._uncommitted = True

    async def push_delta(self, delta: str, *, is_cancelled: Callable[[], bool]) -> None:
        if self._text_exhausted or is_cancelled():
            return
        for phrase in self._chunker.push(delta):
            if is_cancelled() or self._text_exhausted:
                return
            await self._push_phrase(phrase)
            await asyncio.sleep(0)

    async def flush_and_drain(self, sender: asyncio.Task | None, *, is_cancelled: Callable[[], bool]) -> bool:
        if is_cancelled():
            return False
        tail = self._chunker.flush().strip()
        if tail and not self._text_exhausted:
            await self._push_phrase(tail)
        if sender is not None and not is_cancelled():
            await drain(self._session, sender)
            return True
        return False
