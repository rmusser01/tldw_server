"""One-shot Persona Live protocol. No pre-wake samples leave listen()."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass

import aiohttp
from yarl import URL

POLL_SECONDS = 5
MAX_REPLY = 8 * 1024 * 1024
Mic = Callable[[], AbstractContextManager[Callable[[], Awaitable[bytes]]]]
Detector = Callable[[], Callable[[bytes], str]]
log = logging.getLogger(__name__)


class CompanionError(RuntimeError):
    """A failed turn must be discarded, never resumed or replayed."""


@dataclass(frozen=True)
class Route:
    phrase: str
    persona_id: str
    stt: dict
    tts: dict


def routes(items: list[dict]) -> dict[str, Route]:
    """Use Persona Live's punctuation and whitespace equivalence."""
    result = {}
    if not isinstance(items, list) or not items:
        raise ValueError("Configure at least one route")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Expected a route object")
        phrase, persona = item.get("phrase"), item.get("persona_id")
        if not isinstance(phrase, str) or not isinstance(persona, str) or not persona.strip():
            raise ValueError("Each route needs a phrase and persona_id")
        key = " ".join(re.sub(r"[^\w\s]+|_", " ", phrase.lower()).split())
        if not key or key in result:
            raise ValueError("Empty or ambiguous wake phrase")
        stt = item.get("stt", {"model": "base"})
        tts = item.get("tts", {"provider": "tldw", "voice": "af_heart"})
        if not isinstance(stt, dict) or not isinstance(tts, dict):
            raise ValueError("stt and tts must be objects")
        result[key] = Route(phrase.strip(), persona.strip(), stt, tts)
    return result


def server_origin(raw: str) -> URL:
    """Validate with the HTTP client's parser; never resolve a cleartext hostname."""
    url = URL(raw)
    host = url.raw_host
    if (
        not host
        or url.scheme not in {"https", "http"}
        or url.raw_user is not None
        or url.raw_password is not None
        or url.path != "/"
        or url.query_string
        or url.fragment
        or "%" in host
    ):
        raise ValueError("Expected an HTTP(S) origin without credentials, path or query")
    if host == "localhost" and url.scheme == "http":
        url = url.with_host("127.0.0.1")
    elif url.scheme == "http":
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError("Non-loopback servers require HTTPS")
    return url.origin()


async def _reject_redirect(*args) -> None:
    # ws_connect can otherwise follow a redirect with the custom API key header.
    raise CompanionError("Refusing a Persona server redirect")


def client(api_key: str, token: str | None = None) -> aiohttp.ClientSession:
    if bool(api_key) == bool(token):
        raise ValueError("Set exactly one of TLDW_API_KEY or TLDW_TOKEN")
    headers = {"X-API-KEY": api_key} if api_key else {"Authorization": f"Bearer {token}"}
    trace = aiohttp.TraceConfig()
    trace.on_request_redirect.append(_reject_redirect)
    return aiohttp.ClientSession(
        headers=headers, trace_configs=[trace], timeout=aiohttp.ClientTimeout(total=10), trust_env=False
    )


async def _probe(http: aiohttp.ClientSession, origin: URL) -> None:
    async with http.get(origin / "api/v1/persona/live/sessions", params={"limit": 1}, timeout=3) as response:
        body = await response.json() if response.status == 200 else None
        if not isinstance(body, dict) or not isinstance(body.get("sessions"), list):
            raise CompanionError(f"Persona Live unavailable (HTTP {response.status})")


async def listen(http: aiohttp.ClientSession, origin: URL, detector: Detector, mic: Mic) -> str:
    """Bound the lifetime of an idle microphone to authenticated server liveness."""
    origin = server_origin(str(origin))
    await _probe(http, origin)
    detect = detector()

    async def spot() -> str:
        with mic() as read:
            log.info("Listening locally for a wake phrase")
            while True:
                key = detect(await read())
                if key:
                    return key

    task = asyncio.create_task(spot())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=POLL_SECONDS)
            if done:
                return task.result()
            await _probe(http, origin)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _event(ws: aiohttp.ClientWebSocketResponse, sid: str) -> dict:
    while True:
        msg = await ws.receive()
        if msg.type != aiohttp.WSMsgType.TEXT:
            raise CompanionError("Voice stream interrupted")
        event = json.loads(msg.data)
        if not isinstance(event, dict):
            raise CompanionError("Invalid Persona event")
        if event.get("session_id") != sid:
            continue
        code = event.get("reason_code")
        if (
            event.get("level") == "error"
            or event.get("ready") is False
            or code
            in {
                "WAKE_ACTIVATION_REJECTED",
                "WAKE_ACTIVATION_EXPIRED",
                "VOICE_TRIGGER_NOT_HEARD",
                "VOICE_EMPTY_COMMAND_AFTER_TRIGGER",
                "TTS_BACKPRESSURE_DROP",
                "TTS_SEND_FAILED",
                "TTS_UNAVAILABLE_TEXT_ONLY",
                "AUDIO_RATE_LIMITED",
                "VOICE_STOPPED",
            }
        ):
            raise CompanionError(f"Persona Live declined the turn: {code}")
        return event


async def _prepare(ws: aiohttp.ClientWebSocketResponse, sid: str, route: Route, turn: str) -> None:
    await ws.send_json(
        {
            "type": "voice_config",
            "session_id": sid,
            "voice": {"trigger_phrases": [route.phrase], "wake_behavior": "one_shot"},
            "stt": route.stt,
            "tts": route.tts,
        }
    )
    while (await _event(ws, sid)).get("reason_code") != "VOICE_CONFIG_UPDATED":
        pass
    await ws.send_json({"type": "voice_prepare", "session_id": sid, "client_message_id": turn})
    while True:
        event = await _event(ws, sid)
        if (
            event.get("event") == "voice_readiness"
            and event.get("ready") is True
            and event.get("reason_code") == "VOICE_READY"
            and event.get("client_message_id") == turn
        ):
            break
    await ws.send_json(
        {
            "type": "wake_activation",
            "session_id": sid,
            "matched_phrase": route.phrase,
            "detector_kind": "native_companion",
        }
    )
    while (await _event(ws, sid)).get("reason_code") != "WAKE_ACTIVATION_ACCEPTED":
        pass


async def _send_command(ws: aiohttp.ClientWebSocketResponse, sid: str, turn: str, mic: Mic) -> None:
    meta = {"session_id": sid, "client_message_id": turn}
    with mic() as read:
        log.info("Ready for one command")
        # Server VAD normally commits sooner. Bound manual-mode capture as well.
        deadline = asyncio.get_running_loop().time() + 10
        while asyncio.get_running_loop().time() < deadline:
            data = await read()
            await ws.send_json(
                dict(
                    meta, type="audio_chunk", audio_format="pcm16", bytes_base64=base64.b64encode(data).decode("ascii")
                )
            )
    await ws.send_json(dict(meta, type="voice_commit"))


async def _committed(ws: aiohttp.ClientWebSocketResponse, sid: str, turn: str) -> None:
    while True:
        event = await _event(ws, sid)
        if event.get("reason_code") == "VOICE_TURN_COMMITTED" and event.get("client_message_id") == turn:
            return


async def _reply(ws: aiohttp.ClientWebSocketResponse, sid: str, turn: str, mic: Mic) -> bytes:
    sender = asyncio.create_task(_send_command(ws, sid, turn, mic))
    committed = asyncio.create_task(_committed(ws, sid, turn))
    try:
        await asyncio.wait({sender, committed}, return_when=asyncio.FIRST_COMPLETED)
        if sender.done():
            sender.result()
        await committed
    finally:
        sender.cancel()
        committed.cancel()
        await asyncio.gather(sender, committed, return_exceptions=True)

    audio = bytearray()
    index = 0
    count = None
    while True:
        header = await _event(ws, sid)
        if header.get("event") != "tts_audio":
            continue
        if count is None:
            count = header.get("chunk_count")
        if (
            header.get("client_message_id") != turn
            or type(count) is not int
            or not 1 <= count <= 4096
            or header.get("chunk_count") != count
            or header.get("chunk_index") != index
            or header.get("audio_format") not in {"mp3", "wav"}
        ):
            raise CompanionError("Invalid or unrelated speech chunk")
        chunk = await ws.receive()
        if chunk.type != aiohttp.WSMsgType.BINARY or not chunk.data or len(audio) + len(chunk.data) > MAX_REPLY:
            raise CompanionError("Missing or oversized speech data")
        audio.extend(chunk.data)
        index += 1
        if index == count:
            return bytes(audio)


async def once(
    http: aiohttp.ClientSession,
    origin: URL,
    mapping: dict[str, Route],
    detector: Detector,
    mic: Mic,
    play: Callable[[bytes], None],
    cue: Callable[[], None] | None = None,
) -> None:
    """Create only private, one-shot sessions. Never resume or stop the browser's session."""
    origin = server_origin(str(origin))
    key = await listen(http, origin, detector, mic)
    route = mapping[key]
    sessions = origin / "api/v1/persona/live/sessions"
    turn = uuid.uuid4().hex
    body = {
        "persona_id": route.persona_id,
        "reuse_policy": "create_new",
        "surface": "native_companion",
        "idempotency_key": turn,
    }
    async with http.post(sessions, json=body) as response:
        response.raise_for_status()
        session = (await response.json())["session"]
    sid = session["session_id"]
    if session["persona_id"] != route.persona_id or not re.fullmatch(r"[\w-]+", sid):
        raise CompanionError("Unexpected live session")
    try:
        url = (origin / "api/v1/persona/stream").with_scheme("wss" if origin.scheme == "https" else "ws")
        async with http.ws_connect(url, heartbeat=5) as ws:
            await asyncio.wait_for(_prepare(ws, sid, route, turn), 90)
            if cue:
                await asyncio.to_thread(cue)
            data = await asyncio.wait_for(_reply(ws, sid, turn, mic), 120)
    finally:
        try:
            async with http.post(sessions / sid / "stop", timeout=4) as response:
                response.raise_for_status()
        except (aiohttp.ClientError, asyncio.TimeoutError, CompanionError):
            log.warning("Could not confirm session stop; check Persona Live")
    await asyncio.to_thread(play, data)
