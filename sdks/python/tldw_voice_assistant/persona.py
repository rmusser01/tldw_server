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
CAPTURE_SECONDS = 10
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


async def _response_object(response: aiohttp.ClientResponse) -> dict:
    try:
        body = await response.json()
    except ValueError as exc:
        raise CompanionError("Invalid Persona response") from exc
    if not isinstance(body, dict):
        raise CompanionError("Expected a Persona response object")
    return body


async def _probe(http: aiohttp.ClientSession, origin: URL) -> None:
    async with http.get(origin / "api/v1/persona/live/sessions", params={"limit": 1}, timeout=3) as response:
        if response.status != 200 or not isinstance((await _response_object(response)).get("sessions"), list):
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
        try:
            event = json.loads(msg.data)
        except ValueError as exc:
            raise CompanionError("Invalid Persona event") from exc
        if not isinstance(event, dict):
            raise CompanionError("Invalid Persona event")
        if event.get("session_id") != sid:
            continue
        code = event.get("reason_code")
        if code is not None and (not isinstance(code, str) or not re.fullmatch(r"[A-Z0-9_]{1,100}", code)):
            raise CompanionError("Invalid Persona reason code")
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
                "SESSION_TERMINAL",
                "WAKE_DEACTIVATED",
                "TURN_CANCELLED",
            }
        ):
            raise CompanionError(f"Persona Live declined the turn: {code}")
        return event


async def _notice(ws: aiohttp.ClientWebSocketResponse, sid: str, code: str, turn: str | None = None) -> None:
    while True:
        event = await _event(ws, sid)
        if event.get("event") == "notice" and event.get("reason_code") == code:
            if turn is None or event.get("client_message_id") == turn:
                return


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
    await _notice(ws, sid, "VOICE_CONFIG_UPDATED")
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
    await _notice(ws, sid, "WAKE_ACTIVATION_ACCEPTED")


async def _send_command(
    ws: aiohttp.ClientWebSocketResponse, sid: str, turn: str, mic: Mic, stopped: Callable[[], bool]
) -> None:
    if stopped():
        return
    meta = {"session_id": sid, "client_message_id": turn}
    with mic() as read:
        log.info("Ready for one command")
        # Server VAD normally commits sooner. Bound manual-mode capture as well.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CAPTURE_SECONDS
        while not stopped() and loop.time() < deadline:
            try:
                data = await asyncio.wait_for(read(), deadline - loop.time())
            except asyncio.TimeoutError:
                if loop.time() < deadline:
                    raise
                break
            # The final read and server commit can complete in the same loop tick.
            if stopped() or loop.time() >= deadline:
                break
            payload = dict(
                meta, type="audio_chunk", audio_format="pcm16", bytes_base64=base64.b64encode(data).decode("ascii")
            )
            try:
                await asyncio.wait_for(ws.send_json(payload), deadline - loop.time())
            except asyncio.TimeoutError as exc:
                # Never ask the server to act on a partially uploaded command.
                raise CompanionError("Command upload timed out") from exc
    if not stopped():
        await ws.send_json(dict(meta, type="voice_commit"))


async def _reply(ws: aiohttp.ClientWebSocketResponse, sid: str, turn: str, mic: Mic) -> bytes:
    committed = asyncio.create_task(_notice(ws, sid, "VOICE_TURN_COMMITTED", turn))
    sender = asyncio.create_task(_send_command(ws, sid, turn, mic, committed.done))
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
    audio_format = None
    while True:
        header = await _event(ws, sid)
        if header.get("event") == "tool_plan":
            raise CompanionError("Persona Live proposed a tool plan; companion does not confirm plans")
        if header.get("event") != "tts_audio":
            continue
        if count is None:
            count = header.get("chunk_count")
            audio_format = header.get("audio_format")
        if (
            header.get("client_message_id") != turn
            or type(header.get("chunk_count")) is not int
            or not 1 <= count <= 4096
            or header.get("chunk_count") != count
            or type(header.get("chunk_index")) is not int
            or header.get("chunk_index") != index
            or audio_format not in ("mp3", "wav")
            or header.get("audio_format") != audio_format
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
        session = (await _response_object(response)).get("session")
    if not isinstance(session, dict) or session.get("persona_id") != route.persona_id:
        raise CompanionError("Unexpected live session")
    sid = session.get("session_id")
    if not isinstance(sid, str) or not re.fullmatch(r"[\w-]+", sid):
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
