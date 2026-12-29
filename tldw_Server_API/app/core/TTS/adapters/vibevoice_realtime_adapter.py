# vibevoice_realtime_adapter.py
# Description: VibeVoice Realtime TTS adapter skeleton (streaming text -> audio)
#
# Imports
import asyncio
import json
import math
import os
import socket
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse, urlunparse

#
# Third-party Imports
from loguru import logger

from ...LLM_Calls.bounded_daemon import await_owned_worker
from ...Security.egress import evaluate_url_policy
from ..realtime_session import RealtimeSessionConfig, RealtimeTTSSession
from ..tts_exceptions import (
    TTSProviderInitializationError,
    TTSProviderNotConfiguredError,
    TTSProviderUnavailableError,
)
from ..tts_validation import validate_tts_request
from ..utils import parse_bool

#
# Local Imports
from .base import (
    AudioFormat,
    ProviderStatus,
    TTSAdapter,
    TTSCapabilities,
    TTSRequest,
    TTSResponse,
)

#
#######################################################################################################################
#
# VibeVoice Realtime Adapter (Skeleton)


@dataclass(frozen=True)
class _WebSocketEgressValidation:
    """Validated websocket origin and DNS pins from the egress policy check."""

    policy_url: str
    hostname: str
    resolved_ips: tuple[str, ...]


class _PinnedWebSocketResolver:
    """Aiohttp-compatible resolver that pins a validated host to known IPs."""

    def __init__(self, hostname: str, resolved_ips: tuple[str, ...]) -> None:
        """Store the validated hostname and IP addresses for websocket pinning."""
        self._hostname = hostname.strip().rstrip(".").lower()
        self._resolved_ips = resolved_ips

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: int = socket.AF_INET,
    ) -> list[dict[str, Any]]:
        """Resolve the validated websocket hostname to the pinned IP set."""
        if host.strip().rstrip(".").lower() != self._hostname:
            return []
        return [
            {
                "hostname": host,
                "host": ip,
                "port": port,
                "family": socket.AF_INET6 if ":" in ip else socket.AF_INET,
                "proto": 0,
                "flags": socket.AI_NUMERICHOST,
            }
            for ip in self._resolved_ips
        ]

    async def close(self) -> None:
        """Release resolver resources."""
        return None


def _websocket_url_to_policy_url(ws_url: str) -> str:
    """Convert a websocket URL to a redacted HTTP(S) origin for egress checks."""
    try:
        parsed = urlparse(ws_url)
    except (TypeError, ValueError) as exc:
        raise TTSProviderInitializationError(
            "Invalid VibeVoice Realtime websocket URL",
            provider=VibeVoiceRealtimeAdapter.PROVIDER_KEY,
            details={"error": str(exc)},
        ) from exc

    scheme = (parsed.scheme or "").lower()
    try:
        port = parsed.port
    except ValueError as exc:
        raise TTSProviderInitializationError(
            "Invalid VibeVoice Realtime websocket URL port",
            provider=VibeVoiceRealtimeAdapter.PROVIDER_KEY,
            details={"error": str(exc)},
        ) from exc
    if scheme not in {"ws", "wss"}:
        raise TTSProviderInitializationError(
            "VibeVoice Realtime websocket URL must use ws:// or wss://",
            provider=VibeVoiceRealtimeAdapter.PROVIDER_KEY,
            details={"scheme": scheme or None},
        )
    hostname = parsed.hostname
    if not hostname:
        raise TTSProviderInitializationError(
            "VibeVoice Realtime websocket URL must include a hostname",
            provider=VibeVoiceRealtimeAdapter.PROVIDER_KEY,
        )
    policy_scheme = "https" if scheme == "wss" else "http"
    safe_host = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    safe_netloc = f"{safe_host}:{port}" if port is not None else safe_host
    return urlunparse((policy_scheme, safe_netloc, "", "", "", ""))


def _validate_websocket_egress(ws_url: str) -> _WebSocketEgressValidation:
    """Validate websocket egress and return resolved IPs for DNS pinning."""
    policy_url = _websocket_url_to_policy_url(ws_url)
    result = evaluate_url_policy(policy_url)
    if not result.allowed:
        raise TTSProviderInitializationError(
            f"VibeVoice Realtime websocket URL denied by egress policy: {result.reason}",
            provider=VibeVoiceRealtimeAdapter.PROVIDER_KEY,
            details={"reason": result.reason, "url": policy_url},
        )
    parsed = urlparse(policy_url)
    hostname = parsed.hostname or ""
    resolved_ips = tuple(
        str(ip).strip()
        for ip in (getattr(result, "resolved_ips", ()) or ())
        if str(ip).strip()
    )
    return _WebSocketEgressValidation(
        policy_url=policy_url,
        hostname=hostname,
        resolved_ips=resolved_ips,
    )


class VibeVoiceRealtimeAdapter(TTSAdapter):
    """
    Adapter skeleton for Microsoft VibeVoice-Realtime (0.5B).

    This adapter is intentionally minimal; it provides configuration wiring and
    capability metadata, while returning "unavailable" until a realtime backend
    is integrated (local or remote).
    """

    PROVIDER_KEY = "vibevoice_realtime"
    SUPPORTED_FORMATS: set[AudioFormat] = {
        AudioFormat.PCM,
        AudioFormat.WAV,
        AudioFormat.MP3,
        AudioFormat.OPUS,
        AudioFormat.FLAC,
    }
    SUPPORTED_LANGUAGES = {"en"}
    MAX_TEXT_LENGTH = 8192
    DEFAULT_SAMPLE_RATE = 24000

    def __init__(self, config: Optional[dict[str, Any]] = None):
        super().__init__(config)
        cfg = config or {}
        extra_cfg = cfg.get("extra_params") if isinstance(cfg.get("extra_params"), dict) else {}

        self.model_path = (
            cfg.get("vibevoice_realtime_model_path")
            or cfg.get("model_path")
            or extra_cfg.get("model_path")
            or "microsoft/VibeVoice-Realtime-0.5B"
        )
        self.device = (
            cfg.get("vibevoice_realtime_device")
            or cfg.get("device")
            or extra_cfg.get("device")
            or "cpu"
        )
        self.sample_rate = int(
            cfg.get("vibevoice_realtime_sample_rate")
            or cfg.get("sample_rate")
            or extra_cfg.get("sample_rate")
            or self.DEFAULT_SAMPLE_RATE
        )
        self.ws_url = (
            cfg.get("vibevoice_realtime_ws_url")
            or cfg.get("ws_url")
            or extra_cfg.get("ws_url")
            or os.getenv("VIBEVOICE_REALTIME_WS_URL")
        )
        self.ws_timeout = float(
            cfg.get("vibevoice_realtime_ws_timeout")
            or cfg.get("ws_timeout")
            or extra_cfg.get("ws_timeout")
            or os.getenv("VIBEVOICE_REALTIME_WS_TIMEOUT", "30")
        )
        self.ws_headers = self._coerce_headers(
            cfg.get("vibevoice_realtime_ws_headers")
            or cfg.get("ws_headers")
            or extra_cfg.get("ws_headers")
            or os.getenv("VIBEVOICE_REALTIME_WS_HEADERS")
        )
        self.auto_download = parse_bool(
            cfg.get("vibevoice_realtime_auto_download")
            or cfg.get("auto_download")
            or extra_cfg.get("auto_download"),
            default=False,
        )
        self.stream_chunk_ms = int(
            cfg.get("vibevoice_realtime_stream_chunk_ms")
            or cfg.get("stream_chunk_size_ms")
            or cfg.get("stream_chunk_ms")
            or extra_cfg.get("stream_chunk_size_ms")
            or extra_cfg.get("stream_chunk_ms")
            or 40
        )
    async def initialize(self) -> bool:
        """Initialize VibeVoice Realtime adapter (websocket backend)."""
        if not self.ws_url:
            raise TTSProviderNotConfiguredError(
                "VibeVoice Realtime websocket URL not configured",
                provider=self.PROVIDER_KEY,
            )
        self._status = ProviderStatus.AVAILABLE
        return True

    async def get_capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="VibeVoice-Realtime",
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=[],
            supported_formats=self.SUPPORTED_FORMATS,
            max_text_length=self.MAX_TEXT_LENGTH,
            supports_streaming=True,
            supports_voice_cloning=False,
            supports_emotion_control=False,
            supports_speech_rate=True,
            supports_pitch_control=False,
            supports_volume_control=False,
            supports_ssml=False,
            supports_phonemes=False,
            supports_multi_speaker=False,
            supports_background_audio=False,
            latency_ms=200,
            sample_rate=self.sample_rate,
            default_format=AudioFormat.PCM,
        )

    async def generate(self, request: TTSRequest) -> TTSResponse:
        """Realtime adapter does not yet support non-session generation."""
        # Validate input for consistent error handling.
        validate_tts_request(request, provider=self.PROVIDER_KEY)
        raise TTSProviderUnavailableError(
            "VibeVoice Realtime adapter is not yet implemented",
            provider=self.PROVIDER_KEY,
        )

    async def create_realtime_session(self, config: RealtimeSessionConfig) -> RealtimeTTSSession:
        """Create a realtime session backed by a websocket server."""
        if not await self.ensure_initialized():
            raise TTSProviderNotConfiguredError(
                "VibeVoice Realtime adapter not initialized",
                provider=self.PROVIDER_KEY,
            )
        session = _VibeVoiceRealtimeWebSocketSession(
            ws_url=self.ws_url,
            ws_headers=self.ws_headers,
            ws_timeout=self.ws_timeout,
            config=config,
        )
        await session.start()
        return session

    @staticmethod
    def _coerce_headers(raw: Any) -> Optional[dict[str, str]]:
        if raw is None:
            return None
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
        if isinstance(raw, str):
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                return None
        return None


class _VibeVoiceRealtimeWebSocketSession(RealtimeTTSSession):
    """Manage a validated websocket-backed VibeVoice realtime TTS session."""

    # Preserve aiohttp's message limit and allow just one queued audio frame.
    MAX_FRAME_BYTES = 4 * 1024 * 1024

    def __init__(
        self,
        *,
        ws_url: str,
        ws_headers: Optional[dict[str, str]],
        ws_timeout: float,
        config: RealtimeSessionConfig,
    ) -> None:
        self._ws_url = ws_url
        self._ws_headers = ws_headers
        self._ws_timeout = ws_timeout if math.isfinite(ws_timeout) and ws_timeout > 0 else 30.0
        self._config = config
        self._session = None
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        # The second slot is reserved for EOF, even if delivery has stopped.
        self._queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=2)
        self._room = asyncio.Event()
        self._room.set()
        self._finishing = False
        self._closed = False
        self._aborted = False
        self._error: Optional[Exception] = None
        self._release_task: Optional[asyncio.Task[None]] = None

    @property
    def drain_timeout(self) -> float:
        """Maximum seconds to finish the backend and deliver remaining audio."""
        return self._ws_timeout

    @property
    def error(self) -> Optional[Exception]:
        """Return the terminal backend or transport error, if one occurred."""
        return self._error

    async def start(self) -> None:
        """Validate outbound websocket policy and open the realtime backend session."""
        validation = await asyncio.to_thread(_validate_websocket_egress, self._ws_url)
        self._session = self._create_client(validation)
        try:
            self._ws = await self._session.ws_connect(
                self._ws_url,
                headers=self._ws_headers,
                timeout=self._ws_timeout,
                max_msg_size=self.MAX_FRAME_BYTES,
            )
            await self._send_config()
            self._recv_task = asyncio.create_task(self._recv_loop())
        except (Exception, asyncio.CancelledError):
            await self.close()
            raise

    @staticmethod
    def _create_client(validation: _WebSocketEgressValidation) -> Any:
        """Create a client using the addresses approved by the egress check."""
        try:
            import aiohttp
        except Exception as exc:
            raise TTSProviderInitializationError(
                "aiohttp is required for VibeVoice Realtime websocket sessions",
                provider="vibevoice_realtime",
                details={"error": str(exc)},
            ) from exc

        connector = None
        if validation.resolved_ips:
            connector = aiohttp.TCPConnector(
                resolver=_PinnedWebSocketResolver(validation.hostname, validation.resolved_ips),
                use_dns_cache=False,
            )

        return aiohttp.ClientSession(connector=connector)

    async def push_text(self, delta: str) -> None:
        if not delta or self._closed or self._finishing:
            return
        await self._send_json({"type": "text", "delta": delta})

    async def commit(self) -> None:
        if self._closed or self._finishing:
            return
        await self._send_json({"type": "commit"})

    async def finish(self) -> None:
        """End input once and let the concurrent audio sender drain the backend."""
        if self._closed or self._finishing:
            return
        self._finishing = True
        try:
            async with asyncio.timeout(self._ws_timeout):
                await self._send_json({"type": "final"})
                if self._recv_task is not None:
                    await asyncio.wait({self._recv_task})
        except asyncio.CancelledError:
            await self.close()
            raise
        except Exception as exc:
            self._error = exc
            await self.close()

    async def close(self) -> None:
        """Abort without sending final or waiting for downstream capacity."""
        self._aborted = True
        task = self._recv_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        # Cancellation can preempt the receiver before its finally runs.
        await self._close()

    async def audio_stream(self):
        """Release the next read only when this frame leaves the queue."""
        try:
            while True:
                chunk = await self._queue.get()
                if chunk is None or self._aborted:
                    return
                self._room.set()
                yield chunk
        finally:
            if not self._closed:
                await self.close()

    async def _send_config(self) -> None:
        payload = {
            "type": "config",
            "model": self._config.model,
            "voice": self._config.voice,
            "format": self._config.response_format,
            "speed": self._config.speed,
            "lang": self._config.lang_code,
            "extra_params": self._config.extra_params,
        }
        await self._send_json(payload)

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if not self._ws:
            return
        await self._ws.send_json(payload)

    async def _recv_loop(self) -> None:
        """Forward backend audio frames into the consumer queue until the session ends."""
        try:
            if not self._ws:
                return
            import aiohttp

            async for msg in self._ws:
                if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
                    break
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if len(msg.data) > self.MAX_FRAME_BYTES:
                        raise ValueError("VibeVoice audio frame too large")
                    if msg.data:
                        self._room.clear()
                        self._queue.put_nowait(msg.data)
                        await self._room.wait()
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        data = None
                    if not isinstance(data, dict):
                        continue
                    msg_type = str(data.get("type") or "").lower()
                    if msg_type == "done" and self._finishing:
                        return
                    if msg_type == "error":
                        logger.debug("VibeVoice realtime backend reported error")
                        self._error = RuntimeError("VibeVoice realtime backend error")
                        return
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    self._error = RuntimeError("VibeVoice realtime transport error")
                    return
            # aiohttp ends iteration on CLOSE, including abnormal closes.
            code = getattr(self._ws, "close_code", None)
            if not self._finishing or code not in (None, 1000, 1001):
                self._error = RuntimeError("VibeVoice backend closed unexpectedly")
        except Exception as exc:
            self._error = exc
        finally:
            await self._close()

    async def _close(self) -> None:
        """Wake the consumer once and release the transport even on cancellation."""
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)
            self._release_task = asyncio.create_task(self._release_transport())
        if self._release_task is not None:
            await await_owned_worker(self._release_task)

    async def _release_transport(self) -> None:
        """Bound the close handshake independently of the backend drain."""
        try:
            if self._ws is not None:
                async with asyncio.timeout(min(self._ws_timeout, 1.0)):
                    await self._ws.close()
        except Exception as exc:
            logger.debug("VibeVoice socket close failed ({})", type(exc).__name__)
        finally:
            self._ws = None
            if self._session is not None:
                try:
                    await self._session.close()
                except Exception as exc:
                    logger.debug("VibeVoice client close failed ({})", type(exc).__name__)
                self._session = None
