"""Regression tests for retro HTTP, Streaming, Redis, and Usage fixes (TASK-17897)."""

from __future__ import annotations

import asyncio
import io
import sqlite3
import types
import zlib
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import asyncpg
import httpx
import numpy as np
import pytest
import soundfile as sf

from tldw_Server_API.app.core import http_client as hc
from tldw_Server_API.app.core.Infrastructure import redis_factory as rf
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Streaming import speech_chat_service as speech_svc
from tldw_Server_API.app.core.Streaming.streams import SSEStream
from tldw_Server_API.app.core.Usage import pricing_catalog as pricing
from tldw_Server_API.app.core.Usage import usage_tracker

pytestmark = pytest.mark.unit
_URL = "http://93.184.216.34/file"


class _CountingBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closes = 0

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self:
            yield chunk

    def close(self) -> None:
        self.closes += 1

    async def aclose(self) -> None:
        self.close()


# --- PR #4735: http_client brotli and raw RFC 1951 deflate error capture ---


@pytest.mark.asyncio
async def test_brotli_error_body_is_captured_and_bounded() -> None:
    brotli = pytest.importorskip("brotli")
    # Ensure compressed payload exceeds max_bytes so wire reads stop on chunk 1.
    payload = brotli.compress((b"b" * 100_000) + (bytes(range(256)) * 2))
    assert len(payload) > 64
    error = _CountingBody(payload, b"unread")
    transport = httpx.MockTransport(lambda _: httpx.Response(400, headers={"Content-Encoding": "br"}, stream=error))
    async with hc.create_async_client(transport=transport, error_body_max_bytes=64) as client:
        response = await client.get(_URL)
        assert response.status_code == 400
        assert response.content == b"b" * 64
    assert (error.reads, error.closes) == (1, 1)

    # Also verify a tiny high-ratio brotli payload is bounded on decoded output.
    bomb = _CountingBody(brotli.compress(b"b" * 100_000))
    bomb_transport = httpx.MockTransport(lambda _: httpx.Response(400, headers={"Content-Encoding": "br"}, stream=bomb))
    async with hc.create_async_client(transport=bomb_transport, error_body_max_bytes=64) as client:
        response = await client.get(_URL)
        assert response.status_code == 400
        assert response.content == b"b" * 64
    assert (bomb.reads, bomb.closes) == (1, 1)


def test_brotli_unavailable_does_not_read_error_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hc, "_brotli", None)
    error = _CountingBody(b"encoded")
    transport = httpx.MockTransport(lambda _: httpx.Response(400, headers={"Content-Encoding": "br"}, stream=error))
    with hc.create_client(transport=transport, error_body_max_bytes=64) as client:
        response = client.get(_URL)
        assert response.status_code == 400
        assert response.content == b""
    assert (error.reads, error.closes) == (0, 1)


def test_raw_rfc1951_and_zlib_deflate_error_bodies_are_captured_and_bounded() -> None:
    raw_comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw_deflate = raw_comp.compress(b"raw-err-" * 1000) + raw_comp.flush()
    zlib_deflate = zlib.compress(b"zlib-err-" * 1000)

    for compressed, expected_prefix in ((raw_deflate, b"raw-err-"), (zlib_deflate, b"zlib-err-")):
        error = _CountingBody(compressed, b"unread")
        transport = httpx.MockTransport(
            lambda _, body=error: httpx.Response(502, headers={"Content-Encoding": "deflate"}, stream=body)
        )
        with hc.create_client(transport=transport, error_body_max_bytes=32) as client:
            response = client.get(_URL)
            assert response.status_code == 502
            assert len(response.content) == 32
            assert response.content.startswith(expected_prefix)
        assert (error.reads, error.closes) == (1, 1)


# --- PR #4733: speech_chat_service MP3 with estimated libmpg123 frame counts ---


def _id3v2_cbr_mp3_without_xing(sample_rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros((sample_rate, 1), dtype="float32"), sample_rate, format="MP3")
    raw = buf.getvalue()
    first_sync = raw.find(b"\xff\xfb")
    second_sync = raw.find(b"\xff\xfb", first_sync + 4) if first_sync >= 0 else -1
    assert second_sync > 0
    stripped = raw[second_sync:]
    id3_size = 2048
    synchsafe = bytes([(id3_size >> 21) & 0x7F, (id3_size >> 14) & 0x7F, (id3_size >> 7) & 0x7F, id3_size & 0x7F])
    return b"ID3\x03\x00\x00" + synchsafe + (b"\x00" * id3_size) + stripped


def test_id3v2_cbr_mp3_without_xing_header_decodes_despite_overestimated_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mp3_bytes = _id3v2_cbr_mp3_without_xing(44100)
    with sf.SoundFile(io.BytesIO(mp3_bytes)) as probe:
        assert probe.format == "MP3"
        declared = probe.frames
        actual = len(probe.read(dtype="float32"))
    assert declared > actual
    # Set max duration tight enough that declared exceeds it while actual fits.
    monkeypatch.setenv("AUDIO_CHAT_MAX_DURATION_SEC", str((actual + 512) / 44100))

    mono, rate = speech_svc._load_audio_to_mono_np(mp3_bytes)
    assert rate == 44100
    assert len(mono) == actual


# --- PR #4719: SSEStream.done(force=True) preserves queued frames & closes open control frame ---


@pytest.mark.asyncio
async def test_sse_done_force_preserves_queued_event_and_closes_open_control_frame() -> None:
    stream = SSEStream(heartbeat_interval_s=10.0, queue_maxsize=1, provider_control_passthru=True)
    # Fill the single queue slot with an open control-only line.
    await stream.send_raw_sse_line("event: summary")
    assert stream._queue.full()
    assert stream._frame_open is True

    await stream.done(force=True)

    emitted = [line async for line in stream.iter_sse()]
    assert emitted[0] == "event: summary\n"
    assert emitted[1] == "\n"
    assert emitted[2].strip().lower() == "data: [done]"


@pytest.mark.asyncio
async def test_sse_done_force_does_not_evict_queued_error_payload() -> None:
    stream = SSEStream(heartbeat_interval_s=10.0, queue_maxsize=1)
    await stream.send_json({"error": {"code": "upstream_failed", "message": "boom"}})
    assert stream._queue.full()

    await stream.done(force=True)

    emitted = [line async for line in stream.iter_sse()]
    assert len(emitted) == 2
    assert '"upstream_failed"' in emitted[0]
    assert emitted[1].strip().lower() == "data: [done]"


# --- PR #4710: create_async_redis_client closes client on CancelledError during ping() ---


@pytest.mark.asyncio
async def test_create_async_redis_client_closes_client_on_cancelled_ping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ping_started = asyncio.Event()
    closed = False

    class _StallingAsyncRedis:
        async def ping(self) -> bool:
            ping_started.set()
            await asyncio.Future()
            return True

        async def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(
        rf,
        "aioredis",
        types.SimpleNamespace(from_url=lambda *args, **kwargs: _StallingAsyncRedis()),
        raising=False,
    )

    task = asyncio.create_task(rf.create_async_redis_client(context="test-cancel", fallback_to_fake=False))
    await asyncio.wait_for(ping_started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed is True


# --- PR #4709: _get_tokens_daily_ledger handles PG/SQLite symmetrically without admission double-counting ---


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [sqlite3.OperationalError, asyncpg.UndefinedTableError])
async def test_backfill_ledger_init_failure_symmetric_and_does_not_record_usage_failure(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    registry = metrics_manager.MetricsRegistry()
    monkeypatch.setattr(metrics_manager, "_metrics_registry", registry)
    monkeypatch.setattr(usage_tracker, "_tokens_daily_ledger", None)
    monkeypatch.setattr(usage_tracker, "LedgerEntry", object())

    class _BrokenLedger:
        async def initialize(self) -> None:
            raise error_type("init failed")

    monkeypatch.setattr(usage_tracker, "ResourceDailyLedger", _BrokenLedger)

    await usage_tracker.backfill_legacy_tokens_to_ledger(entity_scope="user", entity_value="7")
    assert usage_tracker._tokens_daily_ledger is None
    assert registry.get_cumulative_counter_total("llm_usage_failures_total") == 0

    # Accounting path still records exactly 1 failure on either backend.
    monkeypatch.setattr(usage_tracker, "get_db_pool", AsyncMock(return_value=SimpleNamespace(execute=AsyncMock())))
    monkeypatch.setattr(usage_tracker, "compute_costs", Mock(return_value=(0.0, 0.0, 0.0, False)))
    await usage_tracker.log_llm_usage(
        user_id=7,
        key_id=None,
        provider="openai",
        model="gpt-4o-mini",
        operation="chat",
        endpoint="internal",
        status=200,
        latency_ms=1,
        prompt_tokens=3,
        completion_tokens=2,
    )
    assert registry.get_cumulative_counter_total("llm_usage_failures_total") == 1
    assert [(v.value, v.labels) for v in registry.values["llm_usage_failures_total"]] == [
        (1.0, {"stage": "ledger"})
    ]


# --- PR #4700: pricing_catalog._contains_model symmetric dot boundary ---


def test_contains_model_dot_boundary_is_symmetric() -> None:
    assert pricing._contains_model("gpt-4o-mini.2025", "gpt-4o-mini") is True
    assert pricing._contains_model("gpt-5.4-pro.2", "gpt-5.4-pro") is True
    assert pricing._contains_model("org.gpt-4o-mini", "gpt-4o-mini") is True
    assert pricing._contains_model("gpt-4.prod", "gpt-4") is True
    # Decimal version numbers must never split on either left or right boundary.
    assert pricing._contains_model("gpt-4.5-pro", "5-pro") is False
    assert pricing._contains_model("gpt-4.9", "gpt-4") is False
    assert pricing._contains_model("claude-sonnet-4.5", "claude-sonnet-4") is False


def test_family_rates_selects_dotted_mini_and_pro_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    isolated = pricing.PricingCatalog()
    mini = {"prompt": 0.00015, "completion": 0.0006}
    base = {"prompt": 0.0025, "completion": 0.01}
    pro = {"prompt": 0.03, "completion": 0.12}
    standard = {"prompt": 0.0025, "completion": 0.01}
    isolated._catalog = {
        "openai": {
            "gpt-4o": base,
            "gpt-4o-mini": mini,
            "gpt-5.4": standard,
            "gpt-5.4-pro": pro,
        }
    }
    monkeypatch.setattr(pricing, "_DEFAULT_CATALOG", isolated)

    assert isolated.get_rate_details("openai", "gpt-4o-mini.2025") == (mini, True)
    assert isolated.get_rate_details("openai", "gpt-5.4-pro.2") == (pro, True)
