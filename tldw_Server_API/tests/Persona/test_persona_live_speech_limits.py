"""Bound speech before emitting ordered Persona Live audio frames."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
from tldw_Server_API.app.core.Persona import live_stream_helpers, live_stream_voice, live_tts
from tldw_Server_API.app.core.Persona.live_voice_runtime import PersonaLiveVoiceRegistry
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.fish_s2_adapter import FishS2Adapter
from tldw_Server_API.tests.Persona.test_persona_live_tts_providers import (
    selected_service,  # noqa: F401 -- pytest discovers the imported fixture by name.
)

pytestmark = pytest.mark.integration


@pytest.fixture
def live_voice(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Capture the Live emitter's actual notice, metadata and binary order."""
    events = []

    async def notice(**event: Any) -> None:
        events.append(event)

    async def record(data: Any) -> None:
        events.append(data)

    registry = PersonaLiveVoiceRegistry()
    key = {"user_id": "42", "session_id": "s", "connection_id": "c"}
    registry.complete_preparation(**key, token=registry.begin_preparation(**key))
    monkeypatch.setattr(live_stream_voice, "persona_live_voice_registry", registry)
    return SimpleNamespace(
        authenticated_user_id="42",
        connection_user_id="42",
        voice_connection_id="c",
        ws=None,
        deps=persona_ep,
        session_manager=SimpleNamespace(get_preferences=lambda **kwargs: {"last_turn_type": "voice_commit"}),
        persona_live_stt_state_by_session={
            "s": {
                "voice_runtime": {"tts_provider": "openai", "tts_voice": "nova"},
                "client_message_id": "turn",
                "tts_streaming": True,
            }
        },
        tts_chunk_size_bytes=3,
        tts_max_chunks=2,
        tts_max_total_bytes=8,
        tts_max_in_flight_chunks=2,
        tts_in_flight_by_session={"s": 0},
        tts_seq_by_session={"s": 7},
        tts_audio_send_lock=asyncio.Lock(),
        _emit_notice=notice,
        _ensure_current_turn=lambda session_id: None,
        stream=SimpleNamespace(send_json=record, ws=SimpleNamespace(send_bytes=record)),
        events=events,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocks,byte_cap,reads,expected,truncated",
    [
        ([b"ab"] * 1000, 8, 4, [b"aba", b"bab"], True),
        ([b"ab"] * 1000, 5, 3, [b"aba", b"ba"], True),
        ([b"abcdef" * 10000, b"unused"], 8, 1, [b"abc", b"def"], True),
        ([b"abc", b"", b"def"], 8, 3, [b"abc", b"def"], False),
        ([b"abc", b"de"], 5, 2, [b"abc", b"de"], False),
        ([b"", b"ab"], 8, 2, [b"ab"], False),
    ],
)
async def test_live_speech_caps_provider_reads_and_pairs_frames(
    live_voice: Any,
    selected_service: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    blocks: list[bytes],
    byte_cap: int,
    reads: int,
    expected: list[bytes],
    truncated: bool,
) -> None:
    """Only a boundary-sized response needs to look ahead for truncation."""
    pulled = 0

    async def speech(**kwargs: Any) -> Any:
        nonlocal pulled
        try:
            for block in blocks:
                pulled += 1
                yield block
        finally:
            live_voice.events.append("closed")

    selected_service.generate_speech = speech
    live_voice.tts_max_total_bytes = byte_cap
    await live_stream_voice._emit_persona_live_tts_for_assistant_text(live_voice, session_id="s", assistant_text="Hi")
    assert pulled == reads  # nosec B101
    closed, *events = live_voice.events
    assert closed == "closed"  # nosec B101
    if truncated:
        notice = events.pop(0)
        assert (notice["reason_code"], notice["level"], notice["client_message_id"]) == (  # nosec B101
            "TTS_OUTPUT_TRUNCATED",
            "warning",
            "turn",
        )
    assert events[1::2] == expected  # nosec B101
    for index, header in enumerate(events[::2]):
        assert (header["event"], header["client_message_id"], header["audio_format"]) == (  # nosec B101
            "tts_audio",
            "turn",
            "mp3",
        )
        assert (header["seq"], header["chunk_index"], header["chunk_count"]) == (  # nosec B101
            7 + index,
            index,
            len(expected),
        )


@pytest.mark.asyncio
async def test_live_speech_falls_back_to_mp3_when_format_missing(live_voice: Any) -> None:
    """An empty codec hint preserves the Live default."""

    async def generate(*args: Any, **kwargs: Any) -> tuple[bytes, str]:
        return b"abc", ""

    live_voice.deps = SimpleNamespace(_generate_persona_live_tts_audio=generate)
    await live_stream_voice._emit_persona_live_tts_for_assistant_text(live_voice, session_id="s", assistant_text="Hi")
    header, audio = live_voice.events
    assert (header["audio_format"], audio) == ("mp3", b"abc")  # nosec B101


@pytest.mark.asyncio
async def test_oversized_provider_block_returns_only_requested_prefix(
    selected_service: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
) -> None:
    """The WebSocket chunker must never receive the oversized provider payload."""
    audio, codec = await persona_ep._generate_persona_live_tts_audio("Hi", provider="openai", voice="nova", max_bytes=5)
    assert (audio, codec) == (b"provi", "mp3")  # nosec B101


@pytest.mark.asyncio
async def test_prepare_persona_speech_disables_streaming_when_format_cannot_stream(
    selected_service: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
) -> None:
    """Fish S2 native_http supports mp3 synthesis but rejects mp3 streaming."""
    adapter = FishS2Adapter({"backend": "native_http"})
    adapter._initialized = True
    adapter._capabilities = await adapter.get_capabilities()
    selected_service.adapter = adapter

    is_valid, err = await adapter.validate_request(
        TTSRequest(text="Hello", voice="ref-1", format=AudioFormat.MP3, stream=True)
    )
    assert is_valid is False and err and "wav" in err.lower()  # nosec B101
    is_valid_wav, err_wav = await adapter.validate_request(
        TTSRequest(text="Hello", voice="ref-1", format=AudioFormat.WAV, stream=True)
    )
    assert (is_valid_wav, err_wav) == (True, None)  # nosec B101
    assert await live_tts.prepare_persona_speech({"tts_provider": "fish_s2", "tts_voice": "ref-1"}) is False  # nosec B101


def test_clamp_persona_live_helpers_reject_non_finite_booleans_and_fractional_ints() -> None:
    """Malformed float/int settings fall back to their safe default instead of clamping."""
    for bad_float in ("NaN", float("nan"), float("inf"), float("-inf"), True, False, None, "abc"):
        assert (
            live_stream_helpers._clamp_persona_live_float(bad_float, default=0.5, min_value=0.0, max_value=1.0) == 0.5
        )  # nosec B101
    assert live_stream_helpers._clamp_persona_live_float("1.5", default=0.5, min_value=0.0, max_value=1.0) == 1.0  # nosec B101

    for bad_int in (True, False, 51.9, "51.9", float("nan"), float("inf"), None, "abc"):
        assert live_stream_helpers._clamp_persona_live_int(bad_int, default=10, min_value=1, max_value=100) == 10  # nosec B101
    assert live_stream_helpers._clamp_persona_live_int(51.0, default=10, min_value=1, max_value=100) == 51  # nosec B101
    assert live_stream_helpers._clamp_persona_live_int("200", default=10, min_value=1, max_value=100) == 100  # nosec B101
