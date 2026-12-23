"""Meeting insights must obey the stream policy and remain bounded under load."""

import asyncio
import json
import threading

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Insights import (
    LiveInsightSettings,
    LiveMeetingInsights,
)

pytestmark = pytest.mark.unit


class Socket:
    def __init__(self):
        self.frames = []

    async def send_json(self, frame):
        self.frames.append(frame)


def segment(number, text):
    return {"segment_id": number, "is_final": True, "text": text, "audio": b"x" * 1000}


def summary(text="done"):
    content = {
        "summary": [text],
        "action_items": [{"description": text, "owner": text}],
        "topics": [text],
        "decisions": [text],
    }
    return {"choices": [{"message": {"content": json.dumps(content)}}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("redact", [False, True])
async def test_provider_and_generated_fields_follow_socket_policy(monkeypatch, redact):
    person = "speaker@example.test"
    prompts = []
    socket = Socket()
    policy = stt_policy.STTPolicy(42, True, 0, redact, True, ["email"])
    proxy = stt_policy.RedactingWebSocketProxy(socket, policy=policy)

    class Moderation:
        def _load_builtin_pii_rules(self):
            return []

        def redact_text(self, text, policy):
            return text.replace(person, "[PII]")

        def redact_texts(self, texts, policy):
            return [self.redact_text(text, policy) for text in texts]

    monkeypatch.setattr(stt_policy, "get_moderation_service", Moderation)

    def provider(**kwargs):
        prompts.append(kwargs["messages_payload"][-1]["content"])
        return summary(person)

    settings = LiveInsightSettings(enabled=True, summary_interval_seconds=0)
    engine = LiveMeetingInsights(proxy, settings, chat_call=provider)
    for _ in range(2):
        await engine.on_transcript(dict(segment(1, "Discuss " + person), speaker=person))
        await engine.on_commit("Discuss " + person)
        await engine.reset()
    await engine.close()
    assert [f["stage"] for f in socket.frames] == ["live", "final"] * 2
    assert len(prompts) == 4
    for prompt, frame in zip(prompts, socket.frames, strict=True):
        expected = "[PII]" if redact else person
        assert "Discuss " + expected in prompt
        assert (person not in prompt) == redact
        assert frame["summary"] == frame["topics"] == frame["decisions"] == [expected]
        assert frame["action_items"] == [{"description": expected, "owner": expected}]


@pytest.mark.asyncio
async def test_slow_provider_coalesces_and_drains_ten_thousand_segments():
    socket = Socket()
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    prompts = []

    def provider(**kwargs):
        prompts.append(kwargs["messages_payload"][-1]["content"])
        loop.call_soon_threadsafe(started.set)
        if not release.wait(15):
            raise TimeoutError
        return summary()

    settings = LiveInsightSettings(
        enabled=True,
        summary_interval_seconds=0,
        context_window_segments=2,
        max_context_chars=40,
        final_summary_max_chars=80,
    )
    engine = LiveMeetingInsights(socket, settings, chat_call=provider)
    try:
        await engine.on_transcript(segment(1, "first"))
        await asyncio.wait_for(started.wait(), 5)
        for i in range(2, 10001):
            await engine.on_transcript(segment(i, f"point {i}"))
        assert len(engine._pending) == 1
        assert len(engine._segments) <= 10
        assert all("audio" not in s for s in engine._segments)
        assert sum(len(s["text"]) for s in engine._segments) <= 80
    finally:
        release.set()
        await engine.on_commit(None)
        await engine.close()
    assert len(prompts) == 3
    assert [m["stage"] for m in socket.frames] == ["live", "live", "final"]
    assert socket.frames[1]["source"]["segment_range"] == [9999, 10000]
    assert socket.frames[2]["source"]["total_segments"] == 10000
    assert socket.frames[2]["source"]["coverage"] == "partial"
    assert "point 10000" in prompts[-1] and "first" not in prompts[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_partial_final_prompt_and_source_when_early_decision_does_not_fit(live):
    socket = Socket()
    prompts = []

    def provider(**kwargs):
        prompts.append(kwargs["messages_payload"][-1]["content"])
        if live and len(prompts) == 1:
            raise ValueError("prior live call failed")
        return summary()

    settings = LiveInsightSettings(
        enabled=True, summary_interval_seconds=0, live_updates=live, final_summary_max_chars=12
    )
    engine = LiveMeetingInsights(socket, settings, chat_call=provider)
    await engine.on_transcript(segment(1, "early decision"))
    await engine.on_transcript(segment(2, "late verdict"))
    await engine.on_commit("early decision late verdict")
    await engine.close()
    assert len(prompts) == 1 + int(live)
    assert "late verdict" in prompts[-1] and "early decision" not in prompts[-1]
    assert "entire session" not in prompts[-1] and "excerpt" in prompts[-1]
    source = socket.frames[-1]["source"]
    assert source["coverage"] == "partial"
    assert source["included_chars"] == 12
    assert source["omitted_chars"] == 15
    assert source["total_segments"] == 2
    assert source.get("segment_range") != [1, 2]


@pytest.mark.asyncio
async def test_short_final_preserves_source_and_reset_forgets_previous_window():
    socket = Socket()
    engine = LiveMeetingInsights(
        socket, LiveInsightSettings(enabled=True, live_updates=False), chat_call=lambda **kw: summary()
    )
    await engine.on_transcript(segment(1, "x" * 1000000))
    assert len(engine._segments[0]["text"]) <= 12000
    await engine.reset()
    await engine.on_transcript(segment(1, "short"))
    await engine.on_commit("short")
    await engine.close()
    assert len(socket.frames) == 1
    source = socket.frames[0]["source"]
    assert source["coverage"] == "full" and source["omitted_chars"] == 0
    assert source["segment_range"] == [1, 1] and source["total_segments"] == 1


@pytest.mark.parametrize("value", [0, -1, "bad", None, float("inf"), 10**20])
def test_limits_have_finite_positive_server_bounds(value):
    settings = LiveInsightSettings.from_client_payload(
        {"context_window_segments": value, "max_context_chars": value, "final_summary_max_chars": value}
    )
    assert 1 <= settings.context_window_segments <= 256
    assert 1 <= settings.max_context_chars <= 24000
    assert 1 <= settings.final_summary_max_chars <= 48000


@pytest.mark.asyncio
async def test_disabled_insights_do_not_retain_or_dispatch():
    socket = Socket()
    engine = LiveMeetingInsights(socket, LiveInsightSettings(), chat_call=lambda **kw: pytest.fail("unexpected"))
    await engine.on_transcript(segment(1, "abc"))
    await engine.on_commit("abc")
    await engine.close()
    assert not engine._segments
    assert not socket.frames


@pytest.mark.asyncio
async def test_close_cancels_live_worker_and_coalesced_request(monkeypatch):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    socket = Socket()

    async def wait_for_close(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    settings = LiveInsightSettings(enabled=True, summary_interval_seconds=0)
    engine = LiveMeetingInsights(socket, settings)
    monkeypatch.setattr(engine, "_call_llm", wait_for_close)
    await engine.on_transcript(segment(1, "live"))
    await asyncio.wait_for(started.wait(), 2)
    await engine.on_transcript(segment(2, "coalesced"))
    await asyncio.wait_for(engine.close(), 2)
    await engine.on_commit("live coalesced")
    assert cancelled.is_set()
    assert not engine._pending
    assert not socket.frames


@pytest.mark.asyncio
async def test_parakeet_commit_obeys_policy_at_both_model_boundaries(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming import transcriber
    from tldw_Server_API.tests.Audio.test_ws_transcribe_control_v2_integration import (
        _audio_frame,
        _DummyWebSocket,
        _strict_config,
    )
    from tldw_Server_API.tests.unit.test_moderation_execution_service import make_service

    prompts = []
    person = "private@example.com"
    service = make_service()
    monkeypatch.setattr(stt_policy, "get_moderation_service", lambda: service)
    monkeypatch.setattr(transcriber, "_variant_decode_fn", lambda *_: lambda audio, rate: "Ask " + person)

    def provider(**kwargs):
        prompts.append(kwargs["messages_payload"][-1]["content"])
        return summary(person)

    monkeypatch.setattr(LiveMeetingInsights, "_adapter_chat_call", staticmethod(provider))
    ws = _DummyWebSocket(
        [
            {
                **_strict_config(),
                "model": "parakeet",
                "enable_partial": False,
                "insights": {"enabled": True, "summary_interval_seconds": 0},
            },
            _audio_frame(123),
            {"type": "commit"},
            {"type": "stop"},
        ]
    )
    policy = stt_policy.STTPolicy(42, True, 0, True, True, ["email"])
    proxy = stt_policy.RedactingWebSocketProxy(ws, policy=policy)
    await unified.handle_unified_websocket(proxy, unified.UnifiedStreamingConfig(enable_vad=False))
    insights = [f for f in ws.sent if f["type"] == "insight"]
    assert [f["stage"] for f in insights] == ["live", "final"]
    assert len(prompts) == 2
    assert person not in str(prompts) and person not in str(insights)
    assert all("Ask [PII]" in prompt for prompt in prompts)


@pytest.mark.asyncio
async def test_policy_failure_blocks_provider_and_retry_rechecks_commit(monkeypatch):
    socket = Socket()
    policy = stt_policy.STTPolicy(42, True, 0, True, True, [])
    proxy = stt_policy.RedactingWebSocketProxy(socket, policy=policy)
    prompts = []
    available = False

    class Moderation:
        def _load_builtin_pii_rules(self):
            return []

        def redact_texts(self, texts, policy):
            if not available:
                raise RuntimeError("failed to moderate private name")
            return [t.replace("private name", "[PII]") for t in texts]

    def provider(**kwargs):
        prompts.append(kwargs["messages_payload"][-1]["content"])
        return summary("private name")

    monkeypatch.setattr(stt_policy, "get_moderation_service", Moderation)
    settings = LiveInsightSettings(enabled=True, summary_interval_seconds=0)
    engine = LiveMeetingInsights(proxy, settings, chat_call=provider)
    await engine.on_transcript(segment(1, "private name"))
    await engine.on_commit("private name")
    assert not prompts
    assert all(f["type"] == "insight_error" for f in socket.frames)
    available = True
    await engine.on_commit("private name")
    await engine.close()
    assert len(prompts) == 1
    assert "private name" not in str(prompts) + str(socket.frames)
    assert socket.frames[-1]["summary"] == ["[PII]"]


@pytest.mark.asyncio
@given(
    texts=st.lists(st.text(alphabet="a海🙂", min_size=1, max_size=35), min_size=1, max_size=20),
    cap=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=24, deadline=None)
async def test_retained_suffix_tracks_exact_source_size(texts, cap):
    config = LiveInsightSettings(enabled=True, live_updates=False, final_summary_max_chars=cap)
    engine = LiveMeetingInsights(Socket(), config)
    for index, text in enumerate(texts, start=1):
        await engine.on_transcript(segment(index, text))
    original = "\n".join(texts)
    limited = "\n".join(s["text"] for s in engine._select_segments("final"))
    await engine.close()
    assert engine._total_chars == len(original)
    assert engine._retained_chars == len(limited) <= cap
    assert limited == original[-cap:].lstrip("\n")
