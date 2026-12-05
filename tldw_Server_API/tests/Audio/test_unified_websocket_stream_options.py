"""Keep the unified audio wrapper's options independent of model startup."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Streaming_Unified as unified,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("audio_idle", "stream_idle", "expected"),
    (
        (None, None, None),
        ("0.25", "0.75", 0.25),
        (None, "0.75", 0.75),
        ("", "0.75", 0.75),
        ("invalid", "0.75", None),
        ("0", "0.75", 0.0),
        ("-1", None, -1.0),
    ),
)
def test_unified_stream_idle_option_precedence(monkeypatch, audio_idle, stream_idle, expected):
    for key, value in (
        ("AUDIO_WS_IDLE_TIMEOUT_S", audio_idle),
        ("STREAM_IDLE_TIMEOUT_S", stream_idle),
    ):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.delenv("AUDIO_WS_COMPAT_ERROR_TYPE", raising=False)
    websocket = object()
    stream = object()
    calls = []

    def construct(ws, **options):
        calls.append((ws, options))
        return stream

    monkeypatch.setattr(unified, "WebSocketStream", construct)

    assert unified._create_unified_websocket_stream(websocket) is stream
    assert calls == [
        (
            websocket,
            {
                "heartbeat_interval_s": None,
                "compat_error_type": True,
                "close_on_done": True,
                "idle_timeout_s": expected,
                "labels": {"component": "audio", "endpoint": "audio_unified_ws"},
            },
        )
    ]


@pytest.mark.parametrize(("value", "expected"), (("y", True), ("0", False)))
def test_unified_stream_compatibility_option(monkeypatch, value, expected):
    monkeypatch.setenv("AUDIO_WS_COMPAT_ERROR_TYPE", value)
    monkeypatch.setattr(unified, "WebSocketStream", lambda _ws, **options: options)

    options = unified._create_unified_websocket_stream(object())

    assert options["compat_error_type"] is expected


def test_unified_stream_constructor_failure_propagates(monkeypatch):
    failure = RuntimeError("synthetic constructor failure")

    def construct(_ws, **_options):
        raise failure

    monkeypatch.setattr(unified, "WebSocketStream", construct)

    with pytest.raises(RuntimeError) as raised:
        unified._create_unified_websocket_stream(object())

    assert raised.value is failure


@pytest.mark.asyncio
async def test_unified_handler_starts_wrapper_before_configuration(monkeypatch):
    events = []
    failure = RuntimeError("synthetic start failure")

    async def start():
        events.append("start")
        raise failure

    def construct(_ws, **_options):
        events.append("construct")
        return SimpleNamespace(start=start)

    monkeypatch.setattr(unified, "WebSocketStream", construct)

    with pytest.raises(RuntimeError) as raised:
        await unified.handle_unified_websocket(object())

    assert raised.value is failure
    assert events == ["construct", "start"]
