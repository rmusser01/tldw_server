"""A session observer owns a slot through the last step of teardown."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["construct", "stop", "cancel"])
async def test_stream_releases_slot_on_interrupted_lifecycle(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    """Failures must propagate after the acquired observer slot has been returned."""
    websocket = AsyncMock(headers={})
    client = AsyncMock()
    token = object()
    release = Mock()
    stream = AsyncMock()
    stream.start.side_effect = RuntimeError("startup failed")
    factory = Mock(return_value=stream)
    error = asyncio.CancelledError if stage == "cancel" else RuntimeError

    async def interrupt_stop() -> None:
        release.assert_not_called()
        raise error("interrupted")

    if stage == "construct":
        factory.side_effect = error("interrupted")
    else:
        stream.stop.side_effect = interrupt_stop

    monkeypatch.setattr(endpoint, "_authenticate_ws", AsyncMock(return_value=1))
    monkeypatch.setattr(endpoint, "_resolve_acp_session_persona_id", AsyncMock(return_value=None))
    monkeypatch.setattr(endpoint, "_acp_ws_try_acquire_quota", Mock(return_value=(token, None)))
    monkeypatch.setattr(endpoint, "_acp_ws_release_quota", release)
    monkeypatch.setattr(endpoint._streams, "WebSocketStream", factory)

    with pytest.raises(error, match="interrupted"):
        await endpoint.acp_session_stream(
            websocket,
            "interrupted-observer",
            last_sequence=0,
            hub=endpoint.get_acp_interactive_control_hub(),
            runner_factory=AsyncMock(return_value=client),
        )
    release.assert_called_once_with(token)
