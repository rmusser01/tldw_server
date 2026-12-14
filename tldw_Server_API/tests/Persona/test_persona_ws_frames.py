"""Persona stream text-frame validation on an authenticated connection."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Persona import session_manager
from tldw_Server_API.tests.Persona import test_persona_ws as base_ws

pytestmark = pytest.mark.integration

_mock_persona_auth = base_ws._mock_persona_auth


def test_invalid_frames_leave_the_connection_and_history_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a valid unknown event may create the existing scaffold reply."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_db"))
    manager = session_manager.get_session_manager()
    with TestClient(base_ws.fastapi_app) as client, client.websocket_connect("/api/v1/persona/stream") as ws:
        connected = ws.receive_json()
        offered = connected["session_id"]
        for raw in (
            '{"broken":',
            "null",
            "42",
            '["x"]',
            "true",
            '"text"',
            '{"event":["x"]}',
            '{"type":{"x":1}}',
            '{"type":[]}',
            '{"event":{}}',
            "{}",
            '{"type":null}',
            '{"event":""}',
            '{"type":"   "}',
        ):
            ws.send_text(raw)
            notice = ws.receive_json()
            base_ws._assert_event_meta_fields(notice, session_id=offered)
            assert notice["event"] == "notice"  # nosec B101
            assert notice["level"] == "error"  # nosec B101
            assert notice["reason_code"] == "INVALID_FRAME"  # nosec B101
            assert notice["message"] == "Expected a JSON object with a string event name."  # nosec B101
        assert manager.get(offered) is None  # nosec B101

        ws.send_json({"event": "unknown_probe"})
        reply = ws.receive_json()
        assert reply["event"] == "assistant_delta" and reply["text_delta"] == "(scaffold)"  # nosec B101
        assert ws.receive_json()["reason_code"] == "ECHO_EVENT"  # nosec B101
        assert len(manager.list_turns(session_id=offered, user_id="1")) == 1  # nosec B101
