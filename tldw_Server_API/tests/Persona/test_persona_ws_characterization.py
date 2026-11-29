"""Characterization of ``persona_stream`` before it is split (TASK-13950.26 PR L).

The frame literals below were recorded from the base handler and then frozen: they are what it does, not what
it should do. A move that reorders, drops or adds a frame, or leaks an owned task or DB handle, fails here.
Timer-driven frames (processing notices, heartbeats) are kept out by construction: every case ends at a barrier
frame (a following ``cancel`` or the final assistant delta), and no case lasts long enough for a timer to fire.
"""

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.tests.Persona import test_persona_ws as base_ws
from tldw_Server_API.tests.Persona.test_persona_ws import (
    _assert_event_meta_fields,
    _recv_until,
    _seed_persona_session,
    fastapi_app,
)

pytestmark = pytest.mark.unit

# The autouse auth/session-manager fixture of test_persona_ws.py, bound here so it applies without a new patch site.
_mock_persona_auth = base_ws._mock_persona_auth

SESSION = "sess_characterization"
BARRIER = "barrier"


def _stub_turn(monkeypatch, answer="Characterized reply"):
    async def complete(**kwargs):
        return answer

    monkeypatch.setattr(live_conversation, "complete_persona_turn", complete)


def _frames_until(ws, predicate):
    frames = []

    def seen(frame):
        frames.append(frame)
        return predicate(frame)

    _recv_until(ws, seen)
    return frames


def _barrier(frame):
    return frame.get("reason_code") == "PLAN_CANCELLED" and BARRIER in str(frame.get("message"))


CASES = {  # name -> inbound frame
    "user_message": {"type": "user_message", "text": "hello there"},
    "cancel": {"type": "cancel", "reason": "first"},
    "unknown_type": {"type": "mystery_frame"},
    "confirm_plan_without_pending_plan": {"type": "confirm_plan", "plan_id": "nope", "approved_steps": [0]},
    "voice_config_invalid_payload": {"type": "voice_config", "session_id": ""},
}

# Recorded three times at b95d5b83f8 with identical output. The user_message turn is the only background work and
# it ends at its final assistant_delta; the trailing cancel is the fence, so no timer frame can be in a literal.
CANCELLED = ("notice", "PLAN_CANCELLED")
CONNECTED = ("notice", "WS_CONNECTED")
EXPECTED: dict[str, list[tuple[str, str | None]]] = {
    "user_message": [CONNECTED, ("assistant_delta", None), CANCELLED],
    "cancel": [CONNECTED, CANCELLED, CANCELLED],
    "unknown_type": [CONNECTED, ("assistant_delta", None), ("notice", "ECHO_EVENT"), CANCELLED],
    "confirm_plan_without_pending_plan": [CONNECTED, ("notice", "PLAN_NOT_FOUND"), CANCELLED],
    "voice_config_invalid_payload": [CONNECTED, ("notice", "SESSION_ID_REQUIRED"), CANCELLED],
}


@pytest.mark.parametrize("name", list(CASES))
def test_persona_ws_frame_sequence_per_inbound_type(name, monkeypatch, tmp_path):
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=SESSION, mode="persistent_scoped")
    _stub_turn(monkeypatch)
    frame = CASES[name]
    with TestClient(fastapi_app) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            received = [json.loads(ws.receive_text())]
            ws.send_text(json.dumps({"session_id": SESSION, **frame}))
            if name == "user_message":  # the turn runs in a task: wait for its final delta, then fence the rest
                received += _frames_until(ws, lambda f: f.get("event") == "assistant_delta" and f.get("done") is True)
            ws.send_text(json.dumps({"type": "cancel", "session_id": SESSION, "reason": BARRIER}))
            received += _frames_until(ws, _barrier)
    assert [(f.get("event"), f.get("reason_code")) for f in received] == EXPECTED[name]
    last_seq: dict[str, int] = {}
    for f in received:
        _assert_event_meta_fields(f, session_id=f["session_id"])
        assert f["event_seq"] > last_seq.get(f["session_id"], -1)
        last_seq[f["session_id"]] = f["event_seq"]
    if name == "user_message":
        assert [f["text_delta"] for f in received if f.get("event") == "assistant_delta"] == ["Characterized reply"]


def test_persona_ws_teardown_cancels_owned_tasks_and_closes_the_db(monkeypatch, tmp_path):
    """The handler's finally cancels the pending turn, then calls close_all_connections and close_connection once each."""
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=SESSION, mode="persistent_scoped")
    started, cancelled = threading.Event(), threading.Event()

    async def hang(**kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(live_conversation, "complete_persona_turn", hang)
    calls: list[tuple[str, int]] = []
    for method in ("close_all_connections", "close_connection"):
        monkeypatch.setattr(CharactersRAGDB, method, _spy(getattr(CharactersRAGDB, method), method, calls))
    with TestClient(fastapi_app) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            ws.receive_text()
            ws.send_text(json.dumps({"type": "user_message", "session_id": SESSION, "text": "hello there"}))
            assert started.wait(8.0), "the turn never reached the model call"
            assert not cancelled.is_set()
    assert cancelled.is_set()
    (owner,) = {ident for name, ident in calls if name == "close_all_connections"}
    # MEASURED at b95d5b83f8: one earlier close_connection (the turn's worker-thread DB work), then the finally's
    # close_all_connections (which itself closes the current connection once) and its own close_connection.
    assert [name for name, ident in calls if ident == owner] == [
        "close_connection",
        "close_all_connections",
        "close_connection",
        "close_connection",
    ]


def _spy(original, name, calls):
    def spy(self, *args, **kwargs):
        calls.append((name, id(self)))
        return original(self, *args, **kwargs)

    return spy
