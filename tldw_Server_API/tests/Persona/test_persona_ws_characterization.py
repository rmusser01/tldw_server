"""Characterization of ``persona_stream`` before it is split (TASK-13950.26 PR L).

The frame literals below were recorded from the base handler and then frozen: they are what it does, not what
it should do. A move that reorders, drops or adds a frame, or leaks an owned task or DB handle, fails here.
Timer-driven frames (processing notices, heartbeats) are kept out by construction: every case ends at a barrier
frame (a following ``cancel``), the barrier is sent only after the turn registry holds no task for the session,
and no case lasts long enough for a timer to fire.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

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
REPLY = "Characterized reply"


def _stub_turn(monkeypatch, answer=REPLY, error=None):
    async def complete(**kwargs):
        if error is not None:
            raise error
        return answer

    monkeypatch.setattr(live_conversation, "complete_persona_turn", complete)


def _frames_until(ws, predicate):
    frames = []

    def seen(frame):
        frames.append(frame)
        return predicate(frame)

    _recv_until(ws, seen)
    return frames


def _is_barrier(frame):
    return frame.get("reason_code") == "PLAN_CANCELLED" and BARRIER in str(frame.get("message"))


def _turn_idle(timeout=8.0):
    """Wait, bounded, until no turn task is registered for the session (the registry has no event to wait on)."""
    gate = threading.Event()
    registry = live_conversation.persona_live_turn_registry
    for _ in range(int(timeout / 0.01)):
        with registry._lock:
            if not registry._tasks.get(("1", SESSION)):
                return
        gate.wait(0.01)
    raise AssertionError("the turn task never finished")


def _is_delta(frame):
    return frame.get("event") == "assistant_delta" and frame.get("done") is True


def _reason(code):
    return lambda f: f.get("reason_code") == code


def _event(name):
    return lambda f: f.get("event") == name


def _plan_confirmation(received):
    plan = next(f for f in received if f.get("event") == "tool_plan")
    return {"type": "confirm_plan", "plan_id": plan["plan_id"], "approved_steps": [plan["steps"][0]["idx"]]}


# name -> (setup, steps); a step is (inbound frame or builder(received), predicate ending that step) and
# ``None`` as the predicate means "no frames expected before the barrier".
def _plain(frame):
    return [(frame, None)]


CASES = {
    "user_message": (None, [({"type": "user_message", "text": "hello there"}, _is_delta)]),
    "turn_conversation_unavailable": (
        {"error": live_conversation.PersonaConversationError("provider down")},
        [({"type": "user_message", "text": "hello there"}, _reason("CONVERSATION_UNAVAILABLE"))],
    ),
    "turn_session_unavailable": (
        {"answer": None},
        [({"type": "user_message", "text": "hello there"}, _reason("SESSION_UNAVAILABLE"))],
    ),
    "turn_state_context_disabled": (
        None,
        [({"type": "user_message", "text": "hello there", "use_persona_state_context": False}, _is_delta)],
    ),
    "turn_tool_plan": (None, [({"type": "user_message", "text": "https://example.com"}, _event("tool_plan"))]),
    "turn_tool_plan_confirmed": (
        None,
        [
            ({"type": "user_message", "text": "https://example.com"}, _event("tool_plan")),
            (_plan_confirmation, _event("tool_result")),
        ],
    ),
    "cancel": (None, _plain({"type": "cancel", "reason": "first"})),
    "unknown_type": (None, _plain({"type": "mystery_frame"})),
    "confirm_plan_without_pending_plan": (
        None,
        _plain({"type": "confirm_plan", "plan_id": "nope", "approved_steps": [0]}),
    ),
    "voice_config_invalid_payload": (None, _plain({"type": "voice_config", "session_id": ""})),
}


class _FakeServer:
    initialized = True

    async def initialize(self):
        return None

    async def handle_http_request(self, request, user_id=None, metadata=None):
        return SimpleNamespace(error=None, result={"ok": True, "tool": request.params.get("name")})


# Recorded three times at b95d5b83f8 with identical output. (event, reason_code, session): "S" is the seeded
# session, "D" the connection's default session offered by the first frame.
S, D = "S", "D"
CONNECTED = ("notice", "WS_CONNECTED", D)
CANCELLED = ("notice", "PLAN_CANCELLED", S)
DELTA = ("assistant_delta", None, S)
EXPECTED: dict[str, list[tuple[str, str | None, str]]] = {
    "user_message": [CONNECTED, DELTA, CANCELLED],
    "turn_conversation_unavailable": [CONNECTED, ('notice', 'CONVERSATION_UNAVAILABLE', S), CANCELLED],
    "turn_session_unavailable": [CONNECTED, ('notice', 'SESSION_UNAVAILABLE', S), CANCELLED],
    "turn_state_context_disabled": [CONNECTED, ('notice', 'PERSONA_STATE_DISABLED', S), DELTA, CANCELLED],
    "turn_tool_plan": [CONNECTED, ('tool_plan', None, S), CANCELLED],
    "turn_tool_plan_confirmed": [CONNECTED, ('tool_plan', None, S), ('tool_call', None, S), ('tool_result', None, S), CANCELLED],
    "cancel": [CONNECTED, CANCELLED, CANCELLED],
    "unknown_type": [CONNECTED, DELTA, ('notice', 'ECHO_EVENT', S), CANCELLED],
    "confirm_plan_without_pending_plan": [CONNECTED, ('notice', 'PLAN_NOT_FOUND', S), CANCELLED],
    "voice_config_invalid_payload": [CONNECTED, ('notice', 'SESSION_ID_REQUIRED', D), CANCELLED],
}


def _record(name, monkeypatch, tmp_path):
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=SESSION, mode="persistent_scoped")
    setup, steps = CASES[name]
    _stub_turn(monkeypatch, **(setup or {}))
    monkeypatch.setattr("tldw_Server_API.app.core.MCP_unified.get_mcp_server", lambda: _FakeServer())
    with TestClient(fastapi_app) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            received = [json.loads(ws.receive_text())]
            for frame, until in steps:
                if callable(frame):
                    frame = frame(received)
                ws.send_text(json.dumps({"session_id": SESSION, **frame}))
                if until is not None:
                    received += _frames_until(ws, until)
                    _turn_idle()
            ws.send_text(json.dumps({"type": "cancel", "session_id": SESSION, "reason": BARRIER}))
            received += _frames_until(ws, _is_barrier)
    return received


@pytest.mark.parametrize("name", list(CASES))
def test_persona_ws_frame_sequence_per_inbound_type(name, monkeypatch, tmp_path):
    received = _record(name, monkeypatch, tmp_path)
    first_session = received[0]["session_id"]
    tagged = [(f.get("event"), f.get("reason_code"), S if f["session_id"] == SESSION else D) for f in received]
    assert tagged == EXPECTED[name]
    last_seq: dict[str, int] = {}
    for f, (_, _, tag) in zip(received, tagged, strict=True):
        _assert_event_meta_fields(f, session_id=SESSION if tag == S else first_session)
        assert f["event_seq"] > last_seq.get(f["session_id"], -1)
        last_seq[f["session_id"]] = f["event_seq"]
    if name in {"user_message", "turn_state_context_disabled"}:
        assert [f["text_delta"] for f in received if f.get("event") == "assistant_delta"] == [REPLY]


def test_persona_ws_teardown_cancels_owned_tasks_and_closes_the_db(monkeypatch, tmp_path):
    """The finally cancels the pending turn first, then calls close_all_connections and close_connection.

    Asserted from the moment the turn starts (the DB constructor's own close is excluded): the handler's DB sees
    ``close_all_connections`` (which closes the current connection itself), then the finally's own
    ``close_connection``. The turn must already be cancelled when ``close_all_connections`` runs, so a loop
    shutdown that cancels it later does not satisfy the test.
    """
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
    calls: list[tuple[str, str, bool]] = []  # (method, client_id, turn already cancelled)
    recording = threading.Event()
    for method in ("close_all_connections", "close_connection"):
        monkeypatch.setattr(CharactersRAGDB, method, _spy(getattr(CharactersRAGDB, method), method, calls, recording, cancelled))
    with TestClient(fastapi_app) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            ws.receive_text()
            ws.send_text(json.dumps({"type": "user_message", "session_id": SESSION, "text": "hello there"}))
            assert started.wait(8.0), "the turn never reached the model call"
            recording.set()
            assert not cancelled.is_set()
    assert cancelled.is_set()
    persona_calls = [(method, was_cancelled) for method, client_id, was_cancelled in calls if client_id == "1"]
    assert persona_calls == [("close_all_connections", True), ("close_connection", True), ("close_connection", True)]


def _spy(original, name, calls, recording, cancelled):
    def spy(self, *args, **kwargs):
        if recording.is_set():
            calls.append((name, self.client_id, cancelled.is_set()))
        return original(self, *args, **kwargs)

    return spy
