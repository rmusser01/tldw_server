"""What outlives a persona socket, measured at the base (TASK-13950.26 PR L).

``persona_stream`` is one function whose ~50 nested closures refer to each other and to its locals. With the
cyclic GC off, this records for five ways a socket can end whether the ``WebSocketStream`` and the turn's
``asyncio.Task`` are freed by refcounting alone, and that both are dead after ``gc.collect()``. Task N's state
object holds the stream strongly, so a closure cycle through it would keep the stream alive here. The "before
collect" values are a measurement of the base, not a requirement; if a rewrite improves one, tighten it.

The DB handle is not probed: ``CharactersRAGDB`` is a self-cycle (its stores keep ``_db``), so it is cyclic
garbage for any handler. Auth revocation by the watchdog is not driven: the autouse fixture replaces
``_resolve_authenticated_user_id`` with a function that always succeeds, and making the second authentication
fail would need a new endpoint patch site.
"""

import asyncio
import gc
import json
import threading
import weakref
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.app.core.Persona.live_control import persona_live_stream_registry
from tldw_Server_API.app.core.Persona.session_manager import SessionManager
from tldw_Server_API.app.core.Streaming.streams import WebSocketStream
from tldw_Server_API.tests.Persona import test_persona_ws as base_ws
from tldw_Server_API.tests.Persona.test_persona_ws import _recv_until, _seed_persona_session, fastapi_app

pytestmark = pytest.mark.unit

_mock_persona_auth = base_ws._mock_persona_auth
SESSION = "sess_lifetime"
USER_MESSAGE = {"type": "user_message", "session_id": SESSION, "text": "hello there"}

# MEASURED at b95d5b83f8: True = already dead before gc.collect() (None = no such object in that case).
DEAD_BEFORE_COLLECT = {
    "clean_turn_then_close": {"stream": True, "turn_task": True},
    # held by a closure-cell cycle (the stream's cell sits in tuples of mutually referencing closures) and by
    # the handler frame, which a CancelledError traceback keeps (found once by hand with gc.get_referrers)
    "close_with_pending_turn": {"stream": False, "turn_task": False},
    "exception_in_the_loop": {"stream": True, "turn_task": None},
    "registry_stop": {"stream": True, "turn_task": True},
}


@contextmanager
def _gc_off():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _is_delta(frame):
    return frame.get("event") == "assistant_delta" and frame.get("done") is True


def _clean_turn_then_close(ws):
    ws.send_text(json.dumps(USER_MESSAGE))
    _recv_until(ws, _is_delta)


def _close_with_pending_turn(ws):
    ws.send_text(json.dumps(USER_MESSAGE))
    assert TURN_STARTED.wait(8.0), "the turn never reached the model call"


def _exception_in_the_loop(ws):
    ws.send_text(json.dumps({"type": "mystery_frame", "session_id": SESSION}))
    _recv_until(ws, lambda f: f.get("event") == "error" or f.get("type") == "error")


def _registry_stop(ws):
    ws.send_text(json.dumps(USER_MESSAGE))
    _recv_until(ws, _is_delta)
    persona_live_stream_registry.stop(user_id="1", session_id=SESSION)
    _recv_until(ws, lambda f: f.get("reason_code") == "SESSION_TERMINAL")


TURN_STARTED = threading.Event()
CASES = {
    "clean_turn_then_close": _clean_turn_then_close,
    "close_with_pending_turn": _close_with_pending_turn,
    "exception_in_the_loop": _exception_in_the_loop,
    "registry_stop": _registry_stop,
}


@pytest.mark.parametrize("case", list(CASES))
def test_persona_socket_objects_are_freed_after_collection_and_the_base_refcount_state_is_recorded(
    case, monkeypatch, tmp_path
):
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=SESSION, mode="persistent_scoped")
    refs: dict[str, weakref.ref] = {}
    TURN_STARTED.clear()

    async def turn(**kwargs):
        refs["turn_task"] = weakref.ref(asyncio.current_task())
        TURN_STARTED.set()
        if case == "close_with_pending_turn":
            await asyncio.Event().wait()
        return "Lifetime reply"

    def explode(self, *args, **kwargs):
        raise RuntimeError("boom in the loop")

    original_stop = WebSocketStream.stop

    async def stop(self, *args, **kwargs):
        refs["stream"] = weakref.ref(self)
        return await original_stop(self, *args, **kwargs)

    monkeypatch.setattr(live_conversation, "complete_persona_turn", turn)
    monkeypatch.setattr(WebSocketStream, "stop", stop)
    if case == "exception_in_the_loop":
        monkeypatch.setattr(SessionManager, "create", explode)
    with _gc_off():
        with TestClient(fastapi_app) as client:
            with client.websocket_connect("/api/v1/persona/stream") as ws:
                ws.receive_text()
                CASES[case](ws)
        before = {key: ref() is None for key, ref in refs.items()}
        gc.collect()
        assert all(ref() is None for ref in refs.values())
    expected = {k: v for k, v in DEAD_BEFORE_COLLECT[case].items() if v is not None}
    assert before == expected
