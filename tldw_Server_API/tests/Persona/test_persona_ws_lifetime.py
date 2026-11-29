"""What outlives a persona socket, measured at the base (TASK-13950.26 PR L).

``persona_stream`` is one function whose ~50 nested closures refer to each other and to its locals. This
records, with the cyclic GC off, whether the DB handle and the stream object are freed by refcounting when the
socket closes, and that a ``gc.collect()`` frees them. The first part is a measurement of the base, not a
requirement: Task N's rewrite must not make it worse, and if it improves it the literal is tightened.
"""

import gc
import json
import weakref
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.app.core.Streaming.streams import WebSocketStream
from tldw_Server_API.tests.Persona import test_persona_ws as base_ws
from tldw_Server_API.tests.Persona.test_persona_ws import _recv_until, _seed_persona_session, fastapi_app

pytestmark = pytest.mark.unit

_mock_persona_auth = base_ws._mock_persona_auth
SESSION = "sess_lifetime"
# MEASURED at b95d5b83f8 (see the lifetime part of the task-L report): True = already dead before gc.collect().
DEAD_BEFORE_COLLECT = {"db": False, "stream": True}


@contextmanager
def _gc_off():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def test_persona_socket_objects_are_freed_after_collection_and_the_base_refcount_state_is_recorded(monkeypatch, tmp_path):
    _seed_persona_session(tmp_path, monkeypatch, user_id="1", session_id=SESSION, mode="persistent_scoped")

    async def answer(**kwargs):
        return "Lifetime reply"

    monkeypatch.setattr(live_conversation, "complete_persona_turn", answer)
    refs: dict[str, weakref.ref] = {}

    def watch(cls, method, key):
        original = getattr(cls, method)

        def spy(self, *args, **kwargs):
            refs[key] = weakref.ref(self)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, method, spy)

    watch(CharactersRAGDB, "close_all_connections", "db")  # only the handler's scope DB is closed this way
    watch(WebSocketStream, "stop", "stream")
    with _gc_off():
        with TestClient(fastapi_app) as client:
            with client.websocket_connect("/api/v1/persona/stream") as ws:
                ws.receive_text()
                ws.send_text(json.dumps({"type": "user_message", "session_id": SESSION, "text": "hello there"}))
                _recv_until(ws, lambda f: f.get("event") == "assistant_delta" and f.get("done") is True)
        assert set(refs) == {"db", "stream"}
        before = {key: ref() is None for key, ref in refs.items()}
        gc.collect()
        assert {key: ref() is None for key, ref in refs.items()} == {"db": True, "stream": True}
    assert before == DEAD_BEFORE_COLLECT
