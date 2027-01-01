"""Tests for Persona Buddy live-control REST and WebSocket behavior."""

import asyncio
import hashlib
import json
import queue
import threading
import time
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona as persona_ep
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from tldw_Server_API.app.core.Persona import live_control as live_control_module
from tldw_Server_API.app.core.Persona.exemplar_prompt_assembly import PersonaExemplarPromptAssembly
from tldw_Server_API.app.core.Persona.exemplar_runtime import PersonaExemplarRuntimeContext
from tldw_Server_API.app.core.Persona.live_claims import creation_key_digest
from tldw_Server_API.app.core.Persona.live_control import persona_live_stream_registry
from tldw_Server_API.app.core.Persona.live_voice_runtime import persona_live_voice_registry
from tldw_Server_API.app.core.Persona.session_manager import SessionManager

pytestmark = pytest.mark.unit

fastapi_app = FastAPI()
fastapi_app.add_middleware(ChaChaOperationMiddleware)
fastapi_app.include_router(persona_ep.router, prefix="/api/v1/persona")


@pytest.fixture()
def persona_db(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "persona_live_control.db"), client_id="persona-live-control-tests")
    yield db
    db.close_connection()


@pytest.fixture(autouse=True)
def _clear_overrides_and_registry():
    fastapi_app.dependency_overrides.clear()
    persona_live_stream_registry.clear()
    yield
    fastapi_app.dependency_overrides.clear()
    persona_live_stream_registry.clear()


def _client_for_user(user_id: int, db: CharactersRAGDB) -> TestClient:
    async def override_user():
        return User(id=user_id, username=f"user-{user_id}", email=None, is_active=True)

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    return TestClient(fastapi_app)


def _create_profile(db: CharactersRAGDB, *, user_id: str, persona_id: str, name: str | None = None) -> str:
    return db.create_persona_profile(
        {
            "id": persona_id,
            "user_id": user_id,
            "name": name or persona_id.replace("_", " ").title(),
            "mode": "session_scoped",
            "system_prompt": f"{persona_id} helper",
            "is_active": True,
        }
    )


def _create_session(
    db: CharactersRAGDB,
    *,
    user_id: str,
    persona_id: str,
    session_id: str,
    status: str = "active",
    surface: str = "api.persona",
    preferences: dict | None = None,
) -> str:
    return db.create_persona_session(
        {
            "id": session_id,
            "persona_id": persona_id,
            "user_id": user_id,
            "mode": "session_scoped",
            "status": status,
            "scope_snapshot_json": {
                "scope_snapshot_id": f"scope-{session_id}",
                "audit": {"scope_snapshot_id": f"scope-{session_id}"},
            },
            "preferences_json": preferences or {"use_memory_context": True},
            "activity_surface": surface,
        }
    )


def _session_ids(payload: dict) -> list[str]:
    return [item["session_id"] for item in payload["sessions"]]


def test_voice_capability_requires_preparation_and_stop_invalidates(persona_db):
    _create_profile(persona_db, user_id="1", persona_id="voice-migu")
    _create_session(persona_db, user_id="1", persona_id="voice-migu", session_id="voice-session")
    key = {"user_id": "1", "session_id": "voice-session", "connection_id": "voice-connection"}
    stopped = []
    persona_live_stream_registry.mark_connected(**key, on_stop=lambda: stopped.append(True))
    try:
        row = persona_db.get_persona_session("voice-session", user_id="1")
        summary = live_control_module.build_live_session_summary(persona_db, user_id="1", row=row, is_focused=False)
        assert summary["capabilities"]["voice"] is False
        token = persona_live_voice_registry.begin_preparation(**key)
        assert persona_live_voice_registry.complete_preparation(**key, token=token)
        summary = live_control_module.build_live_session_summary(persona_db, user_id="1", row=row, is_focused=False)
        assert summary["capabilities"]["voice"] is True
        stopped_summary = live_control_module.stop_live_session(persona_db, user_id="1", session_id="voice-session")
        assert stopped_summary["capabilities"]["voice"] is False
        assert not persona_live_voice_registry.is_ready(user_id="1", session_id="voice-session")
        assert stopped == [True]
    finally:
        persona_live_voice_registry.clear(**key)
        persona_live_stream_registry.mark_disconnected(**key)


def test_stream_stop_notifies_only_matching_owner_and_live_connection():
    registry = live_control_module.PersonaLiveStreamRegistry()
    notices = []
    registry.mark_connected(user_id="1", session_id="s", connection_id="gone", on_stop=lambda: notices.append("gone"))
    registry.mark_connected(user_id="1", session_id="s", connection_id="live", on_stop=lambda: notices.append("live"))
    registry.mark_connected(user_id="2", session_id="s", connection_id="other", on_stop=lambda: notices.append("other"))
    registry.mark_disconnected(user_id="1", session_id="s", connection_id="gone")
    registry.stop(user_id="1", session_id="s")
    assert notices == ["live"]


def _recv_until(client, predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        inbox: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                inbox.put(("ok", client.receive_text()))
            except Exception as exc:  # pragma: no cover - defensive test harness path
                inbox.put(("err", exc))

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()
        remaining = max(0.0, deadline - time.monotonic())
        try:
            status, payload = inbox.get(timeout=remaining)
        except queue.Empty:
            break
        if status == "err":
            raise payload  # type: ignore[misc]
        try:
            data = json.loads(str(payload))
        except Exception:
            continue
        if predicate(data):
            return data
    raise AssertionError("Expected event not received in time")


def test_recv_until_keeps_one_reader_for_a_delayed_event():
    competing_read = threading.Event()

    class DelayedSocket:
        calls = 0

        def receive_text(self):
            self.calls += 1
            if self.calls == 1:
                # Hold the event past the former 100 ms polling interval.
                competing_read.wait(timeout=0.25)
            else:
                competing_read.set()
            return '{"event":"notice"}'

    socket = DelayedSocket()
    _recv_until(socket, lambda data: data.get("event") == "notice")
    if competing_read.is_set():
        pytest.fail("A second reader competed for the same WebSocket event")


def _install_persona_stream_test_stubs(
    monkeypatch,
    manager: SessionManager,
    persona_db: CharactersRAGDB,
    *,
    user_id: str = "1",
    persisted_turns: list[dict[str, object]] | None = None,
) -> None:
    async def _fake_resolve_authenticated_user_id(*args, **kwargs):
        return user_id, True, True

    def _fake_persist_persona_turn(**kwargs: object) -> bool:
        if persisted_turns is not None:
            persisted_turns.append(kwargs)
        return True

    async def _fake_resolve_persona_exemplar_runtime_context(**kwargs: object) -> PersonaExemplarRuntimeContext:
        return PersonaExemplarRuntimeContext(
            assembly=PersonaExemplarPromptAssembly(
                sections=[],
                selected_exemplars=[],
                rejected_exemplars=[],
            ),
            selection_metadata={},
        )

    monkeypatch.setattr(persona_ep, "_resolve_authenticated_user_id", _fake_resolve_authenticated_user_id)
    monkeypatch.setattr(
        persona_ep, "_open_persona_ws_db",
        lambda user_id: CharactersRAGDB(str(persona_db.db_path), client_id=str(user_id)),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: manager)
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.memory_integration.persist_persona_turn", _fake_persist_persona_turn)
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.companion_context.load_companion_context", lambda **kwargs: {})
    monkeypatch.setattr(
        persona_ep,
        "resolve_persona_exemplar_runtime_context",
        _fake_resolve_persona_exemplar_runtime_context,
    )


def _session_summary(payload: dict, session_id: str) -> dict:
    return next(item for item in payload["sessions"] if item["session_id"] == session_id)


def test_live_sessions_requires_auth():
    with TestClient(fastapi_app) as client:
        resp = client.get("/api/v1/persona/live/sessions")
        assert resp.status_code == 401


def test_live_sessions_list_returns_owned_session_summaries(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a", name="Persona A")
    _create_profile(persona_db, user_id="2", persona_id="persona_b", name="Persona B")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-owned")
    _create_session(persona_db, user_id="2", persona_id="persona_b", session_id="sess-other")

    with _client_for_user(1, persona_db) as client:
        resp = client.get("/api/v1/persona/live/sessions")

    assert resp.status_code == 200
    payload = resp.json()
    assert _session_ids(payload) == ["sess-owned"]
    summary = payload["sessions"][0]
    assert summary["persona_id"] == "persona_a"
    assert summary["persona_name"] == "Persona A"
    assert summary["lifecycle"] == "idle"
    assert summary["allowed_actions"] == ["focus", "stop", "send_text_ws"]
    assert summary["capabilities"] == {
        "text": True,
        "voice": False,
        "browser_microphone_required": False,
    }


def test_live_sessions_list_batches_persona_name_lookup(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a", name="Persona A")
    _create_profile(persona_db, user_id="1", persona_id="persona_b", name="Persona B")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")
    _create_session(persona_db, user_id="1", persona_id="persona_b", session_id="sess-b")

    def fail_per_row_profile_lookup(*args, **kwargs):
        raise AssertionError("live session listing should batch persona profile lookup")

    monkeypatch.setattr(persona_db, "get_persona_profile", fail_per_row_profile_lookup)

    with _client_for_user(1, persona_db) as client:
        resp = client.get("/api/v1/persona/live/sessions")

    assert resp.status_code == 200
    names_by_session = {item["session_id"]: item["persona_name"] for item in resp.json()["sessions"]}
    assert names_by_session == {"sess-a": "Persona A", "sess-b": "Persona B"}


def test_live_session_create_resume_compatible_reuses_active_session(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        created = client.post(
            "/api/v1/persona/session",
            json={"persona_id": "research_assistant", "surface": "companion.conversation"},
        )
        assert created.status_code == 200
        session_id = created.json()["session_id"]

        live = client.post(
            "/api/v1/persona/live/sessions",
            json={"persona_id": "research_assistant", "surface": "companion.conversation"},
        )

    assert live.status_code == 200
    assert live.json()["session"]["session_id"] == session_id
    assert live.json()["session"]["is_focused"] is True


def test_live_session_create_resume_compatible_omitted_surface_uses_default_surface(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        companion = client.post(
            "/api/v1/persona/session",
            json={"persona_id": "research_assistant", "surface": "companion.conversation"},
        )
        assert companion.status_code == 200
        companion_session_id = companion.json()["session_id"]

        live = client.post(
            "/api/v1/persona/live/sessions",
            json={"persona_id": "research_assistant"},
        )

    assert live.status_code == 200
    live_session_id = live.json()["session"]["session_id"]
    assert live_session_id != companion_session_id
    live_row = persona_db.get_persona_session(live_session_id, user_id="1", include_deleted=False)
    assert live_row is not None
    assert live_row["activity_surface"] == "api.persona"


def test_live_session_create_new_honors_idempotency_key(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        first = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": " create-key-1 ",
                "surface": "companion.conversation",
            },
        )
        second = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "create-key-1",
                "surface": "companion.conversation",
            },
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["session"]["session_id"] == second.json()["session"]["session_id"]


def test_live_session_create_idempotency_serializes_concurrent_requests(
    monkeypatch: pytest.MonkeyPatch,
    persona_db: CharactersRAGDB,
) -> None:
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    original_materialize = live_control_module.persist_persona_session
    materialize_calls = 0
    materialize_call_lock = threading.Lock()

    def slow_materialize(*args: Any, **kwargs: Any) -> Any:
        nonlocal materialize_calls
        if not kwargs.get("resume_session_id"):
            with materialize_call_lock:
                materialize_calls += 1
            time.sleep(0.2)
        return original_materialize(*args, **kwargs)

    monkeypatch.setattr(live_control_module, "persist_persona_session", slow_materialize)
    results: queue.Queue[dict[str, Any]] = queue.Queue()
    errors: queue.Queue[BaseException] = queue.Queue()

    def create_live_session() -> None:
        try:
            results.put(
                live_control_module.create_or_resume_live_session(
                    persona_db,
                    session_manager=SessionManager(),
                    user_id="1",
                    persona_id="persona_a",
                    reuse_policy="create_new",
                    idempotency_key="same-create-key",
                )
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.put(exc)

    threads = [threading.Thread(target=create_live_session) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not any(thread.is_alive() for thread in threads)
    assert errors.empty(), list(errors.queue)
    created = [results.get_nowait()["session_id"] for _ in range(results.qsize())]
    assert len(created) == 2
    assert len(set(created)) == 1
    assert materialize_calls == 1


def test_live_session_idempotency_key_ignores_stopped_session(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        first = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "retry-after-stop",
                "surface": "companion.conversation",
            },
        )
        assert first.status_code == 200
        first_session_id = first.json()["session"]["session_id"]
        stopped = client.post(f"/api/v1/persona/live/sessions/{first_session_id}/stop")
        second = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "retry-after-stop",
                "surface": "companion.conversation",
            },
        )

    assert stopped.status_code == 200
    assert second.status_code == 200
    assert second.json()["session"]["session_id"] != first_session_id
    stopped_row = persona_db.get_persona_session(first_session_id, user_id="1", include_deleted=False)
    assert stopped_row is not None
    assert "create_idempotency_key" not in stopped_row["preferences"].get("persona_live_control", {})


def test_live_session_create_new_unknown_persona_returns_not_found(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        resp = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "missing_persona",
                "reuse_policy": "create_new",
                "idempotency_key": "unknown-create-key",
                "surface": "companion.conversation",
            },
        )

    assert resp.status_code == 404


def test_live_session_resume_compatible_unknown_persona_returns_not_found(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        resp = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "missing_persona",
                "reuse_policy": "resume_compatible",
                "surface": "companion.conversation",
            },
        )

    assert resp.status_code == 404


def test_live_session_create_uses_existing_session_materialization(monkeypatch, persona_db: CharactersRAGDB):
    manager = SessionManager()
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: manager)

    with _client_for_user(1, persona_db) as client:
        created = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "surface": "companion.conversation",
            },
        )

    assert created.status_code == 200
    session_id = created.json()["session"]["session_id"]
    row = persona_db.get_persona_session(session_id, user_id="1", include_deleted=False)
    assert row is not None
    assert row["scope_snapshot"]["scope_snapshot_id"]
    assert row["scope_snapshot"]["audit"]["scope_snapshot_id"] == row["scope_snapshot"]["scope_snapshot_id"]
    assert row["preferences"]["use_memory_context"] is True
    assert row["preferences"]["use_companion_context"] is True
    assert "companion_activity_surface" not in row["preferences"]
    assert row["activity_surface"] == "companion.conversation"
    assert (
        manager.get_preferences(session_id=session_id, user_id="1")["companion_activity_surface"]
        == "companion.conversation"
    )


def test_live_session_created_by_live_control_can_resume_existing_session_endpoint(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        created = client.post(
            "/api/v1/persona/live/sessions",
            json={"persona_id": "research_assistant", "reuse_policy": "create_new"},
        )
        assert created.status_code == 200
        session_id = created.json()["session"]["session_id"]

        resumed = client.post(
            "/api/v1/persona/session",
            json={"persona_id": "research_assistant", "resume_session_id": session_id},
        )

    assert resumed.status_code == 200
    assert resumed.json()["session_id"] == session_id
    assert resumed.json()["scope_snapshot_id"]


def test_live_session_focus_last_write_wins(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-b")

    with _client_for_user(1, persona_db) as client:
        first = client.post("/api/v1/persona/live/sessions/sess-a/focus")
        second = client.post("/api/v1/persona/live/sessions/sess-b/focus")
        listed = client.get("/api/v1/persona/live/sessions")

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["session"]["focus_generation"] > first.json()["session"]["focus_generation"]
    assert listed.json()["focused_session_id"] == "sess-b"


def test_live_session_focus_a_then_b_only_marks_b_focused(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-b")

    with _client_for_user(1, persona_db) as client:
        assert client.post("/api/v1/persona/live/sessions/sess-a/focus").status_code == 200
        assert client.post("/api/v1/persona/live/sessions/sess-b/focus").status_code == 200
        listed = client.get("/api/v1/persona/live/sessions")

    payload = listed.json()
    focused = [item for item in payload["sessions"] if item["is_focused"]]
    assert [item["session_id"] for item in focused] == ["sess-b"]


def test_live_session_focus_reconciles_stale_focused_rows_after_missed_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    persona_db: CharactersRAGDB,
) -> None:
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-stale",
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 12,
                }
            }
        },
    )
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-target")
    original_focused_rows = live_control_module._focused_session_rows
    call_count = 0

    def stale_first_focus_snapshot(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return []
        return original_focused_rows(*args, **kwargs)

    monkeypatch.setattr(live_control_module, "_focused_session_rows", stale_first_focus_snapshot)

    with _client_for_user(1, persona_db) as client:
        response = client.post("/api/v1/persona/live/sessions/sess-target/focus")

    assert response.status_code == 200, response.text
    focused_rows = persona_db.list_focused_persona_sessions(user_id="1")
    assert [row["id"] for row in focused_rows] == ["sess-target"]  # nosec B101


def test_live_session_focus_retries_conflicted_clear_updates(
    monkeypatch: pytest.MonkeyPatch,
    persona_db: CharactersRAGDB,
) -> None:
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-old",
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 12,
                }
            }
        },
    )
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-target")
    original_update = persona_db.update_persona_session
    conflict_seen = False

    def conflict_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal conflict_seen
        session_id = str(kwargs.get("session_id") or (args[0] if args else ""))
        update_data = kwargs.get("update_data")
        preferences = update_data.get("preferences_json") if isinstance(update_data, dict) else None
        live = preferences.get("persona_live_control") if isinstance(preferences, dict) else None
        focus = live.get("focus") if isinstance(live, dict) else None
        if session_id == "sess-old" and isinstance(focus, dict) and focus.get("focused") is False and not conflict_seen:
            conflict_seen = True
            raise ConflictError("simulated stale focus row", entity="persona_sessions", entity_id=session_id)
        return original_update(*args, **kwargs)

    monkeypatch.setattr(persona_db, "update_persona_session", conflict_once)

    summary = live_control_module.focus_live_session(persona_db, user_id="1", session_id="sess-target")

    assert summary["is_focused"] is True
    assert conflict_seen is True
    focused_rows = persona_db.list_focused_persona_sessions(user_id="1")
    assert [row["id"] for row in focused_rows] == ["sess-target"]  # nosec B101


def test_live_session_focus_uses_utc_iso_focus_timestamp(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")

    with _client_for_user(1, persona_db) as client:
        response = client.post("/api/v1/persona/live/sessions/sess-a/focus")

    assert response.status_code == 200
    focused_at = response.json()["session"]["focused_at"]
    assert focused_at.endswith("+00:00")


def test_live_session_focus_and_stop_return_not_found_for_other_user_session(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-owned")

    with _client_for_user(2, persona_db) as client:
        focus_resp = client.post("/api/v1/persona/live/sessions/sess-owned/focus")
        stop_resp = client.post("/api/v1/persona/live/sessions/sess-owned/stop")

    assert focus_resp.status_code == 404
    assert stop_resp.status_code == 404


def test_live_session_stop_marks_closed_and_clears_focus(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")

    with _client_for_user(1, persona_db) as client:
        assert client.post("/api/v1/persona/live/sessions/sess-a/focus").status_code == 200
        stopped = client.post("/api/v1/persona/live/sessions/sess-a/stop")
        listed = client.get("/api/v1/persona/live/sessions")

    assert stopped.status_code == 200
    assert stopped.json()["session"]["status"] == "closed"
    assert stopped.json()["session"]["lifecycle"] == "stopped"
    assert stopped.json()["session"]["is_focused"] is False
    assert listed.json()["focused_session_id"] is None


def test_live_session_stop_terminal_session_is_idempotent(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-archived",
        status="archived",
    )

    with _client_for_user(1, persona_db) as client:
        stopped = client.post("/api/v1/persona/live/sessions/sess-archived/stop")

    assert stopped.status_code == 200
    assert stopped.json()["session"]["status"] == "archived"
    row = persona_db.get_persona_session("sess-archived", user_id="1", include_deleted=False)
    assert row is not None
    assert row["status"] == "archived"


def test_live_session_focus_and_stop_preserve_unrelated_preferences(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-pref",
        preferences={
            "use_memory_context": False,
            "custom_nested": {"retained": True},
        },
    )

    with _client_for_user(1, persona_db) as client:
        assert client.post("/api/v1/persona/live/sessions/sess-pref/focus").status_code == 200
        focused_row = persona_db.get_persona_session("sess-pref", user_id="1", include_deleted=False)
        assert focused_row is not None
        assert focused_row["preferences"]["use_memory_context"] is False
        assert focused_row["preferences"]["custom_nested"] == {"retained": True}

        assert client.post("/api/v1/persona/live/sessions/sess-pref/stop").status_code == 200
        stopped_row = persona_db.get_persona_session("sess-pref", user_id="1", include_deleted=False)
        assert stopped_row is not None
        assert stopped_row["preferences"]["use_memory_context"] is False
        assert stopped_row["preferences"]["custom_nested"] == {"retained": True}


def test_live_session_focus_preserves_fresh_preference_state(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-race",
        preferences={"use_memory_context": True},
    )
    stale_row = persona_db.get_persona_session("sess-race", user_id="1", include_deleted=False)
    assert stale_row is not None
    fresh_preferences = dict(stale_row["preferences"])
    fresh_preferences["concurrent_setting"] = "kept"
    persona_db.update_persona_session(
        session_id="sess-race",
        user_id="1",
        update_data={"preferences_json": fresh_preferences},
    )

    live_control_module._update_live_control_preferences(
        persona_db,
        row=stale_row,
        user_id="1",
        focus={"focused": True, "focused_at": "2026-05-20T00:00:00+00:00", "focus_generation": 12},
    )

    focused_row = persona_db.get_persona_session("sess-race", user_id="1", include_deleted=False)
    assert focused_row is not None
    assert focused_row["preferences"]["concurrent_setting"] == "kept"


def test_live_sessions_ignore_stale_focused_closed_session(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-closed",
        status="closed",
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 999,
                }
            }
        },
    )

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions")

    payload = listed.json()
    assert payload["focused_session_id"] is None
    assert payload["sessions"][0]["is_focused"] is False


def test_live_session_rest_created_without_stream_is_idle(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        created = client.post(
            "/api/v1/persona/live/sessions",
            json={"persona_id": "research_assistant", "reuse_policy": "create_new"},
        )

    assert created.status_code == 200
    assert created.json()["session"]["lifecycle"] == "idle"


def test_voice_commit_message_preserves_bounded_client_message_id():
    long_client_message_id = f" {'x' * 140} "

    payload = persona_ep._persona_live_voice_commit_message(
        session_id="sess-voice",
        transcript="hello",
        source="persona_live_voice",
        commit_source="manual",
        client_message_id=long_client_message_id,
    )

    assert payload["session_id"] == "sess-voice"
    assert payload["client_message_id"] == "x" * 128


def test_persona_stream_voice_commit_records_bounded_client_message_id(monkeypatch, persona_db: CharactersRAGDB):
    from tldw_Server_API.tests.Persona.test_persona_ws import (
        _prepare_test_voice,
        _stub_persona_conversation,
    )

    _stub_persona_conversation(monkeypatch)
    async def unavailable_test_audio(*args, **kwargs):
        raise RuntimeError("Test audio is unavailable")

    monkeypatch.setattr(persona_ep, "_generate_persona_live_tts_audio", unavailable_test_audio)
    manager = SessionManager()
    persisted_turns: list[dict[str, object]] = []
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db, persisted_turns=persisted_turns)
    session_id = "sess-voice-commit-ws"
    _create_profile(persona_db, user_id="1", persona_id="research_assistant")
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id)

    with TestClient(fastapi_app) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            _prepare_test_voice(ws, session_id, configure=True)
            ws.send_text(
                json.dumps(
                    {
                        "type": "voice_commit",
                        "session_id": session_id,
                        "transcript": "Please summarize this session",
                        "client_message_id": f" {'v' * 140} ",
                    }
                )
            )
            committed = _recv_until(
                ws,
                lambda data: data.get("event") == "notice"
                and data.get("reason_code") == "VOICE_TURN_COMMITTED"
                and data.get("session_id") == session_id,
            )
            reply = _recv_until(
                ws,
                lambda data: data.get("event") == "assistant_delta" and data.get("session_id") == session_id,
            )

    assert committed["transcript"] == "Please summarize this session"
    assert reply["session_id"] == session_id
    assert reply["text_delta"] == "Test conversational reply"
    assert reply["client_message_id"] == "v" * 128
    turns = manager.list_turns(session_id=session_id, user_id="1", limit=10)
    voice_turn = next(turn for turn in turns if turn["type"] == "voice_commit")
    assert voice_turn["metadata"]["client_message_id"] == "v" * 128
    persisted_voice_turn = next(turn for turn in persisted_turns if turn["turn_type"] == "voice_commit")
    assert persisted_voice_turn["metadata"]["client_message_id"] == "v" * 128


def test_live_session_active_stream_presence_is_connected(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")
    persona_live_stream_registry.mark_connected(user_id="1", session_id="sess-a")

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions")

    assert listed.status_code == 200
    assert listed.json()["sessions"][0]["lifecycle"] == "connected"


def test_live_session_idempotency_scans_beyond_first_page(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())

    with _client_for_user(1, persona_db) as client:
        first = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "paged-key",
                "surface": "companion.conversation",
            },
        )
        assert first.status_code == 200
        first_session_id = first.json()["session"]["session_id"]
        for idx in range(205):
            filler = client.post(
                "/api/v1/persona/live/sessions",
                json={
                    "persona_id": "research_assistant",
                    "reuse_policy": "create_new",
                    "idempotency_key": f"filler-{idx}",
                    "surface": "companion.conversation",
                },
            )
            assert filler.status_code == 200

        second = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "paged-key",
                "surface": "companion.conversation",
            },
        )

    assert second.status_code == 200
    assert second.json()["session"]["session_id"] == first_session_id


def test_live_session_focus_only_touches_target_and_previously_focused(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-b")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-untouched")

    with _client_for_user(1, persona_db) as client:
        assert client.post("/api/v1/persona/live/sessions/sess-a/focus").status_code == 200
        untouched_before = persona_db.get_persona_session("sess-untouched", user_id="1", include_deleted=False)
        assert untouched_before is not None
        assert client.post("/api/v1/persona/live/sessions/sess-b/focus").status_code == 200

    untouched_after = persona_db.get_persona_session("sess-untouched", user_id="1", include_deleted=False)
    assert untouched_after is not None
    assert untouched_after["version"] == untouched_before["version"]
    assert untouched_after["last_modified"] == untouched_before["last_modified"]


def test_live_session_focus_does_not_paginate_all_sessions(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    monkeypatch.setattr(live_control_module, "_SESSION_SCAN_PAGE_SIZE", 2)
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    for idx in range(5):
        _create_session(persona_db, user_id="1", persona_id="persona_a", session_id=f"sess-{idx}")

    original_list = persona_db.list_persona_sessions

    def fail_on_scan_page(*args, **kwargs):
        if int(kwargs.get("offset") or 0) > 0:
            raise AssertionError("focus should not paginate every persona session")
        return original_list(*args, **kwargs)

    monkeypatch.setattr(persona_db, "list_persona_sessions", fail_on_scan_page)

    with _client_for_user(1, persona_db) as client:
        response = client.post("/api/v1/persona/live/sessions/sess-4/focus")

    assert response.status_code == 200
    assert response.json()["session"]["session_id"] == "sess-4"


def test_live_session_list_reports_focus_outside_returned_page(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    focused_session_id = "sess-old-focused"
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id=focused_session_id,
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 999,
                }
            }
        },
    )
    for idx in range(5):
        _create_session(
            persona_db,
            user_id="1",
            persona_id="persona_a",
            session_id=f"sess-newer-{idx}",
        )

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions?limit=3")

    assert listed.status_code == 200
    payload = listed.json()
    assert payload["focused_session_id"] == focused_session_id
    assert focused_session_id not in {item["session_id"] for item in payload["sessions"]}


def test_live_session_list_detects_pretty_printed_focus_metadata(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    focused_session_id = "sess-pretty-focused"
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id=focused_session_id,
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 11,
                }
            }
        },
    )
    row = persona_db.get_persona_session(focused_session_id, user_id="1", include_deleted=False)
    assert row is not None
    persona_db.update_persona_session(
        session_id=focused_session_id,
        user_id="1",
        update_data={"preferences_json": json.dumps(row["preferences"], indent=2, sort_keys=True)},
    )

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions")

    assert listed.status_code == 200
    assert listed.json()["focused_session_id"] == focused_session_id


def test_live_session_list_does_not_paginate_all_sessions_for_focus(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    monkeypatch.setattr(live_control_module, "_SESSION_SCAN_PAGE_SIZE", 2)
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    focused_session_id = "sess-old-focused"
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id=focused_session_id,
        preferences={
            "persona_live_control": {
                "focus": {
                    "focused": True,
                    "focused_at": "2026-05-20T00:00:00+00:00",
                    "focus_generation": 999,
                }
            }
        },
    )
    for idx in range(5):
        _create_session(
            persona_db,
            user_id="1",
            persona_id="persona_a",
            session_id=f"sess-newer-{idx}",
        )

    original_list = persona_db.list_persona_sessions

    def fail_on_scan_page(*args, **kwargs):
        if int(kwargs.get("offset") or 0) > 0:
            raise AssertionError("focus lookup should not paginate every persona session")
        return original_list(*args, **kwargs)

    monkeypatch.setattr(persona_db, "list_persona_sessions", fail_on_scan_page)

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions?limit=3")

    assert listed.status_code == 200
    payload = listed.json()
    assert payload["focused_session_id"] == focused_session_id
    assert focused_session_id not in {item["session_id"] for item in payload["sessions"]}


def test_persona_stream_user_message_marks_live_session_connected_and_cleanup(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    manager = SessionManager()
    persisted_turns: list[dict[str, object]] = []
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db, persisted_turns=persisted_turns)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")
    session_id = "sess-user-message-ws"
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id)

    with _client_for_user(1, persona_db) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            ws.send_text(
                json.dumps(
                    {
                        "type": "user_message",
                        "session_id": session_id,
                        "text": "Find notes about what I should focus on next.",
                        "client_message_id": f" {'u' * 140} ",
                    }
                )
            )
            _recv_until(
                ws,
                lambda data: data.get("event") == "tool_plan" and data.get("session_id") == session_id,
            )
            listed = client.get("/api/v1/persona/live/sessions")

        disconnected = client.get("/api/v1/persona/live/sessions")

    assert listed.status_code == 200
    assert _session_summary(listed.json(), session_id)["lifecycle"] == "connected"
    assert disconnected.status_code == 200
    assert _session_summary(disconnected.json(), session_id)["lifecycle"] == "idle"
    turns = manager.list_turns(session_id=session_id, user_id="1", limit=10)
    user_turn = next(turn for turn in turns if turn["type"] == "user_message")
    assert user_turn["metadata"]["client_message_id"] == "u" * 128
    persisted_user_turn = next(turn for turn in persisted_turns if turn["turn_type"] == "user_message")
    assert persisted_user_turn["metadata"]["client_message_id"] == "u" * 128


def test_persona_stream_user_message_rejects_stopped_session(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    manager = SessionManager()
    persisted_turns: list[dict[str, object]] = []
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db, persisted_turns=persisted_turns)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")
    session_id = "sess-stopped-user-message"
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id, status="closed")

    with _client_for_user(1, persona_db) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            ws.send_text(
                json.dumps(
                    {
                        "type": "user_message",
                        "session_id": session_id,
                        "text": "Can you still hear me?",
                    }
                )
            )
            notice = _recv_until(
                ws,
                lambda data: data.get("event") == "notice"
                and data.get("reason_code") == "SESSION_TERMINAL"
                and data.get("session_id") == session_id,
            )

    assert notice["level"] == "error"
    assert manager.list_turns(session_id=session_id, user_id="1", limit=10) == []
    assert persisted_turns == []


def test_persona_stream_voice_commit_rejects_stopped_session_before_commit_side_effects(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    manager = SessionManager()
    persisted_turns: list[dict[str, object]] = []
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db, persisted_turns=persisted_turns)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")
    session_id = "sess-stopped-voice-commit"
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id, status="closed")

    with _client_for_user(1, persona_db) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            ws.send_text(
                json.dumps(
                    {
                        "type": "voice_commit",
                        "session_id": session_id,
                        "transcript": "This should not commit.",
                    }
                )
            )
            notice = _recv_until(
                ws,
                lambda data: data.get("event") == "notice"
                and data.get("reason_code") == "SESSION_TERMINAL"
                and data.get("session_id") == session_id,
            )

    assert notice["level"] == "error"
    assert not any(turn.get("turn_type") == "voice_commit" for turn in persisted_turns)
    preferences = manager.get_preferences(session_id=session_id, user_id="1")
    assert preferences.get("last_turn_type") != "voice_commit"


def test_persona_stream_user_message_preserves_private_live_control_preferences(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    from tldw_Server_API.tests.Persona.test_persona_ws import _stub_persona_conversation

    _stub_persona_conversation(monkeypatch)
    manager = SessionManager()
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")

    with _client_for_user(1, persona_db) as client:
        created = client.post(
            "/api/v1/persona/live/sessions",
            json={
                "persona_id": "research_assistant",
                "reuse_policy": "create_new",
                "idempotency_key": "preserve-private-key",
            },
        )
        assert created.status_code == 200
        session_id = created.json()["session"]["session_id"]

        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            ws.send_text(
                json.dumps(
                    {
                        "type": "user_message",
                        "session_id": session_id,
                        "text": "Please continue.",
                    }
                )
            )
            reply = _recv_until(
                ws,
                lambda data: data.get("event") == "assistant_delta" and data.get("session_id") == session_id,
            )

            assert reply["text_delta"] == "Test conversational reply"
            row = persona_db.get_persona_session(session_id, user_id="1", include_deleted=False)

    assert row is not None
    live_preferences = row["preferences"]["persona_live_control"]
    assert live_preferences["create_idempotency_key"] == "preserve-private-key"
    assert live_preferences["focus"]["focused"] is True


def test_persona_stream_voice_config_marks_live_session_connected_and_cleanup(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    manager = SessionManager()
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")
    session_id = "sess-voice-config-ws"
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id)

    with _client_for_user(1, persona_db) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws:
            _ = json.loads(ws.receive_text())
            ws.send_text(
                json.dumps(
                    {
                        "type": "voice_config",
                        "session_id": session_id,
                        "voice": {"trigger_phrases": []},
                    }
                )
            )
            _recv_until(
                ws,
                lambda data: data.get("event") == "notice"
                and data.get("reason_code") == "VOICE_CONFIG_UPDATED"
                and data.get("session_id") == session_id,
            )
            listed = client.get("/api/v1/persona/live/sessions")

        disconnected = client.get("/api/v1/persona/live/sessions")

    assert listed.status_code == 200
    assert _session_summary(listed.json(), session_id)["lifecycle"] == "connected"
    assert disconnected.status_code == 200
    assert _session_summary(disconnected.json(), session_id)["lifecycle"] == "idle"


def test_persona_stream_presence_refcounts_multiple_websockets_on_same_session(
    monkeypatch,
    persona_db: CharactersRAGDB,
):
    manager = SessionManager()
    _install_persona_stream_test_stubs(monkeypatch, manager, persona_db)
    _create_profile(persona_db, user_id="1", persona_id="research_assistant", name="Research Assistant")
    session_id = "sess-two-websockets"
    _create_session(persona_db, user_id="1", persona_id="research_assistant", session_id=session_id)

    with _client_for_user(1, persona_db) as client:
        with client.websocket_connect("/api/v1/persona/stream") as ws1:
            _ = json.loads(ws1.receive_text())
            ws1.send_text(
                json.dumps(
                    {
                        "type": "voice_config",
                        "session_id": session_id,
                        "voice": {"trigger_phrases": []},
                    }
                )
            )
            _recv_until(
                ws1,
                lambda data: data.get("event") == "notice"
                and data.get("reason_code") == "VOICE_CONFIG_UPDATED"
                and data.get("session_id") == session_id,
            )
            with client.websocket_connect("/api/v1/persona/stream") as ws2:
                _ = json.loads(ws2.receive_text())
                ws2.send_text(
                    json.dumps(
                        {
                            "type": "voice_config",
                            "session_id": session_id,
                            "voice": {"trigger_phrases": []},
                        }
                    )
                )
                _recv_until(
                    ws2,
                    lambda data: data.get("event") == "notice"
                    and data.get("reason_code") == "VOICE_CONFIG_UPDATED"
                    and data.get("session_id") == session_id,
                )

            after_one_close = client.get("/api/v1/persona/live/sessions")

        after_both_close = client.get("/api/v1/persona/live/sessions")

    assert after_one_close.status_code == 200
    assert _session_summary(after_one_close.json(), session_id)["lifecycle"] == "connected"
    assert after_both_close.status_code == 200
    assert _session_summary(after_both_close.json(), session_id)["lifecycle"] == "idle"


def test_live_session_terminal_status_excludes_send_text_action(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(persona_db, user_id="1", persona_id="persona_a", session_id="sess-closed", status="closed")

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions")

    summary = listed.json()["sessions"][0]
    assert summary["lifecycle"] == "stopped"
    assert summary["allowed_actions"] == []


def test_live_session_summary_redacts_sensitive_preferences(monkeypatch, persona_db: CharactersRAGDB):
    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.get_session_manager", lambda: SessionManager())
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="sess-sensitive",
        preferences={
            "provider_api_key": "sk-secret",
            "raw_prompt": "private instructions",
            "persona_live_control": {"create_idempotency_key": "safe-key"},
        },
    )

    with _client_for_user(1, persona_db) as client:
        listed = client.get("/api/v1/persona/live/sessions")

    encoded = str(listed.json())
    assert "preferences" not in listed.json()["sessions"][0]
    assert "sk-secret" not in encoded
    assert "private instructions" not in encoded
    assert "safe-key" not in encoded


@pytest.mark.parametrize(
    ("surface", "scope"),
    [(" Persona.SidePanel ", "persona.sidepanel"), ("unknown", "api.persona"), (None, "api.persona")],
)
def test_creation_key_digest_matches_persisted_claims(surface, scope):
    key = " Key-π "
    expected = hashlib.sha256(scope.encode() + b"\0" + key.encode()).hexdigest()
    assert creation_key_digest(surface, key) == expected


def test_live_create_keeps_each_active_key_until_stop(persona_db):
    def create(client, key, policy):
        response = client.post(
            "/api/v1/persona/live/sessions",
            json={"persona_id": "persona_a", "reuse_policy": policy, "idempotency_key": key},
        )
        assert response.status_code == 200, response.text
        return response.json()["session"]["session_id"]

    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="legacy",
        preferences={"persona_live_control": {"create_idempotency_key": "first"}},
    )
    with _client_for_user(1, persona_db) as client:
        assert create(client, "second", "resume_compatible") == "legacy"
        assert create(client, "first", "create_new") == "legacy"
        assert create(client, "second", "create_new") == "legacy"
        stopped = client.post("/api/v1/persona/live/sessions/legacy/stop")
        assert stopped.status_code == 200, stopped.text
        replacement = create(client, "first", "create_new")
        assert replacement != "legacy"
        assert create(client, "second", "create_new") not in {"legacy", replacement}


def test_live_focus_fault_rolls_back_before_another_handle_can_see_it(persona_db, monkeypatch):
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    for session_id in ("a", "b"):
        _create_session(persona_db, user_id="1", persona_id="persona_a", session_id=session_id)
    live_control_module.focus_live_session(persona_db, user_id="1", session_id="a")
    reader = CharactersRAGDB(persona_db.db_path_str, client_id="live-independent-reader")
    prior_update = persona_db.update_persona_session
    observed = []

    def fail_during_move(*args, **kwargs):
        if kwargs["session_id"] == "a":
            observed.append([row["id"] for row in reader.list_focused_persona_sessions(user_id="1")])
            raise CharactersRAGDBError("controlled focus write failure")
        return prior_update(*args, **kwargs)

    try:
        with monkeypatch.context() as fault:
            fault.setattr(persona_db, "update_persona_session", fail_during_move)
            with _client_for_user(1, persona_db) as client:
                response = client.post("/api/v1/persona/live/sessions/b/focus")
            assert response.status_code == 500
        assert observed == [["a"]]
        assert [row["id"] for row in reader.list_focused_persona_sessions(user_id="1")] == ["a"]
    finally:
        reader.close_all_connections()


def test_stale_stream_preference_patch_preserves_focus_move(persona_db):
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    for session_id in ("a", "b"):
        _create_session(persona_db, user_id="1", persona_id="persona_a", session_id=session_id)
    writer = CharactersRAGDB(persona_db.db_path_str, client_id="other-live-writer")
    try:
        live_control_module.focus_live_session(persona_db, user_id="1", session_id="a")
        stale = writer.get_persona_session("a", user_id="1")["preferences"]
        live_control_module.focus_live_session(persona_db, user_id="1", session_id="b")
        persona_ep._persist_persona_session_preferences(
            writer, session_id="a", user_id="1", base_preferences=stale, patch_preferences={"memory_top_k": 9}
        )
        assert writer.get_persona_session("a", user_id="1")["preferences"]["memory_top_k"] == 9
        assert [row["id"] for row in persona_db.list_focused_persona_sessions(user_id="1")] == ["b"]
        live_control_module.stop_live_session(persona_db, user_id="1", session_id="b")
        assert writer.list_focused_persona_sessions(user_id="1") == []
    finally:
        writer.close_all_connections()


def _live_process_worker(path, target, ready, start_create, creating, peer_creating, start_focus, result):
    """Use an independent runtime, lock and database handle for each worker."""
    db = CharactersRAGDB(path, client_id=f"live-process-{target}")
    try:
        insert = db.create_persona_session

        def competing_insert(data):
            creating.set()
            # Two unprotected readers can both reach insertion. With serialized
            # admission the first proceeds while its peer waits outside the write.
            peer_creating.wait(1)
            return insert(data)

        db.create_persona_session = competing_insert
        ready.set()
        start_create.wait(timeout=20)
        created = live_control_module.create_or_resume_live_session(
            db,
            session_manager=SessionManager(),
            user_id="1",
            persona_id="persona_a",
            idempotency_key="cross-worker-key",
            reuse_policy="create_new",
        )
        start_focus.wait(timeout=20)
        focused = live_control_module.focus_live_session(db, user_id="1", session_id=target)
        result.put((created["session_id"], focused["session_id"]))
    finally:
        db.close_all_connections()


def test_separate_processes_claim_one_create_and_leave_one_focus(persona_db):
    import multiprocessing

    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    targets = ("target-a", "target-b")
    for target in targets:
        _create_session(persona_db, user_id="1", persona_id="persona_a", session_id=target)
    ctx = multiprocessing.get_context("spawn")
    start_create, start_focus = ctx.Event(), ctx.Barrier(2)
    creating, ready = [ctx.Event() for _ in targets], [ctx.Event() for _ in targets]
    result = ctx.Queue()
    workers = []
    try:
        for i, target in enumerate(targets):
            worker = ctx.Process(
                target=_live_process_worker,
                args=(
                    persona_db.db_path_str,
                    target,
                    ready[i],
                    start_create,
                    creating[i],
                    creating[1 - i],
                    start_focus,
                    result,
                ),
            )
            worker.start()
            workers.append(worker)
            assert ready[i].wait(30), "worker did not open its database"
        start_create.set()
        for worker in workers:
            worker.join(30)
            assert worker.exitcode == 0
        outcomes = [result.get(timeout=5) for _ in workers]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        result.close()
    created = {session_id for session_id, _ in outcomes}
    assert len(created) == 1
    assert {row["id"] for row in persona_db.list_persona_sessions(user_id="1")} == set(targets) | created
    assert {target for _, target in outcomes} == set(targets)
    focused = persona_db.list_focused_persona_sessions(user_id="1")
    assert len(focused) == 1 and focused[0]["id"] in targets
    live_control_module.stop_live_session(persona_db, user_id="1", session_id=focused[0]["id"])
    assert persona_db.list_focused_persona_sessions(user_id="1") == []


def test_live_key_remains_bound_to_its_original_surface_after_explicit_resume(persona_db):
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    _create_session(
        persona_db,
        user_id="1",
        persona_id="persona_a",
        session_id="original",
        preferences={"persona_live_control": {"create_idempotency_key": "portable"}},
    )
    with _client_for_user(1, persona_db) as client:
        moved = client.post(
            "/api/v1/persona/session",
            json={
                "persona_id": "persona_a",
                "resume_session_id": "original",
                "surface": "persona.sidepanel",
            },
        )
        assert moved.status_code == 200, moved.text
        create = {"persona_id": "persona_a", "reuse_policy": "create_new", "idempotency_key": "portable"}
        other = client.post("/api/v1/persona/live/sessions", json={**create, "surface": "persona.sidepanel"})
        assert other.status_code == 200, other.text
        assert other.json()["session"]["session_id"] != "original"
        original = client.post("/api/v1/persona/live/sessions", json=create)
        assert original.status_code == 200, original.text
        assert original.json()["session"]["session_id"] == "original"
    assert persona_db.get_persona_session("original", user_id="1")["activity_surface"] == "api.persona"


def test_live_create_failure_rolls_back_row_and_runtime_publication(persona_db, monkeypatch):
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    manager = SessionManager()
    original = persona_db.update_persona_session

    def fail_after_key_write(**kwargs):
        original(**kwargs)
        raise CharactersRAGDBError("injected before focus and commit")

    def create():
        return live_control_module.create_or_resume_live_session(
            persona_db,
            session_manager=manager,
            user_id="1",
            persona_id="persona_a",
            reuse_policy="create_new",
            idempotency_key="retry-on-failure",
        )

    with monkeypatch.context() as fault:
        fault.setattr(persona_db, "update_persona_session", fail_after_key_write)
        with pytest.raises(CharactersRAGDBError):
            create()
    assert persona_db.list_persona_sessions(user_id="1") == []
    assert manager.list_sessions(user_id="1") == []
    first = create()
    assert create()["session_id"] == first["session_id"]


@pytest.fixture(params=("sqlite", "postgresql"))
def live_transition_handles(request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if request.param == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    handles = [CharactersRAGDB(tmp_path / "live.db", client_id="1", backend=backend) for _ in range(2)]
    try:
        yield handles
    finally:
        for handle in handles:
            handle.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.integration
def test_live_claim_and_focus_across_independent_checkouts(live_transition_handles, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    handles = live_transition_handles
    start = threading.Barrier(2)
    _create_profile(handles[0], user_id="1", persona_id="pg-live")
    targets = ["pg-a", "pg-b"]
    for target in targets:
        _create_session(handles[0], user_id="1", persona_id="pg-live", session_id=target)
    for handle in handles:
        handle.close_connection()

    def request(i):
        with chacha_operation(independent=True):
            start.wait(timeout=15)
            created = live_control_module.create_or_resume_live_session(
                handles[i],
                session_manager=SessionManager(),
                user_id="1",
                persona_id="pg-live",
                reuse_policy="create_new",
                idempotency_key="both-workers",
                surface="persona.sidepanel",
            )
        with chacha_operation(independent=True):
            start.wait(timeout=15)
            live_control_module.focus_live_session(handles[i], user_id="1", session_id=targets[i])
        return created["session_id"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        created = list(executor.map(request, range(2)))
    assert created[0] == created[1]
    with chacha_operation(independent=True):
        assert len(handles[0].list_persona_sessions(user_id="1")) == 3
        focused = handles[0].list_focused_persona_sessions(user_id="1")
        assert len(focused) == 1 and focused[0]["id"] in targets
        winner = focused[0]["id"]
        other = next(target for target in targets if target != winner)
        stale = handles[0].get_persona_session(winner, user_id="1")["preferences"]
        live_control_module.focus_live_session(handles[0], user_id="1", session_id=other)
    with chacha_operation(independent=True):
        persona_ep._persist_persona_session_preferences(
            handles[1],
            session_id=winner,
            user_id="1",
            base_preferences=stale,
            patch_preferences={"memory_top_k": 9},
        )
        assert handles[1].get_persona_session(winner, user_id="1")["preferences"]["memory_top_k"] == 9
        assert [row["id"] for row in handles[1].list_focused_persona_sessions(user_id="1")] == [other]

    update = handles[0].update_persona_session

    def fail_during_clear(**kwargs):
        if kwargs["session_id"] == other:
            with chacha_operation(independent=True):
                assert [row["id"] for row in handles[1].list_focused_persona_sessions(user_id="1")] == [other]
            raise CharactersRAGDBError("injected before focus commits")
        return update(**kwargs)

    with monkeypatch.context() as fault, chacha_operation(independent=True):
        fault.setattr(handles[0], "update_persona_session", fail_during_clear)
        with pytest.raises(CharactersRAGDBError):
            live_control_module.focus_live_session(handles[0], user_id="1", session_id=winner)
    with chacha_operation(independent=True):
        assert [row["id"] for row in handles[0].list_focused_persona_sessions(user_id="1")] == [other]
        live_control_module.stop_live_session(handles[0], user_id="1", session_id=other)
        assert handles[0].list_focused_persona_sessions(user_id="1") == []

    def create(key, policy):
        with chacha_operation(independent=True):
            return live_control_module.create_or_resume_live_session(
                handles[1],
                session_manager=SessionManager(),
                user_id="1",
                persona_id="pg-live",
                reuse_policy=policy,
                idempotency_key=key,
                surface="persona.sidepanel",
            )["session_id"]

    assert create("extra", "resume_compatible") == created[0]
    assert create("both-workers", "create_new") == created[0]
    with chacha_operation(independent=True):
        live_control_module.stop_live_session(handles[0], user_id="1", session_id=created[0])
    assert create("both-workers", "create_new") != created[0]


def test_stopping_legacy_focus_winner_clears_preexisting_durable_losers(persona_db):
    _create_profile(persona_db, user_id="1", persona_id="persona_a")
    for generation, session_id in enumerate(("earlier", "winner"), start=1):
        _create_session(
            persona_db,
            user_id="1",
            persona_id="persona_a",
            session_id=session_id,
            preferences={"persona_live_control": {"focus": {"focused": True, "focus_generation": generation}}},
        )
    with _client_for_user(1, persona_db) as client:
        stopped = client.post("/api/v1/persona/live/sessions/winner/stop")
        assert stopped.status_code == 200, stopped.text
        listed = client.get("/api/v1/persona/live/sessions")
        assert listed.json()["focused_session_id"] is None
    assert persona_db.list_focused_persona_sessions(user_id="1") == []


def test_postgres_live_transitions_take_the_same_owner_lock_before_work():
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha.persona_state_store import PersonaStateStore

    def record_lock(owner):
        connection = MagicMock()
        entered = []

        @contextmanager
        def transaction():
            entered.append(True)
            try:
                yield connection
            finally:
                entered.pop()

        store = PersonaStateStore(SimpleNamespace(backend_type=BackendType.POSTGRESQL, transaction=transaction))
        with store.live_control_transaction(owner):
            assert entered == [True]
            (sql, keys), _ = connection.execute.call_args
            assert sql == "SELECT pg_advisory_xact_lock(?, ?)"
            connection.execute.return_value.fetchone.assert_called_once_with()
        assert entered == []
        return keys

    first = record_lock("owner-one")
    assert record_lock("owner-one") == first
    assert record_lock("owner-two") != first


def test_live_resume_fetches_bounded_rows_with_long_history(persona_db, monkeypatch):
    """A missing claim must not pull any historical sessions into the service."""
    owner = {"user_id": "1", "persona_id": "history"}
    _create_profile(persona_db, **owner)
    with persona_db.transaction():
        _create_session(
            persona_db,
            **owner,
            session_id="old",
            preferences={"persona_live_control": {"create_idempotency_key": "old-key"}},
        )
        for index in range(2000):
            _create_session(persona_db, **owner, session_id=f"closed-{index}", status="closed")
        _create_session(persona_db, **owner, session_id="active")
    store = persona_db.persona_state_store
    decode = store._persona_session_row_to_dict
    decoded = []

    def count(row):
        result = decode(row)
        if result:
            decoded.append(result["id"])
        return result

    monkeypatch.setattr(store, "_persona_session_row_to_dict", count)
    manager = SessionManager()
    for key, expected in [("new-key", "active"), ("old-key", "old")]:
        decoded.clear()
        session = live_control_module.create_or_resume_live_session(
            persona_db, session_manager=manager, **owner, idempotency_key=key
        )
        assert session["session_id"] == expected
        assert len(decoded) <= 12
        assert set(decoded) <= {"active", "old"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "suffix", "blocked_call"),
    [
        ("GET", "", "list_persona_sessions"),
        ("POST", "", "get_persona_profile"),
        ("POST", "/sample/focus", "get_persona_session"),
        ("POST", "/sample/stop", "get_persona_session"),
    ],
)
async def test_live_handlers_allow_async_probe_during_storage(persona_db, monkeypatch, method, suffix, blocked_call):
    """Only the event loop can release the first pending synchronous DB read."""
    owner = {"user_id": "1", "persona_id": "probe"}
    _create_profile(persona_db, **owner)
    _create_session(persona_db, **owner, session_id="sample")
    monkeypatch.setattr(persona_ep._session_manager, "get_session_manager", lambda: SessionManager())
    fastapi_app.dependency_overrides[get_request_user] = lambda: User(id=1, username="user-1", is_active=True)
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: persona_db
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    progress = []
    original = getattr(persona_db, blocked_call)

    def blocking_read(*args, **kwargs):
        if not progress:
            loop.call_soon_threadsafe(entered.set)
            progress.append(release.wait(timeout=2))
        return original(*args, **kwargs)

    async def probe():
        await asyncio.wait_for(entered.wait(), timeout=5)
        release.set()

    monkeypatch.setattr(persona_db, blocked_call, blocking_read)
    body = {"persona_id": "probe"} if method == "POST" and not suffix else None
    async with AsyncClient(transport=ASGITransport(app=fastapi_app), base_url="http://test") as client:
        response, _ = await asyncio.gather(
            client.request(method, f"/api/v1/persona/live/sessions{suffix}", json=body),
            probe(),
        )
    assert response.status_code == 200, response.text
    assert progress == [True]


@pytest.mark.integration
def test_live_candidate_scope_claims_and_tie_order(live_transition_handles, monkeypatch):
    """Legacy scalar and original-surface claims retain their distinct matching rules."""
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.Persona.live_claims import creation_key_digest

    db = live_transition_handles[0]
    owner = {"user_id": "1", "persona_id": "claim-owner"}
    surface = "api.persona"
    key = "retry-'quoted'-Ω"
    store = db.persona_state_store
    with chacha_operation(independent=True):
        _create_profile(db, **owner)
        monkeypatch.setattr(store, "_get_current_utc_timestamp_iso", lambda: "2026-01-01T00:00:00Z")
        with store.live_control_transaction("1"):
            for session_id, status in [
                ("z-active", "active"),
                ("a-paused", "paused"),
                ("0-closed", "closed"),
                ("0-archived", "archived"),
                ("0-deleted", "active"),
            ]:
                db.create_persona_session(
                    {
                        **owner,
                        "id": session_id,
                        "status": status,
                        "activity_surface": surface,
                        "deleted": session_id == "0-deleted",
                        "preferences_json": {"persona_live_control": {"create_idempotency_key": key}},
                    }
                )
            _create_session(
                db,
                **owner,
                session_id="moved",
                surface="persona.sidepanel",
                preferences={
                    "persona_live_control": {
                        "create_key_digests": [creation_key_digest(surface, "original")],
                        "create_idempotency_key": "superseded",
                    }
                },
            )
            for lookup_key in [None, key]:
                scope = dict(owner, activity_surface=surface, idempotency_key=lookup_key)
                assert store.find_live_session_id(**scope) == "a-paused"
                assert store.find_live_session_id(**{**scope, "user_id": "2"}) is None
                assert store.find_live_session_id(**{**scope, "persona_id": "other"}) is None
            assert store.find_live_session_id(**owner, activity_surface=surface, idempotency_key="original") == "moved"
            for lookup_key in [key, "original", "superseded"]:
                assert (
                    store.find_live_session_id(
                        **owner, activity_surface="persona.sidepanel", idempotency_key=lookup_key
                    )
                    is None
                )
