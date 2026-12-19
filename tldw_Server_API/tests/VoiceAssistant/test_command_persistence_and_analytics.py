"""Voice command, persisted session and analytics regression tests."""

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import voice_assistant
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VoiceAssistant import db_helpers
from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionResult, ActionType, VoiceCommand
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager
from tldw_Server_API.tests.VoiceAssistant.test_ws_integration import DummyWebSocket

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
PREFIX = "/api/v1/voice"


@pytest.fixture
async def voice(tmp_path, monkeypatch):
    db = CharactersRAGDB(tmp_path / "voice.db", client_id="1")
    sessions = VoiceSessionManager()
    registry = VoiceCommandRegistry()
    router = VoiceCommandRouter(
        registry=registry, session_manager=sessions, parser=IntentParser(registry, llm_enabled=False),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_command_router", lambda: router)
    monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_command_registry", lambda: registry)
    action = AsyncMock(return_value=ActionResult(success=True, action_type=ActionType.LLM_CHAT, response_text="done"))
    monkeypatch.setattr(router, "_execute_llm_chat", action)
    app = FastAPI()
    app.include_router(voice_assistant.router, prefix=PREFIX)
    app.dependency_overrides[voice_assistant.get_request_user] = lambda: User(id=1, username="voice")
    app.dependency_overrides[voice_assistant.get_chacha_db_for_user] = lambda: db
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client, db, router
    finally:
        await sessions.stop()
        db.close_all_connections()


async def command(client, text):
    response = await client.post(f"{PREFIX}/command", json={"text": text, "include_tts": False})
    assert response.status_code == 200, response.text
    return response.json()


def register(db, command_id, *, confirm=False):
    db_helpers.save_voice_command(db, VoiceCommand(
        id=command_id, name=command_id, user_id=1, phrases=[command_id],
        action_type=ActionType.LLM_CHAT, action_config={}, requires_confirmation=confirm,
    ))


async def test_fallbacks_contribute_to_usage_without_occupying_a_rank(voice):
    client, db, _ = voice
    assert (await command(client, "cobalt sky"))["success"]
    response = await client.get(f"{PREFIX}/analytics")
    assert response.status_code == 200, response.text
    assert response.json()["total_commands_processed"] == 1
    assert response.json()["top_commands"] == []

    for command_id in ("zebra", "amber"):
        register(db, command_id)
        assert (await command(client, command_id))["success"]
    data = (await client.get(f"{PREFIX}/analytics")).json()
    assert data["total_commands_processed"] == 3
    assert sum(day["total_commands"] for day in data["usage_by_day"]) == 3
    assert [(row["command_id"], row["total_invocations"]) for row in data["top_commands"]] == [("amber", 1), ("zebra", 1)]
    for resolution, expected in (("planner_fallback", 1), ("direct_command", 2)):
        assert db_helpers.get_voice_resolution_stats(db, user_id=1, resolution_type=resolution)["total_invocations"] == expected


@pytest.mark.parametrize("confirm", [False, True])
async def test_analytics_append_failure_preserves_completed_turn(voice, monkeypatch, confirm):
    client, db, _ = voice
    register(db, "turquoise", confirm=confirm)
    monkeypatch.setattr(db_helpers, "record_voice_command_event", Mock(side_effect=RuntimeError("metrics unavailable")))
    result = await command(client, "turquoise")
    assert result["success"]
    stored = db_helpers.get_voice_session(db, result["session_id"])
    assert stored.get_context_messages() == [
        {"role": "user", "content": "turquoise"},
        {"role": "assistant", "content": result["action_result"]["response_text"]},
    ]
    assert stored.last_action_result["success"] is True
    assert (stored.pending_intent.command_id if stored.pending_intent else None) == ("turquoise" if confirm else None)
    info = (await client.get(f"{PREFIX}/sessions/{result['session_id']}")).json()
    assert (info["state"], info["turn_count"]) == ("awaiting_confirmation" if confirm else "idle", 2)


async def test_cancelled_request_finishes_queued_session_and_analytics_writes(voice, monkeypatch):
    client, db, _ = voice
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    original_save = db_helpers.save_voice_session
    committed = []

    def blocked_save(db, session):
        if session.conversation_history:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            committed.append(session.session_id)
        return original_save(db, session)

    monkeypatch.setattr(db_helpers, "save_voice_session", blocked_save)
    request = asyncio.create_task(command(client, "cobalt sky"))
    try:
        await asyncio.wait_for(started.wait(), 2)
        request.cancel()
    finally:
        release.set()
        outcome, = await asyncio.gather(request, return_exceptions=True)
    assert isinstance(outcome, asyncio.CancelledError)
    session_id, = committed
    assert len(db_helpers.get_voice_session(db, session_id).conversation_history) == 2
    assert db_helpers.get_voice_analytics_summary_stats(db, user_id=1)["total_commands"] == 1


@pytest.fixture
def ws_voice(voice, monkeypatch):
    """The voice fixture wired to the websocket endpoint: same router, DB and an authenticated principal."""
    _, db, router = voice
    monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_session_manager", lambda: router.session_manager)
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id", AsyncMock(return_value=db)
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.websocket_principal.resolve_ws_principal_first_frame",
        AsyncMock(return_value=AuthPrincipal(kind="user", user_id=1)),
    )
    return db, router


async def _open_config_socket():
    socket = DummyWebSocket([{"type": "config"}])
    await voice_assistant.websocket_voice_assistant(socket)
    ack, = (frame for frame in socket.sent_json if frame["type"] == "auth_ok")
    assert any(frame["type"] == "config_ack" for frame in socket.sent_json)
    return ack


async def test_websocket_acknowledges_session_storage_when_registry_refresh_fails(ws_voice, monkeypatch):
    db, router = ws_voice
    monkeypatch.setattr(router.registry, "load_defaults", Mock(side_effect=RuntimeError("bad defaults")))

    ack = await _open_config_socket()

    stored = db_helpers.get_voice_session(db, ack["session_id"])
    assert stored and stored.user_id == 1
    assert ack.get("session_persisted", True)


async def test_websocket_reports_session_storage_failure_in_the_ack(ws_voice, monkeypatch):
    db, _ = ws_voice
    monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.save_voice_session", Mock(side_effect=OSError("private database path")))

    ack = await _open_config_socket()

    assert db_helpers.get_voice_session(db, ack["session_id"]) is None
    assert ack["session_persisted"] is False


async def test_registry_failure_preserves_new_session_before_action(voice, monkeypatch):
    client, db, router = voice
    monkeypatch.setattr(router.registry, "load_user_commands", Mock(side_effect=RuntimeError("registry unavailable")))
    persisted_at_action = []

    async def act(intent, session):
        persisted_at_action.append(db_helpers.get_voice_session(db, session.session_id))
        return ActionResult(success=True, action_type=ActionType.LLM_CHAT, response_text="done")

    monkeypatch.setattr(router, "_execute_llm_chat", act)
    result = await command(client, "cobalt sky")
    assert result["success"]
    assert persisted_at_action[0] and persisted_at_action[0].session_id == result["session_id"]
    assert (await client.get(f"{PREFIX}/sessions/{result['session_id']}")).json()["turn_count"] == 2


@pytest.mark.parametrize("fail_at", ["creation", "after_action"])
async def test_session_write_failure_is_distinct_from_an_optional_event_failure(voice, monkeypatch, fail_at):
    client, _, router = voice
    original_save = db_helpers.save_voice_session

    def fail_save(db, session):
        if bool(session.conversation_history) == (fail_at == "after_action"):
            raise OSError("internal database path")
        return original_save(db, session)

    monkeypatch.setattr(db_helpers, "save_voice_session", fail_save)
    result = await command(client, "cobalt sky")
    assert result["success"] is False
    assert "session" in result["action_result"]["response_text"].lower()
    assert "internal database path" not in result["action_result"]["response_text"]
    assert result["intent"]["confidence"] == (0.0 if fail_at == "creation" else 0.5)
    assert router._execute_llm_chat.await_count == (1 if fail_at == "after_action" else 0)


@pytest.fixture
def slot_command(voice):
    """Persist a pattern whose match has a distinctive name, slot and confidence."""
    _, db, _ = voice
    db_helpers.save_voice_command(db, VoiceCommand(
        id="forecast", name="City forecast", user_id=1, phrases=["forecast for {city}"],
        action_type=ActionType.LLM_CHAT, action_config={"message": "private template"},
        requires_confirmation=True,
    ))
    return {
        "type": "intent", "action_type": "llm_chat", "command_name": "City forecast",
        "entities": {"city": "New York"}, "confidence": 0.97, "requires_confirmation": True,
    }


async def test_rest_reports_registered_intent_before_confirmation(voice, slot_command):
    client, _, router = voice
    result = await command(client, "forecast for New York")
    assert result["intent"] == slot_command
    router._execute_llm_chat.assert_not_awaited()


@pytest.mark.parametrize("reply", ["yes", "no"])
async def test_socket_defers_start_until_approved(ws_voice, slot_command, monkeypatch, reply):
    _, router = ws_voice
    monkeypatch.setattr(voice_assistant, "_stream_tts_response", AsyncMock())
    socket = DummyWebSocket([{"type": "text", "text": "forecast for New York"}, {"type": "text", "text": reply}])
    await voice_assistant.websocket_voice_assistant(socket)
    frames = socket.sent_json
    first, second = [index for index, frame in enumerate(frames) if frame["type"] == "intent"]
    assert frames[first] == slot_command
    assert frames[second - 1]["state"] == "awaiting_confirmation"
    assert frames[-1]["state"] == "idle"
    assert [frame["type"] for frame in frames[first:second]] == [
        "intent", "action_result", "state_change", "state_change",
    ]
    starts = [frame["action_type"] for frame in frames[second:] if frame["type"] == "action_start"]
    assert starts == (["llm_chat"] if reply == "yes" else [])
    assert router._execute_llm_chat.await_count == int(reply == "yes")


async def test_socket_announces_action_before_slow_handler_returns(ws_voice, monkeypatch):
    _, router = ws_voice
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_action(intent, session):
        entered.set()
        await release.wait()
        return ActionResult(success=False, action_type=ActionType.LLM_CHAT, response_text="unavailable")

    monkeypatch.setattr(router, "_execute_llm_chat", slow_action)
    monkeypatch.setattr(voice_assistant, "_stream_tts_response", AsyncMock())
    socket = DummyWebSocket([{"type": "text", "text": "cobalt sky"}])
    task = asyncio.create_task(voice_assistant.websocket_voice_assistant(socket))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert [frame["type"] for frame in socket.sent_json] == ["auth_ok", "intent", "action_start"]
        assert socket.sent_json[1]["confidence"] == 0.5
    finally:
        release.set()
        await task
    result, = [frame for frame in socket.sent_json if frame["type"] == "action_result"]
    assert result["success"] is False
    assert socket.sent_json[-1]["state"] == "error"


@pytest.mark.parametrize("registered", [True, False])
async def test_custom_action_starts_only_with_a_handler(voice, monkeypatch, registered):
    _, db, router = voice
    db_helpers.save_voice_command(db, VoiceCommand(
        id="record", name="Record", user_id=1, phrases=["record it"],
        action_type=ActionType.CUSTOM, action_config={"action": "record"},
    ))
    if registered:
        router.register_custom_handler(
            "record", AsyncMock(return_value=ActionResult(success=True, action_type=ActionType.CUSTOM, response_text="done"))
        )
    monkeypatch.setattr(voice_assistant, "_stream_tts_response", AsyncMock())
    socket = DummyWebSocket([])
    session = await router.session_manager.create_session(user_id=1)
    await voice_assistant._process_text_command(socket, "record it", 1, session.session_id, {}, router, db)
    assert [frame["type"] for frame in socket.sent_json].count("action_start") == int(registered)
    assert socket.sent_json[-1]["state"] == ("idle" if registered else "error")
