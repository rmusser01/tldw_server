"""Voice command, persisted session and analytics regression tests."""

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from starlette.websockets import WebSocket

import tldw_Server_API.app.core.VoiceAssistant as _VoiceAssistant
from tldw_Server_API.app.api.v1.endpoints import voice_assistant
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VoiceAssistant import db_helpers
from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionResult, ActionType, VoiceCommand
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager
from tldw_Server_API.app.core.VoiceAssistant.workflow_handler import VoiceWorkflowHandler
from tldw_Server_API.tests.VoiceAssistant.test_ws_integration import _tts_factory_tripwire

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
PREFIX = "/api/v1/voice"


@pytest.fixture
def voice_provider(monkeypatch):
    """Bound only the canonical external parse call, with fatal guards below it."""
    from tldw_Server_API.app.core.LLM_Calls import gateway

    provider = AsyncMock(
        return_value={
            "choices": [
                {"message": {"role": "assistant", "content": json.dumps({"intent": "chat", "confidence": 0.9})}}
            ],
        }
    )
    quota_guard = AsyncMock(side_effect=AssertionError("voice persistence fixture must not enter the real LLM gateway"))
    adapter_guard = Mock(side_effect=AssertionError("voice persistence fixture must not load a real LLM adapter"))
    monkeypatch.setattr(gateway, "perform_chat_api_call_async", provider)
    monkeypatch.setattr(gateway, "check_llm_call_async", quota_guard)
    monkeypatch.setattr(gateway, "_get_llm_registry", adapter_guard)
    try:
        yield provider
    finally:
        quota_guard.assert_not_called()
        adapter_guard.assert_not_called()
        assert provider.call_count == provider.await_count
        for call in provider.await_args_list:
            assert call.args == ()
            kwargs = dict(call.kwargs)
            system_message = kwargs.pop("system_message")
            assert system_message.startswith("You are an intent parser for a voice assistant.")
            assert kwargs == {
                "api_endpoint": "openai",
                "api_key": None,
                "messages_payload": [{"role": "user", "content": "cobalt sky"}],
                "temp": 0.1,
                "max_tokens": 200,
                "streaming": False,
                "llm_surface": "voice.assistant",
            }


@pytest.fixture
async def voice(tmp_path, monkeypatch, voice_provider):
    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB, DB_Manager
    from tldw_Server_API.app.core.TTS import tts_service_v2
    from tldw_Server_API.app.core.VoiceAssistant import registry as registry_module
    from tldw_Server_API.app.core.VoiceAssistant import router as router_module
    from tldw_Server_API.app.core.VoiceAssistant import session as session_module

    def reject_ambient(*args, **kwargs):
        raise AssertionError("private voice stores must not select an ambient backend")

    monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", reject_ambient)
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", reject_ambient)
    monkeypatch.setattr(DB_Manager, "_ensure_content_backend_loaded", reject_ambient)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    path = tmp_path / "user_databases" / "1" / "ChaChaNotes.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    tts_factory = _tts_factory_tripwire()
    monkeypatch.setattr(tts_service_v2, "get_tts_service_v2", tts_factory)
    db = None
    sessions = VoiceSessionManager()
    try:
        db = CharactersRAGDB(path, client_id="1", owner_user_id="1", backend=backend)
        assert db.backend_type == BackendType.SQLITE and db.db_path == path
        registry = VoiceCommandRegistry()
        router = VoiceCommandRouter(
            registry=registry,
            session_manager=sessions,
            parser=IntentParser(registry),
            workflow_handler=VoiceWorkflowHandler(),
        )
        monkeypatch.setattr(session_module, "_session_manager_instance", sessions)
        monkeypatch.setattr(registry_module, "_registry_instance", registry)
        monkeypatch.setattr(router_module, "_router_instance", router)
        # Only the external action is doubled; router/session/persistence remain real.
        # Actual LLM action/provider behavior is covered separately from this store contract.
        action = AsyncMock(
            return_value=ActionResult(success=True, action_type=ActionType.LLM_CHAT, response_text="done")
        )
        monkeypatch.setattr(router, "_execute_llm_chat", action)
        app = FastAPI()
        app.add_middleware(ChaChaOperationMiddleware)
        app.include_router(voice_assistant.router, prefix=PREFIX)
        app.dependency_overrides[voice_assistant.get_request_user] = lambda: User(id=1, username="voice")
        app.dependency_overrides[voice_assistant.get_chacha_db_for_user] = lambda: db
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client, db, router
    finally:
        try:
            await sessions.stop()
            if db is not None:
                db.close_all_connections()
            backend.get_pool().close_all()
        finally:
            tts_factory.assert_not_called()


@pytest.fixture
async def voice_socket_auth(voice, tmp_path, monkeypatch, fresh_services):
    """Authenticate real AUTH frames against private SQLite and published ChaCha owners."""
    from cryptography.fernet import Fernet

    from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps
    from tldw_Server_API.app.core.AuthNZ import database as auth_database
    from tldw_Server_API.app.core.AuthNZ import session_manager as auth_sessions
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.settings import Settings, reset_settings
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    def reject_external(*args, **kwargs):
        raise AssertionError("private voice auth must not connect to PostgreSQL or Redis")

    _, db, _ = voice
    path = tmp_path / "users.db"
    database_url = f"sqlite:///{path}"
    resolve_paths = auth_database.DatabasePool._resolve_sqlite_paths

    def private_paths(url):
        assert url == database_url, "voice auth attempted an unowned SQLite path"
        return resolve_paths(url)

    pool = None
    runtime = ChaChaRuntimeManager()
    try:
        with monkeypatch.context() as private:
            for name, value in {
                "AUTH_MODE": "multi_user",
                "DATABASE_URL": database_url,
                "JWT_SECRET_KEY": Fernet.generate_key().decode(),
                "JWT_ALGORITHM": "HS256",
                "JWT_SECONDARY_SECRET": Fernet.generate_key().decode(),
                "API_KEY_PEPPER": "task99-private-voice-synthetic-pepper",
                "SESSION_ENCRYPTION_KEY": Fernet.generate_key().decode(),
                "REDIS_URL": "",
                "TEST_MODE": "true",
                "AUTHNZ_SCHEDULER_ENABLED": "false",
            }.items():
                private.setenv(name, value)
            private.setattr(auth_database.asyncpg, "create_pool", reject_external)
            private.setattr(auth_sessions.redis_async, "from_url", reject_external)
            private.setattr(auth_database.DatabasePool, "_resolve_sqlite_paths", staticmethod(private_paths))
            reset_settings()
            settings = Settings()
            pool = auth_database.DatabasePool(settings)
            await pool.initialize()
            assert pool.backend_type == "sqlite" and Path(pool.db_path) == path
            ensure_authnz_tables(path)
            fresh_services.db_pool = pool
            user_id = await create_authnz_test_user(
                pool,
                username="voice",
                email="voice@example.test",
                user_id=1,
                is_verified=True,
            )
            assert user_id == 1
            jwt = JWTService(settings)
            fresh_services.jwt_service = jwt
            fresh_services.chacha_runtime = runtime
            assert DatabasePaths.get_user_base_directory(user_id) == db.db_path.parent
            assert await runtime.get_db(str(db.db_path.parent), lambda: db, user_id=user_id) is db
            assert await ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id(user_id, client_id="voice_assistant") is db
            app = FastAPI()
            app.add_middleware(ChaChaOperationMiddleware)
            app.state.services = fresh_services
            yield SimpleNamespace(token=jwt.create_access_token(user_id, "voice", "user"), app=app)
    finally:
        try:
            await runtime.aclose()
            if fresh_services.session_manager is not None:
                await fresh_services.session_manager.shutdown()
            if pool is not None:
                await pool.close()
        finally:
            reset_settings()


def voice_socket(auth, *, token=None):
    """Use Starlette's actual first-frame receive/accept state machine, without a listener."""
    incoming = [
        {"type": "websocket.connect"},
        {"type": "websocket.receive", "text": json.dumps({"type": "auth", "token": token or auth.token})},
        {"type": "websocket.receive", "text": json.dumps({"type": "config"})},
        {"type": "websocket.disconnect", "code": 1000},
    ]
    sent_json, close_codes = [], []

    async def receive():
        return incoming.pop(0)

    async def send(message):
        if message["type"] == "websocket.send":
            sent_json.append(json.loads(message["text"]))
        elif message["type"] == "websocket.close":
            close_codes.append(message["code"])

    socket = WebSocket(
        {
            "type": "websocket",
            "path": f"{PREFIX}/assistant",
            "headers": [],
            "query_string": b"",
            "client": ("127.0.0.1", 50000),
            "server": ("test", 80),
            "scheme": "ws",
            "app": auth.app,
        },
        receive=receive,
        send=send,
    )
    socket.sent_json = sent_json
    socket.close_codes = close_codes
    return socket


async def command(client, text):
    response = await client.post(f"{PREFIX}/command", json={"text": text, "include_tts": False})
    assert response.status_code == 200, response.text
    return response.json()


def register(db, command_id, *, confirm=False):
    db_helpers.save_voice_command(
        db,
        VoiceCommand(
            id=command_id,
            name=command_id,
            user_id=1,
            phrases=[command_id],
            action_type=ActionType.LLM_CHAT,
            action_config={},
            requires_confirmation=confirm,
        ),
    )


async def test_fallbacks_contribute_to_usage_without_occupying_a_rank(voice, voice_provider):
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
    assert [(row["command_id"], row["total_invocations"]) for row in data["top_commands"]] == [
        ("amber", 1),
        ("zebra", 1),
    ]
    for resolution, expected in (("planner_fallback", 1), ("direct_command", 2)):
        assert (
            db_helpers.get_voice_resolution_stats(db, user_id=1, resolution_type=resolution)["total_invocations"]
            == expected
        )
    assert voice_provider.await_count == 1


@pytest.mark.parametrize("confirm", [False, True])
async def test_analytics_append_failure_preserves_completed_turn(voice, monkeypatch, confirm, voice_provider):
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
    assert voice_provider.await_count == 0


async def test_cancelled_request_finishes_queued_session_and_analytics_writes(voice, monkeypatch, voice_provider):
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
        (outcome,) = await asyncio.gather(request, return_exceptions=True)
    assert isinstance(outcome, asyncio.CancelledError)
    (session_id,) = committed
    assert len(db_helpers.get_voice_session(db, session_id).conversation_history) == 2
    assert db_helpers.get_voice_analytics_summary_stats(db, user_id=1)["total_commands"] == 1
    assert voice_provider.await_count == 1


@pytest.mark.parametrize("failure", ["registry", "persistence"])
async def test_websocket_acknowledges_session_storage_separately_from_registry_refresh(
    voice, voice_socket_auth, monkeypatch, failure, voice_provider
):
    _, db, router = voice
    if failure == "registry":
        target, attribute, error = router.registry, "load_defaults", RuntimeError("bad defaults")
    else:
        target, attribute, error = _VoiceAssistant, "save_voice_session", OSError("private database path")
    monkeypatch.setattr(target, attribute, Mock(side_effect=error))
    socket = voice_socket(voice_socket_auth)

    await voice_assistant.websocket_voice_assistant(socket)

    (ack,) = (frame for frame in socket.sent_json if frame["type"] == "auth_ok")
    assert any(frame["type"] == "config_ack" for frame in socket.sent_json)
    stored = db_helpers.get_voice_session(db, ack["session_id"])
    if failure == "registry":
        assert stored and stored.user_id == 1
        assert ack.get("session_persisted", True)
    else:
        assert stored is None
        assert ack["session_persisted"] is False
    assert voice_provider.await_count == 0


async def test_websocket_rejects_a_bad_signature_before_creating_a_session(voice, voice_socket_auth, voice_provider):
    _, _, router = voice
    signed_part = voice_socket_auth.token.rsplit(".", 1)[0]
    socket = voice_socket(voice_socket_auth, token=f"{signed_part}.invalidsignature")

    await voice_assistant.websocket_voice_assistant(socket)

    assert [frame["type"] for frame in socket.sent_json] == ["auth_error"]
    assert socket.close_codes == [4401]
    assert router.session_manager._sessions == {}
    assert voice_provider.await_count == 0


async def test_registry_failure_preserves_new_session_before_action(voice, monkeypatch, voice_provider):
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
    assert voice_provider.await_count == 1


@pytest.mark.parametrize("fail_at", ["creation", "after_action"])
async def test_session_write_failure_is_distinct_from_an_optional_event_failure(
    voice, monkeypatch, fail_at, voice_provider
):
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
    assert router._execute_llm_chat.await_count == (1 if fail_at == "after_action" else 0)
    assert voice_provider.await_count == (1 if fail_at == "after_action" else 0)
