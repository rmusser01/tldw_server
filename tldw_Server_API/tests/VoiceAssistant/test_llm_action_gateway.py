"""Exercise real Voice routing with only its external provider service controlled."""

import asyncio
import json
from configparser import ConfigParser
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.VoiceAssistant import db_helpers
from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, VoiceCommand, VoiceIntent
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]

TEXT = "compose a cobalt nebula limerick"
REPLY = "A concise controlled reply."
PRIVATE = "synthetic-private-provider-sentinel-7e2c"
VOICE_SYSTEM = """You are a helpful voice assistant. Keep your responses concise and natural-sounding for speech.
Avoid using markdown, code blocks, or special formatting.
Respond conversationally and get straight to the point."""


def _reply(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _command(*, confirm=False):
    return VoiceCommand(
        id="controlled-voice-command",
        user_id=1,
        name="Cobalt Command",
        phrases=["cobalt command"],
        action_type=ActionType.LLM_CHAT,
        action_config={"message": "Explicit registered message"},
        requires_confirmation=confirm,
    )


def _assert_call(provider, text, *, parsing=False):
    provider.assert_awaited_once()
    kwargs = provider.await_args.kwargs
    assert kwargs["api_endpoint"] == "openai"
    assert kwargs["api_key"] is None
    assert kwargs["messages_payload"] == [{"role": "user", "content": text}]
    assert kwargs["temp"] == (0.1 if parsing else 0.7)
    assert kwargs["max_tokens"] == (200 if parsing else 150)
    assert kwargs["streaming"] is False
    assert kwargs["llm_surface"] == "voice.assistant"
    assert "input_data" not in kwargs and "custom_prompt" not in kwargs
    if parsing:
        assert kwargs["system_message"].startswith("You are an intent parser for a voice assistant.")
    else:
        assert kwargs["system_message"] == VOICE_SYSTEM


@pytest_asyncio.fixture
async def voice(monkeypatch):
    async def forbid_llm_preflight(*_args, **_kwargs):
        pytest.fail("A controlled Voice test entered the real LLM gateway")

    def forbid_provider():
        pytest.fail("A controlled Voice test attempted a real provider registry lookup")

    monkeypatch.setattr(gateway, "check_llm_call_async", forbid_llm_preflight)
    monkeypatch.setattr(gateway, "_get_llm_registry", forbid_provider)
    provider = AsyncMock(return_value=_reply(REPLY))
    monkeypatch.setattr(gateway, "perform_chat_api_call_async", provider)
    registry = VoiceCommandRegistry()
    registry.load_defaults()
    sessions = VoiceSessionManager()
    parser = IntentParser(registry, llm_enabled=False)
    router = VoiceCommandRouter(registry=registry, parser=parser, session_manager=sessions)
    records = []
    sink = logger.add(lambda message: records.append(str(message)), level="DEBUG")
    try:
        yield SimpleNamespace(
            provider=provider,
            registry=registry,
            sessions=sessions,
            parser=parser,
            router=router,
            records=records,
        )
    finally:
        logger.remove(sink)
        await sessions.stop()


@pytest.mark.parametrize(
    "response,expected",
    [
        (_reply(REPLY), REPLY),
        (REPLY, REPLY),
        (None, "I'm not sure how to respond to that."),
        (_reply(""), "I'm not sure how to respond to that."),
    ],
)
async def test_real_action_uses_canonical_payload_and_text(voice, response, expected):
    voice.provider.return_value = response
    session = await voice.sessions.create_session(user_id=1)
    session.add_turn("assistant", "Previous private history must not be added to this call")

    result, session_id = await voice.router.process_command(TEXT, 1, session.session_id)

    assert result.success is True
    assert result.action_type == ActionType.LLM_CHAT
    assert result.response_text == expected
    assert result.result_data == {"response": expected}
    assert session_id == session.session_id
    assert session.conversation_history[-1]["content"] == expected
    _assert_call(voice.provider, TEXT)


async def test_registered_action_uses_its_explicit_message(voice):
    intent = VoiceIntent(
        action_type=ActionType.LLM_CHAT,
        action_config={"message": "Configured message"},
        raw_text=TEXT,
    )
    session = await voice.sessions.create_session(user_id=1)

    result = await voice.router._execute_intent(intent, session)

    assert result.success is True
    _assert_call(voice.provider, "Configured message")


async def test_confirmation_defers_provider_until_same_owner_approves(voice):
    voice.registry.register_command(_command(confirm=True))
    result, session_id = await voice.router.process_command("cobalt command", 1)
    assert result.success is True
    voice.provider.assert_not_awaited()
    session = await voice.sessions.get_session(session_id)
    assert session.pending_intent is not None

    result, returned = await voice.router.process_command("yes", 1, session_id)

    assert returned == session_id
    assert result.success is True
    assert session.pending_intent is None
    _assert_call(voice.provider, "Explicit registered message")


async def test_foreign_session_is_not_adopted_or_modified(voice):
    foreign = await voice.sessions.create_session(user_id=2)
    foreign.add_turn("user", "Foreign draft sentinel")
    before = [dict(turn) for turn in foreign.conversation_history]

    result, session_id = await voice.router.process_command(TEXT, 1, foreign.session_id)

    assert result.success is True
    assert session_id != foreign.session_id
    assert (await voice.sessions.get_session(session_id)).user_id == 1
    assert foreign.user_id == 2
    assert foreign.conversation_history == before
    _assert_call(voice.provider, TEXT)


async def test_real_action_persists_the_actual_controlled_reply(voice, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB, DB_Manager

    ambient = Mock(side_effect=AssertionError("Voice persistence must not select an ambient backend"))
    monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", ambient)
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", ambient)
    monkeypatch.setattr(DB_Manager, "_ensure_content_backend_loaded", ambient)
    path = tmp_path / "voice-gateway.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    db = None
    try:
        db = CharactersRAGDB(path, client_id="1", owner_user_id="1", backend=backend)
        assert db.backend_type == BackendType.SQLITE and db.db_path == path
        assert db.owner_user_id == "1"
        result, session_id = await voice.router.process_command(TEXT, 1, db=db)
        saved = db_helpers.get_voice_session(db, session_id)

        assert result.success is True
        assert saved.user_id == 1
        assert [(turn["role"], turn["content"]) for turn in saved.conversation_history] == [
            ("user", TEXT),
            ("assistant", REPLY),
        ]
        assert saved.last_action_result == {
            "success": True,
            "action_type": "llm_chat",
            "data": {"response": REPLY},
        }
        _assert_call(voice.provider, TEXT)
    finally:
        try:
            if db is not None:
                db.close_all_connections()
        finally:
            backend.get_pool().close_all()
            ambient.assert_not_called()


async def test_ambient_store_selection_is_refused_before_a_connection(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB

    ambient = Mock(side_effect=AssertionError("Ambient backend selector refused"))
    connect = Mock(side_effect=AssertionError("A connection must not precede selector refusal"))
    monkeypatch.setattr(ChaChaNotes_DB, "get_content_backend", ambient)
    monkeypatch.setattr(SQLiteBackend, "connect", connect)
    path = tmp_path / "not-opened.db"

    with pytest.raises(AssertionError, match="Ambient backend selector refused"):
        CharactersRAGDB(path, client_id="1", config=ConfigParser())

    ambient.assert_called_once()
    connect.assert_not_called()
    assert not path.exists()


async def test_default_parser_and_real_action_make_exactly_two_service_calls(voice):
    voice.router.parser = IntentParser(voice.registry)
    voice.provider.side_effect = [
        _reply(json.dumps({"intent": "chat", "confidence": 0.9})),
        _reply(REPLY),
    ]

    result, session_id = await voice.router.process_command(TEXT, 1)

    assert result.success is True
    assert result.response_text == REPLY
    assert result.result_data == {"response": REPLY}
    assert voice.provider.call_count == voice.provider.await_count == 2
    parse_call, action_call = voice.provider.await_args_list
    for call, temperature, tokens in ((parse_call, 0.1, 200), (action_call, 0.7, 150)):
        assert call.args == ()
        assert call.kwargs["messages_payload"] == [{"role": "user", "content": TEXT}]
        assert call.kwargs["api_endpoint"] == "openai" and call.kwargs["api_key"] is None
        assert call.kwargs["temp"] == temperature and call.kwargs["max_tokens"] == tokens
        assert call.kwargs["streaming"] is False and call.kwargs["llm_surface"] == "voice.assistant"
        assert "input_data" not in call.kwargs and "custom_prompt" not in call.kwargs
    assert parse_call.kwargs["system_message"].startswith("You are an intent parser for a voice assistant.")
    assert action_call.kwargs["system_message"] == VOICE_SYSTEM
    session = await voice.sessions.get_session(session_id)
    assert session.user_id == 1
    assert [(turn["role"], turn["content"]) for turn in session.conversation_history] == [
        ("user", TEXT),
        ("assistant", REPLY),
    ]


async def test_action_cancellation_propagates_without_retry(voice):
    voice.provider.side_effect = asyncio.CancelledError()
    session = await voice.sessions.create_session(user_id=1)

    with pytest.raises(asyncio.CancelledError):
        await voice.router.process_command(TEXT, 1, session.session_id)

    _assert_call(voice.provider, TEXT)
    assert [turn["role"] for turn in session.conversation_history] == ["user"]


@pytest.mark.parametrize("fenced", [False, True])
async def test_real_parser_accepts_flat_or_fenced_chat(voice, fenced):
    body = json.dumps({"intent": "chat", "confidence": 0.9})
    voice.provider.return_value = _reply(f"```json\n{body}\n```" if fenced else body)
    parser = IntentParser(voice.registry)

    parsed = await parser.parse(TEXT, 1, {"conversation_history": [{"role": "user", "content": PRIVATE}]})

    assert parsed.match_method == "llm"
    assert parsed.intent.action_type == ActionType.LLM_CHAT
    assert parsed.intent.raw_text == TEXT
    _assert_call(voice.provider, TEXT, parsing=True)
    assert PRIVATE not in json.dumps(voice.provider.await_args.kwargs)


@pytest.mark.parametrize("fenced", [False, True])
async def test_real_parser_preserves_nested_command_entities(voice, fenced):
    voice.registry.register_command(_command(confirm=True))
    entities = {"topic": "cobalt {literal}", "options": {"style": "brief"}}
    body = json.dumps(
        {
            "intent": "command",
            "command_name": "Cobalt Command",
            "entities": entities,
            "confidence": 0.9,
        }
    )
    voice.provider.return_value = _reply(f"```json\n{body}\n```" if fenced else body)

    parsed = await IntentParser(voice.registry).parse(TEXT, 1)

    assert parsed.match_method == "llm"
    assert parsed.intent.command_id == "controlled-voice-command"
    assert parsed.intent.entities == entities
    assert parsed.intent.requires_confirmation is True
    assert parsed.intent.action_config == {"message": "Explicit registered message", **entities}
    _assert_call(voice.provider, TEXT, parsing=True)


@pytest.mark.parametrize(
    "body",
    [
        "not JSON",
        "[]",
        '{"intent":"command","command_name":"Unknown Command","confidence":0.8}',
        '{"intent":"command","command_name":"Cobalt Command","entities":"invalid","confidence":0.8}',
    ],
)
async def test_parser_malformed_or_unknown_command_has_safe_chat_fallback(voice, body):
    voice.registry.register_command(_command())
    voice.provider.return_value = _reply(body)

    parsed = await IntentParser(voice.registry).parse(TEXT, 1)

    assert parsed.intent.action_type == ActionType.LLM_CHAT
    assert parsed.intent.command_id is None
    assert parsed.intent.action_config == {"message": TEXT}
    assert parsed.intent.entities == {}
    _assert_call(voice.provider, TEXT, parsing=True)


async def test_action_provider_error_withholds_private_diagnostics(voice):
    voice.provider.side_effect = RuntimeError(PRIVATE)
    session = await voice.sessions.create_session(user_id=1)

    result = await voice.router._execute_intent(
        VoiceIntent(action_type=ActionType.LLM_CHAT, raw_text=TEXT),
        session,
    )

    assert result.success is False
    assert result.response_text == "I encountered an error generating a response."
    assert result.error_message == "LLM request failed"
    assert PRIVATE not in json.dumps(result.model_dump())
    assert PRIVATE not in "\n".join(voice.records)
    _assert_call(voice.provider, TEXT)


@pytest.mark.parametrize("provider_error", [True, False])
async def test_parser_errors_never_log_provider_text_or_exception(voice, provider_error):
    if provider_error:
        voice.provider.side_effect = RuntimeError(PRIVATE)
    else:
        voice.provider.return_value = _reply(PRIVATE)

    parsed = await IntentParser(voice.registry).parse(TEXT, 1)

    assert parsed.intent.action_type == ActionType.LLM_CHAT
    assert parsed.intent.command_id is None
    assert PRIVATE not in "\n".join(voice.records)
    _assert_call(voice.provider, TEXT, parsing=True)


async def test_parser_cancellation_propagates_without_retry(voice):
    voice.provider.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await IntentParser(voice.registry).parse(TEXT, 1)

    _assert_call(voice.provider, TEXT, parsing=True)


@pytest.mark.parametrize("code", ["provider_disabled", "provider_unavailable"])
@pytest.mark.parametrize("parse", [True, False])
async def test_provider_refusal_is_a_bounded_failure(voice, code, parse):
    from tldw_Server_API.app.core.exceptions import ChatConfigurationError

    if code == "provider_disabled":
        voice.provider.side_effect = ChatConfigurationError(PRIVATE, error_code=code)
    else:
        voice.provider.return_value = {"error": {"code": code, "message": PRIVATE}}
    voice.router.parser = IntentParser(voice.registry, llm_enabled=parse)

    result, _ = await voice.router.process_command(TEXT, 1)

    assert result.success is False
    assert result.error_message == code
    assert PRIVATE not in json.dumps(result.model_dump())
    assert PRIVATE not in "\n".join(voice.records)
    voice.provider.assert_awaited_once()
