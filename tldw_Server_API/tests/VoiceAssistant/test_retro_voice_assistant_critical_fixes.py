"""Regression tests for retroactive VoiceAssistant critical fixes (#5221, #5225, #5217, #5232, #5220 / TASK-17867)."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import pytest

from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id
from tldw_Server_API.app.core.VoiceAssistant import db_helpers
from tldw_Server_API.app.core.VoiceAssistant.llm import VoiceProviderError, request_reply
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import (
    ActionType,
    VoiceIntent,
    VoiceSessionContext,
    VoiceSessionState,
)
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_reply_binds_llm_call_context_user_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """VoiceAssistant request_reply propagates user_id into llm_call_context for quotas/moderation (#5221 C1)."""
    from tldw_Server_API.app.core import config_llm_providers
    from tldw_Server_API.app.core.LLM_Calls import gateway as llm_gateway

    observed_users: list[int | None] = []

    async def _fake_call(**_kwargs: Any) -> dict[str, Any]:
        observed_users.append(current_llm_user_id())
        return {"choices": [{"message": {"content": "hello"}}]}

    monkeypatch.setattr(config_llm_providers, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(llm_gateway, "perform_chat_api_call_async", _fake_call)

    out = await request_reply(
        [{"role": "user", "content": "hi"}],
        "sys",
        temperature=0.1,
        max_tokens=32,
        user_id=42,
    )
    assert out == "hello"
    assert observed_users == [42]
    assert current_llm_user_id() is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_pending_respects_owner_and_processing_state() -> None:
    """cancel_pending never wipes another user's or actively PROCESSING cached session (#5225 C2)."""
    mgr = VoiceSessionManager()
    owner_session = VoiceSessionContext(
        session_id="sess-1",
        user_id=10,
        state=VoiceSessionState.AWAITING_CONFIRMATION,
        pending_intent=VoiceIntent(action_type=ActionType.CUSTOM, action_config={"action": "help"}, raw_text="help"),
        last_activity=datetime.utcnow(),
    )
    mgr._sessions["sess-1"] = owner_session

    # Foreign user cannot wipe cached pending intent (db=None)
    assert await mgr.cancel_pending("sess-1", user_id=99, db=None) is False
    assert owner_session.pending_intent is not None
    assert owner_session.state == VoiceSessionState.AWAITING_CONFIRMATION

    # Active PROCESSING session cannot be wiped
    owner_session.state = VoiceSessionState.PROCESSING
    assert await mgr.cancel_pending("sess-1", user_id=10, db=None) is False
    assert owner_session.pending_intent is not None
    assert owner_session.state == VoiceSessionState.PROCESSING

    # Owned AWAITING_CONFIRMATION session clears cleanly
    owner_session.state = VoiceSessionState.AWAITING_CONFIRMATION
    assert await mgr.cancel_pending("sess-1", user_id=10, db=None) is True
    assert owner_session.pending_intent is None
    assert owner_session.state == VoiceSessionState.IDLE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_router_mutates_local_session_even_if_evicted_mid_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evicting the cached session mid-turn must not leave local session stuck in PROCESSING (#5225 C1)."""
    mgr = VoiceSessionManager()
    reg = VoiceCommandRegistry()
    reg.load_defaults()
    router = VoiceCommandRouter(registry=reg, session_manager=mgr)

    orig_execute = router._execute_intent

    async def _evicting_execute(intent, session, **kwargs):
        # Simulate cache eviction mid-turn before completion
        await mgr.end_session(session.session_id)
        return await orig_execute(intent, session, **kwargs)

    monkeypatch.setattr(router, "_execute_intent", _evicting_execute)
    session, _ = await mgr.get_or_create_session(None, user_id=7)
    result, returned_id = await router.process_command("help", user_id=7, session_id=session.session_id)
    assert result.success is True
    assert returned_id == session.session_id
    assert session.state == VoiceSessionState.IDLE
    assert len(session.conversation_history) == 2


@pytest.mark.unit
def test_registry_bounds_multislot_redos_and_rejects_whitespace_only_slots() -> None:
    """phrase_pattern rejects >4 slots or adjacent unseparated slots, and whitespace-only captures score 0 (#5220)."""
    assert VoiceCommandRegistry.phrase_pattern("{a} {b} {c} {d} {e}") is None
    assert VoiceCommandRegistry.phrase_pattern("{a}{b}") is None
    assert VoiceCommandRegistry.phrase_pattern("{a}   {b}") is None

    # Valid template with non-empty literal separator works and rejects whitespace-only captures.
    assert VoiceCommandRegistry._matches_phrase("remind me to buy milk at 5pm", "remind me to {task} at {time}") == 0.97
    assert VoiceCommandRegistry._matches_phrase("remind me to    at 5pm", "remind me to {task} at {time}") == 0.0


@pytest.mark.unit
def test_get_voice_command_counts_parameterizes_integer_flags() -> None:
    """get_voice_command_counts binds integer params instead of literal 1/0 for PG compatibility (#5217 I3)."""
    recorded: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeDB:
        def execute_query(self, query: str, params: tuple[Any, ...]) -> list[dict[str, int]]:
            recorded.append((query, params))
            return [{"total_commands": 3, "enabled_commands": 2}]

    counts = db_helpers.get_voice_command_counts(_FakeDB(), user_id=5)
    assert counts == {"total": 3, "enabled": 2}
    assert len(recorded) == 1
    query, params = recorded[0]
    assert "enabled = ?" in query
    assert "deleted = ?" in query
    assert params == (1, 5, 0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_voice_command_dry_run_maps_provider_error_instead_of_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """voice_command_dry_run returns bounded 429/502 on VoiceProviderError instead of 500 (#5221 I2)."""
    from types import SimpleNamespace
    from fastapi import HTTPException
    from tldw_Server_API.app.api.v1.endpoints import voice_assistant as ep
    from tldw_Server_API.app.core.VoiceAssistant import intent_parser as ip

    class _FailingParser:
        def __init__(self, registry: Any = None) -> None:
            pass

        async def parse(self, **_kwargs: Any) -> Any:
            raise VoiceProviderError("provider_rate_limited", "Your language model quota has been reached.")

    monkeypatch.setattr(ip, "IntentParser", _FailingParser)
    fake_reg = SimpleNamespace(
        load_defaults=lambda: None,
        refresh_user_commands=lambda *_a, **_kw: [],
    )
    monkeypatch.setattr(ep._VoiceAssistant, "get_voice_command_registry", lambda: fake_reg)

    with pytest.raises(HTTPException) as exc_info:
        await ep.voice_command_dry_run(
            payload=ep.VoiceCommandDryRunRequest(phrase="something ambiguous"),
            request=SimpleNamespace(),
            current_user=SimpleNamespace(id=1),
            db=SimpleNamespace(),
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.detail["error_code"] == "provider_rate_limited"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_transcribe_audio_respects_stt_concurrency_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """_transcribe_audio bounds concurrent STT threads via semaphore (#5232 I3)."""
    from tldw_Server_API.app.api.v1.endpoints import voice_assistant as ep

    active = 0
    max_active = 0

    def _slow_stt(_audio: Any, _config: Any) -> str:
        nonlocal active, max_active
        import time

        active += 1
        max_active = max(max_active, active)
        time.sleep(0.05)
        active -= 1
        return "ok"

    monkeypatch.setattr(ep, "_STT_CONCURRENCY_LIMIT", 2)
    monkeypatch.setattr(ep, "_STT_SEMAPHORES", {})
    monkeypatch.setattr(ep, "_transcribe_voice_pcm", _slow_stt)

    results = await asyncio.gather(*[ep._transcribe_audio(b"\x00" * 16, {}) for _ in range(6)])
    assert results == ["ok"] * 6
    assert max_active <= 2
