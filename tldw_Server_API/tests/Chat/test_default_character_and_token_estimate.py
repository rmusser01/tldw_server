"""Batch 2 Stage 3: default-character cache, single token estimate, bounded walk."""

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from fastapi import HTTPException

pytestmark = pytest.mark.unit

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_helpers import (
    get_or_create_character_context,
    invalidate_default_character_id_cache,
)
from tldw_Server_API.app.core.Character_Chat.constants import DEFAULT_CHARACTER_NAME


class _CountingChatDB:
    """Chat DB stub counting default-character name lookups."""

    def __init__(self, card: Optional[Dict[str, Any]]):
        self._card = card
        self.name_lookups: List[str] = []
        self.client_id = "client"
        self.owner_user_id = "client"

    def get_character_card_by_name(self, name: str):
        self.name_lookups.append(name)
        return dict(self._card) if self._card is not None else None

    def get_conversation_by_id(self, _conversation_id: str):
        return None


class _RequestStub:
    def __init__(self):
        self.character_id = None
        self.persona_id = None
        self.conversation_id = None
        self.messages: List[Any] = []
        self.tldw_history_selection_v1 = None
        self.tldw_continuation = None


@pytest.mark.asyncio
async def test_default_character_looked_up_once_per_request():
    """Moderation-type resolution plus assistant-context resolution share one lookup."""
    db = _CountingChatDB({"id": 7, "name": DEFAULT_CHARACTER_NAME, "system_prompt": "p"})
    request_data = _RequestStub()
    loop = asyncio.get_running_loop()

    # Sequence mirrors one /chat/completions request: moderation chat-type
    # resolution first, then assistant-context resolution (which itself calls
    # get_or_create_character_context).
    await chat_service.resolve_input_moderation_chat_type(
        chat_db=db, request_data=request_data, loop=loop,
    )
    await chat_service._resolve_assistant_context_for_chat(
        chat_db=db, request_data=request_data, loop=loop, conversation_id=None,
    )
    await get_or_create_character_context(db, None, loop)

    assert db.name_lookups.count(DEFAULT_CHARACTER_NAME) == 1


@pytest.mark.asyncio
async def test_default_character_cache_invalidated_on_crud():
    db = _CountingChatDB({"id": 7, "name": "Assistant", "system_prompt": "p"})
    loop = asyncio.get_running_loop()

    first = await chat_service._resolve_default_character_id(db, loop)
    invalidate_default_character_id_cache(db)
    second = await chat_service._resolve_default_character_id(db, loop)

    assert first == second == 7
    assert len(db.name_lookups) == 2


@pytest.mark.asyncio
async def test_default_character_lookup_miss_not_cached():
    """Cache misses must re-query so ensure-default flows are not shadowed."""
    db = _CountingChatDB(None)
    loop = asyncio.get_running_loop()

    assert await chat_service._resolve_default_character_id(db, loop) is None
    assert await chat_service._resolve_default_character_id(db, loop) is None

    assert len(db.name_lookups) == 2


class _AdmissionRejectQueue:
    """Active queue stub that records admission kwargs then rejects admission."""

    is_running = True

    def __init__(self):
        self.captured: Dict[str, Any] = {}

    async def enqueue(self, **kwargs):
        self.captured = dict(kwargs)
        raise ValueError("Queue rate limit exceeded")


class _DummyMetrics:
    def track_rate_limit(self, *_args, **_kwargs):
        pass

    def track_llm_call(self, *_args, **_kwargs):
        pass


class _DummyProviderManager:
    def record_failure(self, *_args, **_kwargs):
        pass

    def record_success(self, *_args, **_kwargs):
        pass


def _estimate_counter(monkeypatch):
    calls = {"count": 0}

    def _counting_estimate(request_json: str) -> int:
        calls["count"] += 1
        return 999

    monkeypatch.setattr(chat_service, "estimate_tokens_from_json", _counting_estimate)
    return calls


async def _enqueue_with_non_stream(
    monkeypatch: pytest.MonkeyPatch, kwargs_extra: Dict[str, Any]
) -> Dict[str, Any]:
    queue = _AdmissionRejectQueue()
    base: Dict[str, Any] = {
        "current_loop": asyncio.get_running_loop(),
        "cleaned_args": {
            "api_endpoint": "openai",
            "api_key": "k",
            "messages_payload": [],
            "model": "m",
            "streaming": False,
        },
        "selected_provider": "openai",
        "provider": "openai",
        "model": "m",
        "request_json": "{}",
        "request": SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/api/v1/chat/completions"),
            headers={},
            state=SimpleNamespace(user_id=None, api_key_id=None),
        ),
        "metrics": _DummyMetrics(),
        "provider_manager": _DummyProviderManager(),
        "templated_llm_payload": [],
        "should_persist": False,
        "final_conversation_id": "conv-est",
        "character_card_for_context": {},
        "chat_db": None,
        "save_message_fn": chat_service_noop_save(),
        "audit_service": None,
        "audit_context": None,
        "client_id": "client-est",
        "queue_execution_enabled": True,
        "enable_provider_fallback": False,
        "llm_call_func": lambda: {},
        "refresh_provider_params": lambda _provider: ({}, None),
        "moderation_getter": lambda: None,
    }
    base.update(kwargs_extra)
    monkeypatch.setattr(chat_service, "get_request_queue", lambda: queue)

    with pytest.raises(HTTPException) as excinfo:
        await chat_service.execute_non_stream_call(**base)
    assert excinfo.value.status_code in (429, 503)
    return queue.captured


def chat_service_noop_save():
    async def _save(*_args, **_kwargs):
        return None

    return _save


@pytest.mark.asyncio
async def test_token_estimate_computed_once(monkeypatch):
    """A threaded estimate is used verbatim; no recomputation in chat_service."""
    calls = _estimate_counter(monkeypatch)

    captured = await _enqueue_with_non_stream(
        monkeypatch, {"estimated_request_tokens": 123}
    )

    assert captured.get("estimated_tokens") == 123
    assert calls["count"] == 0


@pytest.mark.asyncio
async def test_token_estimate_backcompat_recomputes_when_none(monkeypatch):
    """Omitting the threaded estimate keeps the old compute-in-place behavior."""
    calls = _estimate_counter(monkeypatch)

    captured = await _enqueue_with_non_stream(monkeypatch, {})

    assert captured.get("estimated_tokens") == 999
    assert calls["count"] == 1


@pytest.mark.asyncio
async def test_streaming_token_estimate_threaded(monkeypatch):
    """Streaming queue admission receives the threaded estimate without recompute."""
    calls = _estimate_counter(monkeypatch)
    queue = _AdmissionRejectQueue()
    monkeypatch.setattr(chat_service, "get_request_queue", lambda: queue)

    with pytest.raises(HTTPException) as excinfo:
        await chat_service.execute_streaming_call(
            current_loop=asyncio.get_running_loop(),
            cleaned_args={
                "api_endpoint": "openai",
                "api_key": "k",
                "messages_payload": [],
                "model": "m",
                "streaming": True,
            },
            selected_provider="openai",
            provider="openai",
            model="m",
            request_json="{}",
            request=SimpleNamespace(
                method="POST",
                url=SimpleNamespace(path="/api/v1/chat/completions"),
                headers={},
                state=SimpleNamespace(user_id=None, api_key_id=None),
            ),
            metrics=_DummyMetrics(),
            provider_manager=_DummyProviderManager(),
            templated_llm_payload=[],
            should_persist=False,
            final_conversation_id="conv-est-stream",
            character_card_for_context=None,
            chat_db=None,
            save_message_fn=chat_service_noop_save(),
            audit_service=None,
            audit_context=None,
            client_id="client-est-stream",
            queue_execution_enabled=True,
            enable_provider_fallback=False,
            llm_call_func=lambda: iter(()),
            refresh_provider_params=lambda _provider: ({}, None),
            moderation_getter=lambda: None,
            estimated_request_tokens=77,
        )
    assert excinfo.value.status_code in (429, 503)
    assert queue.captured.get("estimated_tokens") == 77
    assert calls["count"] == 0


class _AncestryChatDB:
    """Records message fetches over a linear parent chain."""

    def __init__(self, depth: int):
        self._records = {
            f"msg-{idx}": {
                "id": f"msg-{idx}",
                "conversation_id": "conv",
                "parent_message_id": f"msg-{idx - 1}" if idx > 0 else None,
            }
            for idx in range(depth)
        }
        self.fetches: List[str] = []

    def get_message_by_id(self, message_id: str):
        self.fetches.append(message_id)
        return self._records.get(message_id)


@pytest.mark.asyncio
async def test_continuation_walk_bounded():
    """A 50-deep ancestry with history_limit=10 fetches at most 10 messages."""
    db = _AncestryChatDB(50)
    loop = asyncio.get_running_loop()

    chain, metadata = await chat_service._resolve_tldw_continuation_history(
        chat_db=db,
        loop=loop,
        conversation_id="conv",
        from_message_id="msg-49",
        mode="branch",
        history_limit=10,
        history_order="asc",
    )

    assert len(db.fetches) == 10
    assert [record["id"] for record in chain] == [f"msg-{idx}" for idx in range(40, 50)]
    assert metadata["applied"] is True
