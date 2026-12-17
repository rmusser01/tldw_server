"""Batch 2 Stage 3: default-character cache, single token estimate, bounded walk."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

import tldw_Server_API.app.core.Chat.request_queue as _request_queue

pytestmark = pytest.mark.unit

from tldw_Server_API.app.core.Character_Chat.constants import DEFAULT_CHARACTER_NAME
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_helpers import (
    get_or_create_character_context,
    invalidate_default_character_id_cache,
)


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


@pytest.mark.asyncio
async def test_endpoint_estimates_the_initialized_inference_payload_once(monkeypatch):
    from tldw_Server_API.app.core.Chat import completion_admission
    from tldw_Server_API.app.core.Chat.call_state import ChatCompletionCall

    messages = [{"role": "user", "content": "ordinary prompt"}]
    payload = {"messages": messages, "tldw_turn": {"receipt": "persistence only"}}
    state = ChatCompletionCall()
    state.validation_request_data = SimpleNamespace(model_dump=lambda: payload)
    state.metrics = SimpleNamespace(metrics=SimpleNamespace(
        validation_duration=Mock(), request_size_bytes=Mock(),
    ))
    state.enforce_image_size = False
    state.max_image_bytes = 1024
    validate_size = Mock()
    monkeypatch.setattr(completion_admission, "validate_request_payload", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(completion_admission, "validate_request_size", validate_size)
    estimate = Mock(return_value=37)
    monkeypatch.setattr(completion_admission, "estimate_tokens_from_json", estimate)

    await completion_admission._revalidate_injected_request(state)

    validate_size.assert_called_once_with(json.dumps(payload))
    assert json.loads(state.request_json) == {"messages": messages}
    estimate.assert_called_once_with(state.request_json)
    assert state._estimated_request_tokens == 37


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
    monkeypatch.setattr(_request_queue, "get_request_queue", lambda: queue)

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
    monkeypatch.setattr(_request_queue, "get_request_queue", lambda: queue)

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


@pytest.mark.asyncio
async def test_saved_media_analysis_updates_cached_token_estimate(monkeypatch):
    """_prepare_saved_media_analysis must refresh state._estimated_request_tokens after injecting media text."""
    from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
    from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
    from tldw_Server_API.app.api.v1.utils import media_analysis
    from tldw_Server_API.app.core.Chat.chat_service import estimate_tokens_from_json

    large_media_text = "word " * 500

    async def media_db_for_user(request, user):
        assert user.id == 1
        yield object()

    monkeypatch.setattr(
        media_analysis,
        "get_media_source_projection",
        lambda *_a, **_k: {
            "source_invalid": False,
            "source_text": large_media_text,
            "media_type": "text",
        },
    )

    msg = SimpleNamespace(role="user", content="Summarize this")
    request_data = SimpleNamespace(
        messages=[msg],
        model="gpt-4o",
        max_completion_tokens=None,
        max_tokens=None,
        model_dump=lambda: {"model": "gpt-4o", "messages": [{"role": msg.role, "content": msg.content}]},
    )
    state = SimpleNamespace(
        request_data=request_data,
        request_model_was_explicit=True,
        selected_provider="openai",
        selected_model="gpt-4o",
        request=SimpleNamespace(app=SimpleNamespace(
            dependency_overrides={DB_Deps.get_media_db_for_user: media_db_for_user},
        )),
        current_user=SimpleNamespace(id=1),
        media_analysis_id=42,
        analyzed_source_sha256=None,
        request_json='{"model":"gpt-4o","messages":[{"role":"user","content":"Summarize this"}]}',
        _estimated_request_tokens=15,
    )

    await chat_endpoint._prepare_saved_media_analysis(state)

    expected = estimate_tokens_from_json(state.request_json)
    assert state._estimated_request_tokens == expected
    assert state._estimated_request_tokens > 100


@pytest.mark.asyncio
async def test_default_character_cache_invalidated_on_empty_update_payload():
    """Empty-payload character touch updates version and must invalidate default character cache."""
    from tldw_Server_API.app.core.Character_Chat.modules.character_db import (
        update_existing_character_details,
    )

    class _TouchingChatDB(_CountingChatDB):
        def update_character_card(self, _character_id: int, _payload: Dict[str, Any], _expected_version: int) -> bool:
            return True

    db = _TouchingChatDB({"id": 7, "name": DEFAULT_CHARACTER_NAME, "system_prompt": "p", "version": 1})
    loop = asyncio.get_running_loop()

    assert await chat_service._resolve_default_character_id(db, loop) == 7
    assert len(db.name_lookups) == 1

    assert update_existing_character_details(db, 7, {}, expected_version=1) is True
    assert await chat_service._resolve_default_character_id(db, loop) == 7
    assert len(db.name_lookups) == 2


@pytest.mark.asyncio
async def test_ensure_default_character_async_clears_pending_on_cancel(monkeypatch):
    """Cancelling an observer must allow a retry after its worker finishes."""
    from concurrent.futures import Future

    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
    from tldw_Server_API.app.core.DB_Management.chacha.default_character_state import DefaultCharacterState

    class _FakeRuntime:
        def executor(self):
            return None

        def track(self, _fut):
            pass

        def count(self, _name: str):
            pass

    monkeypatch.setattr(chacha_db_provider, "get_chacha_runtime", lambda: _FakeRuntime())

    started = asyncio.Event()
    gate = asyncio.Event()

    async def _slow_wait_for(_aw, timeout):
        started.set()
        await gate.wait()

    monkeypatch.setattr(chacha_db_provider.asyncio, "wait_for", _slow_wait_for)

    state = DefaultCharacterState()
    db_stub = SimpleNamespace(default_character_state=state)
    worker = state.start("default", Future)
    task = asyncio.create_task(chacha_db_provider._ensure_default_character_async(db_stub, user_id=1, worker=worker))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert state.start("default", Future) is None
    worker.set_result(7)
    assert state.start("default", Future) is not None
