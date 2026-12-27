"""Request cancellation at non-streaming chat admission and persistence boundaries."""

import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec

import pytest
from fastapi import Request

from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Chat import (
    chat_metrics,
    chat_service,
    completion_admission,
    completion_execution,
    completion_preparation,
    persistence_service,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("stage", ["request_audit", "reserve", "input_moderation", "save"])
async def test_preflight_cancellation_releases_only_owned_resources(monkeypatch, stage):
    """Interrupt the real handler before dispatch, including after a successful reservation."""
    entered = asyncio.Event()

    async def pause(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    audit = AsyncMock()
    governor = AsyncMock()
    governor.reserve.return_value = (SimpleNamespace(allowed=True), "reservation")
    metrics = MagicMock()
    span = metrics.track_request.return_value
    close_runtime = create_autospec(ProviderCredentialRuntime.close, side_effect=ProviderCredentialRuntime.close)
    dispatch = AsyncMock()
    db = Mock(client_id="client")
    app = SimpleNamespace(state=SimpleNamespace(rg_governor=governor, rg_policy_loader=Mock(get_policy=lambda _: {})))
    request = Request(
        {
            "type": "http",
            "app": app,
            "method": "POST",
            "path": "/api/v1/chat/completions",
            "headers": [],
            "client": ("127.0.0.1", 1234),
            "state": {"user_id": 1},
        }
    )
    payload = ChatCompletionRequest(
        model="gpt-4o-mini",
        api_provider="openai",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
    )

    async def prepare(state, *args, **kwargs):
        await persistence_service._save_message_turn_to_db(
            state.chat_db,
            "conversation",
            {"role": "user", "content": "Hello"},
            use_transaction=True,
        )

    monkeypatch.setattr(ProviderCredentialRuntime, "close", close_runtime)
    monkeypatch.setattr(chat_metrics, "get_chat_metrics", lambda: metrics)
    monkeypatch.setattr(usage_quota_deps, "llm_quota_refusal", AsyncMock(return_value=None))
    monkeypatch.setattr(llm_provider_overrides, "validate_provider_override", Mock(return_value=None))
    monkeypatch.setattr(config, "rg_enabled", lambda _: True)
    monkeypatch.setattr(completion_admission, "derive_entity_key", lambda _: "user:1")
    monkeypatch.setattr(completion_admission, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "moderate_input_messages", pause if stage == "input_moderation" else AsyncMock())
    monkeypatch.setattr(completion_execution, "execute_chat_completion", dispatch)
    if stage == "save":
        monkeypatch.setattr(completion_preparation, "prepare_chat_completion_call", prepare)
        monkeypatch.setattr(persistence_service, "_process_content_for_db_sync", pause)
    else:
        monkeypatch.setattr(completion_preparation, "prepare_chat_completion_call", AsyncMock())
    if stage == "request_audit":
        audit.log_event.side_effect = pause
    else:
        # Optional audit outages must still allow admission.
        audit.log_event.side_effect = OSError("audit temporarily unavailable")
    if stage == "reserve":
        governor.reserve.side_effect = pause

    owner = asyncio.create_task(
        chat.create_chat_completion(
            request=request,
            request_data=payload,
            chat_db=db,
            current_user=SimpleNamespace(id=1),
            audit_service=audit,
            usage_log=Mock(),
            billing_org_id=None,
            scope_type=None,
            workspace_id=None,
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    audit.log_event.assert_awaited_once()
    dispatch.assert_not_awaited()
    close_runtime.assert_awaited_once()
    if stage == "request_audit":
        governor.reserve.assert_not_awaited()
        metrics.track_request.assert_not_called()
    else:
        governor.reserve.assert_awaited_once()
        span.__aenter__.assert_awaited_once()
        span.__aexit__.assert_awaited_once()
        assert span.__aexit__.await_args.args[0] is asyncio.CancelledError
    if stage in {"input_moderation", "save"}:
        governor.commit.assert_awaited_once_with("reservation", actuals={"tokens": 0})
    else:
        governor.commit.assert_not_awaited()


@pytest.mark.parametrize("error", [InputError, ConflictError, CharactersRAGDBError])
async def test_supported_database_errors_still_return_none(error):
    db = Mock(client_id="client", transaction=nullcontext)
    db.add_message.side_effect = error("cannot save")
    result = await persistence_service._save_message_turn_to_db(
        db,
        "conversation",
        {"role": "assistant", "content": "Hello"},
    )
    assert result is None
    db.add_message.assert_called_once()


@pytest.mark.parametrize("transactional", [False, True])
async def test_cancelled_write_drains_without_replaying_conflict(transactional):
    """Finish a running attempt before teardown, even if the database reports a late error."""
    loop = asyncio.get_running_loop()
    writing = asyncio.Event()
    release = threading.Event()
    attempts = []

    def write(payload):
        attempts.append(payload["sender"])
        loop.call_soon_threadsafe(writing.set)
        if not release.wait(timeout=5):
            raise RuntimeError("write barrier timed out")
        raise ConflictError("late conflict")

    db = Mock(client_id="client", transaction=nullcontext, add_message=write)
    save = asyncio.create_task(
        persistence_service._save_message_turn_to_db(
            db,
            "conversation",
            {"role": "assistant", "content": "Hello"},
            use_transaction=transactional,
        )
    )
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        save.cancel()
        await asyncio.sleep(0)
        draining = not save.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await save
    assert draining
    assert attempts == ["assistant"]


@pytest.mark.parametrize("transactional", [False, True])
async def test_cancelled_queued_save_never_starts_writing(monkeypatch, transactional):
    """Simulate an executor accepting a job before a worker becomes available."""
    loop = asyncio.get_running_loop()
    queued = loop.create_future()
    result = loop.create_future()

    def submit(executor, operation):
        queued.set_result(operation)
        return result

    db = Mock(client_id="client", transaction=nullcontext)
    with monkeypatch.context() as context:
        context.setattr(loop, "run_in_executor", submit)
        save = asyncio.create_task(
            persistence_service._save_message_turn_to_db(
                db,
                "conversation",
                {"role": "user", "content": "Hello"},
                use_transaction=transactional,
            )
        )
        operation = await asyncio.wait_for(queued, timeout=5)
        save.cancel()
        await asyncio.sleep(0)
        if not result.cancelled():
            result.set_result(operation())
        with pytest.raises(asyncio.CancelledError):
            await save
    db.add_message.assert_not_called()


async def test_active_transaction_still_retries_conflicts():
    db = Mock(client_id="client", transaction=nullcontext)
    db.add_message.side_effect = [ConflictError("retry"), "message-1"]
    saved = await persistence_service._save_message_turn_to_db(
        db,
        "conversation",
        {"role": "assistant", "content": "Hello"},
        use_transaction=True,
    )
    assert saved == "message-1"
    assert db.add_message.call_count == 2
