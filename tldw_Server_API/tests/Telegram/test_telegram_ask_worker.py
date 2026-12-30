"""Serve real Telegram webhook submissions with a fake provider and transport."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.utils.chatops.telegram_support import _register_telegram_actor_link_for_tests
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.services.startup_content_jobs_pollers import provide_content_jobs_worker_specs
from tldw_Server_API.app.services.telegram_delivery_service import TelegramDeliveryService
from tldw_Server_API.tests.Services.test_startup_content_jobs_pollers import _context
from tldw_Server_API.tests.Telegram.test_telegram_jobs_and_delivery import (
    _DummyResponse,
    _seed_telegram_bot,
)
from tldw_Server_API.tests.Telegram.test_telegram_jobs_and_delivery import (
    client as client,
)
from tldw_Server_API.tests.Telegram.test_telegram_jobs_and_delivery import (
    job_manager_override as job_manager_override,
)
from tldw_Server_API.tests.Telegram.test_telegram_jobs_and_delivery import (
    principal_override as principal_override,
)


def _spec():
    return {spec.name: spec for spec in provide_content_jobs_worker_specs()}["telegram_ask_jobs_task"]


def test_telegram_worker_tracks_route_and_sidecar(monkeypatch):
    spec = _spec()
    monkeypatch.delenv("TELEGRAM_ASK_JOBS_WORKER_ENABLED", raising=False)
    live = replace(
        _context(route_enabled=lambda key, *, default_stable=True: key == "telegram" and not default_stable),
        test_mode=False,
    )
    assert spec.enabled(live)
    assert not spec.enabled(replace(live, sidecar_mode=True))
    assert not spec.enabled(replace(live, route_enabled=lambda *_a, **_kw: False))
    monkeypatch.setenv("TELEGRAM_ASK_JOBS_WORKER_ENABLED", "false")
    assert not spec.enabled(live)


def _post(client, secret, update_id=507):
    response = client.post(
        "/api/v1/telegram/webhook",
        headers={"X-Telegram-Bot-Api-Secret-Token": secret},
        json={
            "update_id": update_id,
            "message": {
                "message_id": 73,
                "message_thread_id": 9,
                "chat": {"id": -500, "type": "supergroup"},
                "from": {"id": 77},
                "text": "/ask@example_bot What happened?",
            },
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def ask(client, principal_override, job_manager_override, monkeypatch, tmp_path):
    token = f"123:{uuid4().hex}"
    secret = uuid4().hex
    _seed_telegram_bot(
        client,
        principal_override,
        scope_type="team",
        scope_id=22,
        bot_token=token,
        webhook_secret=secret,
    )
    _register_telegram_actor_link_for_tests(scope_type="team", scope_id=22, telegram_user_id=77, auth_user_id=901)
    accepted = _post(client, secret)
    assert accepted["status"] == "queued"
    assert _post(client, secret)["status"] == "duplicate"
    job = job_manager_override.get_job(accepted["job_id"])
    from tldw_Server_API.app.services import telegram_ask_worker as worker

    db = CharactersRAGDB(db_path=str(tmp_path / "telegram-chat.db"), client_id="fixture")
    users = AsyncMock()
    users.get_user_by_id.return_value = {"id": 901, "is_active": True}
    monkeypatch.setattr(worker, "AuthnzUsersRepo", SimpleNamespace(from_pool=AsyncMock(return_value=users)))
    open_db = AsyncMock(return_value=db)
    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", open_db)
    monkeypatch.setattr(worker, "jobs_manager_from_env", lambda: job_manager_override)
    credentials = SimpleNamespace(provider="ollama", app_config={"ollama_api": {"model": "local-chat"}})
    runtime = AsyncMock()
    runtime.resolve.return_value = credentials
    factory = Mock(return_value=runtime)
    monkeypatch.setattr(worker, "ProviderCredentialRuntime", factory)
    monkeypatch.setattr(worker, "get_default_provider", lambda: "ollama")
    model = AsyncMock(return_value={"choices": [{"message": {"content": "A summary."}}]})
    monkeypatch.setattr(worker, "perform_chat_api_call_async", model)
    sent = _DummyResponse(200, {"ok": True, "result": {"message_id": 71}})
    transport = Mock(return_value=sent)
    monkeypatch.setattr(worker, "TelegramDeliveryService", partial(TelegramDeliveryService, transport=transport))
    yield SimpleNamespace(
        token=token,
        manager=job_manager_override,
        job=job,
        model=model,
        transport=transport,
        sent=sent,
        worker=worker,
        users=users,
        open_db=open_db,
        db=db,
        factory=factory,
    )
    db.close_connection()


async def _run(ask):
    stop = asyncio.Event()
    task = asyncio.create_task(_spec().factory(_context(), stop))
    try:
        async with asyncio.timeout(15):
            while not task.done():
                row = ask.manager.get_job(ask.job["id"])
                if row["status"] in {"completed", "failed", "quarantined"}:
                    return row
                await asyncio.sleep(0.02)
        pytest.fail("worker exited before completion")
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=5)


def test_webhook_to_lifespan_worker_targets_one_thread(client, ask):
    result = client.portal.call(_run, ask)
    assert result["status"] == "completed", result.get("last_error")
    assert result["result"]["telegram_message_id"] == 71
    assert result["result"]["request_id"] == ask.job["request_id"]
    assert result["result"]["delivery_correlation_id"]
    ask.open_db.assert_awaited_once_with(901)
    assert ask.factory.call_args.kwargs["user_id"] == 901
    assert ask.model.await_args.kwargs["messages"][-1] == {"role": "user", "content": "What happened?"}
    conversation = ask.job["payload"]["session"]["assistant_conversation_id"]
    assert len(ask.db.message_store.get_recent_conversation_text(conversation, 10)) == 2
    ask.transport.assert_called_once()
    assert ask.transport.call_args.kwargs["json"] == {
        "chat_id": -500,
        "text": "A summary.",
        "message_thread_id": 9,
        "reply_to_message_id": 73,
    }
    assert ask.transport.call_args.kwargs["url"].endswith(f"/bot{ask.token}/sendMessage")


def _claim(ask):
    row = ask.manager.acquire_next_job(
        domain="telegram", queue="default", worker_id="interrupted", lease_seconds=60, job_type="telegram.ask"
    )
    assert row
    return row


def _release(ask, claim):
    assert ask.manager.release_job(claim["id"], worker_id="interrupted", lease_id=claim["lease_id"], enforce=True)


def test_explicit_rejection_retries_saved_turn(client, ask):
    ask.transport.side_effect = [_DummyResponse(429, {"ok": False, "error_code": 429}), ask.sent]
    claim = _claim(ask)
    with pytest.raises(ask.worker.AskFailure, match="telegram_delivery_rejected") as failure:
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert failure.value.retryable
    correlation = ask.manager.get_job(claim["id"])["payload"]["delivery"]["delivery_correlation_id"]
    _release(ask, claim)
    result = client.portal.call(_run, ask)
    assert result["status"] == "completed"
    assert result["result"]["delivery_correlation_id"] == correlation
    assert ask.transport.call_count == 2
    ask.model.assert_awaited_once()


def test_reclaimed_job_does_not_resend_after_reply(client, ask):
    claim = _claim(ask)
    sent = client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    _release(ask, claim)
    result = client.portal.call(_run, ask)
    assert result["status"] == "completed"
    assert result["result"] == sent
    assert "response_body" not in sent
    ask.transport.assert_called_once()
    ask.model.assert_awaited_once()


def test_timeout_after_send_is_not_replayed(client, ask):
    ask.transport.side_effect = TimeoutError("private fixture detail")
    claim = _claim(ask)
    with pytest.raises(ask.worker.AskFailure, match="telegram_delivery_unknown"):
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    _release(ask, claim)
    result = client.portal.call(_run, ask)
    assert result["status"] == "failed"
    assert "telegram_delivery_unknown" in str(result)
    assert "private fixture detail" not in str(result)
    ask.transport.assert_called_once()


def test_telegram_rejects_permanent_error_without_retries(client, ask):
    ask.transport.return_value = _DummyResponse(400, {"ok": False, "description": "private fixture detail"})
    result = client.portal.call(_run, ask)
    assert result["status"] == "failed"
    assert "telegram_delivery_rejected" in str(result)
    assert "private fixture detail" not in str(result)
    ask.transport.assert_called_once()


def test_mismatched_execution_scope_is_not_used(client, ask):
    claim = _claim(ask)
    claim["payload"]["execution_identity"]["telegram_thread_id"] = 700
    with pytest.raises(ask.worker.AskFailure, match="telegram_identity_invalid"):
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    ask.model.assert_not_awaited()
    ask.transport.assert_not_called()


def test_worker_cancellation_releases_unsent_ask(client, ask):
    async def cancel():
        started = asyncio.Event()

        async def slow(**kwargs):
            started.set()
            await asyncio.Event().wait()

        ask.model.side_effect = slow
        task = asyncio.create_task(ask.worker.run_telegram_ask_worker())
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    client.portal.call(cancel)
    ask.transport.assert_not_called()
    assert ask.manager.get_job(ask.job["id"])["status"] == "queued"
    ask.model.side_effect = None
    assert client.portal.call(_run, ask)["status"] == "completed"
    ask.transport.assert_called_once()


def test_lost_lease_before_save_does_not_commit_or_send(client, ask):
    claim = _claim(ask)

    async def lose(**kwargs):
        _release(ask, claim)
        return {"choices": [{"message": {"content": "stale"}}]}

    ask.model.side_effect = lose
    with pytest.raises(ask.worker.WorkerLeaseLost):
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    ask.transport.assert_not_called()
    conversation = claim["payload"]["session"]["assistant_conversation_id"]
    assert not ask.db.get_conversation_by_id(conversation)


def test_unknown_outcome_has_correlation_before_delivery(client, ask):
    observed = []

    def observe(**kwargs):
        observed.append(ask.manager.get_job(ask.job["id"])["payload"]["delivery"])
        return ask.sent

    ask.transport.side_effect = observe
    result = client.portal.call(_run, ask)
    assert observed[0]["status"] == "sending"
    assert observed[0]["delivery_correlation_id"] == result["result"]["delivery_correlation_id"]


def test_standalone_worker_bootstraps_runtime(monkeypatch):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
    from tldw_Server_API.app.services import telegram_ask_worker as worker

    calls = []

    @asynccontextmanager
    async def overrides():
        calls.append("load")
        try:
            yield
        finally:
            calls.append("cleanup")

    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.Moderation import gateway_hooks

    async def run(stop_event):
        assert not stop_event.is_set()
        calls.append("run")

    pool = AsyncMock()
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    register = Mock(side_effect=lambda **kwargs: calls.append("policy"))
    monkeypatch.setattr(gateway_hooks, "register_moderation_gateway_hooks", register)

    monkeypatch.setattr(llm_provider_overrides, "standalone_llm_provider_overrides", overrides)
    monkeypatch.setattr(worker, "run_telegram_ask_worker", run)
    asyncio.run(worker.main())
    register.assert_called_once_with(worker=True)
    assert calls == ["policy", "load", "run", "cleanup"]
    pool.close.assert_awaited_once()


def test_inactive_owner_does_not_run_assistant(client, ask):
    ask.users.get_user_by_id.return_value = {"id": 901, "is_active": False}
    result = client.portal.call(_run, ask)
    assert result["status"] == "failed"
    assert "telegram_actor_unavailable" in str(result)
    ask.model.assert_not_awaited()
    ask.transport.assert_not_called()


def test_lease_lost_during_staging_rolls_back_exchange(client, ask, monkeypatch):
    from contextlib import contextmanager

    claim = _claim(ask)
    lock = ask.manager.lock_live_lease
    held = False
    entered = []
    save = ask.db.message_store.add_message

    @contextmanager
    def observe_lock(*args):
        nonlocal held
        with lock(*args) as live:
            held = True
            try:
                yield live
            finally:
                held = False

    def after_stage(message, **kwargs):
        result = save(message, **kwargs)
        entered.append((message["sender"], held))
        if message["sender"] == "assistant":
            assert not held
            _release(ask, claim)
        return result

    monkeypatch.setattr(ask.manager, "lock_live_lease", observe_lock)
    monkeypatch.setattr(ask.db.message_store, "add_message", after_stage)
    with pytest.raises(ask.worker.WorkerLeaseLost):
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert entered == [("user", False), ("assistant", False)]
    conversation = claim["payload"]["session"]["assistant_conversation_id"]
    assert not ask.db.get_conversation_by_id(conversation)
    ask.transport.assert_not_called()


def test_policy_refusal_fails_without_retrying(client, ask):
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    ask.model.side_effect = LLMPolicyRefusal(detail="blocked by moderation")
    claim = _claim(ask)
    with pytest.raises(ask.worker.AskFailure) as exc_info:
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert exc_info.value.failure_code == "telegram_policy_refused"
    assert exc_info.value.retryable is False
    ask.transport.assert_not_called()


def test_soft_deleted_telegram_conversation_is_restored_on_ask(client, ask):
    conversation = ask.job["payload"]["session"]["assistant_conversation_id"]
    ask.db.add_conversation({"id": conversation, "title": "Telegram", "source": "telegram"})
    existing = ask.db.get_conversation_by_id(conversation)
    assert ask.db.soft_delete_conversation(conversation, int(existing["version"]))
    assert ask.db.get_conversation_by_id(conversation) is None

    result = client.portal.call(_run, ask)
    assert result["status"] == "completed"
    restored = ask.db.get_conversation_by_id(conversation)
    assert restored is not None and not restored.get("deleted")
    ask.transport.assert_called_once()


def test_soft_delete_between_transient_delivery_retries_reuses_saved_answer(client, ask):
    """Soft-deleting the conversation after a 429 must not re-run LLM inference or loop on ConflictError."""
    ask.transport.side_effect = [
        _DummyResponse(429, {"ok": False, "error_code": 429, "description": "Too Many Requests"}),
        ask.sent,
    ]
    claim = _claim(ask)
    with pytest.raises(ask.worker.AskFailure) as exc_info:
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert exc_info.value.retryable is True
    conversation = claim["payload"]["session"]["assistant_conversation_id"]
    existing = ask.db.conversation_store.get_conversation_by_id(conversation)
    assert existing is not None
    assert ask.db.soft_delete_conversation(conversation, int(existing["version"]))

    receipt = client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert receipt["status"] == "sent"
    ask.model.assert_awaited_once()
    assert ask.transport.call_count == 2


def test_post_call_content_filter_fails_permanently_through_worker_sdk(client, ask):
    """Output moderation (finish_reason=content_filter) must fail without retry and skip Telegram delivery."""
    ask.model.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Output violates moderation policy"},
                "finish_reason": "content_filter",
            }
        ]
    }
    result = client.portal.call(_run, ask)
    assert result["status"] == "failed"
    assert "telegram_policy_refused" in str(result)
    ask.transport.assert_not_called()


def test_byok_resolution_policy_error_fails_without_retry(client, ask):
    """Permanent BYOK policy/config errors fail fast instead of burning retries."""
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError

    ask.factory.return_value.resolve.side_effect = ByokResolutionError(
        "credential_scope_revoked", "ollama"
    )
    claim = _claim(ask)
    with pytest.raises(ask.worker.AskFailure) as exc_info:
        client.portal.call(ask.worker.handle_telegram_ask, ask.manager, claim)
    assert exc_info.value.failure_code == "telegram_provider_misconfigured"
    assert exc_info.value.retryable is False
    ask.transport.assert_not_called()
