"""Serve Telegram asks with the linked owner's Chat store and the shared Jobs lease."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
from typing import Any
from uuid import UUID, uuid4, uuid5

from tldw_Server_API.app.core.AuthNZ import database as authnz_database
from tldw_Server_API.app.core.AuthNZ.account_lock import is_security_locked
from tldw_Server_API.app.core.AuthNZ.permissions import TELEGRAM_RECEIVE, TELEGRAM_REPLY
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import get_telegram_runtime_repo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import (
    get_chacha_db_for_user_id,
    shutdown_chacha_resources,
)
from tldw_Server_API.app.core.Chat.chat_target_resolution import get_default_model_for_provider
from tldw_Server_API.app.core.config_llm_providers import get_default_provider
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.exceptions import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatModelNotAvailableError,
    LLMPolicyRefusal,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call_async
from tldw_Server_API.app.core.LLM_Calls.provider_results import extract_response_content, raise_if_content_filtered
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import capture_provider_override_call_snapshot
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCredentialRuntime,
    configured_provider_model_from_snapshot,
)
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import (
    AuthnzOrgProviderSecretsRepo,
)
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import (
    decrypt_byok_payload,
    loads_envelope,
)
from tldw_Server_API.app.core.Telegram.session_mapper import (
    build_telegram_session_key,
    derive_telegram_assistant_conversation_id,
)
from tldw_Server_API.app.services.telegram_delivery_service import (
    TelegramDeliveryService,
    build_delivery_correlation_id,
)


class AskFailure(RuntimeError):
    """Only bounded diagnostic codes can cross the worker boundary."""

    def __init__(self, code: str, *, retryable: bool = False) -> None:
        super().__init__(code)
        self.failure_code = code
        self.retryable = retryable


def _validate(job: dict[str, Any]) -> None:
    """Bind the current lease to the exact actor, scope, request and session minted at intake."""
    try:
        payload = job["payload"]
        message = payload["telegram"]
        identity = payload["execution_identity"]
        tenant = f"{message['scope_type']}:{message['scope_id']}"
        key = build_telegram_session_key(
            tenant_id=tenant,
            chat_type=message["chat_type"] or "private",
            telegram_user_id=message["telegram_user_id"],
            telegram_chat_id=message["telegram_chat_id"],
            topic_or_thread_id=message["topic_or_thread_id"],
        )
        conversation = derive_telegram_assistant_conversation_id(key)
        expected = {
            "source": "telegram",
            "tenant_id": tenant,
            "auth_user_id": job["owner_user_id"],
            "request_id": job["request_id"],
            "conversation_id": conversation,
            "telegram_thread_id": message["topic_or_thread_id"],
            **{field: message[field] for field in ("telegram_user_id", "telegram_chat_id", "scope_type", "scope_id")},
        }
        valid = not (
            any(identity.get(k) != value for k, value in expected.items())
            or message["linked_actor"]["auth_user_id"] != job["owner_user_id"]
            or message["linked_actor"]["telegram_user_id"] != message["telegram_user_id"]
            or message["command"]["action"] != "ask"
            or not message["command"]["input"].strip()
            or message["telegram_chat_id"] is None
            or payload["request_id"] != job["request_id"]
            or payload["session"] != {"tenant_id": tenant, "session_key": key, "assistant_conversation_id": conversation}
            or not {TELEGRAM_RECEIVE, TELEGRAM_REPLY}.issubset(identity["permissions"])
            or datetime.fromisoformat(identity["expires_at"]) <= datetime.now(timezone.utc)
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise AskFailure("telegram_identity_invalid")


async def _get_secret_db_pool() -> Any:
    return await authnz_database.get_db_pool()


async def _fetch_telegram_bot_secret(scope: str, scope_id: int) -> dict[str, Any] | None:
    """Decrypt the org/team Telegram bot secret directly through core repositories."""
    pool = await _get_secret_db_pool()
    secrets = AuthnzOrgProviderSecretsRepo(pool)
    await secrets.ensure_tables()
    row = await secrets.fetch_secret(scope, scope_id, "telegram")
    encrypted_blob = row["encrypted_blob"] if row else None
    if not encrypted_blob:
        return None
    try:
        payload = decrypt_byok_payload(loads_envelope(encrypted_blob))
    except (TypeError, ValueError, RuntimeError):
        return None
    return payload if isinstance(payload, dict) else None


async def _resolve_bot(job: dict[str, Any]) -> str:
    """Recheck the live link and resolve the bot afresh. Never persist its token in Jobs."""
    _validate(job)
    message = job["payload"]["telegram"]
    scope, scope_id = message["scope_type"], message["scope_id"]
    repo = await get_telegram_runtime_repo()
    actor = await repo.get_actor_link(scope_type=scope, scope_id=scope_id, telegram_user_id=message["telegram_user_id"])
    users = await AuthnzUsersRepo.from_pool()
    user = await users.get_user_by_id(int(job["owner_user_id"]))
    if (
        not actor
        or str(actor["auth_user_id"]) != job["owner_user_id"]
        or not user
        or not user.get("is_active")
        or is_security_locked(user)
    ):
        raise AskFailure("telegram_actor_unavailable")
    bot = await _fetch_telegram_bot_secret(scope, scope_id)
    if (
        not bot
        or not bot.get("enabled")
        or bot.get("bot_username") != message["bot_username"]
        or not bot.get("bot_token")
    ):
        raise AskFailure("telegram_bot_unavailable")
    return str(bot["bot_token"])


async def _generate(owner: int, messages: list[dict[str, str]]) -> str:
    """Use owner credentials and gateway policy hooks under the SDK's usage context."""
    provider = await asyncio.to_thread(get_default_provider)
    default_model = await asyncio.to_thread(get_default_model_for_provider, provider)
    runtime = ProviderCredentialRuntime(
        user_id=owner,
        team_ids=[],
        org_ids=[],
        trusted_base_url_override=False,
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )
    try:
        try:
            credentials = await runtime.resolve(provider, model=default_model)
        except ByokResolutionError as exc:
            retryable = exc.code == "credential_store_unavailable"
            raise AskFailure("telegram_provider_misconfigured", retryable=retryable) from None
        model = default_model or configured_provider_model_from_snapshot(
            credentials.provider, credentials.app_config
        )
        try:
            response = await perform_chat_api_call_async(
                api_provider=credentials.provider,
                model=model,
                messages=messages,
                max_tokens=1024,
                timeout=90,
                llm_surface="telegram.ask",
                **{PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: credentials},
            )
            await runtime.mark_used(credentials)
            raise_if_content_filtered(response)
        except LLMPolicyRefusal:
            raise AskFailure("telegram_policy_refused", retryable=False) from None
        except (
            ChatAuthenticationError,
            ChatBadRequestError,
            ChatConfigurationError,
            ChatModelNotAvailableError,
        ):
            raise AskFailure("telegram_provider_rejected", retryable=False) from None
        answer = extract_response_content(response)
        if not isinstance(answer, str) or not answer.strip():
            raise AskFailure("telegram_empty_answer")
        return answer.strip()[:4096]
    finally:
        await await_owned_worker(runtime.close())


def _save_turn(manager: JobManager, job: dict[str, Any], db: CharactersRAGDB, conversation: str, answer: str) -> None:
    """Commit one deterministic exchange under the live lease before attempting delivery."""
    request = UUID(job["request_id"])
    # Take the Chat write lock first, then hold the Jobs lease guard through commit.
    with ExitStack() as guards, db.transaction() as conn:
        existing = db.conversation_store.get_conversation_by_id(conversation, include_deleted=True)
        if not existing:
            db.conversation_store.add_conversation(
                {"id": conversation, "title": "Telegram", "source": "telegram"}, conn=conn
            )
        elif existing.get("deleted"):
            conn.execute(
                "UPDATE conversations SET deleted = 0, version = version + 1, last_modified = ?, client_id = ? "
                "WHERE id = ? AND deleted = 1",
                (datetime.now(timezone.utc).isoformat(), db.client_id, conversation),
            )
        for role, content in (("user", job["payload"]["telegram"]["command"]["input"]), ("assistant", answer)):
            db.message_store.add_message(
                {
                    "id": str(uuid5(request, role)),
                    "conversation_id": conversation,
                    "sender": role,
                    "content": content,
                },
                conn=conn,
            )
        if not guards.enter_context(manager.lock_live_lease(job["id"], job["lease_id"])):
            raise WorkerLeaseLost()


async def _answer(manager: JobManager, job: dict[str, Any]) -> str:
    """A rejected delivery retries the already generated turn without a second inference."""
    owner = int(job["owner_user_id"])
    conversation = job["payload"]["session"]["assistant_conversation_id"]
    message_id = str(uuid5(UUID(job["request_id"]), "assistant"))
    with chacha_operation(independent=True):
        db = await get_chacha_db_for_user_id(owner)
        saved = await await_owned_worker(
            asyncio.to_thread(db.message_store.get_message_by_id, message_id, True)
        )
        if saved:
            if saved["conversation_id"] != conversation or saved["sender"] != "assistant":
                raise AskFailure("telegram_turn_mismatch")
            return str(saved["content"])
        recent = await await_owned_worker(
            asyncio.to_thread(db.message_store.get_recent_conversation_text, conversation, 20)
        )
    messages = [
        {"role": row["sender"], "content": str(row["content"])[:4096]}
        for row in reversed(recent)
        if row["sender"] in {"assistant", "user"} and row["content"]
    ]
    messages.append({"role": "user", "content": job["payload"]["telegram"]["command"]["input"]})
    answer = await _generate(owner, messages)
    with chacha_operation(independent=True):
        await await_owned_worker(asyncio.to_thread(_save_turn, manager, job, db, conversation, answer))
    return answer


def _checkpoint(manager: JobManager, job: dict[str, Any], receipt: dict[str, Any]) -> None:
    payload = {**job["payload"], "delivery": receipt}
    if not manager.replace_job_payload(
        job["id"],
        payload=payload,
        expected_uuid=job["uuid"],
        expected_domain="telegram",
        expected_worker_id=job["worker_id"],
        expected_lease_id=job["lease_id"],
        expected_payload=job["payload"],
    ):
        raise WorkerLeaseLost()
    job["payload"] = payload


def _send(manager: JobManager, job: dict[str, Any], token: str, text: str) -> dict[str, Any]:
    """Do not replay an ambiguous send. Telegram has no idempotency key for sendMessage."""
    message = job["payload"]["telegram"]
    target = {
        "chat_id": message["telegram_chat_id"],
        "request_id": job["request_id"],
        "message_thread_id": message["topic_or_thread_id"],
        "reply_to_message_id": message["message_id"],
    }
    correlation = build_delivery_correlation_id(text=text, **target)
    if not manager.owns_live_lease(job["id"], job["lease_id"]):
        raise WorkerLeaseLost()
    _checkpoint(manager, job, {**target, "status": "sending", "delivery_correlation_id": correlation})
    if not manager.owns_live_lease(job["id"], job["lease_id"]):
        raise WorkerLeaseLost()
    result = TelegramDeliveryService().send_message(
        bot_token=token,
        text=text,
        attempt=job["retry_count"] + 1,
        **target,
    )
    receipt = {k: v for k, v in result.items() if k not in {"response_body", "error"}}
    if result["status"] == "sent":
        _checkpoint(manager, job, receipt)
        return receipt
    body = result["response_body"] or {}
    code = body.get("error_code") or result["status_code"]
    if body.get("ok") is not False:
        raise AskFailure("telegram_delivery_unknown")
    retry = code == 429 or (isinstance(code, int) and 500 <= code < 600)
    receipt["status"] = "retry" if retry else "rejected"
    _checkpoint(manager, job, receipt)
    raise AskFailure("telegram_delivery_rejected", retryable=retry)


async def handle_telegram_ask(manager: JobManager, job: dict[str, Any]) -> dict[str, Any]:
    """Resume a claimed ask without resending successful or uncertain attempts."""
    try:
        delivery = job["payload"].get("delivery") or {}
        if delivery.get("status") == "sent":
            return dict(delivery)
        if delivery.get("status") == "sending":
            raise AskFailure("telegram_delivery_unknown")
        if delivery.get("status") == "rejected":
            raise AskFailure("telegram_delivery_rejected")
        await _resolve_bot(job)
        answer = await _answer(manager, job)
        token = await _resolve_bot(job)
        return await await_owned_worker(asyncio.to_thread(_send, manager, job, token, answer))
    except asyncio.CancelledError:
        # Every owned write or network call has drained. Preserve its receipt
        # and return the exact lease for immediate recovery on a healthy worker.
        with contextlib.suppress(Exception):
            await await_owned_worker(
                asyncio.to_thread(
                    manager.release_job,
                    job["id"],
                    worker_id=job["worker_id"],
                    lease_id=job["lease_id"],
                    enforce=True,
                )
            )
        raise
    except (AskFailure, WorkerLeaseLost):
        raise
    except Exception:  # noqa: BLE001 - provider and transport exceptions may include credentials
        raise AskFailure("telegram_processing_failed", retryable=True) from None


async def run_telegram_ask_worker(stop_event: asyncio.Event | None = None) -> None:
    """Run the Jobs consumer until lifespan quiesces it."""
    if stop_event is not None and stop_event.is_set():
        return
    manager = jobs_manager_from_env()
    sdk = WorkerSDK(
        manager,
        WorkerConfig(
            domain="telegram",
            queue="default",
            worker_id=f"telegram-{os.getpid()}-{uuid4()}",
            lease_seconds=60,
        ),
    )

    watcher: asyncio.Task[None] | None = None
    if stop_event is not None:

        async def stop() -> None:
            await stop_event.wait()
            sdk.stop()

        watcher = asyncio.create_task(stop())
    try:
        await sdk.run(handler=partial(handle_telegram_ask, manager), job_type="telegram.ask")
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


async def main() -> None:
    """Own the standalone bot's AuthNZ pool, gateway policy and process signals."""
    from tldw_Server_API.app.core.Moderation.gateway_hooks import register_moderation_gateway_hooks
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides

    register_moderation_gateway_hooks(worker=True)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    previous = {}

    def request_stop(_signum: int, _frame: object) -> None:
        loop.call_soon_threadsafe(stop_event.set)

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, request_stop)
        pool = await authnz_database.get_db_pool()
        try:
            async with standalone_llm_provider_overrides():
                if not stop_event.is_set():
                    await run_telegram_ask_worker(stop_event)
        finally:
            await shutdown_chacha_resources()
            await pool.close()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    asyncio.run(main())
