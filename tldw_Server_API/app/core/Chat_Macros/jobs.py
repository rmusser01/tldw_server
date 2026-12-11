"""Jobs integration for chat macro execution."""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_owner
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.Chat.command_router import reserved_core_command_names
from tldw_Server_API.app.core.Chat_Macros.branch_runner import ChatMacroLLMBranchRunner
from tldw_Server_API.app.core.Chat_Macros.exceptions import MacroStorageError
from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor, MacroExecutorSettings
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.Chat_Macros.service import ChatMacrosService
from tldw_Server_API.app.core.Chat_Macros.storage import ChatMacroStorage
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import decode_native_admission
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager

CHAT_MACROS_DOMAIN = "chat_macros"
CHAT_MACROS_JOB_TYPE = "chat_macro_run"
_POST_BACK_SCAN_LIMIT = 500
_DEFAULT_JOB_MANAGER: JobManager | None = None


def chat_macro_jobs_queue() -> str:
    """Return the configured chat macro Jobs queue."""

    return (os.getenv("CHAT_MACROS_JOBS_QUEUE") or "default").strip() or "default"


@owns_chacha_checkouts
async def capture_macro_admission(owner_user_id: int, db: Any) -> ChatCopyAuthority:
    """Freeze the configured owner epoch and bind its permanent quota namespace."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import _verify_configured_owner

    _verify_configured_owner(db, owner_user_id)
    admission = await asyncio.to_thread(db.capture_chat_write_admission)
    native = AuthnzNativeStorageRepo(await get_db_pool())
    pool_id = await native.subject_pool_identity(owner_user_id)
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=admission.owner_namespace_id)
    return ChatCopyAuthority(
        FrozenChatSubject(owner_user_id, pool_id, admission.client_id, admission.owner_namespace_id),
        admission,
    )


def enqueue_chat_macro_run_job(
    *,
    repository: ChatMacroRepository,
    subject: FrozenChatSubject,
    macro_run_id: str,
    job_manager: JobManager | None = None,
    priority: int = 5,
) -> dict[str, Any]:
    """Derive a content-free delivery only from the guarded persisted original."""
    with repository.admitted_run(macro_run_id) as (_conn, run, original):
        if re.fullmatch(r"[1-9][0-9]*", run.user_id) is None or len(run.user_id) > 19 or int(run.user_id) > 2**63 - 1:
            raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
        authority = ChatCopyAuthority(subject, original)
    jm = job_manager or JobManager()
    return jm.create_job(
        domain=CHAT_MACROS_DOMAIN,
        queue=chat_macro_jobs_queue(),
        job_type=CHAT_MACROS_JOB_TYPE,
        payload={"macro_run_id": run.run_id, "chat_admission_json": run.chat_admission_json},
        owner_user_id=run.user_id,
        priority=priority,
        max_retries=1,
        idempotency_key=f"chat_macro_run:{run.run_id}",
        chat_copy_admission=authority,
    )


async def handle_chat_macro_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one acquired chat macro job."""

    payload = _validated_payload(job)
    run_id = str(payload["macro_run_id"])
    user_id = str(payload["user_id"])
    chat_db = None
    executor = None
    try:
        _, chat_db = await _load_original_macro_repository(job)
        # Each branch owns an independent checkout through the executor.
        executor = chacha_operation(independent=True)(build_chat_macro_executor)(chat_db=chat_db, user_id=user_id)
        run = await executor.execute_run(run_id)
        return {"macro_run_id": run.run_id, "status": run.status}
    except ConflictError:
        raise
    except Exception:  # noqa: BLE001 - preserve the worker error after terminalizing the run
        if executor is not None:
            try:
                await asyncio.to_thread(
                    chacha_operation(independent=True)(executor.repository.update_run_status),
                    run_id,
                    status="failed",
                    error_code="unexpected_execution_error",
                    error_message="Macro execution failed unexpectedly.",
                )
            except ConflictError:
                raise
            except Exception as status_exc:  # noqa: BLE001 - original worker failure takes precedence
                logger.error(
                    "Failed to mark chat macro run {} terminal after worker error: {}",
                    run_id,
                    type(status_exc).__name__,
                )
        raise
    finally:
        _close_worker_database(chat_db)


async def should_cancel_chat_macro_job(
    job: dict[str, Any],
    *,
    job_manager: JobManager | None = None,
    repository: ChatMacroRepository | None = None,
) -> bool:
    """Return true when a macro job should stop and mirror cancellation to the run."""

    jm = job_manager or _default_job_manager()
    job_id = int(job["id"])
    current = jm.get_job(job_id)
    if not current:
        return False

    status = str(current.get("status") or "").strip().lower()
    cancel_requested = bool(current.get("cancel_requested_at")) or status == "cancelled"
    if not cancel_requested:
        return False

    reason = "requested"
    accepted = _validated_payload(job)
    latest = _validated_payload(current)
    if accepted != latest:
        raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
    await _mark_macro_run_cancelled(job, repository=repository)

    if current.get("cancel_requested_at"):
        try:
            jm.finalize_cancelled(job_id, reason=reason)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Chat macro job cancellation finalize skipped for job {}: {}", job_id, exc)
    return True


def build_chat_macro_executor(
    *,
    chat_db: Any,
    user_id: str,
    branch_runner: Any | None = None,
    settings: MacroExecutorSettings | None = None,
) -> ChatMacroExecutor:
    """Build the executor used by the Jobs worker."""

    if str(user_id) != chat_db.client_id:
        raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
    repository = ChatMacroRepository(chat_db)
    repository.ensure_ready()
    service = ChatMacrosService(
        user_id=str(user_id),
        storage=ChatMacroStorage(DatabasePaths.get_user_base_directory(user_id)),
        repository=repository,
        core_commands=reserved_core_command_names(),
    )
    output_settings = settings or MacroExecutorSettings(
        output_profiles=_output_profiles_from_service(service),
    )
    runner = branch_runner or ChatMacroLLMBranchRunner()

    def _macro_loader(run: Any) -> Any:
        return _load_macro_definition_for_run(service, run)

    @chacha_operation(independent=True)
    def _post_back(*, run_id: str, final_output: str, post_idempotency_key: str) -> str:
        return post_chat_macro_final_output(
            chat_db=chat_db,
            repository=repository,
            run_id=run_id,
            final_output=final_output,
            post_idempotency_key=post_idempotency_key,
        )

    return ChatMacroExecutor(
        repository=repository,
        macro_loader=_macro_loader,
        branch_runner=runner,
        settings=output_settings,
        post_back=_post_back,
    )


def post_chat_macro_final_output(
    *,
    chat_db: Any,
    repository: ChatMacroRepository,
    run_id: str,
    final_output: str,
    post_idempotency_key: str,
) -> str:
    """Persist a final macro output as a visible assistant message, idempotently."""

    if repository.db is not chat_db:
        raise MacroStorageError("macro repository and message writes must use the same database")

    with repository.admitted_run(run_id) as (conn, run, _admission):
        if not run.conversation_id:
            return ""

        existing = run.final_message_id or _find_existing_macro_post(
            chat_db,
            conversation_id=run.conversation_id,
            post_idempotency_key=post_idempotency_key,
        )
        if existing:
            message_id = str(existing)
            repository.mark_final_posted(
                run_id,
                final_message_id=message_id,
                post_idempotency_key=post_idempotency_key,
            )
        else:
            content = final_output if final_output else "Macro completed with no output."
            message_id = chat_db.add_message(
                {
                    "conversation_id": run.conversation_id,
                    "sender": "assistant",
                    "content": content,
                    "client_id": run.user_id,
                },
                conn=conn,
            )
            if not message_id:
                raise MacroStorageError("failed to persist chat macro final message")
            message_id = str(message_id)
            repository.mark_final_posted(
                run_id,
                final_message_id=message_id,
                post_idempotency_key=post_idempotency_key,
            )

        metadata = {
            "chat_macro": {
                "run_id": run.run_id,
                "name": run.macro_name,
                "command": run.macro_command,
                "status": "completed",
                "detail_url": f"/api/v1/chat/macros/runs/{run.run_id}",
                "output_profile": run.output_profile,
                "post_idempotency_key": post_idempotency_key,
            }
        }
        if not chat_db.add_message_metadata(message_id, extra=metadata, conn=conn):
            raise MacroStorageError(f"failed to persist chat macro metadata for message {message_id}")
        return message_id


def _default_job_manager() -> JobManager:
    """Reuse the fallback manager used by cancellation polling."""
    global _DEFAULT_JOB_MANAGER
    if _DEFAULT_JOB_MANAGER is None:
        _DEFAULT_JOB_MANAGER = JobManager()
    return _DEFAULT_JOB_MANAGER


def _validated_payload(job: dict[str, Any]) -> dict[str, Any]:
    """Validate the immutable delivery locator against its canonical Job owner."""
    if job.get("domain") != CHAT_MACROS_DOMAIN or job.get("job_type") != CHAT_MACROS_JOB_TYPE:
        raise ValueError("unsupported_chat_macro_job")
    payload = job.get("payload")
    owner = job.get("owner_user_id")
    if (
        not isinstance(payload, dict)
        or set(payload) != {"macro_run_id", "chat_admission_json"}
        or type(owner) is not str
        or re.fullmatch(r"[1-9][0-9]*", owner) is None
        or len(owner) > 19
        or int(owner) > 2**63 - 1
        or type(payload.get("macro_run_id")) is not str
        or not 1 <= len(payload["macro_run_id"]) <= 128
        or payload["macro_run_id"].strip() != payload["macro_run_id"]
    ):
        raise ValueError("invalid_chat_macro_job_payload")
    try:
        admission = decode_native_admission(payload["chat_admission_json"], expected_client_id=owner)
    except ValueError as exc:
        raise ConflictError("native_owner_macro_admission_invalid", entity="chat_macro_runs") from exc
    return {"macro_run_id": payload["macro_run_id"], "user_id": owner, "admission": admission}


@owns_chacha_checkouts(independent=True)
async def _load_original_macro_repository(
    job: dict[str, Any],
    *,
    repository: ChatMacroRepository | None = None,
) -> tuple[ChatMacroRepository, Any | None]:
    """Resolve retained namespace before opening configured execution storage."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import (
        AuthnzNativeStorageRepo,
        NativeStorageUnavailable,
    )

    payload = _validated_payload(job)
    original = payload["admission"]
    try:
        subject = await AuthnzNativeStorageRepo(await get_db_pool()).resolve_original_chat_subject(
            client_id=original.client_id,
            owner_namespace_id=original.owner_namespace_id,
        )
    except (ValueError, NativeStorageUnavailable) as exc:
        raise ConflictError("native_owner_macro_subject_unavailable", entity="chat_macro_runs") from exc
    owned_db = None
    try:
        if repository is None:
            try:
                owned_db = await get_chacha_db_for_owner(
                    subject.user_id, expected_owner_namespace_id=original.owner_namespace_id
                )
            except HTTPException as exc:
                # The configured HTTP dependency wraps cold-open DB conflicts.
                # Internal deferred writers preserve the original terminal leaf.
                if isinstance(exc.__cause__, ConflictError) and exc.__cause__.args in (
                    ("native_owner_mismatch",),
                    ("native_owner_namespace_missing",),
                    ("native_owner_namespace_stale",),
                ):
                    raise exc.__cause__ from None
                raise
            repository = ChatMacroRepository(owned_db)
        if repository.db.client_id != payload["user_id"]:
            raise ConflictError("native_owner_mismatch", entity="chat_macro_runs")
        await asyncio.to_thread(repository.get_publishable_run, payload["macro_run_id"], admission=original)
        return repository, owned_db
    except BaseException:
        _close_worker_database(owned_db)
        raise


@owns_chacha_checkouts
async def _mark_macro_run_cancelled(
    job: dict[str, Any],
    *,
    repository: ChatMacroRepository | None,
) -> None:
    """Mirror cancellation only into the original run and release our borrower."""
    owned_db = None
    try:
        repo, owned_db = await _load_original_macro_repository(job, repository=repository)
        run_id = _validated_payload(job)["macro_run_id"]
        await asyncio.to_thread(repo.request_cancel, run_id)
        await asyncio.to_thread(
            repo.update_run_status,
            run_id,
            status="cancelled",
            error_code="cancelled",
            error_message="Macro job was cancelled before execution completed.",
        )
    finally:
        _close_worker_database(owned_db)


def _load_macro_definition_for_run(service: ChatMacrosService, run: Any) -> Any:
    digest = str(getattr(run, "macro_digest", "") or "")
    for item in service.list_macros():
        if digest and item.digest == digest:
            return item.definition
    name = str(getattr(run, "macro_name", "") or "")
    if name:
        item = service.get_macro(name)
        if not digest or item.digest == digest:
            return item.definition
    raise MacroStorageError("macro definition for run is no longer available")


def _output_profiles_from_service(service: ChatMacrosService) -> dict[str, Any]:
    settings = service.get_settings()
    raw_profiles = settings.get("output_profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        return {"default": service.resolve_output_profile("default")}
    profiles: dict[str, Any] = {}
    for name in raw_profiles:
        try:
            profiles[str(name)] = service.resolve_output_profile(str(name))
        except Exception as exc:  # noqa: BLE001 - invalid user profiles should not kill worker startup
            logger.debug("Skipping invalid chat macro output profile {}: {}", name, exc)
    profiles.setdefault("default", service.resolve_output_profile("default"))
    return profiles


def _find_existing_macro_post(
    chat_db: Any,
    *,
    conversation_id: str,
    post_idempotency_key: str,
) -> str | None:
    messages = chat_db.get_messages_for_conversation(
        conversation_id,
        limit=_POST_BACK_SCAN_LIMIT,
        offset=0,
        order_by_timestamp="DESC",
    )
    assistant_ids = [str(message["id"]) for message in messages if message.get("sender") == "assistant"]
    metadata_by_id = chat_db.get_message_metadata_map(assistant_ids)
    for message_id in assistant_ids:
        metadata = metadata_by_id.get(message_id) or {}
        extra = metadata.get("extra") if isinstance(metadata, dict) else None
        chat_macro = extra.get("chat_macro") if isinstance(extra, dict) else None
        if isinstance(chat_macro, dict) and chat_macro.get("post_idempotency_key") == post_idempotency_key:
            return message_id
    return None


def _close_worker_database(db: Any) -> None:
    if db is None:
        return
    try:
        if hasattr(db, "release_context_connection"):
            db.release_context_connection()
            return
        if hasattr(db, "close_connection"):
            db.close_connection()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Chat macro worker DB cleanup skipped for {}.", type(db).__name__)


__all__ = [
    "CHAT_MACROS_DOMAIN",
    "CHAT_MACROS_JOB_TYPE",
    "ChatMacroLLMBranchRunner",
    "build_chat_macro_executor",
    "chat_macro_jobs_queue",
    "enqueue_chat_macro_run_job",
    "handle_chat_macro_job",
    "post_chat_macro_final_output",
    "should_cancel_chat_macro_job",
]
