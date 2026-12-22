"""Governed Jobs-backed ACP branch restore, lifecycle projection, and reconciliation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    OperationReceipt,
    StopEvidence,
    replay_or_conflict,
)
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id
from tldw_Server_API.app.core.Chat_Macros.models import MacroBranchRecord
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.services.acp_linked_session_service import (
    ACPLinkedSessionService,
    _bounded_key,
)

CHAT_MACROS_DOMAIN = "chat_macros"
CHAT_MACRO_ACP_OPEN_JOB_TYPE = "chat_macro_acp_open"
CHAT_MACRO_ACP_RECONCILE_JOB_TYPE = "chat_macro_acp_reconcile"
MAX_IDEMPOTENCY_KEY_LENGTH = 128
MAX_RECONCILE_BATCH = 50
DEFAULT_MAX_RECONCILE_ATTEMPTS = 3

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_VALID_HISTORY_STATUSES = frozenset({"none", "saved", "expired", "unavailable"})
_TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled", "dead_letter"})
_PRELAUNCH_DEFINITE_CODES = frozenset(
    {
        "retention_capacity_exceeded",
        "runtime_capacity_exceeded",
        "runtime_unavailable",
        "history_expired",
        "history_not_restorable",
        "context_budget_exceeded",
        "operation_not_found",
    }
)

AuthorizerFn = Callable[[int, BranchRef, str | None, str], Awaitable[None]]
RGCheckerFn = Callable[[int, BranchRef], Awaitable[None] | None]


def _default_queue() -> str:
    return (os.getenv("CHAT_MACROS_JOBS_QUEUE") or "default").strip() or "default"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_exact_non_negative_int(value: object, *, name: str) -> int:
    if type(value) is not int or value < 0 or value > (1 << 63) - 1:
        raise LinkedACPError("invalid_operation_claim")
    return value


def _validate_client_idempotency_key(value: object) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or len(value) > MAX_IDEMPOTENCY_KEY_LENGTH
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise LinkedACPError("invalid_operation_claim")
    return value


def restore_job_key(receipt_id: str) -> str:
    """Derive a globally unique Jobs idempotency key from a server-issued receipt ID."""
    if (
        type(receipt_id) is not str
        or not receipt_id.strip()
        or receipt_id != receipt_id.strip()
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in receipt_id)
    ):
        raise ValueError("receipt_id must be a non-empty identifier without control characters")
    return f"chat-macro-acp:receipt:{receipt_id}"


def compute_reopen_input_fingerprint(
    user_id: int,
    run_id: str,
    branch_id: str,
    expected_generation: int,
    expected_history_revision: int,
) -> str:
    """Compute a stable SHA-256 fingerprint binding a reopen key to its exact preconditions."""
    payload = {
        "op": "reopen",
        "mode": "interactive",
        "user_id": user_id,
        "run_id": run_id,
        "branch_id": branch_id,
        "expected_generation": expected_generation,
        "expected_history_revision": expected_history_revision,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_restore_receipt_ready(receipt: OperationReceipt) -> bool:
    """Return True when a restore receipt represents a completed, active runtime."""
    return (
        receipt.state == "completed"
        and receipt.runtime_state == "active"
        and receipt.session_id is not None
    )


def _decode_job_payload(raw_payload: object) -> dict[str, Any]:
    if isinstance(raw_payload, dict):
        return raw_payload
    if isinstance(raw_payload, str):
        try:
            parsed = json.loads(raw_payload)
        except (TypeError, ValueError):
            raise LinkedACPError("job_correlation_mismatch") from None
        if isinstance(parsed, dict):
            return parsed
    raise LinkedACPError("job_correlation_mismatch")


def validate_restore_job(
    job: dict[str, Any],
    receipt: OperationReceipt,
    *,
    expected_queue: str | None = None,
    expected_domain: str = CHAT_MACROS_DOMAIN,
    expected_job_type: str = CHAT_MACRO_ACP_OPEN_JOB_TYPE,
) -> None:
    """Verify every scoped correlation field between a Job row and an OperationReceipt."""
    if not isinstance(job, dict):
        raise LinkedACPError("job_correlation_mismatch")
    target_queue = expected_queue or _default_queue()
    expected_key = receipt.job_key or restore_job_key(receipt.receipt_id)
    raw_owner = job.get("owner_user_id")
    owner_ok = raw_owner is not None and not isinstance(raw_owner, bool) and str(raw_owner) == str(receipt.branch.user_id)
    if (
        job.get("domain") != expected_domain
        or job.get("queue") != target_queue
        or job.get("job_type") != expected_job_type
        or not owner_ok
        or job.get("idempotency_key") != expected_key
    ):
        raise LinkedACPError("job_correlation_mismatch")

    payload = _decode_job_payload(job.get("payload"))
    payload_gen = payload.get("generation")
    payload_user = payload.get("user_id")
    if (
        payload.get("receipt_id") != receipt.receipt_id
        or payload.get("run_id") != receipt.branch.run_id
        or payload.get("branch_id") != receipt.branch.branch_id
        or type(payload_gen) is not int
        or payload_gen != receipt.generation
        or type(payload_user) is not int
        or payload_user != receipt.branch.user_id
    ):
        raise LinkedACPError("job_correlation_mismatch")


def _anchor_iso_from_meta(meta: dict[str, Any] | None) -> str | None:
    if not isinstance(meta, dict):
        return None
    raw = meta.get("linked_conversation_activity_at") or meta.get("created_at")
    return str(raw) if isinstance(raw, str) and raw.strip() else None


def _compute_expires_at(
    meta: dict[str, Any] | None,
    *,
    retention_days: int,
) -> str | None:
    if retention_days < 0:
        return None
    anchor_raw = _anchor_iso_from_meta(meta)
    if anchor_raw is None:
        return None
    anchor = parse_iso_utc(anchor_raw)
    if anchor is None:
        return None
    return (_normalize_utc(anchor) + timedelta(days=retention_days)).isoformat()


def _is_expired(
    meta: dict[str, Any] | None,
    fallback_expires_at: str | None,
    *,
    retention_days: int,
    now: datetime,
) -> bool:
    if retention_days < 0:
        return False
    now_utc = _normalize_utc(now)
    anchor_raw = _anchor_iso_from_meta(meta)
    if anchor_raw is not None:
        anchor = parse_iso_utc(anchor_raw)
        if anchor is None:
            return True
        return anchor <= now_utc - timedelta(days=retention_days)
    if fallback_expires_at:
        expires_dt = parse_iso_utc(fallback_expires_at)
        if expires_dt is not None:
            return expires_dt <= now_utc
    return False


def _derive_runtime_status(
    *,
    branch: MacroBranchRecord,
    fence: dict[str, Any] | None,
    latest_meta: dict[str, Any] | None,
    ops: list[OperationReceipt],
) -> Literal["not_created", "creating", "active", "stopping", "stopped", "unknown"]:
    if any(op.state == "recovery_required" or op.runtime_state == "unknown" for op in ops):
        return "unknown"
    fence_gen = int(fence["current_generation"]) if fence is not None else branch.acp_generation
    curr_ops = [op for op in ops if op.generation == fence_gen]
    if any(op.kind == "stop" and op.state == "pending" for op in curr_ops):
        return "stopping"
    if any(op.kind in {"create", "reopen"} and op.state == "pending" and op.runtime_state == "creating" for op in curr_ops):
        return "creating"
    if latest_meta is not None:
        if latest_meta.get("linked_stop_intent_at") is not None:
            return "stopped" if bool(latest_meta.get("linked_teardown_verified")) else "stopping"
        if latest_meta.get("status") == "active":
            return "active"
        if bool(latest_meta.get("linked_teardown_verified")):
            return "stopped"
        return "unknown"
    lifecycle_ops = [op for op in curr_ops if op.kind in {"create", "reopen", "stop"}]
    if lifecycle_ops and all(
        op.state == "completed"
        and op.runtime_state == "stopped"
        and (op.not_created or (op.runtime_stopped and op.resources_destroyed))
        for op in lifecycle_ops
    ):
        return "stopped"
    if fence is not None and fence_gen >= 1 and int(fence.get("stopped_generation") or 0) >= fence_gen:
        return "stopped"
    return branch.acp_runtime_status


def _derive_history_status(
    *,
    branch: MacroBranchRecord,
    latest_meta: dict[str, Any] | None,
    retention_days: int,
    now: datetime,
) -> Literal["none", "saved", "expired", "unavailable"]:
    raw_status: str = branch.acp_history_status
    if latest_meta is not None:
        candidate = str(latest_meta.get("linked_history_status") or "none")
        if candidate in _VALID_HISTORY_STATUSES:
            raw_status = candidate
    if raw_status == "saved" and _is_expired(
        latest_meta,
        branch.acp_history_expires_at,
        retention_days=retention_days,
        now=now,
    ):
        return "expired"
    if raw_status == "none":
        return "none"
    if raw_status == "saved":
        return "saved"
    if raw_status == "expired":
        return "expired"
    return "unavailable"


def sync_branch_projection_from_acp(
    branch: MacroBranchRecord,
    *,
    user_id: int,
    repository: ChatMacroRepository,
    linked_store: ACPLinkedStore | None,
    retention_days: int = 30,
    now: datetime | None = None,
) -> MacroBranchRecord:
    """Sync a macro branch's sanitized ACP metadata from the durable ACP fence and session."""
    if linked_store is None:
        return branch
    branch_ref = BranchRef(user_id=user_id, run_id=branch.run_id, branch_id=branch.branch_id)
    fence = linked_store.get_branch_fence(branch_ref)
    if fence is None:
        return branch
    now_dt = now or _utcnow()
    fence_gen = int(fence["current_generation"])
    fence_rev = int(fence["history_revision"])
    if fence_gen < branch.acp_generation:
        return branch
    latest_sid = str(fence["latest_session_id"]) if fence.get("latest_session_id") else branch.acp_latest_session_id
    root_sid = str(fence["root_session_id"]) if fence.get("root_session_id") else branch.acp_root_session_id
    latest_meta = linked_store.get_linked_session(latest_sid) if latest_sid else None
    ops = linked_store.list_branch_operations(branch_ref, limit=20)
    runtime_status = _derive_runtime_status(branch=branch, fence=fence, latest_meta=latest_meta, ops=ops)
    history_status = _derive_history_status(
        branch=branch,
        latest_meta=latest_meta,
        retention_days=retention_days,
        now=now_dt,
    )
    expires_at = (
        _compute_expires_at(latest_meta, retention_days=retention_days)
        if latest_meta is not None and history_status == "saved"
        else (None if history_status == "none" else branch.acp_history_expires_at)
    )
    active_receipt_id = (
        str(fence["active_receipt_id"]) if fence.get("active_receipt_id") else branch.acp_active_receipt_id
    )
    stop_ops = [op for op in ops if op.kind == "stop" and op.generation == fence_gen]
    cleanup_receipt_id = stop_ops[0].receipt_id if stop_ops else branch.acp_cleanup_receipt_id

    updated = repository.sync_acp_branch_projection(
        branch.run_id,
        branch.branch_id,
        acp_generation=fence_gen,
        acp_history_revision=fence_rev,
        acp_latest_session_id=latest_sid,
        acp_root_session_id=root_sid,
        acp_history_status=history_status,
        acp_runtime_status=runtime_status,
        acp_active_receipt_id=active_receipt_id,
        acp_cleanup_receipt_id=cleanup_receipt_id,
        acp_history_expires_at=expires_at,
        user_id=str(user_id),
    )
    if not updated:
        return branch
    refreshed = repository.get_branch(branch.run_id, branch.branch_id)
    return refreshed if refreshed is not None else branch


def project_branch_lifecycle(
    branch: MacroBranchRecord,
    *,
    user_id: int,
    run_status: str,
    linked_store: ACPLinkedStore | None = None,
    retention_days: int = 30,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build sanitized lifecycle metadata for run detail without exposing handles or content."""
    now_dt = now or _utcnow()
    branch_ref = BranchRef(user_id=user_id, run_id=branch.run_id, branch_id=branch.branch_id)
    fence = linked_store.get_branch_fence(branch_ref) if linked_store is not None else None
    ops = linked_store.list_branch_operations(branch_ref, limit=20) if linked_store is not None else []
    latest_sid = (
        str(fence["latest_session_id"])
        if fence is not None and fence.get("latest_session_id")
        else branch.acp_latest_session_id
    )
    root_sid = (
        str(fence["root_session_id"])
        if fence is not None and fence.get("root_session_id")
        else branch.acp_root_session_id
    )
    latest_meta = linked_store.get_linked_session(latest_sid) if (linked_store is not None and latest_sid) else None
    generation = max(branch.acp_generation, int(fence["current_generation"]) if fence is not None else 0)
    history_revision = max(branch.acp_history_revision, int(fence["history_revision"]) if fence is not None else 0)
    runtime_status = _derive_runtime_status(branch=branch, fence=fence, latest_meta=latest_meta, ops=ops)
    history_status = _derive_history_status(
        branch=branch,
        latest_meta=latest_meta,
        retention_days=retention_days,
        now=now_dt,
    )
    expires_at = (
        _compute_expires_at(latest_meta, retention_days=retention_days)
        if latest_meta is not None and history_status == "saved"
        else branch.acp_history_expires_at
    )
    active_receipt_id = (
        str(fence["active_receipt_id"])
        if fence is not None and fence.get("active_receipt_id")
        else branch.acp_active_receipt_id
    )
    stop_ops = [op for op in ops if op.kind == "stop" and op.generation == generation]
    cleanup_receipt_id = stop_ops[0].receipt_id if stop_ops else branch.acp_cleanup_receipt_id

    is_terminal = run_status in _TERMINAL_STATUSES and branch.status in _TERMINAL_STATUSES
    has_recovery = any(op.state == "recovery_required" or op.runtime_state == "unknown" for op in ops)
    has_pending = any(op.state == "pending" for op in ops)
    expired = history_status == "expired" or (
        history_status == "saved"
        and _is_expired(latest_meta, expires_at, retention_days=retention_days, now=now_dt)
    )
    restorable_check_ok = history_status == "saved" and not expired and latest_sid is not None
    if restorable_check_ok and linked_store is not None and latest_sid is not None:
        try:
            linked_store.capture_source_cut(
                user_id,
                latest_sid,
                now=now_dt,
                retention_days=retention_days,
            )
        except LinkedACPError:
            restorable_check_ok = False

    lifecycle_state: Literal["saved", "active", "expired", "cleanup_pending", "recovery_required", "none"]
    replay_eligible = False
    permitted_actions: list[str] = []

    if branch.execution_strategy == "chat_native":
        lifecycle_state = "none"
    elif has_recovery or runtime_status == "unknown":
        lifecycle_state = "recovery_required"
    elif has_pending or runtime_status in {"creating", "stopping"}:
        lifecycle_state = "cleanup_pending"
    elif expired:
        lifecycle_state = "expired"
    elif runtime_status == "active" and latest_sid is not None:
        lifecycle_state = "active"
        replay_eligible = bool(is_terminal and restorable_check_ok)
        if replay_eligible:
            permitted_actions = ["open_acp"]
    elif history_status == "saved" and latest_sid is not None and runtime_status in {"stopped", "not_created"}:
        lifecycle_state = "saved"
        replay_eligible = bool(is_terminal and restorable_check_ok)
        if replay_eligible:
            permitted_actions = ["open_acp"]
    else:
        lifecycle_state = "none"

    active_op_payload: dict[str, Any] | None = None
    selected_op = next(
        (op for op in ops if op.state in {"recovery_required", "pending"}),
        ops[0] if ops else None,
    )
    if selected_op is not None:
        active_op_payload = {
            "operation_id": selected_op.receipt_id,
            "kind": selected_op.kind,
            "state": selected_op.state,
            "runtime_state": selected_op.runtime_state,
            "generation": selected_op.generation,
            "updated_at": selected_op.updated_at,
        }

    restore_boundary: Literal["history_only"] | None = (
        "history_only" if lifecycle_state in {"saved", "active"} and branch.execution_strategy != "chat_native" else None
    )
    return {
        "execution_strategy": branch.execution_strategy,
        "fallback_reason": branch.fallback_reason,
        "retention_intent": branch.retention_intent,
        "retention_source": branch.retention_source,
        "acp_child_session_id": branch.acp_child_session_id,
        "acp_root_session_id": root_sid,
        "acp_latest_session_id": latest_sid,
        "acp_generation": generation,
        "acp_history_revision": history_revision,
        "acp_history_status": history_status,
        "acp_runtime_status": runtime_status,
        "acp_history_expires_at": expires_at,
        "acp_active_receipt_id": active_receipt_id,
        "acp_cleanup_receipt_id": cleanup_receipt_id,
        "lifecycle_state": lifecycle_state,
        "replay_eligible": replay_eligible,
        "permitted_actions": permitted_actions,
        "restore_boundary": restore_boundary,
        "active_operation": active_op_payload,
    }


def _lookup_restore_job(
    job_manager: Any,
    *,
    job_key: str,
    owner_user_id: int,
    queue: str,
    job_type: str = CHAT_MACRO_ACP_OPEN_JOB_TYPE,
) -> dict[str, Any] | None:
    lookup = getattr(job_manager, "get_job_or_archived_by_idempotency_key", None)
    if not callable(lookup):
        return None
    found = lookup(
        idempotency_key=job_key,
        domain=CHAT_MACROS_DOMAIN,
        queue=queue,
        job_type=job_type,
        owner_user_id=str(owner_user_id),
    )
    return found if isinstance(found, dict) else None


def _enqueue_restore_job(
    job_manager: Any,
    *,
    receipt: OperationReceipt,
    queue: str,
) -> dict[str, Any]:
    job_key = receipt.job_key or restore_job_key(receipt.receipt_id)
    payload = {
        "receipt_id": receipt.receipt_id,
        "run_id": receipt.branch.run_id,
        "branch_id": receipt.branch.branch_id,
        "generation": receipt.generation,
        "user_id": receipt.branch.user_id,
    }
    created = job_manager.create_job(
        domain=CHAT_MACROS_DOMAIN,
        queue=queue,
        job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
        owner_user_id=str(receipt.branch.user_id),
        idempotency_key=job_key,
        payload=payload,
        priority=5,
        max_retries=2,
    )
    if not isinstance(created, dict):
        raise LinkedACPError("job_correlation_mismatch")
    return created


def _mark_unlaunched_not_created(store: ACPLinkedStore, receipt_id: str) -> None:
    latest = store.get_operation_by_id(receipt_id)
    if (
        latest is None
        or latest.not_created
        or latest.state != "pending"
        or latest.session_id is not None
        or latest.owner_id is not None
    ):
        return
    try:
        store.mark_stop(
            receipt_id,
            StopEvidence(
                operation_id=receipt_id,
                runtime_stopped=False,
                resources_destroyed=False,
                not_created=True,
            ),
        )
    except LinkedACPError:
        return


async def _admit_and_enqueue_receipt(
    *,
    store: ACPLinkedStore,
    job_manager: Any,
    receipt: OperationReceipt,
    queue: str,
) -> OperationReceipt:
    job_key = receipt.job_key or restore_job_key(receipt.receipt_id)
    store.bind_job_key(receipt.receipt_id, job_key)
    bound = store.get_operation_by_id(receipt.receipt_id)
    if bound is None:
        raise LinkedACPError("operation_not_found")

    try:
        existing_job = _lookup_restore_job(
            job_manager,
            job_key=job_key,
            owner_user_id=bound.branch.user_id,
            queue=queue,
        )
    except Exception:  # noqa: BLE001 - preserve pending identity when lookup is temporarily unavailable
        return bound

    if existing_job is not None:
        try:
            validate_restore_job(existing_job, bound, expected_queue=queue)
        except LinkedACPError:
            store.mark_recovery_required(bound.receipt_id)
            raise
        status_str = str(existing_job.get("status") or "").strip().lower()
        if status_str in _TERMINAL_JOB_STATUSES:
            store.mark_recovery_required(bound.receipt_id)
            raise LinkedACPError("recovery_required")
        return bound

    try:
        created_job = _enqueue_restore_job(job_manager, receipt=bound, queue=queue)
    except ValueError as exc:
        # Only proven pre-commit rejection with verified absence permits not_created=True.
        try:
            after_reject = _lookup_restore_job(
                job_manager,
                job_key=job_key,
                owner_user_id=bound.branch.user_id,
                queue=queue,
            )
        except Exception:  # noqa: BLE001 - lookup failure leaves admission uncertain
            return bound
        if after_reject is not None:
            try:
                validate_restore_job(after_reject, bound, expected_queue=queue)
            except LinkedACPError:
                store.mark_recovery_required(bound.receipt_id)
                raise
            return bound
        _mark_unlaunched_not_created(store, bound.receipt_id)
        if "quota" in str(exc).lower():
            raise LinkedACPError("runtime_capacity_exceeded") from None
        raise LinkedACPError("runtime_unavailable") from None
    except Exception:  # noqa: BLE001 - unknown admission preserves receipt, job_key, and reservations
        try:
            recovered = _lookup_restore_job(
                job_manager,
                job_key=job_key,
                owner_user_id=bound.branch.user_id,
                queue=queue,
            )
        except Exception:  # noqa: BLE001 - keep pending/job_key intact for reconciliation
            return bound
        if recovered is not None:
            try:
                validate_restore_job(recovered, bound, expected_queue=queue)
            except LinkedACPError:
                store.mark_recovery_required(bound.receipt_id)
                raise
        return bound

    try:
        validate_restore_job(created_job, bound, expected_queue=queue)
    except LinkedACPError:
        store.mark_recovery_required(bound.receipt_id)
        raise
    return bound


async def open_acp_branch(
    user_id: int,
    run_id: str,
    branch_id: str,
    expected_generation: int,
    expected_history_revision: int,
    key: str,
    *,
    repository: ChatMacroRepository,
    linked_service: ACPLinkedSessionService | None,
    job_manager: Any | None,
    authorizer: AuthorizerFn | None = None,
    rg_checker: RGCheckerFn | None = None,
    retention_days: int | None = None,
    max_context_bytes: int | None = None,
    queue: str | None = None,
    clock: Callable[[], datetime] | None = None,
) -> OperationReceipt:
    """Admit, replay, or converge a governed Jobs-backed interactive ACP branch restore."""
    validated_user_id = _validate_exact_non_negative_int(user_id, name="user_id")
    exp_gen = _validate_exact_non_negative_int(expected_generation, name="expected_generation")
    exp_rev = _validate_exact_non_negative_int(expected_history_revision, name="expected_history_revision")
    validated_key = _validate_client_idempotency_key(key)
    if linked_service is None or job_manager is None:
        raise LinkedACPError("runtime_unavailable")

    now_dt = (clock or _utcnow)()
    store = linked_service.store
    effective_retention = linked_service.retention_days if retention_days is None else retention_days
    effective_max_ctx = linked_service.max_context_bytes if max_context_bytes is None else max_context_bytes
    target_queue = queue or _default_queue()
    auth_fn = authorizer or linked_service._authorizer

    run = repository.get_run(run_id)
    branch = repository.get_branch(run_id, branch_id)
    if run is None or branch is None or str(run.user_id) != str(validated_user_id):
        raise LinkedACPError("branch_not_found")

    branch = sync_branch_projection_from_acp(
        branch,
        user_id=validated_user_id,
        repository=repository,
        linked_store=store,
        retention_days=effective_retention,
        now=now_dt,
    )
    branch_ref = BranchRef(user_id=validated_user_id, run_id=run_id, branch_id=branch_id)
    await auth_fn(validated_user_id, branch_ref, branch.acp_latest_session_id, "reopen")
    if rg_checker is not None:
        checked = rg_checker(validated_user_id, branch_ref)
        if asyncio.iscoroutine(checked):
            await checked

    fingerprint = compute_reopen_input_fingerprint(
        validated_user_id,
        run_id,
        branch_id,
        exp_gen,
        exp_rev,
    )

    existing = store.get_operation(branch_ref, validated_key, "reopen")
    if existing is not None:
        replay_or_conflict(
            existing,
            input_fingerprint=fingerprint,
            expected_generation=exp_gen,
            expected_history_revision=exp_rev,
        )
        if (
            existing.not_created
            or existing.runtime_state == "stopped"
            or (existing.runtime_stopped and existing.resources_destroyed)
        ):
            raise LinkedACPError("operation_closed_refresh_required")
        if is_restore_receipt_ready(existing) and existing.session_id is not None:
            sess = store.get_linked_session(existing.session_id)
            if sess is None or sess.get("status") != "active" or sess.get("linked_stop_intent_at") is not None:
                raise LinkedACPError("operation_closed_refresh_required")
            store.read_linked_messages(
                validated_user_id,
                existing.session_id,
                now=now_dt,
                retention_days=effective_retention,
                allow_unprompted_bootstrap=True,
            )
            return existing
        if existing.state == "pending" and existing.runtime_state == "active" and existing.session_id is not None:
            return existing
        if existing.job_key is not None:
            try:
                job_row = _lookup_restore_job(
                    job_manager,
                    job_key=existing.job_key,
                    owner_user_id=validated_user_id,
                    queue=target_queue,
                )
            except Exception:  # noqa: BLE001 - keep pending receipt intact for polling
                return existing
            if job_row is not None:
                try:
                    validate_restore_job(job_row, existing, expected_queue=target_queue)
                except LinkedACPError:
                    store.mark_recovery_required(existing.receipt_id)
                    raise
                if str(job_row.get("status") or "").strip().lower() in _TERMINAL_JOB_STATUSES:
                    if existing.state == "pending":
                        store.mark_recovery_required(existing.receipt_id)
                    raise LinkedACPError("recovery_required")
                return existing
            if existing.state == "recovery_required":
                raise LinkedACPError("recovery_required")
            return existing
        if existing.state == "recovery_required":
            raise LinkedACPError("recovery_required")
        return await _admit_and_enqueue_receipt(
            store=store,
            job_manager=job_manager,
            receipt=existing,
            queue=target_queue,
        )

    if run.status not in _TERMINAL_STATUSES or branch.status not in _TERMINAL_STATUSES:
        raise LinkedACPError("macro_run_not_terminal")
    ops = store.list_branch_operations(branch_ref, limit=20)
    if branch.acp_runtime_status == "unknown" or any(op.state == "recovery_required" for op in ops):
        raise LinkedACPError("recovery_required")
    if branch.acp_runtime_status == "stopping" or any(op.kind == "stop" and op.state == "pending" for op in ops):
        raise LinkedACPError("cleanup_pending")
    if (
        branch.execution_strategy == "chat_native"
        or not branch.acp_latest_session_id
        or branch.acp_history_status == "none"
    ):
        raise LinkedACPError("branch_not_retained")
    if branch.acp_history_status == "expired":
        raise LinkedACPError("history_expired")
    if branch.acp_history_status != "saved":
        raise LinkedACPError("history_not_restorable")

    fence = store.get_branch_fence(branch_ref)
    current_gen = int(fence["current_generation"]) if fence is not None else branch.acp_generation
    current_rev = int(fence["history_revision"]) if fence is not None else branch.acp_history_revision
    if exp_gen != current_gen or exp_rev != current_rev:
        raise LinkedACPError("stale_branch_precondition")

    latest_sid = str(fence["latest_session_id"]) if (fence is not None and fence.get("latest_session_id")) else branch.acp_latest_session_id
    if not latest_sid:
        raise LinkedACPError("branch_not_retained")

    # Active-generation convergence: a different key converges to the live authorized session.
    latest_meta = store.get_linked_session(latest_sid)
    if (
        latest_meta is not None
        and latest_meta.get("status") == "active"
        and latest_meta.get("linked_stop_intent_at") is None
        and branch.acp_runtime_status == "active"
    ):
        store.read_linked_messages(
            validated_user_id,
            latest_sid,
            now=now_dt,
            retention_days=effective_retention,
            allow_unprompted_bootstrap=True,
        )
        active_rcpt = next(
            (
                op
                for op in ops
                if op.generation == current_gen
                and op.kind in {"create", "reopen"}
                and op.session_id == latest_sid
                and op.runtime_state == "active"
            ),
            None,
        )
        if active_rcpt is not None:
            return active_rcpt

    # Verify latest retained source cut before claiming a new generation.
    store.capture_source_cut(
        validated_user_id,
        latest_sid,
        now=now_dt,
        retention_days=effective_retention,
        max_context_bytes=effective_max_ctx,
    )

    try:
        claimed, _ = store.claim_operation_with_status(
            branch_ref,
            exp_gen,
            exp_rev,
            validated_key,
            "reopen",
            fingerprint,
        )
    except LinkedACPError as exc:
        if exc.code == "stale_branch_generation":
            raise LinkedACPError("stale_branch_precondition") from exc
        raise

    return await _admit_and_enqueue_receipt(
        store=store,
        job_manager=job_manager,
        receipt=claimed,
        queue=target_queue,
    )


async def handle_chat_macro_acp_open_job(
    job: dict[str, Any],
    *,
    repository: ChatMacroRepository | None = None,
    linked_service: ACPLinkedSessionService | None = None,
    authorizer: AuthorizerFn | None = None,
    clock: Callable[[], datetime] | None = None,
    queue: str | None = None,
) -> dict[str, Any]:
    """Execute one Jobs-backed interactive ACP branch reopen."""
    if linked_service is None:
        from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import (
            get_acp_linked_session_service,
        )

        linked_service = get_acp_linked_session_service()
    if linked_service is None:
        raise LinkedACPError("runtime_unavailable")

    payload = _decode_job_payload(job.get("payload"))
    receipt_id = payload.get("receipt_id")
    if type(receipt_id) is not str or not receipt_id.strip():
        raise LinkedACPError("job_correlation_mismatch")

    store = linked_service.store
    receipt = store.get_operation_by_id(receipt_id)
    if receipt is None:
        raise LinkedACPError("operation_not_found")
    validate_restore_job(job, receipt, expected_queue=queue)

    if receipt.not_created or (receipt.runtime_stopped and receipt.resources_destroyed):
        return {"status": "stopped", "receipt_id": receipt.receipt_id, "generation": receipt.generation}

    owned_db = None
    repo = repository
    now_dt = (clock or _utcnow)()
    auth_fn = authorizer or linked_service._authorizer
    try:
        if repo is None:
            owned_db = await get_chacha_db_for_user_id(
                receipt.branch.user_id,
                client_id=f"chat-macro-restore-{receipt.branch.user_id}",
            )
            repo = chacha_operation(independent=True)(ChatMacroRepository)(owned_db)
            await asyncio.to_thread(chacha_operation(independent=True)(repo.ensure_ready))

        run = await asyncio.to_thread(chacha_operation(independent=True)(repo.get_run), receipt.branch.run_id)
        branch = await asyncio.to_thread(
            chacha_operation(independent=True)(repo.get_branch),
            receipt.branch.run_id,
            receipt.branch.branch_id,
        )
        if run is None or branch is None or str(run.user_id) != str(receipt.branch.user_id):
            _mark_unlaunched_not_created(store, receipt.receipt_id)
            raise LinkedACPError("branch_not_found")

        if receipt.session_id is not None and receipt.runtime_state == "active":
            created = receipt
        else:
            if receipt.state == "recovery_required":
                raise LinkedACPError("recovery_required")
            if run.status not in _TERMINAL_STATUSES or branch.status not in _TERMINAL_STATUSES:
                _mark_unlaunched_not_created(store, receipt.receipt_id)
                raise LinkedACPError("macro_run_not_terminal")
            fence = store.get_branch_fence(receipt.branch)
            source_sid = (
                str(fence["latest_session_id"])
                if fence is not None and fence.get("latest_session_id")
                else branch.acp_latest_session_id
            )
            if not source_sid:
                _mark_unlaunched_not_created(store, receipt.receipt_id)
                raise LinkedACPError("branch_not_retained")

            try:
                await auth_fn(receipt.branch.user_id, receipt.branch, source_sid, "reopen")
                source_cut = store.capture_source_cut(
                    receipt.branch.user_id,
                    source_sid,
                    now=now_dt,
                    retention_days=linked_service.retention_days,
                    max_context_bytes=linked_service.max_context_bytes,
                )
                created = await linked_service.create_child(
                    receipt.branch.user_id,
                    receipt.receipt_id,
                    source_cut,
                    mode="interactive",
                )
            except PermissionError:
                _mark_unlaunched_not_created(store, receipt.receipt_id)
                raise
            except LinkedACPError as exc:
                if exc.code in _PRELAUNCH_DEFINITE_CODES:
                    _mark_unlaunched_not_created(store, receipt.receipt_id)
                raise

        if created.not_created or created.session_id is None:
            return {"status": "not_created", "receipt_id": created.receipt_id, "generation": created.generation}

        new_session_id = created.session_id
        # Post-create expiry recheck before publishing the session reference.
        if linked_service.retention_days >= 0:
            try:
                store.read_linked_messages(
                    receipt.branch.user_id,
                    new_session_id,
                    now=now_dt,
                    retention_days=linked_service.retention_days,
                    allow_unprompted_bootstrap=True,
                )
            except LinkedACPError as exc:
                if exc.code == "history_expired":
                    await linked_service.stop(
                        None,
                        new_session_id,
                        created.generation,
                        _bounded_key("stop", new_session_id, f"g{created.generation}"),
                        "history_expired",
                    )
                raise

        new_meta = store.get_linked_session(new_session_id)
        root_session_id = (
            str(new_meta["linked_root_session_id"])
            if new_meta is not None and new_meta.get("linked_root_session_id")
            else (branch.acp_root_session_id or new_session_id)
        )
        advanced = await asyncio.to_thread(
            chacha_operation(independent=True)(repo.advance_acp_head),
            receipt.branch.run_id,
            receipt.branch.branch_id,
            receipt.expected_generation,
            receipt.expected_history_revision,
            new_session_id,
            receipt.receipt_id,
            new_generation=created.generation,
            new_history_revision=receipt.expected_history_revision,
            root_session_id=root_session_id,
            user_id=str(receipt.branch.user_id),
        )
        if not advanced:
            current_branch = await asyncio.to_thread(
                chacha_operation(independent=True)(repo.get_branch),
                receipt.branch.run_id,
                receipt.branch.branch_id,
            )
            already_published = (
                current_branch is not None
                and current_branch.acp_generation == created.generation
                and current_branch.acp_latest_session_id == new_session_id
                and current_branch.acp_active_receipt_id == receipt.receipt_id
            )
            if not already_published:
                await linked_service.stop(
                    None,
                    new_session_id,
                    created.generation,
                    _bounded_key("stop", new_session_id, f"g{created.generation}"),
                    "head_cas_conflict",
                )
                raise LinkedACPError("stale_branch_generation")

        expires_at = _compute_expires_at(new_meta, retention_days=linked_service.retention_days)
        await asyncio.to_thread(
            chacha_operation(independent=True)(repo.sync_acp_branch_projection),
            receipt.branch.run_id,
            receipt.branch.branch_id,
            acp_generation=created.generation,
            acp_history_revision=receipt.expected_history_revision,
            acp_latest_session_id=new_session_id,
            acp_root_session_id=root_session_id,
            acp_history_status="saved",
            acp_runtime_status="active",
            acp_active_receipt_id=receipt.receipt_id,
            acp_history_expires_at=expires_at,
            user_id=str(receipt.branch.user_id),
        )
        store.mark_completed(receipt.receipt_id, refs_reconciled=True)
        return {
            "status": "ready",
            "receipt_id": receipt.receipt_id,
            "run_id": receipt.branch.run_id,
            "branch_id": receipt.branch.branch_id,
            "session_id": new_session_id,
            "generation": created.generation,
            "history_revision": receipt.expected_history_revision,
        }
    finally:
        if owned_db is not None:
            try:
                if hasattr(owned_db, "release_context_connection"):
                    owned_db.release_context_connection()
                elif hasattr(owned_db, "close_connection"):
                    owned_db.close_connection()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                logger.debug("Restore worker DB cleanup skipped for {}.", type(owned_db).__name__)


async def _try_sync_after_reconcile(
    receipt: OperationReceipt,
    *,
    repository: ChatMacroRepository | None,
    linked_service: ACPLinkedSessionService,
    now_dt: datetime,
) -> None:
    owned_db = None
    repo = repository
    try:
        if repo is None:
            owned_db = await get_chacha_db_for_user_id(
                receipt.branch.user_id,
                client_id=f"chat-macro-reconcile-{receipt.branch.user_id}",
            )
            repo = chacha_operation(independent=True)(ChatMacroRepository)(owned_db)
            await asyncio.to_thread(chacha_operation(independent=True)(repo.ensure_ready))
        branch = await asyncio.to_thread(
            chacha_operation(independent=True)(repo.get_branch),
            receipt.branch.run_id,
            receipt.branch.branch_id,
        )
        if branch is not None:
            await asyncio.to_thread(
                chacha_operation(independent=True)(sync_branch_projection_from_acp),
                branch,
                user_id=receipt.branch.user_id,
                repository=repo,
                linked_store=linked_service.store,
                retention_days=linked_service.retention_days,
                now=now_dt,
            )
        if receipt.generation >= 1 and (
            receipt.not_created or (receipt.runtime_stopped and receipt.resources_destroyed)
        ):
            linked_service.store.mark_generation_refs_reconciled(receipt.branch, receipt.generation)
    except Exception as exc:  # noqa: BLE001 - owner/run deletion must not block stop-only cleanup
        logger.debug("Skipped macro branch projection sync after reconcile: {}", type(exc).__name__)
    finally:
        if owned_db is not None:
            try:
                if hasattr(owned_db, "release_context_connection"):
                    owned_db.release_context_connection()
                elif hasattr(owned_db, "close_connection"):
                    owned_db.close_connection()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                logger.debug("Reconcile worker DB cleanup skipped for {}.", type(owned_db).__name__)


async def handle_chat_macro_acp_reconcile_job(
    job: dict[str, Any],
    *,
    repository: ChatMacroRepository | None = None,
    linked_service: ACPLinkedSessionService | None = None,
    job_manager: Any | None = None,
    clock: Callable[[], datetime] | None = None,
    queue: str | None = None,
) -> dict[str, Any]:
    """Run bounded, durable, stop-only reconciliation for unresolved linked ACP receipts."""
    if linked_service is None:
        from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import (
            get_acp_linked_session_service,
        )

        linked_service = get_acp_linked_session_service()
    if linked_service is None:
        raise LinkedACPError("runtime_unavailable")

    jm = job_manager or JobManager()
    store = linked_service.store
    target_queue = queue or _default_queue()
    now_dt = (clock or _utcnow)()
    raw_payload = job.get("payload")
    if raw_payload is None:
        payload: dict[str, Any] = {}
    else:
        payload = _decode_job_payload(raw_payload)

    retry_count = int(job.get("retry_count") or 0)
    max_attempts = int(payload.get("max_attempts") or DEFAULT_MAX_RECONCILE_ATTEMPTS)
    if retry_count >= max(1, max_attempts):
        return {"reconciled": 0, "skipped_exhausted": True}

    receipt_id = payload.get("receipt_id")
    targets: list[OperationReceipt] = []
    if type(receipt_id) is str and receipt_id.strip():
        one = store.get_operation_by_id(receipt_id)
        if one is not None:
            targets.append(one)
    else:
        raw_batch = payload.get("batch_limit")
        batch_limit = min(int(raw_batch), MAX_RECONCILE_BATCH) if type(raw_batch) is int and raw_batch > 0 else MAX_RECONCILE_BATCH
        raw_stale = payload.get("stale_after_seconds")
        stale_after = int(raw_stale) if type(raw_stale) is int and raw_stale >= 0 else 60
        cutoff = _normalize_utc(now_dt) - timedelta(seconds=stale_after)
        targets = store.list_stale_operations(before=cutoff, limit=batch_limit)

    reconciled = 0
    in_progress = 0
    errors: list[str] = []
    for rcpt in targets:
        if rcpt.kind == "reopen" and rcpt.job_key is not None and rcpt.session_id is None and not rcpt.not_created:
            try:
                job_row = _lookup_restore_job(
                    jm,
                    job_key=rcpt.job_key,
                    owner_user_id=rcpt.branch.user_id,
                    queue=target_queue,
                )
            except Exception as exc:  # noqa: BLE001 - keep receipt for bounded retry
                errors.append(type(exc).__name__)
                continue
            if job_row is not None:
                try:
                    validate_restore_job(job_row, rcpt, expected_queue=target_queue)
                except LinkedACPError as exc:
                    store.mark_recovery_required(rcpt.receipt_id)
                    errors.append(exc.code)
                    continue
                if str(job_row.get("status") or "").strip().lower() not in _TERMINAL_JOB_STATUSES:
                    in_progress += 1
                    continue

        try:
            updated = await linked_service.reconcile(rcpt.receipt_id)
        except LinkedACPError as exc:
            errors.append(exc.code)
            continue
        except Exception as exc:  # noqa: BLE001 - bounded failure leaves recovery_required intact
            errors.append(type(exc).__name__)
            continue
        await _try_sync_after_reconcile(
            updated,
            repository=repository,
            linked_service=linked_service,
            now_dt=now_dt,
        )
        reconciled += 1

    return {
        "reconciled": reconciled,
        "in_progress": in_progress,
        "error_count": len(errors),
    }


__all__ = [
    "CHAT_MACRO_ACP_OPEN_JOB_TYPE",
    "CHAT_MACRO_ACP_RECONCILE_JOB_TYPE",
    "compute_reopen_input_fingerprint",
    "handle_chat_macro_acp_open_job",
    "handle_chat_macro_acp_reconcile_job",
    "is_restore_receipt_ready",
    "open_acp_branch",
    "project_branch_lifecycle",
    "restore_job_key",
    "sync_branch_projection_from_acp",
    "validate_restore_job",
]
