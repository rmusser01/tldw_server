"""Governed Jobs-backed ACP branch restore, lifecycle projection, and reconciliation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Final, Literal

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
from tldw_Server_API.app.services.chacha_owner_sweep import sqlite_chacha_database_missing


class _UnsetType(Enum):
    UNSET = 0


_UNSET: Final = _UnsetType.UNSET

CHAT_MACROS_DOMAIN = "chat_macros"
CHAT_MACRO_ACP_OPEN_JOB_TYPE = "chat_macro_acp_open"
CHAT_MACRO_ACP_RECONCILE_JOB_TYPE = "chat_macro_acp_reconcile"
MAX_IDEMPOTENCY_KEY_LENGTH = 128
MAX_RECONCILE_BATCH = 50
DEFAULT_MAX_RECONCILE_ATTEMPTS = 3

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_VALID_HISTORY_STATUSES = frozenset({"none", "saved", "expired", "unavailable"})
_TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled", "quarantined", "dead_letter"})
_CAPACITY_REJECTION_MARKERS = ("quota", "concurrent job limit", "fair-share", "limit_exceeded")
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

_RG_LEASES_LOCK = threading.Lock()
_ACTIVE_RG_LEASES: dict[str, tuple[Any, str]] = {}

AuthorizerFn = Callable[[int, BranchRef, str | None, str], Awaitable[None]]
RGCheckerFn = Callable[[int, BranchRef], Awaitable[tuple[Any, str] | None] | tuple[Any, str] | None]


def register_rg_lease(job_key: str, governor: Any, handle_id: str) -> None:
    """Track an active in-process Resource Governor lease so the open worker releases it promptly."""
    if not job_key or governor is None or not handle_id:
        return
    with _RG_LEASES_LOCK:
        _ACTIVE_RG_LEASES[job_key] = (governor, handle_id)


async def release_rg_lease(job_key: str | None) -> None:
    """Release a tracked in-process Resource Governor lease if present."""
    if not job_key:
        return
    with _RG_LEASES_LOCK:
        entry = _ACTIVE_RG_LEASES.pop(job_key, None)
    if entry is None:
        return
    governor, handle_id = entry
    await _commit_rg_handle(governor, handle_id)


async def _commit_rg_handle(governor: Any, handle_id: str) -> None:
    try:
        await governor.commit(handle_id, actuals={})
    except Exception as exc:  # noqa: BLE001 - TTL remains as crash backstop
        logger.debug("open-acp RG lease release skipped: {}", type(exc).__name__)


def _default_queue() -> str:
    return (os.getenv("CHAT_MACROS_JOBS_QUEUE") or "default").strip() or "default"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_exact_non_negative_int(value: object, *, name: str) -> int:
    del name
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
    owner_ok = (
        raw_owner is not None
        and not isinstance(raw_owner, bool)
        and str(raw_owner) == str(receipt.branch.user_id)
    )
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
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import _linked_retention_anchor_raw

    raw = _linked_retention_anchor_raw(meta.get("linked_conversation_activity_at"), meta.get("created_at"))
    return raw if raw.strip() else None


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
    if any(
        op.kind in {"create", "reopen"} and op.state == "pending" and op.runtime_state == "creating"
        for op in curr_ops
    ):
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
    latest_session_missing: bool = False,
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
    if raw_status == "saved" and latest_session_missing:
        return "unavailable"
    if raw_status == "none":
        return "none"
    if raw_status == "saved":
        return "saved"
    if raw_status == "expired":
        return "expired"
    return "unavailable"


def _check_active_prompt_state(store: ACPLinkedStore, branch_ref: BranchRef, generation: int) -> None:
    if generation < 1:
        return
    gen_ops = store.list_branch_operations(branch_ref, generation=generation, limit=20)
    if any(op.kind == "prompt" and op.state == "recovery_required" for op in gen_ops):
        raise LinkedACPError("recovery_required")
    if any(op.kind == "prompt" and op.state == "pending" for op in gen_ops):
        raise LinkedACPError("prompt_in_progress")


def _assert_generation_safe_to_publish(
    store: ACPLinkedStore,
    branch_ref: BranchRef,
    generation: int,
    session_id: str,
) -> dict[str, Any]:
    gen_ops = store.list_branch_operations(branch_ref, generation=generation, limit=20)
    if any(op.state == "recovery_required" or op.runtime_state == "unknown" for op in gen_ops):
        raise LinkedACPError("recovery_required")
    if any(op.kind == "stop" for op in gen_ops):
        raise LinkedACPError("cleanup_pending")
    meta = store.get_linked_session(session_id)
    if meta is None or meta.get("status") != "active" or meta.get("linked_stop_intent_at") is not None:
        raise LinkedACPError("cleanup_pending")
    return meta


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
    if fence_gen > branch.acp_generation and any(
        op.generation == fence_gen and op.kind in {"create", "reopen"} and op.state == "pending"
        for op in ops
    ):
        # Keep the branch head on the last published session until the open worker CAS-publishes.
        return branch
    history_status = _derive_history_status(
        branch=branch,
        latest_meta=latest_meta,
        retention_days=retention_days,
        now=now_dt,
        latest_session_missing=bool(latest_sid and latest_meta is None),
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
    clear_cleanup_receipt = not stop_ops and fence_gen > branch.acp_generation
    cleanup_receipt_id = (
        stop_ops[0].receipt_id if stop_ops else (None if clear_cleanup_receipt else branch.acp_cleanup_receipt_id)
    )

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
        clear_cleanup_receipt_id=clear_cleanup_receipt,
        acp_history_expires_at=expires_at,
        user_id=str(user_id),
    )
    refreshed = repository.get_branch(branch.run_id, branch.branch_id) if updated else branch
    result_branch = refreshed if refreshed is not None else branch
    if (
        fence_gen >= 1
        and runtime_status == "stopped"
        and (
            updated
            or (
                result_branch.acp_generation == fence_gen
                and result_branch.acp_history_revision == fence_rev
                and result_branch.acp_runtime_status == "stopped"
            )
        )
    ):
        linked_store.mark_generation_refs_reconciled(branch_ref, fence_gen)
    return result_branch


def project_branch_lifecycle(
    branch: MacroBranchRecord,
    *,
    user_id: int,
    run_status: str,
    linked_store: ACPLinkedStore | None = None,
    retention_days: int = 30,
    max_context_bytes: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build sanitized lifecycle metadata for run detail without exposing handles or content."""
    now_dt = now or _utcnow()
    branch_ref = BranchRef(user_id=user_id, run_id=branch.run_id, branch_id=branch.branch_id)
    fence = linked_store.get_branch_fence(branch_ref) if linked_store is not None else None
    ops = linked_store.list_branch_operations(branch_ref, limit=20) if linked_store is not None else []
    fence_gen = int(fence["current_generation"]) if fence is not None else 0
    has_unpublished_pending_open = fence_gen > branch.acp_generation and any(
        op.generation == fence_gen and op.kind in {"create", "reopen"} and op.state == "pending"
        for op in ops
    )
    latest_sid = (
        branch.acp_latest_session_id
        if has_unpublished_pending_open
        else (
            str(fence["latest_session_id"])
            if fence is not None and fence.get("latest_session_id")
            else branch.acp_latest_session_id
        )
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
        latest_session_missing=bool(linked_store is not None and latest_sid and latest_meta is None),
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
    cleanup_receipt_id = (
        stop_ops[0].receipt_id
        if stop_ops
        else (None if generation > branch.acp_generation else branch.acp_cleanup_receipt_id)
    )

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
                max_context_bytes=max_context_bytes,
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
        "history_only"
        if lifecycle_state in {"saved", "active"} and branch.execution_strategy != "chat_native"
        else None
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
        stopped = store.mark_stop(
            receipt_id,
            StopEvidence(
                operation_id=receipt_id,
                runtime_stopped=False,
                resources_destroyed=False,
                not_created=True,
            ),
        )
        if stopped and latest.generation >= 1:
            store.mark_generation_refs_reconciled(latest.branch, latest.generation)
    except LinkedACPError:
        return


def _resolve_terminal_job_receipt(
    store: ACPLinkedStore,
    receipt_id: str,
    *,
    user_id: int,
    now_dt: datetime,
    retention_days: int,
) -> OperationReceipt:
    """Re-read receipt state after seeing a terminal job so completion races never corrupt live sessions."""
    latest = store.get_operation_by_id(receipt_id)
    if latest is None:
        raise LinkedACPError("operation_not_found")
    if (
        latest.not_created
        or latest.runtime_state == "stopped"
        or (latest.runtime_stopped and latest.resources_destroyed)
    ):
        raise LinkedACPError("operation_closed_refresh_required")
    if is_restore_receipt_ready(latest) and latest.session_id is not None:
        sess = store.get_linked_session(latest.session_id)
        if sess is None or sess.get("status") != "active" or sess.get("linked_stop_intent_at") is not None:
            raise LinkedACPError("operation_closed_refresh_required")
        _check_active_prompt_state(store, latest.branch, latest.generation)
        store.read_linked_messages(
            user_id,
            latest.session_id,
            now=now_dt,
            retention_days=retention_days,
            allow_unprompted_bootstrap=True,
        )
        return latest
    if latest.state == "pending":
        try:
            store.mark_recovery_required(latest.receipt_id)
        except LinkedACPError as exc:
            if exc.code == "invalid_operation_claim":
                reread = store.get_operation_by_id(latest.receipt_id)
                if reread is not None and (
                    reread.not_created
                    or reread.runtime_state == "stopped"
                    or (reread.runtime_stopped and reread.resources_destroyed)
                ):
                    raise LinkedACPError("operation_closed_refresh_required") from None
            raise
    raise LinkedACPError("recovery_required")


def _is_capacity_rejection_message(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _CAPACITY_REJECTION_MARKERS)


async def _admit_and_enqueue_receipt(
    *,
    store: ACPLinkedStore,
    job_manager: Any,
    receipt: OperationReceipt,
    queue: str,
    now_dt: datetime,
    retention_days: int,
    rg_lease: tuple[Any, str] | None = None,
) -> OperationReceipt:
    job_key = receipt.job_key or restore_job_key(receipt.receipt_id)
    store.bind_job_key(receipt.receipt_id, job_key)
    bound = store.get_operation_by_id(receipt.receipt_id)
    if bound is None:
        if rg_lease is not None:
            await _commit_rg_handle(*rg_lease)
        raise LinkedACPError("operation_not_found")

    try:
        existing_job = _lookup_restore_job(
            job_manager,
            job_key=job_key,
            owner_user_id=bound.branch.user_id,
            queue=queue,
        )
    except Exception:  # noqa: BLE001 - preserve pending identity when lookup is temporarily unavailable
        if rg_lease is not None:
            register_rg_lease(job_key, *rg_lease)
        return bound

    if existing_job is not None:
        try:
            validate_restore_job(existing_job, bound, expected_queue=queue)
        except LinkedACPError:
            if rg_lease is not None:
                await _commit_rg_handle(*rg_lease)
            store.mark_recovery_required(bound.receipt_id)
            raise
        status_str = str(existing_job.get("status") or "").strip().lower()
        if status_str in _TERMINAL_JOB_STATUSES:
            if rg_lease is not None:
                await _commit_rg_handle(*rg_lease)
            return _resolve_terminal_job_receipt(
                store,
                bound.receipt_id,
                user_id=bound.branch.user_id,
                now_dt=now_dt,
                retention_days=retention_days,
            )
        if rg_lease is not None:
            register_rg_lease(job_key, *rg_lease)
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
            if rg_lease is not None:
                register_rg_lease(job_key, *rg_lease)
            return bound
        if after_reject is not None:
            try:
                validate_restore_job(after_reject, bound, expected_queue=queue)
            except LinkedACPError:
                if rg_lease is not None:
                    await _commit_rg_handle(*rg_lease)
                store.mark_recovery_required(bound.receipt_id)
                raise
            if str(after_reject.get("status") or "").strip().lower() in _TERMINAL_JOB_STATUSES:
                if rg_lease is not None:
                    await _commit_rg_handle(*rg_lease)
                return _resolve_terminal_job_receipt(
                    store,
                    bound.receipt_id,
                    user_id=bound.branch.user_id,
                    now_dt=now_dt,
                    retention_days=retention_days,
                )
            if rg_lease is not None:
                register_rg_lease(job_key, *rg_lease)
            return bound
        if rg_lease is not None:
            await _commit_rg_handle(*rg_lease)
        _mark_unlaunched_not_created(store, bound.receipt_id)
        if _is_capacity_rejection_message(str(exc)):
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
            if rg_lease is not None:
                register_rg_lease(job_key, *rg_lease)
            return bound
        if recovered is not None:
            try:
                validate_restore_job(recovered, bound, expected_queue=queue)
            except LinkedACPError:
                if rg_lease is not None:
                    await _commit_rg_handle(*rg_lease)
                store.mark_recovery_required(bound.receipt_id)
                raise
            status_str = str(recovered.get("status") or "").strip().lower()
            if status_str in _TERMINAL_JOB_STATUSES:
                if rg_lease is not None:
                    await _commit_rg_handle(*rg_lease)
                return _resolve_terminal_job_receipt(
                    store,
                    bound.receipt_id,
                    user_id=bound.branch.user_id,
                    now_dt=now_dt,
                    retention_days=retention_days,
                )
        if rg_lease is not None:
            register_rg_lease(job_key, *rg_lease)
        return bound

    try:
        validate_restore_job(created_job, bound, expected_queue=queue)
    except LinkedACPError:
        if rg_lease is not None:
            await _commit_rg_handle(*rg_lease)
        store.mark_recovery_required(bound.receipt_id)
        raise
    if str(created_job.get("status") or "").strip().lower() in _TERMINAL_JOB_STATUSES:
        if rg_lease is not None:
            await _commit_rg_handle(*rg_lease)
        return _resolve_terminal_job_receipt(
            store,
            bound.receipt_id,
            user_id=bound.branch.user_id,
            now_dt=now_dt,
            retention_days=retention_days,
        )
    if rg_lease is not None:
        register_rg_lease(job_key, *rg_lease)
    return bound


def _close_owned_db(db: Any) -> None:
    if db is None:
        return
    try:
        if hasattr(db, "release_context_connection"):
            db.release_context_connection()
        elif hasattr(db, "close_connection"):
            db.close_connection()
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Restore DB cleanup skipped for {}.", type(db).__name__)


async def open_acp_branch(
    user_id: int,
    run_id: str,
    branch_id: str,
    expected_generation: int,
    expected_history_revision: int,
    key: str,
    *,
    repository: ChatMacroRepository | None = None,
    linked_service: ACPLinkedSessionService | None | _UnsetType = _UNSET,
    job_manager: Any | None = None,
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

    if isinstance(linked_service, _UnsetType):
        from tldw_Server_API.app.api.v1.endpoints.agent_client_protocol import (
            get_acp_linked_session_service,
        )

        resolved_service: ACPLinkedSessionService | None = get_acp_linked_session_service()
    else:
        resolved_service = linked_service
    if resolved_service is None:
        raise LinkedACPError("runtime_unavailable")
    resolved_jm = job_manager if job_manager is not None else JobManager()
    if resolved_jm is None:
        raise LinkedACPError("runtime_unavailable")

    now_dt = (clock or _utcnow)()
    store = resolved_service.store
    effective_retention = resolved_service.retention_days if retention_days is None else retention_days
    effective_max_ctx = resolved_service.max_context_bytes if max_context_bytes is None else max_context_bytes
    target_queue = queue or _default_queue()
    auth_fn = authorizer or resolved_service._authorizer

    owned_db = None
    repo = repository
    rg_lease: tuple[Any, str] | None = None
    rg_lease_handed_off = False
    try:
        if repo is None:
            if validated_user_id < 1 or await asyncio.to_thread(sqlite_chacha_database_missing, validated_user_id):
                raise LinkedACPError("branch_not_found")
            owned_db = await get_chacha_db_for_user_id(
                validated_user_id,
                client_id=f"chat-macro-open-{validated_user_id}",
            )
            repo = chacha_operation(independent=True)(ChatMacroRepository)(owned_db)
            await asyncio.to_thread(chacha_operation(independent=True)(repo.ensure_ready))

        run = await asyncio.to_thread(chacha_operation(independent=True)(repo.get_run), run_id)
        branch = await asyncio.to_thread(
            chacha_operation(independent=True)(repo.get_branch),
            run_id,
            branch_id,
        )
        if run is None or branch is None or str(run.user_id) != str(validated_user_id):
            raise LinkedACPError("branch_not_found")

        branch_ref = BranchRef(user_id=validated_user_id, run_id=run_id, branch_id=branch_id)
        fence = store.get_branch_fence(branch_ref)
        auth_session_id = (
            str(fence["latest_session_id"])
            if fence is not None and fence.get("latest_session_id")
            else branch.acp_latest_session_id
        )
        # Authorize BEFORE any ChaChaNotes projection write.
        await auth_fn(validated_user_id, branch_ref, auth_session_id, "reopen")

        branch = await asyncio.to_thread(
            chacha_operation(independent=True)(sync_branch_projection_from_acp),
            branch,
            user_id=validated_user_id,
            repository=repo,
            linked_store=store,
            retention_days=effective_retention,
            now=now_dt,
        )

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
                _check_active_prompt_state(store, branch_ref, existing.generation)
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
                        resolved_jm,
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
                        return _resolve_terminal_job_receipt(
                            store,
                            existing.receipt_id,
                            user_id=validated_user_id,
                            now_dt=now_dt,
                            retention_days=effective_retention,
                        )
                    return existing
                if existing.state == "recovery_required":
                    raise LinkedACPError("recovery_required")
                return existing
            if existing.state == "recovery_required":
                raise LinkedACPError("recovery_required")
            if rg_checker is not None:
                checked = rg_checker(validated_user_id, branch_ref)
                if asyncio.iscoroutine(checked):
                    checked = await checked
                if isinstance(checked, tuple) and len(checked) == 2:
                    rg_lease = checked
            rg_lease_handed_off = True
            return await _admit_and_enqueue_receipt(
                store=store,
                job_manager=resolved_jm,
                receipt=existing,
                queue=target_queue,
                now_dt=now_dt,
                retention_days=effective_retention,
                rg_lease=rg_lease,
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

        latest_sid = (
            str(fence["latest_session_id"])
            if (fence is not None and fence.get("latest_session_id"))
            else branch.acp_latest_session_id
        )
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
            _check_active_prompt_state(store, branch_ref, current_gen)
            store.read_linked_messages(
                validated_user_id,
                latest_sid,
                now=now_dt,
                retention_days=effective_retention,
                allow_unprompted_bootstrap=True,
            )
            gen_ops = store.list_branch_operations(branch_ref, generation=current_gen, limit=20)
            active_rcpt = next(
                (
                    op
                    for op in gen_ops
                    if op.kind in {"create", "reopen"}
                    and op.session_id == latest_sid
                    and op.runtime_state == "active"
                ),
                None,
            )
            if active_rcpt is None and fence is not None and fence.get("active_receipt_id"):
                candidate = store.get_operation_by_id(str(fence["active_receipt_id"]))
                if (
                    candidate is not None
                    and candidate.generation == current_gen
                    and candidate.kind in {"create", "reopen"}
                    and candidate.session_id == latest_sid
                    and candidate.runtime_state == "active"
                ):
                    active_rcpt = candidate
            if active_rcpt is not None:
                return active_rcpt

        # Verify latest retained source cut before reserving capacity or claiming a new generation.
        store.capture_source_cut(
            validated_user_id,
            latest_sid,
            now=now_dt,
            retention_days=effective_retention,
            max_context_bytes=effective_max_ctx,
        )

        # Reserve jobs RG lease ONLY for genuinely new creations (after replay & convergence).
        if rg_checker is not None:
            checked = rg_checker(validated_user_id, branch_ref)
            if asyncio.iscoroutine(checked):
                checked = await checked
            if isinstance(checked, tuple) and len(checked) == 2:
                rg_lease = checked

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

        rg_lease_handed_off = True
        return await _admit_and_enqueue_receipt(
            store=store,
            job_manager=resolved_jm,
            receipt=claimed,
            queue=target_queue,
            now_dt=now_dt,
            retention_days=effective_retention,
            rg_lease=rg_lease,
        )
    except BaseException:
        if rg_lease is not None and not rg_lease_handed_off:
            await _commit_rg_handle(*rg_lease)
        raise
    finally:
        _close_owned_db(owned_db)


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
    rg_key = receipt.job_key or restore_job_key(receipt.receipt_id)

    owned_db = None
    repo = repository
    now_dt = (clock or _utcnow)()
    auth_fn = authorizer or linked_service._authorizer
    try:
        if receipt.not_created or (receipt.runtime_stopped and receipt.resources_destroyed):
            return {"status": "stopped", "receipt_id": receipt.receipt_id, "generation": receipt.generation}

        if repo is None:
            if await asyncio.to_thread(sqlite_chacha_database_missing, receipt.branch.user_id):
                _mark_unlaunched_not_created(store, receipt.receipt_id)
                raise LinkedACPError("branch_not_found")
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

        if receipt.session_id is not None:
            _assert_generation_safe_to_publish(store, receipt.branch, receipt.generation, receipt.session_id)
            if receipt.runtime_state != "active":
                raise LinkedACPError("recovery_required")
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
            if created.not_created and created.generation >= 1:
                store.mark_generation_refs_reconciled(created.branch, created.generation)
            return {"status": "not_created", "receipt_id": created.receipt_id, "generation": created.generation}

        new_session_id = created.session_id
        # Verify no concurrent stop intent or recovery state before publishing head.
        new_meta = _assert_generation_safe_to_publish(store, receipt.branch, created.generation, new_session_id)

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

        root_session_id = (
            str(new_meta["linked_root_session_id"])
            if new_meta.get("linked_root_session_id")
            else (branch.acp_root_session_id or new_session_id)
        )
        expires_at = _compute_expires_at(new_meta, retention_days=linked_service.retention_days)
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
            acp_history_status="saved",
            acp_runtime_status="active",
            acp_history_expires_at=expires_at,
            clear_cleanup_receipt_id=True,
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
        # Active reopen stays refs_reconciled=False until verified stop is projected.
        store.mark_completed(receipt.receipt_id, refs_reconciled=False)
        # Reconcile the superseded prior generation now that ChaChaNotes moved to the new head.
        if receipt.expected_generation >= 1:
            store.mark_generation_refs_reconciled(receipt.branch, receipt.expected_generation)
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
        await release_rg_lease(rg_key)
        _close_owned_db(owned_db)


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
            if await asyncio.to_thread(sqlite_chacha_database_missing, receipt.branch.user_id):
                return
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
        _close_owned_db(owned_db)


async def _reconcile_stopped_generation(
    branch_ref: BranchRef,
    generation: int,
    *,
    repository: ChatMacroRepository | None,
    linked_service: ACPLinkedSessionService,
    now_dt: datetime,
) -> None:
    owned_db = None
    repo = repository
    try:
        if repo is None:
            if await asyncio.to_thread(sqlite_chacha_database_missing, branch_ref.user_id):
                linked_service.store.mark_generation_refs_reconciled(branch_ref, generation)
                return
            owned_db = await get_chacha_db_for_user_id(
                branch_ref.user_id,
                client_id=f"chat-macro-reconcile-{branch_ref.user_id}",
            )
            repo = chacha_operation(independent=True)(ChatMacroRepository)(owned_db)
            await asyncio.to_thread(chacha_operation(independent=True)(repo.ensure_ready))
        branch = await asyncio.to_thread(
            chacha_operation(independent=True)(repo.get_branch),
            branch_ref.run_id,
            branch_ref.branch_id,
        )
        if branch is not None:
            await asyncio.to_thread(
                chacha_operation(independent=True)(sync_branch_projection_from_acp),
                branch,
                user_id=branch_ref.user_id,
                repository=repo,
                linked_store=linked_service.store,
                retention_days=linked_service.retention_days,
                now=now_dt,
            )
        linked_service.store.mark_generation_refs_reconciled(branch_ref, generation)
    except Exception as exc:  # noqa: BLE001 - retry transient ChaChaNotes errors before reconciling refs
        logger.warning("Skipped branch sync for stopped generation reconcile: {}", type(exc).__name__)
    finally:
        _close_owned_db(owned_db)


def _is_receipt_older_than(rcpt: OperationReceipt, cutoff: datetime) -> bool:
    if not rcpt.updated_at:
        return True
    updated_dt = parse_iso_utc(rcpt.updated_at)
    if updated_dt is None:
        return True
    return updated_dt <= _normalize_utc(cutoff)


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
    payload: dict[str, Any] = {} if raw_payload is None else _decode_job_payload(raw_payload)

    raw_max_attempts = payload.get("max_attempts")
    max_attempts = (
        int(raw_max_attempts)
        if type(raw_max_attempts) is int and raw_max_attempts >= 1
        else DEFAULT_MAX_RECONCILE_ATTEMPTS
    )
    raw_stale = payload.get("stale_after_seconds")
    stale_after = int(raw_stale) if type(raw_stale) is int and raw_stale >= 0 else 60
    cutoff = _normalize_utc(now_dt) - timedelta(seconds=stale_after)

    raw_batch = payload.get("batch_limit")
    batch_limit = (
        min(int(raw_batch), MAX_RECONCILE_BATCH)
        if type(raw_batch) is int and raw_batch > 0
        else MAX_RECONCILE_BATCH
    )

    receipt_id = payload.get("receipt_id")
    single_target = type(receipt_id) is str and bool(receipt_id.strip())
    targets: list[OperationReceipt] = []
    if single_target:
        one = store.get_operation_by_id(str(receipt_id))
        if one is not None:
            if one.state == "completed":
                if one.runtime_state == "stopped" and (
                    one.not_created or (one.runtime_stopped and one.resources_destroyed)
                ):
                    await _try_sync_after_reconcile(
                        one,
                        repository=repository,
                        linked_service=linked_service,
                        now_dt=now_dt,
                    )
                    return {"reconciled": 1, "in_progress": 0, "exhausted": 0, "error_count": 0}
                return {"reconciled": 0, "in_progress": 0, "exhausted": 0, "error_count": 0}
            if one.reconcile_attempts >= max_attempts:
                return {"reconciled": 0, "in_progress": 0, "exhausted": 1, "error_count": 0}
            targets.append(one)
    else:
        targets = store.list_stale_operations(
            before=cutoff,
            limit=batch_limit,
            max_attempts=max_attempts,
        )

    reconciled = 0
    in_progress = 0
    exhausted = 0
    errors: list[str] = []
    retry_error_code: str | None = None

    for rcpt in targets:
        if rcpt.kind == "reopen" and rcpt.state == "pending" and not rcpt.not_created:
            if rcpt.job_key is not None:
                try:
                    job_row = _lookup_restore_job(
                        jm,
                        job_key=rcpt.job_key,
                        owner_user_id=rcpt.branch.user_id,
                        queue=target_queue,
                    )
                except Exception as exc:  # noqa: BLE001 - keep receipt for bounded retry
                    err_code = type(exc).__name__
                    errors.append(err_code)
                    recorded = store.record_reconcile_attempt(rcpt.receipt_id, error_code=err_code, now=now_dt)
                    if recorded.reconcile_attempts >= max_attempts:
                        exhausted += 1
                    else:
                        retry_error_code = retry_error_code or "recovery_required"
                    continue
                if job_row is not None:
                    try:
                        validate_restore_job(job_row, rcpt, expected_queue=target_queue)
                    except LinkedACPError as exc:
                        store.mark_recovery_required(rcpt.receipt_id)
                        store.record_reconcile_attempt(rcpt.receipt_id, error_code=exc.code, now=now_dt)
                        errors.append(exc.code)
                        exhausted += 1
                        continue
                    if str(job_row.get("status") or "").strip().lower() not in _TERMINAL_JOB_STATUSES:
                        in_progress += 1
                        continue
                elif rcpt.state == "pending" and not _is_receipt_older_than(rcpt, cutoff):
                    # Do not race an in-flight create_job whose DB commit may not be visible yet.
                    in_progress += 1
                    continue
            elif rcpt.state == "pending" and not _is_receipt_older_than(rcpt, cutoff):
                # Do not race an in-flight claim before bind_job_key completes.
                in_progress += 1
                continue

        try:
            updated = await linked_service.reconcile(rcpt.receipt_id)
        except LinkedACPError as exc:
            errors.append(exc.code)
            recorded = store.record_reconcile_attempt(rcpt.receipt_id, error_code=exc.code, now=now_dt)
            if recorded.reconcile_attempts >= max_attempts:
                exhausted += 1
            else:
                retry_error_code = retry_error_code or exc.code
            continue
        except Exception as exc:  # noqa: BLE001 - bounded failure leaves recovery_required intact
            err_code = type(exc).__name__
            errors.append(err_code)
            recorded = store.record_reconcile_attempt(rcpt.receipt_id, error_code=err_code, now=now_dt)
            if recorded.reconcile_attempts >= max_attempts:
                exhausted += 1
            else:
                retry_error_code = retry_error_code or "recovery_required"
            continue

        await _try_sync_after_reconcile(
            updated,
            repository=repository,
            linked_service=linked_service,
            now_dt=now_dt,
        )
        is_settled = updated.not_created or (updated.runtime_stopped and updated.resources_destroyed)
        if not is_settled and updated.state in {"pending", "recovery_required"}:
            recorded = store.record_reconcile_attempt(
                updated.receipt_id,
                error_code="recovery_required",
                now=now_dt,
            )
            if recorded.reconcile_attempts >= max_attempts:
                exhausted += 1
            else:
                retry_error_code = retry_error_code or "recovery_required"
        else:
            reconciled += 1

    if not single_target:
        for branch_ref, gen in store.list_unreconciled_stopped_generations(limit=max(1, batch_limit)):
            await _reconcile_stopped_generation(
                branch_ref,
                gen,
                repository=repository,
                linked_service=linked_service,
                now_dt=now_dt,
            )

    if single_target and retry_error_code is not None and exhausted == 0:
        raise LinkedACPError(retry_error_code)

    return {
        "reconciled": reconciled,
        "in_progress": in_progress,
        "exhausted": exhausted,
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
    "register_rg_lease",
    "release_rg_lease",
    "restore_job_key",
    "sync_branch_projection_from_acp",
    "validate_restore_job",
]
