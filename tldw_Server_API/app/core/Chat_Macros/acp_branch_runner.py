"""ACP-backed branch prompt runner for Chat Macros using ACPLinkedSessionService."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import timedelta, timezone
from typing import Any, Literal

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    OperationReceipt,
    StopEvidence,
    can_release_runtime_slot,
)
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService

from .branch_runner import BranchExecutionContext, BranchPromptResult, RetryDisposition
from .context_snapshot import MacroContextSnapshot, redact_sensitive_text

_MAX_IDENTIFIER_LENGTH = 256
_PRELAUNCH_DEFINITE_CODES = frozenset(
    {
        "runtime_unavailable",
        "retention_capacity_exceeded",
        "runtime_capacity_exceeded",
        "history_not_restorable",
        "history_expired",
        "idempotency_input_conflict",
        "operation_not_found",
    }
)
_NON_RETRYABLE_CODES = frozenset(
    {
        "retention_capacity_exceeded",
        "runtime_capacity_exceeded",
        "history_not_restorable",
        "history_expired",
        "idempotency_input_conflict",
        "operation_not_found",
        "stale_branch_generation",
    }
)
_UNCERTAIN_PROMPT_CODES = frozenset(
    {
        "recovery_required",
        "owner_timeout",
        "owner_command_failed",
        "owner_command_cancelled",
        "inaccessible_owner",
        "stale_owner_epoch",
        "capture_integrity_error",
        "prompt_in_progress",
        "operation_in_progress",
        "cleanup_pending",
    }
)


def _bounded_stop_key(session_id: str, generation: int) -> str:
    raw = f"stop:{session_id}:g{generation}"
    if len(raw) <= _MAX_IDENTIFIER_LENGTH:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"stop:{digest}"


def _prompt_storage_key(session_id: str, generation: int, caller_key: str) -> str:
    encoded = json.dumps([session_id, generation, caller_key], ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return f"p:{hashlib.sha256(encoded).hexdigest()}"


def _extract_session_usage(child_meta: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(child_meta, dict):
        return {}
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = child_meta.get(key)
        if type(value) is int and value >= 0:
            usage[key] = value
    return usage


def _drain_detached_stop(task: asyncio.Task[StopEvidence]) -> None:
    try:
        task.result()
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - detached cleanup failure is persisted in DB
        logger.debug("Detached ACP stop task ended with {}", type(exc).__name__)


def _create_fingerprint(execution_context: BranchExecutionContext, kind: str) -> str:
    payload = {
        "op": kind,
        "source_cut": execution_context.source_cut.model_dump(mode="json"),
        "mode": "background",
        "retain_history": execution_context.retain_history,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ChatMacroACPBranchRunner:
    """Execute one macro branch in an isolated, verified-stop linked ACP child session."""

    def __init__(self, lifecycle: ACPLinkedSessionService) -> None:
        """Bind the runner to a shared ACPLinkedSessionService instance."""
        self._lifecycle = lifecycle

    def is_runtime_eligible(self) -> bool:
        """Return whether the backing lifecycle service meets reviewed runtime eligibility."""
        return self._lifecycle.is_runtime_eligible()

    def reconcile_branch_receipts(self, branch: BranchRef, generation: int) -> int:
        """Mark completed ACP receipts for one branch generation reconciled after ChaCha commit."""
        return self._lifecycle.store.mark_generation_refs_reconciled(branch, generation)

    def inspect_attempt_state(self, execution_context: BranchExecutionContext) -> BranchPromptResult | None:
        """Read durable ACP state for one attempt after timeout or cancellation."""
        store = self._lifecycle.store
        branch = execution_context.branch
        create_rcpt = store.get_operation(branch, execution_context.create_key, "create") or store.get_operation(
            branch, execution_context.create_key, "reopen"
        )
        if create_rcpt is None:
            return None
        session_id = create_rcpt.session_id
        generation = create_rcpt.generation
        stop_rcpt = (
            store.get_operation(branch, _bounded_stop_key(session_id, generation), "stop")
            if session_id is not None and generation >= 1
            else None
        )
        prompt_rcpt = (
            store.get_operation_for_session(
                branch.user_id,
                session_id,
                generation,
                _prompt_storage_key(session_id, generation, execution_context.prompt_key),
                "prompt",
            )
            if session_id is not None and generation >= 1
            else None
        )
        child_meta = store.get_linked_session(session_id) if session_id is not None else None
        fence = store.get_branch_fence(branch)

        if create_rcpt.not_created or (
            create_rcpt.runtime_state == "stopped" and create_rcpt.runtime_stopped and create_rcpt.resources_destroyed
        ):
            runtime_status: Literal["not_created", "creating", "active", "stopping", "stopped", "unknown"] = "stopped"
        elif (
            stop_rcpt is not None
            and stop_rcpt.runtime_state == "stopped"
            and stop_rcpt.runtime_stopped
            and stop_rcpt.resources_destroyed
        ):
            runtime_status = "stopped"
        elif (
            create_rcpt.state == "recovery_required"
            or (stop_rcpt is not None and stop_rcpt.state == "recovery_required")
            or (prompt_rcpt is not None and prompt_rcpt.state == "recovery_required")
        ):
            runtime_status = "unknown"
        elif stop_rcpt is not None and stop_rcpt.runtime_state == "stopping":
            runtime_status = "stopping"
        else:
            runtime_status = create_rcpt.runtime_state

        if child_meta is None:
            history_status: Literal["none", "saved", "expired", "unavailable"] = "none"
        elif child_meta.get("linked_history_status") == "expired":
            history_status = "expired"
        else:
            history_status = "unavailable"

        root_session_id = self._resolve_root_session_id(child_meta, fence, session_id)
        session_ref = session_id if (child_meta is not None and execution_context.retain_history) else None
        cleanup_receipt_id = (
            stop_rcpt.receipt_id
            if stop_rcpt is not None
            else (create_rcpt.receipt_id if (create_rcpt.not_created or runtime_status != "stopped") else None)
        )
        cleanup_error_code = (
            "recovery_required"
            if runtime_status != "stopped"
            else ("cleanup_pending" if (not execution_context.retain_history and child_meta is not None) else None)
        )
        return BranchPromptResult(
            status="failed",
            error_code="timeout",
            error_message="ACP branch execution did not complete before timeout.",
            usage=_extract_session_usage(child_meta),
            acp_child_session_id=session_ref,
            acp_root_session_id=root_session_id if session_ref is not None else None,
            acp_latest_session_id=session_ref,
            acp_generation=generation if generation >= 1 else None,
            acp_history_revision=create_rcpt.history_revision,
            acp_history_status=history_status,
            acp_runtime_status=runtime_status,
            acp_active_receipt_id=prompt_rcpt.receipt_id if prompt_rcpt is not None else create_rcpt.receipt_id,
            acp_cleanup_receipt_id=cleanup_receipt_id,
            cleanup_error_code=cleanup_error_code,
            retry_disposition="recovery_required",
        )

    async def run_branch(
        self,
        *,
        prompt: str,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        execution_context: BranchExecutionContext | None = None,
    ) -> BranchPromptResult:
        """Create, prompt, capture, and stop one owned linked ACP child session."""
        del snapshot, model_selection
        if execution_context is None or execution_context.strategy != "acp_fork":
            return BranchPromptResult(
                status="failed",
                error_code="acp_unavailable",
                error_message="Missing ACP branch execution context.",
                retry_disposition="non_retryable",
            )

        store = self._lifecycle.store
        branch = execution_context.branch
        fence = store.get_branch_fence(branch)
        expected_generation = int(fence["current_generation"]) if fence is not None else 0
        expected_revision = int(fence["history_revision"]) if fence is not None else 0
        kind = "create" if expected_generation == 0 else "reopen"
        create_fp = _create_fingerprint(execution_context, kind)

        try:
            claimed = store.claim_operation(
                branch,
                expected_generation,
                expected_revision,
                execution_context.create_key,
                kind,
                create_fp,
            )
        except LinkedACPError as exc:
            disposition: RetryDisposition = (
                "recovery_required"
                if exc.code in {"recovery_required", "cleanup_pending", "operation_in_progress"}
                else "non_retryable"
            )
            return BranchPromptResult(
                status="failed",
                error_code=exc.code,
                error_message=exc.code,
                acp_runtime_status="unknown" if disposition == "recovery_required" else "not_created",
                acp_history_status="none",
                retry_disposition=disposition,
            )

        try:
            create_rcpt = await self._lifecycle.create_child(
                branch.user_id,
                claimed.receipt_id,
                execution_context.source_cut,
                mode="background",
            )
        except asyncio.CancelledError:
            raise
        except LinkedACPError as exc:
            return self._handle_create_failure(claimed.receipt_id, exc.code, exc.code)
        except PermissionError as exc:
            return self._handle_create_failure(
                claimed.receipt_id,
                "permission_denied",
                redact_sensitive_text(str(exc) or "Permission denied."),
                definite_prelaunch=True,
            )
        except Exception as exc:  # noqa: BLE001 - ambiguous create never retries blindly
            return self._handle_create_failure(
                claimed.receipt_id,
                "owner_command_failed",
                redact_sensitive_text(str(exc) or type(exc).__name__),
            )

        if create_rcpt.not_created:
            return BranchPromptResult(
                status="failed",
                error_code="runtime_not_created",
                error_message="ACP child runtime was not created.",
                acp_generation=create_rcpt.generation,
                acp_history_status="none",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id=create_rcpt.receipt_id,
                retry_disposition="retryable_prelaunch",
            )

        if create_rcpt.session_id is None or create_rcpt.generation < 1:
            return BranchPromptResult(
                status="failed",
                error_code="owner_command_failed",
                error_message="ACP child creation returned an incomplete session binding.",
                acp_generation=create_rcpt.generation or None,
                acp_history_status="unavailable" if execution_context.retain_history else "none",
                acp_runtime_status="unknown",
                acp_active_receipt_id=create_rcpt.receipt_id,
                acp_cleanup_receipt_id=create_rcpt.receipt_id,
                cleanup_error_code="recovery_required",
                retry_disposition="recovery_required",
            )

        child_session_id = create_rcpt.session_id
        generation = create_rcpt.generation
        child_meta: dict[str, Any] | None = store.get_linked_session(child_session_id)
        prompt_rcpt: OperationReceipt | None = None
        captured_text = ""
        captured_usage: dict[str, int] = {}
        prompt_saved = False
        prompt_failed_code: str | None = None
        prompt_failed_message: str | None = None
        prompt_uncertain = False
        cancelled_exc: asyncio.CancelledError | None = None
        stop_evidence: StopEvidence | None = None
        stop_error_code: str | None = None
        stop_receipt_id: str | None = None
        purged = False

        try:
            prompt_rcpt = await self._lifecycle.prompt(
                branch.user_id,
                child_session_id,
                generation,
                execution_context.prompt_key,
                [{"role": "user", "content": prompt}],
            )
            child_meta = store.get_linked_session(child_session_id)
            captured_usage = _extract_session_usage(child_meta)
            if prompt_rcpt.state == "completed" and prompt_rcpt.turn_id is not None:
                assistant_text = store.get_linked_turn_assistant_text(
                    branch.user_id,
                    child_session_id,
                    prompt_rcpt.turn_id,
                )
                if (
                    assistant_text is not None
                    and assistant_text.strip()
                    and child_meta is not None
                    and child_meta.get("linked_history_status") == "saved"
                ):
                    captured_text = assistant_text
                    prompt_saved = True
                else:
                    prompt_failed_code = "capture_integrity_error"
                    prompt_failed_message = "ACP turn completed without verified saved assistant output."
                    prompt_uncertain = True
            else:
                prompt_failed_code = "recovery_required"
                prompt_failed_message = "ACP prompt outcome requires recovery."
                prompt_uncertain = True
        except asyncio.CancelledError as exc:
            cancelled_exc = exc
            prompt_failed_code = "cancelled"
            prompt_failed_message = "ACP branch prompt was cancelled."
            prompt_uncertain = True
        except TimeoutError:
            prompt_failed_code = "timeout"
            prompt_failed_message = "ACP branch prompt timed out."
            prompt_uncertain = True
        except LinkedACPError as exc:
            prompt_failed_code = exc.code
            prompt_failed_message = exc.code
            prompt_uncertain = exc.code in _UNCERTAIN_PROMPT_CODES
        except Exception as exc:  # noqa: BLE001 - unexpected prompt errors fail safely after teardown
            prompt_failed_code = "branch_failed"
            prompt_failed_message = redact_sensitive_text(str(exc) or type(exc).__name__)
            prompt_uncertain = True
        finally:
            child_meta = store.get_linked_session(child_session_id) or child_meta
            if not captured_usage:
                captured_usage = _extract_session_usage(child_meta)
            stop_reason = (
                "branch_cancelled"
                if cancelled_exc is not None
                else ("branch_complete" if prompt_saved else "branch_failed")
            )
            stop_op_id = _bounded_stop_key(child_session_id, generation)
            stop_task = asyncio.create_task(
                self._lifecycle.stop(
                    None,
                    child_session_id,
                    generation,
                    stop_op_id,
                    stop_reason,
                )
            )
            try:
                stop_evidence = await asyncio.shield(stop_task)
                stop_receipt_id = stop_evidence.operation_id
            except asyncio.CancelledError:
                stop_task.add_done_callback(_drain_detached_stop)
                stop_error_code = "recovery_required"
                stop_rcpt = store.get_operation(branch, stop_op_id, "stop")
                stop_receipt_id = stop_rcpt.receipt_id if stop_rcpt is not None else create_rcpt.receipt_id
            except Exception:  # noqa: BLE001 - preserve prompt outcome while flagging cleanup
                stop_error_code = "recovery_required"
                stop_rcpt = store.get_operation(branch, stop_op_id, "stop")
                stop_receipt_id = stop_rcpt.receipt_id if stop_rcpt is not None else create_rcpt.receipt_id

            stop_verified = stop_evidence is not None and can_release_runtime_slot(stop_evidence)
            if not stop_verified:
                stop_error_code = "recovery_required"
                if stop_receipt_id is None:
                    stop_rcpt = store.get_operation(branch, stop_op_id, "stop")
                    stop_receipt_id = stop_rcpt.receipt_id if stop_rcpt is not None else create_rcpt.receipt_id
            elif not execution_context.retain_history:
                self._mark_reconciled_quietly(create_rcpt.receipt_id)
                if stop_receipt_id is not None and stop_receipt_id != create_rcpt.receipt_id:
                    self._mark_reconciled_quietly(stop_receipt_id)
                if prompt_rcpt is not None and prompt_rcpt.state == "completed":
                    self._mark_reconciled_quietly(prompt_rcpt.receipt_id)
                purged = store.purge_temporary_branch_session(child_session_id)
                if not purged:
                    stop_error_code = "recovery_required" if prompt_uncertain else "cleanup_pending"

        if cancelled_exc is not None:
            raise cancelled_exc

        stop_verified = stop_evidence is not None and can_release_runtime_slot(stop_evidence)
        history_status = self._resolve_history_status(
            retain_history=execution_context.retain_history,
            prompt_saved=prompt_saved,
            purged=purged,
            error_code=prompt_failed_code,
        )
        runtime_status: Literal["stopped", "unknown"] = "stopped" if stop_verified else "unknown"
        history_expires_at = self._compute_expires_at(child_session_id) if history_status == "saved" else None
        keep_session_ref = execution_context.retain_history and not purged
        session_ref = child_session_id if keep_session_ref else None
        root_session_id = (
            self._resolve_root_session_id(child_meta, fence, child_session_id) if keep_session_ref else None
        )

        if prompt_saved:
            return BranchPromptResult(
                text=captured_text,
                status="completed",
                usage=captured_usage,
                acp_child_session_id=session_ref,
                acp_root_session_id=root_session_id,
                acp_latest_session_id=session_ref,
                acp_generation=generation,
                acp_history_revision=prompt_rcpt.history_revision if prompt_rcpt is not None else 0,
                acp_history_status=history_status,
                acp_runtime_status=runtime_status,
                acp_active_receipt_id=prompt_rcpt.receipt_id if prompt_rcpt is not None else create_rcpt.receipt_id,
                acp_cleanup_receipt_id=stop_receipt_id,
                acp_history_expires_at=history_expires_at,
                cleanup_error_code=stop_error_code,
            )

        if not stop_verified or prompt_uncertain:
            retry_disposition: RetryDisposition = "recovery_required"
        elif prompt_failed_code in _NON_RETRYABLE_CODES or prompt_failed_code == "permission_denied":
            retry_disposition = "non_retryable"
        else:
            retry_disposition = "retryable_after_stop"

        return BranchPromptResult(
            status="failed",
            error_code=prompt_failed_code or "branch_failed",
            error_message=prompt_failed_message or "ACP branch execution failed.",
            usage=captured_usage,
            acp_child_session_id=session_ref,
            acp_root_session_id=root_session_id,
            acp_latest_session_id=session_ref,
            acp_generation=generation,
            acp_history_revision=prompt_rcpt.history_revision if prompt_rcpt is not None else expected_revision,
            acp_history_status=history_status,
            acp_runtime_status=runtime_status,
            acp_active_receipt_id=prompt_rcpt.receipt_id if prompt_rcpt is not None else create_rcpt.receipt_id,
            acp_cleanup_receipt_id=stop_receipt_id,
            cleanup_error_code=stop_error_code,
            retry_disposition=retry_disposition,
        )

    def _handle_create_failure(
        self,
        receipt_id: str,
        error_code: str,
        error_message: str,
        *,
        definite_prelaunch: bool = False,
    ) -> BranchPromptResult:
        store = self._lifecycle.store
        latest = store.get_operation_by_id(receipt_id)
        if (
            latest is not None
            and not latest.not_created
            and latest.state == "pending"
            and latest.session_id is None
            and latest.owner_id is None
            and (definite_prelaunch or error_code in _PRELAUNCH_DEFINITE_CODES)
        ):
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
                latest = store.get_operation_by_id(receipt_id)
            except LinkedACPError:
                latest = store.get_operation_by_id(receipt_id)

        if latest is not None and latest.not_created:
            disposition: RetryDisposition = (
                "retryable_prelaunch" if error_code == "runtime_unavailable" else "non_retryable"
            )
            return BranchPromptResult(
                status="failed",
                error_code=error_code,
                error_message=error_message,
                acp_generation=latest.generation,
                acp_history_status="none",
                acp_runtime_status="stopped",
                acp_cleanup_receipt_id=receipt_id,
                retry_disposition=disposition,
            )

        return BranchPromptResult(
            status="failed",
            error_code=error_code,
            error_message=error_message,
            acp_generation=latest.generation if latest is not None else None,
            acp_history_status="none",
            acp_runtime_status="unknown",
            acp_active_receipt_id=receipt_id,
            acp_cleanup_receipt_id=receipt_id,
            cleanup_error_code="recovery_required",
            retry_disposition="recovery_required",
        )

    def _mark_reconciled_quietly(self, receipt_id: str) -> None:
        try:
            self._lifecycle.store.mark_refs_reconciled(receipt_id)
        except LinkedACPError:
            return

    def _compute_expires_at(self, session_id: str) -> str | None:
        retention_days = self._lifecycle.retention_days
        if retention_days < 0:
            return None
        meta = self._lifecycle.store.get_linked_session(session_id)
        if meta is None:
            return None
        anchor = parse_iso_utc(
            meta.get("linked_conversation_activity_at") or meta.get("last_activity_at") or meta.get("created_at")
        )
        if anchor is None:
            return None
        if anchor.tzinfo is None:
            anchor = anchor.replace(tzinfo=timezone.utc)
        return (anchor.astimezone(timezone.utc) + timedelta(days=retention_days)).isoformat()

    @staticmethod
    def _resolve_root_session_id(
        child_meta: dict[str, Any] | None,
        fence: dict[str, Any] | None,
        fallback_session_id: str | None,
    ) -> str | None:
        if isinstance(child_meta, dict) and child_meta.get("linked_root_session_id"):
            return str(child_meta["linked_root_session_id"])
        if isinstance(fence, dict) and fence.get("root_session_id"):
            return str(fence["root_session_id"])
        return fallback_session_id

    @staticmethod
    def _resolve_history_status(
        *,
        retain_history: bool,
        prompt_saved: bool,
        purged: bool,
        error_code: str | None,
    ) -> Literal["none", "saved", "expired", "unavailable"]:
        if prompt_saved and retain_history:
            return "saved"
        if not retain_history and purged:
            return "none"
        if error_code == "history_expired":
            return "expired"
        return "unavailable"


__all__ = ["ChatMacroACPBranchRunner"]
