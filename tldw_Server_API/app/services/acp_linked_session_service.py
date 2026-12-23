"""Shared idempotent lifecycle service for linked ACP execution, capture, and verified teardown."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal, Protocol, TypeGuard

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_capture import OrderedTurnCapture
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    OperationReceipt,
    SourceCut,
    StopEvidence,
    canonical_messages_bytes,
    canonical_prompt_fingerprint,
    compute_source_cut_fingerprint,
    normalize_linked_prompt,
    replay_or_conflict,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    is_macro_runtime_eligible,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore

_MAX_IDENTIFIER_LENGTH = 256
_TURN_ENVELOPE_OVERHEAD_BYTES = 64
_FORBIDDEN_EVENT_KEYS = frozenset(
    {
        "tool_call",
        "tool_calls",
        "tool_result",
        "tool_use",
        "image",
        "audio",
        "resource",
        "resource_link",
    }
)
_SUPPORTED_STOP_STATUSES = frozenset({"cancelled", "interrupted"})
_STOP_ONLY_PREFIX = "stop-only:"

__all__ = [
    "ACPLinkedSessionService",
    "canonical_prompt_fingerprint",
    "check_linked_content_access",
    "compute_source_cut_fingerprint",
    "resolve_linked_retention_seconds",
    "try_stop_expired_linked_session",
]


class _OwnerRequestClient(Protocol):
    async def request(self, command: OwnerCommand) -> dict[str, object]: ...


def _is_exact_int(value: object) -> TypeGuard[int]:
    return type(value) is int


def _validate_idempotency_key(value: object) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or len(value) > _MAX_IDENTIFIER_LENGTH
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise LinkedACPError("invalid_operation_claim")
    return value


def _validate_identifier(value: object) -> str:
    if type(value) is not str or not value.strip() or len(value) > _MAX_IDENTIFIER_LENGTH:
        raise LinkedACPError("invalid_operation_claim")
    return value


def _validate_user_id(value: object) -> int:
    if not _is_exact_int(value) or value < 0 or value > (1 << 63) - 1:
        raise LinkedACPError("invalid_operation_claim")
    return value


def _validate_generation(value: object) -> int:
    if not _is_exact_int(value) or value < 1 or value > (1 << 63) - 1:
        raise LinkedACPError("invalid_operation_claim")
    return value


def _bounded_key(prefix: str, *parts: object) -> str:
    raw = f"{prefix}:{':'.join(str(part) for part in parts)}"
    if len(raw) <= _MAX_IDENTIFIER_LENGTH:
        return raw
    encoded = json.dumps([prefix, *[str(part) for part in parts]], ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _normalize_operation_id(value: object) -> str:
    if type(value) is not str or not value.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise LinkedACPError("invalid_operation_claim")
    if len(value) <= _MAX_IDENTIFIER_LENGTH:
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    prefix = "stop" if value.startswith("stop:") else "op"
    return f"{prefix}:{digest}"


def _prompt_storage_key(session_id: str, generation: int, caller_key: str) -> str:
    encoded = json.dumps([session_id, generation, caller_key], ensure_ascii=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return f"p:{hashlib.sha256(encoded).hexdigest()}"


def _default_delegation_issuer(
    *,
    scope: Literal["owner", "stop_only"],
    user_id: int | None,
    session_id: str,
    generation: int,
    method: str,
    operation_id: str,
) -> str:
    if scope == "stop_only":
        return f"{_STOP_ONLY_PREFIX}{session_id}:g{generation}:{method}:{operation_id}"
    return f"owner:{user_id}:{session_id}:g{generation}:{method}:{operation_id}"


def _extract_usage(raw_usage: object) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    raw_prompt = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0))
    raw_completion = raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0))
    prompt_tokens = raw_prompt if _is_exact_int(raw_prompt) and raw_prompt >= 0 else 0
    completion_tokens = raw_completion if _is_exact_int(raw_completion) and raw_completion >= 0 else 0
    raw_total = raw_usage.get("total_tokens", prompt_tokens + completion_tokens)
    total_tokens = raw_total if _is_exact_int(raw_total) and raw_total >= 0 else prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _stop_fingerprint(session_id: str, generation: int) -> str:
    payload = json.dumps(
        {"session_id": session_id, "generation": generation, "op": "stop"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ACPLinkedSessionService:
    """Coordinate fenced linked ACP creation, prompt capture, bootstrap, stop, and reconciliation."""

    def __init__(
        self,
        store: ACPLinkedStore,
        runtime: _OwnerRequestClient,
        authorizer: Callable[[int, BranchRef, str | None, str], Awaitable[None]],
        clock: Callable[[], datetime],
        limits: LinkedCapacityLimits | None,
        *,
        profile_provider: Callable[[], Any] | None = None,
        policy_builder: Callable[[int, BranchRef, str, str], Any] | None = None,
        delegation_issuer: Callable[..., Any] | None = None,
        retention_days: int = 30,
        max_turn_bytes: int = 65536,
        max_context_bytes: int | None = None,
        default_owner_id: str = "owner-1",
    ) -> None:
        if limits is not None and not isinstance(limits, LinkedCapacityLimits):
            raise ValueError("limits must be a LinkedCapacityLimits instance")
        if not _is_exact_int(retention_days):
            raise ValueError("retention_days must be an exact integer")
        if not _is_exact_int(max_turn_bytes) or max_turn_bytes < 1:
            raise ValueError("max_turn_bytes must be a positive exact integer")
        if max_context_bytes is not None and (not _is_exact_int(max_context_bytes) or max_context_bytes < 1):
            raise ValueError("max_context_bytes must be a positive exact integer")
        self._store = store
        self._runtime = runtime
        self._authorizer = authorizer
        self._clock = clock
        self._limits = limits
        self._profile_provider = profile_provider
        self._policy_builder = policy_builder
        self._delegation_issuer = delegation_issuer
        self._retention_days = retention_days
        self._max_turn_bytes = max_turn_bytes
        self._max_context_bytes = max_context_bytes
        self._default_owner_id = _validate_identifier(default_owner_id)

    @property
    def store(self) -> ACPLinkedStore:
        """Expose the backing durable store for fenced reads and branch reconciliation."""
        return self._store

    @property
    def retention_days(self) -> int:
        """Return the configured ACP history retention window in days."""
        return self._retention_days

    @property
    def max_context_bytes(self) -> int | None:
        """Return the configured maximum restorable context size in bytes, if any."""
        return self._max_context_bytes

    def is_runtime_eligible(self) -> bool:
        """Synchronously report whether limits and reviewed runtime profile allow background ACP."""
        if self._limits is None or self._profile_provider is None:
            return False
        try:
            measured = self._profile_provider()
        except Exception:  # noqa: BLE001 - fail closed when profile probe fails
            return False
        if inspect.isawaitable(measured):
            if hasattr(measured, "close"):
                measured.close()
            return False
        if not isinstance(measured, tuple) or len(measured) != 2:
            return False
        profile, actual_fingerprint = measured
        return is_macro_runtime_eligible(profile, actual_fingerprint)

    def _require_limits(self) -> LinkedCapacityLimits:
        if self._limits is None:
            raise LinkedACPError("runtime_unavailable")
        return self._limits

    async def _issue_delegation(
        self,
        *,
        scope: Literal["owner", "stop_only"],
        user_id: int | None,
        session_id: str,
        generation: int,
        method: str,
        operation_id: str,
    ) -> str:
        if scope == "owner" and user_id is None:
            raise LinkedACPError("invalid_operation_claim")
        issuer = self._delegation_issuer or _default_delegation_issuer
        token = issuer(
            scope=scope,
            user_id=user_id,
            session_id=session_id,
            generation=generation,
            method=method,
            operation_id=operation_id,
        )
        if inspect.isawaitable(token):
            token = await token
        if type(token) is not str or not token.strip() or len(token) > 8192:
            raise LinkedACPError("invalid_owner_command")
        if scope == "owner" and token.startswith(_STOP_ONLY_PREFIX):
            raise LinkedACPError("invalid_owner_command")
        if scope == "stop_only" and self._delegation_issuer is None and not token.startswith(_STOP_ONLY_PREFIX):
            raise LinkedACPError("invalid_owner_command")
        return token

    async def _verify_profile(self) -> None:
        if self._profile_provider is None:
            raise LinkedACPError("runtime_unavailable")
        measured = self._profile_provider()
        if inspect.isawaitable(measured):
            measured = await measured
        if not isinstance(measured, tuple) or len(measured) != 2:
            raise LinkedACPError("runtime_unavailable")
        profile, actual_fingerprint = measured
        if not is_macro_runtime_eligible(profile, actual_fingerprint):
            raise LinkedACPError("runtime_unavailable")

    async def _build_policy(
        self,
        user_id: int,
        branch: BranchRef,
        session_id: str,
        action: str,
    ) -> dict[str, Any] | None:
        if self._policy_builder is None:
            return None
        built = self._policy_builder(user_id, branch, session_id, action)
        if inspect.isawaitable(built):
            built = await built
        if built is None:
            return None
        if not isinstance(built, dict):
            raise LinkedACPError("runtime_unavailable")
        return built

    def bind_to_session_store(self, session_store: Any) -> None:
        """Register verified stop-only teardown onto ACPSessionStore maintenance paths."""

        async def _stop_handler(session_id: str, reason: str) -> StopEvidence:
            linked = self._store.get_linked_session(session_id)
            if linked is None or linked.get("linked_generation") is None:
                raise LinkedACPError("operation_not_found")
            generation = int(linked["linked_generation"])
            op_id = _bounded_key("stop", session_id, f"g{generation}")
            return await self.stop(None, session_id, generation, op_id, reason)

        session_store.set_linked_stop_handler(_stop_handler)

    async def create_child(
        self,
        user_id: int,
        receipt_id: str,
        source_cut: SourceCut,
        *,
        mode: Literal["background", "interactive"] = "background",
    ) -> OperationReceipt:
        """Consume a claimed create/reopen receipt, copy source prefix, and launch one owner runtime."""
        validated_user_id = _validate_user_id(user_id)
        validated_receipt_id = _validate_identifier(receipt_id)
        if not isinstance(source_cut, SourceCut):
            raise LinkedACPError("invalid_operation_claim")
        if mode not in {"background", "interactive"}:
            raise LinkedACPError("invalid_operation_claim")

        rcpt = self._store.get_operation_by_id(validated_receipt_id)
        if rcpt is None or rcpt.branch.user_id != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if rcpt.kind not in {"create", "reopen"}:
            raise LinkedACPError("invalid_operation_claim")

        await self._authorizer(validated_user_id, rcpt.branch, source_cut.session_id, f"create:{mode}")

        # Replay already-bound or terminal receipts without allocating a second runtime or slot.
        if (
            rcpt.session_id is not None
            or rcpt.state == "completed"
            or rcpt.runtime_state in {"active", "stopping", "stopped"}
        ):
            return rcpt
        if rcpt.state == "recovery_required":
            raise LinkedACPError("recovery_required")

        limits = self._require_limits()
        await self._verify_profile()
        policy = await self._build_policy(validated_user_id, rcpt.branch, source_cut.session_id, f"create:{mode}")

        prefix_bytes = self._store.measure_source_prefix(
            source_cut=source_cut,
            user_id=validated_user_id,
            now=self._clock(),
            retention_days=self._retention_days,
            max_context_bytes=self._max_context_bytes,
        )
        # Reserve both the create receipt and its paired teardown stop receipt.
        self._store.reserve_capacity(
            rcpt.receipt_id,
            prefix_bytes + self._max_turn_bytes,
            1,
            2,
            1,
            limits,
        )

        new_session_id = f"acp-linked-{uuid.uuid4().hex}"
        self._store.copy_linked_prefix_session(
            source_cut=source_cut,
            new_session_id=new_session_id,
            branch=rcpt.branch,
            generation=rcpt.generation,
            mode=mode,
            now=self._clock(),
            retention_days=self._retention_days,
            max_context_bytes=self._max_context_bytes,
            policy_summary=policy,
        )

        try:
            delegation = await self._issue_delegation(
                scope="owner",
                user_id=validated_user_id,
                session_id=new_session_id,
                generation=rcpt.generation,
                method="create",
                operation_id=rcpt.receipt_id,
            )
            params: dict[str, Any] = {
                "mode": mode,
                "run_id": rcpt.branch.run_id,
                "branch_id": rcpt.branch.branch_id,
                "source_session_id": source_cut.session_id,
                "source_message_index": source_cut.message_index,
                "source_fingerprint": source_cut.fingerprint,
                "needs_bootstrap": True,
            }
            if policy is not None:
                params["policy"] = policy
            command = OwnerCommand(
                owner_id=self._default_owner_id,
                session_id=new_session_id,
                generation=rcpt.generation,
                epoch=1,
                operation_id=rcpt.receipt_id,
                method="create",
                params=params,
                delegation=delegation,
            )
        except BaseException:
            self._store.delete_unlaunched_linked_copy(new_session_id, rcpt.branch, rcpt.generation)
            raise

        try:
            response = await self._runtime.request(command)
        except asyncio.CancelledError:
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise
        except LinkedACPError as exc:
            if getattr(exc, "not_created", False) is True:
                self._store.delete_unlaunched_linked_copy(new_session_id, rcpt.branch, rcpt.generation)
                self._store.mark_stop(
                    rcpt.receipt_id,
                    StopEvidence(
                        operation_id=rcpt.receipt_id,
                        runtime_stopped=False,
                        resources_destroyed=False,
                        not_created=True,
                    ),
                )
            else:
                self._store.mark_recovery_required(rcpt.receipt_id)
            raise
        except Exception:  # noqa: BLE001 - Preserve recovery_required on any ambiguous create failure.
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise LinkedACPError("owner_command_failed") from None

        if not isinstance(response, dict):
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise LinkedACPError("owner_command_failed")

        cleanup_handle = response.get("cleanup_handle")
        if type(cleanup_handle) is str and cleanup_handle.strip() and len(cleanup_handle) <= _MAX_IDENTIFIER_LENGTH:
            self._store.set_cleanup_handle(rcpt.receipt_id, cleanup_handle)

        if response.get("not_created") is True and response.get("created") is not True:
            self._store.delete_unlaunched_linked_copy(new_session_id, rcpt.branch, rcpt.generation)
            self._store.mark_stop(
                rcpt.receipt_id,
                StopEvidence(
                    operation_id=rcpt.receipt_id,
                    runtime_stopped=False,
                    resources_destroyed=False,
                    not_created=True,
                ),
            )
            updated = self._store.get_operation_by_id(rcpt.receipt_id)
            if updated is None:
                raise LinkedACPError("operation_not_found")
            return updated

        if response.get("created") is not True:
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise LinkedACPError("owner_command_failed")

        returned_sid = response.get("session_id")
        if returned_sid is not None and returned_sid != new_session_id:
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise LinkedACPError("owner_command_failed")

        raw_owner_id = response.get("owner_id", command.owner_id)
        raw_epoch = response.get("epoch", command.epoch)
        if type(raw_owner_id) is not str or not raw_owner_id.strip() or not _is_exact_int(raw_epoch) or raw_epoch < 1:
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise LinkedACPError("owner_command_failed")

        self._store.record_runtime(rcpt.receipt_id, new_session_id, raw_owner_id, raw_epoch)

        # Recheck retention window before publishing a freshly created restored runtime.
        if self._retention_days >= 0:
            try:
                self._store.read_linked_messages(
                    validated_user_id,
                    new_session_id,
                    now=self._clock(),
                    retention_days=self._retention_days,
                    allow_unprompted_bootstrap=True,
                )
            except LinkedACPError as exc:
                if exc.code == "history_expired":
                    await self.stop(
                        None,
                        new_session_id,
                        rcpt.generation,
                        _bounded_key("stop", new_session_id, f"g{rcpt.generation}"),
                        "history_expired",
                    )
                raise

        updated = self._store.get_operation_by_id(rcpt.receipt_id)
        if updated is None:
            raise LinkedACPError("operation_not_found")
        return updated

    async def prompt(
        self,
        user_id: int,
        session_id: str,
        generation: int,
        key: str,
        prompt: list[dict[str, str]],
    ) -> OperationReceipt:
        """Execute or replay one serialized, idempotent turn for a linked ACP session."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        validated_key = _validate_idempotency_key(key)
        storage_key = _prompt_storage_key(validated_session_id, validated_generation, validated_key)
        normalized_prompt = normalize_linked_prompt(prompt)
        fingerprint = canonical_prompt_fingerprint(normalized_prompt)
        prompt_bytes = canonical_messages_bytes(normalized_prompt)
        reserved_turn_bytes = prompt_bytes + self._max_turn_bytes + _TURN_ENVELOPE_OVERHEAD_BYTES

        sess = self._store.get_linked_session(validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if int(sess["linked_generation"] or 0) != validated_generation:
            raise LinkedACPError("stale_branch_generation")

        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "prompt")

        # Replay before new admission, including after a completed claim has released or budget exhausted.
        existing = self._store.get_operation_for_session(
            validated_user_id,
            validated_session_id,
            validated_generation,
            storage_key,
            "prompt",
        )
        if existing is not None:
            return replay_or_conflict(
                existing,
                input_fingerprint=fingerprint,
                expected_generation=validated_generation,
                expected_history_revision=existing.expected_history_revision,
            )

        if sess.get("linked_stop_intent_at") is not None or sess.get("status") != "active":
            raise LinkedACPError("cleanup_pending")

        quota_error = self._store.check_linked_token_quota(validated_session_id)
        if quota_error is not None:
            if quota_error.get("code") == "budget_exhausted":
                raise LinkedACPError("cleanup_pending")
            raise LinkedACPError("runtime_capacity_exceeded")

        limits = self._require_limits()
        fence = self._store.get_branch_fence(branch)
        if fence is None:
            raise LinkedACPError("invalid_operation_claim")
        current_rev = int(fence["history_revision"])

        try:
            rcpt, is_new = self._store.claim_operation_with_status(
                branch,
                validated_generation,
                current_rev,
                storage_key,
                "prompt",
                fingerprint,
            )
        except LinkedACPError as exc:
            if exc.code == "idempotency_input_conflict":
                raced = self._store.get_operation_for_session(
                    validated_user_id,
                    validated_session_id,
                    validated_generation,
                    storage_key,
                    "prompt",
                )
                if raced is not None:
                    return replay_or_conflict(
                        raced,
                        input_fingerprint=fingerprint,
                        expected_generation=validated_generation,
                        expected_history_revision=raced.expected_history_revision,
                    )
            raise

        if not is_new:
            if rcpt.session_id != validated_session_id or rcpt.generation != validated_generation:
                raise LinkedACPError("idempotency_input_conflict")
            return rcpt

        # Claim acquired; reserve prompt+turn bytes, check bootstrap, and build OwnerCommand before record_runtime.
        needs_bootstrap = False
        bound_owner_id: str | None = None
        bound_epoch: int | None = None
        command: OwnerCommand | None = None
        try:
            self._store.reserve_capacity(rcpt.receipt_id, reserved_turn_bytes, 0, 1, 0, limits)
            sess_now = self._store.get_linked_session(validated_session_id)
            if sess_now is None or sess_now.get("linked_stop_intent_at") is not None or sess_now.get("status") != "active":
                raise LinkedACPError("cleanup_pending")

            quota_now = self._store.check_linked_token_quota(validated_session_id)
            if quota_now is not None:
                if quota_now.get("code") == "budget_exhausted":
                    raise LinkedACPError("cleanup_pending")
                raise LinkedACPError("runtime_capacity_exceeded")

            bootstrap_messages: list[dict[str, str]] | None = None
            needs_bootstrap = bool(sess_now.get("needs_bootstrap"))
            if needs_bootstrap:
                await self._build_policy(validated_user_id, branch, validated_session_id, "bootstrap")
                try:
                    bootstrap_messages = self._store.read_linked_messages(
                        validated_user_id,
                        validated_session_id,
                        now=self._clock(),
                        retention_days=self._retention_days,
                        allow_unprompted_bootstrap=True,
                        exclude_receipt_id=rcpt.receipt_id,
                    )
                except LinkedACPError as exc:
                    if exc.code == "history_expired":
                        self._store.delete_undispatched_prompt_receipt(rcpt.receipt_id)
                        await self.stop(
                            None,
                            validated_session_id,
                            validated_generation,
                            _bounded_key("stop", validated_session_id, f"g{validated_generation}"),
                            "history_expired",
                        )
                    raise

            binding = self._store.get_linked_runtime_binding(validated_session_id, validated_generation)
            if binding is None or binding["owner_id"] is None or binding["epoch"] is None:
                raise LinkedACPError("runtime_unavailable")
            bound_owner_id = str(binding["owner_id"])
            bound_epoch = int(binding["epoch"])

            delegation = await self._issue_delegation(
                scope="owner",
                user_id=validated_user_id,
                session_id=validated_session_id,
                generation=validated_generation,
                method="prompt",
                operation_id=rcpt.receipt_id,
            )
            params: dict[str, Any] = {
                "turn_id": rcpt.turn_id,
                "prompt": normalized_prompt,
            }
            if bootstrap_messages is not None:
                params["bootstrap_messages"] = bootstrap_messages
            command = OwnerCommand(
                owner_id=bound_owner_id,
                session_id=validated_session_id,
                generation=validated_generation,
                epoch=bound_epoch,
                operation_id=rcpt.receipt_id,
                method="prompt",
                params=params,
                delegation=delegation,
            )
        except BaseException:
            self._store.delete_undispatched_prompt_receipt(rcpt.receipt_id)
            raise

        self._store.record_runtime(rcpt.receipt_id, validated_session_id, bound_owner_id, bound_epoch)

        try:
            response = await self._runtime.request(command)
        except asyncio.CancelledError:
            self._store.mark_recovery_required(rcpt.receipt_id)
            raise
        except Exception:  # noqa: BLE001 - Unknown dispatch outcome must never retry in place.
            return self._store.mark_recovery_required(rcpt.receipt_id)

        final_rcpt = await self._finalize_prompt_capture(
            rcpt=rcpt,
            session_id=validated_session_id,
            generation=validated_generation,
            bound_epoch=bound_epoch,
            normalized_prompt=normalized_prompt,
            needs_bootstrap=needs_bootstrap,
            reserved_turn_bytes=reserved_turn_bytes,
            response=response,
        )
        if final_rcpt.state == "completed" and self._store.check_linked_budget_and_mark_stop(validated_session_id):
            await self.stop(
                None,
                validated_session_id,
                validated_generation,
                _bounded_key("stop", validated_session_id, f"g{validated_generation}"),
                "budget_exhausted",
            )
        return final_rcpt

    async def _finalize_prompt_capture(
        self,
        *,
        rcpt: OperationReceipt,
        session_id: str,
        generation: int,
        bound_epoch: int,
        normalized_prompt: list[dict[str, str]],
        needs_bootstrap: bool,
        reserved_turn_bytes: int,
        response: object,
    ) -> OperationReceipt:
        if rcpt.turn_id is None:
            raise LinkedACPError("invalid_operation_claim")
        if not isinstance(response, dict):
            self._store.record_linked_turn(
                receipt_id=rcpt.receipt_id,
                session_id=session_id,
                turn_id=rcpt.turn_id,
                user_messages=normalized_prompt,
                assistant_text=None,
                now=self._clock(),
                history_status="unavailable",
                clear_bootstrap=False,
                complete_receipt=False,
            )
            return self._store.mark_recovery_required(rcpt.receipt_id)

        status_value = response.get("status")
        usage = _extract_usage(response.get("usage"))
        raw_start = response.get("start_sequence")
        if raw_start is not None and (not _is_exact_int(raw_start) or raw_start < 1):
            self._store.record_linked_turn(
                receipt_id=rcpt.receipt_id,
                session_id=session_id,
                turn_id=rcpt.turn_id,
                user_messages=normalized_prompt,
                assistant_text=None,
                now=self._clock(),
                history_status="unavailable",
                clear_bootstrap=False,
                complete_receipt=False,
                usage=usage,
            )
            return self._store.mark_recovery_required(rcpt.receipt_id)
        start_seq = raw_start if _is_exact_int(raw_start) else 1
        capture = OrderedTurnCapture(self._max_turn_bytes, epoch=bound_epoch, start_sequence=start_seq)
        overflowed = False

        try:
            events = response.get("events")
            barrier_sequence = response.get("barrier_sequence")
            if not isinstance(events, list) or not _is_exact_int(barrier_sequence):
                raise LinkedACPError("capture_integrity_error")
            if response.get("late_events") or response.get("ambiguous_events"):
                raise LinkedACPError("capture_integrity_error")
            for event in events:
                if not isinstance(event, dict):
                    raise LinkedACPError("capture_integrity_error")
                if _FORBIDDEN_EVENT_KEYS.intersection(event.keys()):
                    raise LinkedACPError("capture_integrity_error")
                if "type" in event and event["type"] != "text":
                    raise LinkedACPError("capture_integrity_error")
                ev_epoch = event.get("epoch")
                ev_seq = event.get("sequence")
                ev_text = event.get("text")
                if not (_is_exact_int(ev_epoch) and _is_exact_int(ev_seq) and type(ev_text) is str):
                    raise LinkedACPError("capture_integrity_error")
                capture.accept((ev_epoch, ev_seq), ev_text)

            if status_value in _SUPPORTED_STOP_STATUSES:
                cleanly_drained = False
                assistant_text: str | None = None
                try:
                    drained = capture.finish(barrier_sequence)
                    assistant_text = drained or None
                    cleanly_drained = True
                except LinkedACPError:
                    assistant_text = capture.partial_text or None
                can_complete = cleanly_drained and not needs_bootstrap
                updated = self._store.record_linked_turn(
                    receipt_id=rcpt.receipt_id,
                    session_id=session_id,
                    turn_id=rcpt.turn_id,
                    user_messages=normalized_prompt,
                    assistant_text=assistant_text,
                    now=self._clock(),
                    history_status="unavailable",
                    clear_bootstrap=False,
                    complete_receipt=can_complete,
                    usage=usage,
                )
                return updated if can_complete else self._store.mark_recovery_required(rcpt.receipt_id)

            if status_value != "completed":
                raise LinkedACPError("capture_integrity_error")

            completed_text = capture.finish(barrier_sequence)
            if not completed_text.strip():
                raise LinkedACPError("capture_integrity_error")
            turn_bytes = canonical_messages_bytes(
                [*normalized_prompt, {"role": "assistant", "content": completed_text}]
            )
            if turn_bytes > reserved_turn_bytes:
                overflowed = True
                raise LinkedACPError("capture_integrity_error")
            return self._store.record_linked_turn(
                receipt_id=rcpt.receipt_id,
                session_id=session_id,
                turn_id=rcpt.turn_id,
                user_messages=normalized_prompt,
                assistant_text=completed_text,
                now=self._clock(),
                history_status="saved",
                clear_bootstrap=needs_bootstrap,
                complete_receipt=True,
                usage=usage,
            )
        except LinkedACPError as exc:
            if exc.code != "capture_integrity_error":
                raise
            partial = capture.partial_text or None
            self._store.record_linked_turn(
                receipt_id=rcpt.receipt_id,
                session_id=session_id,
                turn_id=rcpt.turn_id,
                user_messages=normalized_prompt,
                assistant_text=partial,
                now=self._clock(),
                history_status="unavailable",
                clear_bootstrap=False,
                complete_receipt=False,
                usage=usage,
            )
            if overflowed or capture.overflowed:
                self._store.mark_capture_overflow(rcpt.receipt_id, session_id)
                updated = self._store.mark_recovery_required(rcpt.receipt_id)
                await self.stop(
                    None,
                    session_id,
                    generation,
                    _bounded_key("stop", session_id, f"g{generation}"),
                    "capture_overflow",
                )
                return updated
            return self._store.mark_recovery_required(rcpt.receipt_id)

    async def stop(
        self,
        user_id: int | None,
        session_id: str,
        generation: int,
        operation_id: str,
        reason: str,
    ) -> StopEvidence:
        """Record stop intent first and require positive owner teardown proof before releasing slots."""
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        stop_key = _normalize_operation_id(operation_id)
        validated_reason = _validate_identifier(reason)

        sess = self._store.get_linked_session(validated_session_id)
        op_rcpt = self._store.get_operation_by_id(stop_key)
        if sess is None:
            if op_rcpt is None:
                raise LinkedACPError("operation_not_found")
            if op_rcpt.generation != validated_generation:
                raise LinkedACPError("stale_branch_generation")
            branch = op_rcpt.branch
        else:
            if int(sess["linked_generation"] or 0) != validated_generation:
                raise LinkedACPError("stale_branch_generation")
            branch = BranchRef(
                user_id=int(sess["user_id"]),
                run_id=str(sess["linked_run_id"]),
                branch_id=str(sess["linked_branch_id"]),
            )

        if user_id is not None:
            validated_user_id = _validate_user_id(user_id)
            if validated_user_id != branch.user_id:
                raise LinkedACPError("operation_not_found")
            await self._authorizer(validated_user_id, branch, validated_session_id, "stop")

        if sess is not None:
            self._store.record_stop_intent(validated_session_id, validated_reason, now=self._clock())

        if (
            op_rcpt is not None
            and op_rcpt.branch == branch
            and op_rcpt.generation == validated_generation
            and op_rcpt.kind in {"create", "reopen", "stop"}
        ):
            target_rcpt = op_rcpt
        else:
            existing_stop = self._store.get_operation(branch, stop_key, "stop")
            if existing_stop is not None and existing_stop.generation == validated_generation:
                target_rcpt = existing_stop
            else:
                fence = self._store.get_branch_fence(branch)
                if fence is None:
                    raise LinkedACPError("operation_not_found")
                target_rcpt = self._store.claim_operation(
                    branch,
                    validated_generation,
                    int(fence["history_revision"]),
                    stop_key,
                    "stop",
                    _stop_fingerprint(validated_session_id, validated_generation),
                )

        if (
            target_rcpt.state == "completed"
            and target_rcpt.runtime_state == "stopped"
            and (target_rcpt.not_created or (target_rcpt.runtime_stopped and target_rcpt.resources_destroyed))
        ):
            return StopEvidence(
                operation_id=target_rcpt.receipt_id,
                runtime_stopped=target_rcpt.runtime_stopped,
                resources_destroyed=target_rcpt.resources_destroyed,
                not_created=target_rcpt.not_created,
            )

        binding = self._store.get_linked_runtime_binding(validated_session_id, validated_generation)
        owner_id = (binding["owner_id"] if binding else None) or target_rcpt.owner_id
        epoch = (binding["epoch"] if binding else None) or target_rcpt.epoch
        cleanup_handle = (binding["cleanup_handle"] if binding else None) or target_rcpt.cleanup_handle

        if owner_id is None or epoch is None:
            evidence = StopEvidence(
                operation_id=target_rcpt.receipt_id,
                runtime_stopped=False,
                resources_destroyed=False,
                not_created=False,
            )
            self._store.mark_stop(target_rcpt.receipt_id, evidence)
            return evidence

        if self._store.has_inflight_prompt(branch, validated_generation):
            cancel_delegation = await self._issue_delegation(
                scope="stop_only",
                user_id=None,
                session_id=validated_session_id,
                generation=validated_generation,
                method="cancel",
                operation_id=target_rcpt.receipt_id,
            )
            cancel_cmd = OwnerCommand(
                owner_id=owner_id,
                session_id=validated_session_id,
                generation=validated_generation,
                epoch=int(epoch),
                operation_id=target_rcpt.receipt_id,
                method="cancel",
                params={"reason": validated_reason},
                delegation=cancel_delegation,
            )
            try:
                await self._runtime.request(cancel_cmd)
            except Exception as exc:  # noqa: BLE001 - Proceed to close even if cancel fails or times out.
                logger.debug("Linked session cancel before close failed ({})", type(exc).__name__)

        close_delegation = await self._issue_delegation(
            scope="stop_only",
            user_id=None,
            session_id=validated_session_id,
            generation=validated_generation,
            method="close",
            operation_id=target_rcpt.receipt_id,
        )
        close_params: dict[str, Any] = {"reason": validated_reason}
        if cleanup_handle is not None:
            close_params["cleanup_handle"] = cleanup_handle
        close_cmd = OwnerCommand(
            owner_id=owner_id,
            session_id=validated_session_id,
            generation=validated_generation,
            epoch=int(epoch),
            operation_id=target_rcpt.receipt_id,
            method="close",
            params=close_params,
            delegation=close_delegation,
        )

        runtime_stopped = False
        resources_destroyed = False
        not_created = False
        try:
            response = await self._runtime.request(close_cmd)
            if isinstance(response, dict):
                runtime_stopped = response.get("runtime_stopped") is True
                resources_destroyed = response.get("resources_destroyed") is True
                if (
                    response.get("not_created") is True
                    and sess is None
                    and target_rcpt.session_id is None
                    and not runtime_stopped
                    and not resources_destroyed
                ):
                    not_created = True
        except Exception as exc:  # noqa: BLE001 - Failed or ambiguous close never releases runtime capacity.
            logger.debug("Linked session close failed ({})", type(exc).__name__)
            runtime_stopped = False
            resources_destroyed = False
            not_created = False

        evidence = StopEvidence(
            operation_id=target_rcpt.receipt_id,
            runtime_stopped=runtime_stopped,
            resources_destroyed=resources_destroyed,
            not_created=not_created,
        )
        self._store.mark_stop(target_rcpt.receipt_id, evidence, owner_id=owner_id, epoch=int(epoch))
        return evidence

    async def get_prompt_receipt(
        self,
        user_id: int,
        session_id: str,
        generation: int,
        key: str,
    ) -> OperationReceipt | None:
        """Return an owner-authorized prompt receipt without dispatching or rebinding."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        validated_key = _validate_idempotency_key(key)
        storage_key = _prompt_storage_key(validated_session_id, validated_generation, validated_key)

        sess = await asyncio.to_thread(self._store.get_linked_session, validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if int(sess["linked_generation"] or 0) != validated_generation:
            raise LinkedACPError("stale_branch_generation")

        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "read_receipt")
        return await asyncio.to_thread(
            self._store.get_operation_for_session,
            validated_user_id,
            validated_session_id,
            validated_generation,
            storage_key,
            "prompt",
        )

    async def reconcile(self, operation_id: str) -> OperationReceipt:
        """Reconcile an unresolved operation receipt via stop-only owner lookup."""
        validated_op_id = _validate_identifier(operation_id)
        rcpt = self._store.get_operation_by_id(validated_op_id)
        if rcpt is None:
            raise LinkedACPError("operation_not_found")

        if rcpt.kind == "prompt":
            if rcpt.state == "completed":
                return rcpt
            return self._store.mark_recovery_required(rcpt.receipt_id)

        if (
            rcpt.state == "completed"
            and rcpt.runtime_state == "stopped"
            and (rcpt.not_created or (rcpt.runtime_stopped and rcpt.resources_destroyed))
        ):
            return rcpt
        if rcpt.state == "completed" and rcpt.kind in {"create", "reopen"} and rcpt.runtime_state == "active":
            active_sess = self._store.get_linked_session(rcpt.session_id) if rcpt.session_id else None
            if active_sess is not None and active_sess.get("linked_stop_intent_at") is None:
                return rcpt

        candidate_session_id = rcpt.session_id or (
            self._store.get_seeded_linked_session_id(
                rcpt.branch.user_id,
                rcpt.branch.run_id,
                rcpt.branch.branch_id,
                rcpt.generation,
            )
            if rcpt.generation >= 1
            else None
        )
        target_session_id = candidate_session_id or rcpt.receipt_id
        binding = (
            self._store.get_linked_runtime_binding(candidate_session_id, rcpt.generation)
            if candidate_session_id is not None and rcpt.generation >= 1
            else None
        )
        owner_id = (binding["owner_id"] if binding else None) or rcpt.owner_id
        epoch = (binding["epoch"] if binding else None) or rcpt.epoch
        cleanup_handle = (binding["cleanup_handle"] if binding else None) or rcpt.cleanup_handle
        lookup_owner = owner_id or self._default_owner_id
        lookup_epoch = int(epoch) if epoch is not None else 1

        delegation = await self._issue_delegation(
            scope="stop_only",
            user_id=None,
            session_id=target_session_id,
            generation=max(1, rcpt.generation),
            method="lookup",
            operation_id=rcpt.receipt_id,
        )
        lookup_params: dict[str, Any] = {"receipt_id": rcpt.receipt_id}
        if cleanup_handle is not None:
            lookup_params["cleanup_handle"] = cleanup_handle
        command = OwnerCommand(
            owner_id=lookup_owner,
            session_id=target_session_id,
            generation=max(1, rcpt.generation),
            epoch=lookup_epoch,
            operation_id=rcpt.receipt_id,
            method="lookup",
            params=lookup_params,
            delegation=delegation,
        )

        try:
            response = await self._runtime.request(command)
        except Exception as exc:  # noqa: BLE001 - Ambiguous lookup retains recovery_required and held capacity.
            logger.debug("Linked session reconcile lookup failed ({})", type(exc).__name__)
            return self._store.mark_recovery_required(rcpt.receipt_id)

        if isinstance(response, dict):
            if (
                response.get("not_created") is True
                and response.get("exists") is not True
                and rcpt.kind in {"create", "reopen"}
                and rcpt.session_id is None
            ):
                if candidate_session_id is not None:
                    self._store.delete_uncreated_recovery_linked_copy(rcpt.receipt_id, candidate_session_id)
                self._store.mark_stop(
                    rcpt.receipt_id,
                    StopEvidence(
                        operation_id=rcpt.receipt_id,
                        runtime_stopped=False,
                        resources_destroyed=False,
                        not_created=True,
                    ),
                )
            elif response.get("exists") is True and candidate_session_id is not None:
                newly_bound = rcpt.session_id is None and rcpt.kind in {"create", "reopen"}
                raw_owner = response.get("owner_id")
                raw_epoch = response.get("epoch")
                resolved_owner_id = (
                    raw_owner
                    if type(raw_owner) is str and raw_owner.strip() and len(raw_owner) <= _MAX_IDENTIFIER_LENGTH
                    else lookup_owner
                )
                resolved_epoch = raw_epoch if _is_exact_int(raw_epoch) and raw_epoch >= 1 else lookup_epoch
                if newly_bound:
                    self._store.bind_recovered_runtime(
                        rcpt.receipt_id,
                        candidate_session_id,
                        resolved_owner_id,
                        resolved_epoch,
                    )
                    stop_owner_id: str | None = resolved_owner_id
                    stop_epoch: int | None = resolved_epoch
                else:
                    stop_owner_id = owner_id
                    stop_epoch = epoch

                if response.get("runtime_stopped") is True and response.get("resources_destroyed") is True:
                    self._store.mark_stop(
                        rcpt.receipt_id,
                        StopEvidence(
                            operation_id=rcpt.receipt_id,
                            runtime_stopped=True,
                            resources_destroyed=True,
                            not_created=False,
                        ),
                        owner_id=stop_owner_id,
                        epoch=stop_epoch,
                    )
                elif response.get("closed") is not True:
                    sess = self._store.get_linked_session(candidate_session_id)
                    if (
                        newly_bound
                        or rcpt.kind == "stop"
                        or rcpt.state in {"pending", "recovery_required"}
                        or (sess is not None and sess.get("linked_stop_intent_at") is not None)
                    ):
                        await self.stop(None, candidate_session_id, rcpt.generation, rcpt.receipt_id, "reconcile_stop")
                    else:
                        return self._store.mark_recovery_required(rcpt.receipt_id)
                else:
                    return self._store.mark_recovery_required(rcpt.receipt_id)
            elif response.get("runtime_stopped") is True and response.get("resources_destroyed") is True:
                self._store.mark_stop(
                    rcpt.receipt_id,
                    StopEvidence(
                        operation_id=rcpt.receipt_id,
                        runtime_stopped=True,
                        resources_destroyed=True,
                        not_created=False,
                    ),
                    owner_id=owner_id,
                    epoch=epoch,
                )
            else:
                return self._store.mark_recovery_required(rcpt.receipt_id)
        else:
            return self._store.mark_recovery_required(rcpt.receipt_id)

        updated = self._store.get_operation_by_id(rcpt.receipt_id)
        if updated is None:
            raise LinkedACPError("operation_not_found")
        return updated

    async def reconcile_session(self, user_id: int, session_id: str, generation: int) -> OperationReceipt:
        """Authorize the owner and reconcile the preferred unresolved receipt for one session generation."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        sess = self._store.get_linked_session(validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if int(sess["linked_generation"] or 0) != validated_generation:
            raise LinkedACPError("stale_branch_generation")
        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "reconcile")
        op_id = self._store.get_session_reconcile_receipt_id(validated_session_id, validated_generation)
        if op_id is None:
            raise LinkedACPError("operation_not_found")
        return await self.reconcile(op_id)

    async def assert_linked_content_access(self, user_id: int, session_id: str) -> None:
        """Enforce owner, current scope, and transactional expiry checks before reading linked content."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        retention_seconds = self._retention_days * 86400 if self._retention_days >= 0 else -1
        sess = await asyncio.to_thread(self._store.get_linked_session, validated_session_id)
        if sess is not None:
            if int(sess["user_id"]) != validated_user_id:
                raise LinkedACPError("session_not_found")
            branch = BranchRef(
                user_id=validated_user_id,
                run_id=str(sess["linked_run_id"]),
                branch_id=str(sess["linked_branch_id"]),
            )
            await self._authorizer(validated_user_id, branch, validated_session_id, "read")
        elif await asyncio.to_thread(self._store.has_macro_origin, validated_session_id):
            owner_id = await asyncio.to_thread(self._store.get_session_owner_id, validated_session_id)
            if owner_id is None or int(owner_id) != validated_user_id:
                raise LinkedACPError("session_not_found")
            origin_branch = await asyncio.to_thread(self._store.resolve_macro_origin_branch, validated_session_id)
            if origin_branch is None or origin_branch.user_id != validated_user_id:
                raise PermissionError("permission_denied")
            await self._authorizer(validated_user_id, origin_branch, validated_session_id, "read")
        await asyncio.to_thread(
            self._store.read_authorized_history,
            validated_user_id,
            validated_session_id,
            self._clock(),
            retention_seconds,
        )

    def assert_generic_fork_supported(self, session_id: str) -> None:
        """Deny generic ACP forks for macro-linked sessions before copy or runtime allocation."""
        if self._store.has_macro_origin(session_id):
            raise LinkedACPError("linked_session_fork_unsupported")

    async def read_linked_history(self, user_id: int, session_id: str) -> list[dict[str, str]]:
        """Return restorable text history only after current owner authorization and expiry checks."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        sess = self._store.get_linked_session(validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "read_history")
        return self._store.read_linked_messages(
            validated_user_id,
            validated_session_id,
            now=self._clock(),
            retention_days=self._retention_days,
        )

    async def cancel(
        self,
        user_id: int,
        session_id: str,
        generation: int,
        reason: str = "user_cancel",
    ) -> StopEvidence:
        """Authorize the owner and drive verified cancel + teardown for one linked session."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        validated_reason = _validate_identifier(reason)

        sess = self._store.get_linked_session(validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if int(sess["linked_generation"] or 0) != validated_generation:
            raise LinkedACPError("stale_branch_generation")
        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "cancel")
        return await self.stop(
            validated_user_id,
            validated_session_id,
            validated_generation,
            _bounded_key("stop", validated_session_id, f"g{validated_generation}"),
            validated_reason,
        )

    async def respond_to_permission(
        self,
        user_id: int,
        session_id: str,
        generation: int,
        request_id: str,
        *,
        approved: bool,
        scope: str | None = "once",
        batch_approve_tier: str | None = None,
    ) -> dict[str, Any]:
        """Forward interactive permission decisions; fail closed on background prompt-only sessions."""
        validated_user_id = _validate_user_id(user_id)
        validated_session_id = _validate_identifier(session_id)
        validated_generation = _validate_generation(generation)
        validated_request_id = _validate_identifier(request_id)

        sess = self._store.get_linked_session(validated_session_id)
        if sess is None or int(sess["user_id"]) != validated_user_id:
            raise LinkedACPError("operation_not_found")
        if int(sess["linked_generation"] or 0) != validated_generation:
            raise LinkedACPError("stale_branch_generation")
        branch = BranchRef(
            user_id=validated_user_id,
            run_id=str(sess["linked_run_id"]),
            branch_id=str(sess["linked_branch_id"]),
        )
        await self._authorizer(validated_user_id, branch, validated_session_id, "permission")

        if sess.get("linked_mode", "background") != "interactive":
            raise LinkedACPError("unsupported_owner_command")

        binding = self._store.get_linked_runtime_binding(validated_session_id, validated_generation)
        if binding is None or binding["owner_id"] is None or binding["epoch"] is None:
            raise LinkedACPError("runtime_unavailable")

        operation_id = _bounded_key("perm", validated_session_id, f"g{validated_generation}", validated_request_id)
        delegation = await self._issue_delegation(
            scope="owner",
            user_id=validated_user_id,
            session_id=validated_session_id,
            generation=validated_generation,
            method="permission",
            operation_id=operation_id,
        )
        params: dict[str, Any] = {
            "request_id": validated_request_id,
            "approved": bool(approved),
            "scope": scope or "once",
        }
        if batch_approve_tier is not None:
            params["batch_approve_tier"] = batch_approve_tier
        command = OwnerCommand(
            owner_id=str(binding["owner_id"]),
            session_id=validated_session_id,
            generation=validated_generation,
            epoch=int(binding["epoch"]),
            operation_id=operation_id,
            method="permission",
            params=params,
            delegation=delegation,
        )
        return await self._runtime.request(command)


def resolve_linked_retention_seconds(store: Any) -> int:
    """Resolve linked retention window in seconds from an ACP session store."""
    raw_days = getattr(store, "_session_retention_days", 30)
    if type(raw_days) is int:
        return raw_days * 86400 if raw_days >= 0 else -1
    return 30 * 86400


async def try_stop_expired_linked_session(
    store: Any,
    session_id: str,
    *,
    linked_svc: ACPLinkedSessionService | None = None,
) -> None:
    """Best-effort record stop intent and stop an active expired linked runtime without masking expiry."""
    getter = getattr(store, "get_session_metadata", None)
    rec = await getter(session_id) if callable(getter) else None
    if rec is None or getattr(rec, "linked_run_id", None) is None or getattr(rec, "status", None) != "active":
        return
    get_db = getattr(store, "get_db", None)
    if callable(get_db):
        try:
            await asyncio.to_thread(ACPLinkedStore(get_db()).record_stop_intent, session_id, "history_expired")
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response if stop intent write fails.
            logger.debug("Expired linked session stop intent failed ({})", type(exc).__name__)
    linked_gen = getattr(rec, "linked_generation", None)
    if linked_svc is not None and type(linked_gen) is int and linked_gen >= 1:
        op_id = _bounded_key("stop", session_id, f"g{linked_gen}")
        try:
            await linked_svc.stop(None, session_id, linked_gen, op_id, "history_expired")
            return
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response if teardown needs recovery.
            logger.debug("Expired linked session stop failed ({})", type(exc).__name__)
            return
    stop_fn = getattr(store, "request_linked_session_stop", None)
    if callable(stop_fn):
        try:
            await stop_fn(session_id, reason="history_expired")
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response when handler is unwired.
            logger.debug("Expired linked session store stop failed ({})", type(exc).__name__)


async def check_linked_content_access(
    user_id: int,
    session_id: str,
    *,
    store: Any,
    linked_svc: ACPLinkedSessionService | None,
    retention_seconds: int,
    now: datetime,
) -> None:
    """Enforce owner, current scope, and expiry checks for macro-origin sessions."""
    get_db = getattr(store, "get_db", None)
    if callable(get_db):
        is_macro = await asyncio.to_thread(ACPLinkedStore(get_db()).has_macro_origin, session_id)
    else:
        getter = getattr(store, "get_session_metadata", None)
        rec = await getter(session_id) if callable(getter) else None
        is_macro = rec is not None and getattr(rec, "linked_run_id", None) is not None
    if not is_macro:
        return
    if linked_svc is not None:
        await linked_svc.assert_linked_content_access(int(user_id), session_id)
        return
    if not callable(get_db):
        raise LinkedACPError("runtime_unavailable")
    await asyncio.to_thread(
        ACPLinkedStore(get_db()).read_authorized_history,
        int(user_id),
        session_id,
        now,
        retention_seconds,
    )
