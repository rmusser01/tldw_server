"""Typed, sanitized errors and strict lifecycle contracts for linked ACP execution."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

_LINKED_ACP_ERROR_CODES = frozenset(
    {
        "runtime_unavailable",
        "invalid_owner_command",
        "unsupported_owner_command",
        "inaccessible_owner",
        "stale_owner_epoch",
        "owner_frame_too_large",
        "owner_timeout",
        "owner_command_cancelled",
        "owner_command_failed",
        "capture_integrity_error",
        "idempotency_input_conflict",
        "stale_branch_generation",
        "operation_not_found",
        "operation_in_progress",
        "prompt_in_progress",
        "cleanup_pending",
        "recovery_required",
        "retention_capacity_exceeded",
        "runtime_capacity_exceeded",
        "stop_evidence_mismatch",
        "invalid_operation_claim",
        "session_not_found",
        "linked_session_fork_unsupported",
        "history_not_restorable",
        "history_expired",
        "job_correlation_mismatch",
        "branch_not_found",
        "operation_closed_refresh_required",
        "macro_run_not_terminal",
        "branch_not_retained",
        "stale_branch_precondition",
        "context_budget_exceeded",
        "permission_denied",
        "policy_unavailable",
    }
)

OperationKind = Literal["create", "prompt", "reopen", "stop"]
OperationState = Literal["pending", "completed", "recovery_required"]
RuntimeState = Literal["not_created", "creating", "active", "stopping", "stopped", "unknown"]
HistoryStatus = Literal["none", "saved", "expired", "unavailable"]


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("identifier must not be blank")
    return value


_NonBlankIdentifier = Annotated[str, Field(min_length=1, max_length=256), AfterValidator(_require_non_blank)]
_NonNegativeInt = Annotated[int, Field(ge=0, le=(1 << 63) - 1)]
_PositiveInt = Annotated[int, Field(ge=1, le=(1 << 63) - 1)]


class LinkedACPError(Exception):
    """Expose a stable error code without leaking runtime exception details."""

    def __init__(self, code: str) -> None:
        if not isinstance(code, str) or code not in _LINKED_ACP_ERROR_CODES:
            raise ValueError("invalid linked ACP error code")
        self.code = code
        super().__init__(code)


class _StrictContract(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", hide_input_in_errors=True)


class BranchRef(_StrictContract):
    """Owner-scoped identity for one macro branch lifecycle."""

    user_id: _NonNegativeInt
    run_id: _NonBlankIdentifier
    branch_id: _NonBlankIdentifier


class SourceCut(_StrictContract):
    """Immutable cut identity referencing a source ACP session message prefix."""

    session_id: _NonBlankIdentifier
    message_index: _NonNegativeInt
    fingerprint: _NonBlankIdentifier


class OperationReceipt(_StrictContract):
    """Durable receipt produced by a fenced linked ACP operation claim."""

    receipt_id: _NonBlankIdentifier
    branch: BranchRef
    generation: _NonNegativeInt
    kind: OperationKind
    state: OperationState
    input_fingerprint: _NonBlankIdentifier
    session_id: _NonBlankIdentifier | None = None
    turn_id: _NonBlankIdentifier | None = None
    job_key: _NonBlankIdentifier | None = None
    owner_id: _NonBlankIdentifier | None = None
    epoch: _PositiveInt | None = None
    expected_generation: _NonNegativeInt = 0
    expected_history_revision: _NonNegativeInt = 0
    history_revision: _NonNegativeInt = 0
    runtime_state: RuntimeState = "not_created"
    cleanup_handle: _NonBlankIdentifier | None = None
    runtime_stopped: bool = False
    resources_destroyed: bool = False
    not_created: bool = False
    refs_reconciled: bool = False
    reconcile_attempts: _NonNegativeInt = 0
    reconcile_error_code: _NonBlankIdentifier | None = None
    created_at: str | None = None
    updated_at: str | None = None
    completed_at: str | None = None


class StopEvidence(_StrictContract):
    """Terminal or partial stop proof reported for one operation receipt."""

    operation_id: _NonBlankIdentifier
    runtime_stopped: bool
    resources_destroyed: bool
    not_created: bool


class LinkedCapacityLimits(_StrictContract):
    """Mandatory positive finite owner/global caps for linked ACP admission."""

    owner_history_bytes: _PositiveInt
    global_history_bytes: _PositiveInt
    owner_copies: _PositiveInt
    global_copies: _PositiveInt
    owner_receipts: _PositiveInt
    global_receipts: _PositiveInt
    owner_runtime_slots: _PositiveInt
    global_runtime_slots: _PositiveInt
    receipt_replay_seconds: _PositiveInt


def can_release_runtime_slot(evidence: StopEvidence) -> bool:
    """Return True only when stop evidence proves non-creation or full teardown."""
    if not isinstance(evidence, StopEvidence):
        return False
    return evidence.not_created or (evidence.runtime_stopped and evidence.resources_destroyed)


def replay_or_conflict(
    existing: OperationReceipt,
    *,
    input_fingerprint: str,
    expected_generation: int,
    expected_history_revision: int,
) -> OperationReceipt:
    """Return an existing receipt only when its claim inputs and fence match."""
    if (
        existing.input_fingerprint != input_fingerprint
        or existing.expected_generation != expected_generation
        or existing.expected_history_revision != expected_history_revision
    ):
        raise LinkedACPError("idempotency_input_conflict")
    return existing


_ALLOWED_TEXT_ROLES = frozenset({"user", "assistant", "system"})
_FORBIDDEN_RAW_MESSAGE_KEYS = frozenset(
    {
        "tool_calls",
        "tool_call",
        "tool_result",
        "tool_use",
        "image",
        "audio",
        "resource",
        "resource_link",
        "function_call",
        "attachments",
        "blocks",
    }
)


def validate_restorable_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Validate that stored messages contain only plain text conversation turns."""
    if not isinstance(messages, list) or not messages:
        raise LinkedACPError("history_not_restorable")
    normalized: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            raise LinkedACPError("history_not_restorable")
        role = item.get("role")
        content = item.get("content")
        if type(role) is not str or role not in _ALLOWED_TEXT_ROLES or type(content) is not str:
            raise LinkedACPError("history_not_restorable")
        raw = item.get("raw_data")
        if raw is not None:
            parsed_raw: Any = raw
            if isinstance(raw, str):
                try:
                    parsed_raw = json.loads(raw)
                except (TypeError, ValueError):
                    raise LinkedACPError("history_not_restorable") from None
            if not isinstance(parsed_raw, dict):
                raise LinkedACPError("history_not_restorable")
            if _FORBIDDEN_RAW_MESSAGE_KEYS.intersection(parsed_raw.keys()):
                raise LinkedACPError("history_not_restorable")
            if "type" in parsed_raw and parsed_raw["type"] != "text":
                raise LinkedACPError("history_not_restorable")
            if "role" in parsed_raw and (
                type(parsed_raw["role"]) is not str or parsed_raw["role"] not in _ALLOWED_TEXT_ROLES
            ):
                raise LinkedACPError("history_not_restorable")
            if "content" in parsed_raw and type(parsed_raw["content"]) is not str:
                raise LinkedACPError("history_not_restorable")
        normalized.append({"role": role, "content": content})
    return normalized


def canonical_messages_bytes(messages: list[dict[str, str]]) -> int:
    """Measure exact UTF-8 byte length of canonical serialized text messages."""
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return len(encoded)


def compute_source_cut_fingerprint(messages: list[dict[str, str]]) -> str:
    """Return canonical lowercase SHA-256 hex digest for plain text conversation messages."""
    cleaned = validate_restorable_messages(messages)
    encoded = json.dumps(cleaned, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def normalize_linked_prompt(prompt: object) -> list[dict[str, str]]:
    """Strictly validate and copy supported text-only prompt messages or ACP v1 text blocks."""
    if not isinstance(prompt, list) or not prompt:
        raise LinkedACPError("invalid_operation_claim")
    normalized: list[dict[str, str]] = []
    for item in prompt:
        if not isinstance(item, dict):
            raise LinkedACPError("invalid_operation_claim")
        keys = set(item.keys())
        if keys == {"role", "content"}:
            role = item["role"]
            content = item["content"]
        elif keys == {"type", "text"} and type(item["type"]) is str and item["type"] == "text":
            role = "user"
            content = item["text"]
        elif keys == {"role", "type", "text"} and type(item["type"]) is str and item["type"] == "text":
            role = item["role"]
            content = item["text"]
        else:
            raise LinkedACPError("invalid_operation_claim")
        if type(role) is not str or role not in _ALLOWED_TEXT_ROLES or type(content) is not str:
            raise LinkedACPError("invalid_operation_claim")
        normalized.append({"role": role, "content": content})
    return normalized


def canonical_prompt_fingerprint(prompt: list[dict[str, str]]) -> str:
    """Return canonical SHA-256 hex digest for a strictly validated linked prompt."""
    normalized = normalize_linked_prompt(prompt)
    encoded = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()
