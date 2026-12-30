"""Typed, sanitized errors and strict lifecycle contracts for linked ACP execution."""

from __future__ import annotations

from tldw_Server_API.app.core.DB_Management.acp_linked_models import (
    _LINKED_ACP_ERROR_CODES,
    BranchRef,
    HistoryStatus,
    LinkedACPError,
    LinkedCapacityLimits,
    OperationKind,
    OperationReceipt,
    OperationState,
    RuntimeState,
    SourceCut,
    StopEvidence,
    can_release_runtime_slot,
    replay_or_conflict,
)

__all__ = [
    "_LINKED_ACP_ERROR_CODES",
    "BranchRef",
    "HistoryStatus",
    "LinkedACPError",
    "LinkedCapacityLimits",
    "OperationKind",
    "OperationReceipt",
    "OperationState",
    "RuntimeState",
    "SourceCut",
    "StopEvidence",
    "can_release_runtime_slot",
    "replay_or_conflict",
]
