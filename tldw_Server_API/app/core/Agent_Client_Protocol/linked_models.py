"""Typed, sanitized errors for the future linked ACP lifecycle."""

from __future__ import annotations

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
    }
)


class LinkedACPError(Exception):
    """Expose a stable error code without leaking runtime exception details."""

    def __init__(self, code: str) -> None:
        if not isinstance(code, str) or code not in _LINKED_ACP_ERROR_CODES:
            raise ValueError("invalid linked ACP error code")
        self.code = code
        super().__init__(code)
