"""Typed, sanitized errors for the future linked ACP lifecycle."""

from __future__ import annotations


class LinkedACPError(Exception):
    """Expose a stable error code without leaking runtime exception details."""

    def __init__(self, code: str) -> None:
        if code != "runtime_unavailable":
            raise ValueError("invalid linked ACP error code")
        self.code = code
        super().__init__(code)
