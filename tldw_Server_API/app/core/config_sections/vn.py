"""Shared VN runtime settings for model calls and capability discovery."""

from __future__ import annotations

from .precedence import resolve

VN_MODEL_LEASE_SECONDS = 300
_DEFAULT_MODEL_TIMEOUT_SECONDS = 120


def runtime_model_timeout_seconds() -> int:
    """Use a whole-second provider budget shorter than the runtime lease."""
    raw = resolve(("VN_RUNTIME_MODEL_TIMEOUT_SECONDS",)).value
    try:
        seconds = int(raw or "")
    except ValueError:
        return _DEFAULT_MODEL_TIMEOUT_SECONDS
    return seconds if 0 < seconds < VN_MODEL_LEASE_SECONDS else _DEFAULT_MODEL_TIMEOUT_SECONDS
