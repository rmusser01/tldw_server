"""Configuration for ACP webhook ingress and per-trigger submission limits."""

from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve

DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES = 1_048_576


def webhook_max_per_minute() -> int:
    """Use the original 60-delivery window when configuration is missing or invalid."""
    raw = resolve(("ACP_WEBHOOK_MAX_PER_MINUTE",)).value
    try:
        limit = int(raw or "60")
    except ValueError:
        return 60
    return limit if limit > 0 else 60


def acp_webhook_max_body_bytes(env: Mapping[str, str] | None = None) -> int:
    """Keep public webhook deliveries bounded independently of runner buffers."""
    raw = resolve(("ACP_WEBHOOK_MAX_BODY_BYTES",), env=env).value
    try:
        limit = int(raw or "0")
    except ValueError:
        return DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES
    return limit if limit > 0 else DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES
