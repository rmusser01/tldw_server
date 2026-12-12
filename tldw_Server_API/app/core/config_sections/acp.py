"""Configuration for ACP webhook ingress."""

from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve

DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES = 1_048_576


def acp_webhook_max_body_bytes(env: Mapping[str, str] | None = None) -> int:
    """Keep public webhook deliveries bounded independently of runner buffers."""
    raw = resolve(("ACP_WEBHOOK_MAX_BODY_BYTES",), env=env).value
    try:
        limit = int(raw or "0")
    except ValueError:
        return DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES
    return limit if limit > 0 else DEFAULT_ACP_WEBHOOK_MAX_BODY_BYTES
