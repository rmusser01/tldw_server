"""Batch limits shared by standalone and integrated MCP transports."""

from __future__ import annotations

import os

DEFAULT_MAX_BATCH_ITEMS = 100
MAX_BATCH_ITEMS_LIMIT = 1_000


def jsonrpc_batch_limit_error(count: int) -> str | None:
    """Check a decoded batch before visiting any members, including notifications."""
    try:
        limit = int(os.environ.get("MCP_MAX_BATCH_ITEMS", DEFAULT_MAX_BATCH_ITEMS))
    except ValueError:
        limit = DEFAULT_MAX_BATCH_ITEMS
    if not 1 <= limit <= MAX_BATCH_ITEMS_LIMIT:
        limit = DEFAULT_MAX_BATCH_ITEMS
    if count > limit:
        return f"Invalid request: batch exceeds the limit of {limit} items"
    return None
