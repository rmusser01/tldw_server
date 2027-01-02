# message_utils.py
# Description: Shared helpers for chat message handling.

from __future__ import annotations

import json
from typing import Any


def is_saved_chat_error_envelope(message: dict[str, Any]) -> bool:
    """Recognize the WebUI's assistant diagnostic envelope, never user text."""
    if message.get("role") != "assistant":
        return False
    content = message.get("content")
    if (
        isinstance(content, list)
        and len(content) == 1
        and isinstance(content[0], dict)
        and content[0].get("type") == "text"
    ):
        content = content[0].get("text")
    prefix = "__tldw_error__:"
    if not isinstance(content, str) or not content.startswith(prefix):
        return False
    try:
        payload = json.loads(content[len(prefix):])
    except (ValueError, TypeError):
        return False
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("summary"), str)
        and isinstance(payload.get("hint"), str)
    )


def should_persist_message_role(role: str | None) -> bool:
    """Return True when a message role is present and non-empty.

    This helper does not enforce a role allowlist; it only guards against
    missing/blank role values.
    """
    if role is None:
        return False
    if isinstance(role, str):
        return bool(role.strip())
    # Unexpected type - fail safe by not persisting.
    return False
