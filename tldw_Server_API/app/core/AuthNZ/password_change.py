"""Administrative password replacement requirements shared by both database backends."""

import json
from typing import Any


def required_change_id(value: Any) -> str | None:
    """Bind a forced change to its administrative reset."""
    metadata = user_metadata(value)
    if metadata.get("force_password_change"):
        return str(metadata.get("password_reset_at") or "legacy")
    return None


def user_metadata(raw_metadata: Any) -> dict[str, Any]:
    """Decode a new copy of stored metadata, accepting legacy empty records."""
    if raw_metadata is None:
        return {}
    if isinstance(raw_metadata, dict):
        return dict(raw_metadata)
    if isinstance(raw_metadata, str):
        try:
            parsed = json.loads(raw_metadata)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}
