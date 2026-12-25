"""Private create-key bindings for an active, owner-scoped Persona session."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.Personalization.companion_activity import normalize_persona_activity_surface
from tldw_Server_API.app.core.Utils.persona_session_keys import normalized_creation_key_digest

LIVE_CONTROL_PREFS_KEY = "persona_live_control"


def creation_key_digest(surface: str | None, key: str) -> str:
    """Bind the key to its original normalized surface even if the session later moves."""
    scope = normalize_persona_activity_surface(surface)
    return normalized_creation_key_digest(scope, key)


def creation_claims(live: dict[str, Any], surface: str | None) -> set[str]:
    """Read scoped bindings, adopting the scalar that older writers kept on this row."""
    hashes = live.get("create_key_digests")
    if isinstance(hashes, list):
        return {value for value in hashes if isinstance(value, str)}
    previous = live.get("create_idempotency_key")
    return {creation_key_digest(surface, previous)} if isinstance(previous, str) and previous else set()
