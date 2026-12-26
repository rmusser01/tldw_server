"""Persona state document fields and their persisted memory types."""

from __future__ import annotations

import hashlib

PERSONA_STATE_FIELD_TO_MEMORY_TYPE = {
    "soul_md": "persona_state_soul",
    "identity_md": "persona_state_identity",
    "heartbeat_md": "persona_state_heartbeat",
}


def creation_key_digest_for_surface(normalized_surface: str, key: str) -> str:
    """Bind a create idempotency key to its already-normalized activity surface."""
    return hashlib.sha256(f"{normalized_surface}\0{key}".encode()).hexdigest()
