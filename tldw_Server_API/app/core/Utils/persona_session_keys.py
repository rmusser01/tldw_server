"""Stable storage encoding for Persona session creation keys."""

import hashlib


def normalized_creation_key_digest(scope: str, key: str) -> str:
    """Hash a normalized activity surface and its exact creation key."""
    return hashlib.sha256(f"{scope}\0{key}".encode()).hexdigest()
