"""Shared Persona transcript limits and the lock its PostgreSQL writers take."""

from __future__ import annotations

import hashlib

TURN_METADATA_DIAGNOSTIC_CHARS = 512

TRANSCRIPT_LOCK = "SELECT pg_advisory_xact_lock(?, ?)"


def transcript_lock_keys(user_id: str) -> tuple[int, int]:
    """Name the PostgreSQL lock that every writer of this user's transcripts takes first."""
    digest = hashlib.sha256(f"persona_transcript_v1\0{user_id}".encode()).digest()
    return (int.from_bytes(digest[:4], "big", signed=True), int.from_bytes(digest[4:8], "big", signed=True))
