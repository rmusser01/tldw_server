"""Short-lived proof of exact OpenAlex identities resolved during Radar preview."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from cryptography.fernet import Fernet, InvalidToken


def _binding(owner: str, query: dict[str, Any], ids: list[str]) -> bytes:
    """Use a distinct purpose and a stable ordering for the preview scope."""
    if not owner or not ids:
        raise ValueError("confirm_exact_identities")
    return json.dumps(
        ["radar-openalex-identities-v1", owner, query, sorted(ids)],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def generate(owner: str, query: dict[str, Any], ids: list[str]) -> str:
    """Seal the normalized query and successful provider resolutions for one owner."""
    tokens = Fernet(os.environ["RESEARCH_RADAR_CONTINUATION_KEY"].encode())
    token: str = tokens.encrypt(_binding(owner, query, ids)).decode("ascii")
    return token


def verify(owner: str, query: dict[str, Any], ids: list[str], token: str | None) -> None:
    """Require an authenticated preview no more than one hour old for this exact scope."""
    if not token or len(token) > 4096 or not re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", token):
        raise ValueError("confirm_exact_identities")
    try:
        tokens = Fernet(os.environ["RESEARCH_RADAR_CONTINUATION_KEY"].encode())
        proof = tokens.decrypt(token.encode("ascii"), ttl=3600)
    except (InvalidToken, KeyError, ValueError):
        raise ValueError("confirm_exact_identities") from None
    if proof != _binding(owner, query, ids):
        raise ValueError("confirm_exact_identities")
