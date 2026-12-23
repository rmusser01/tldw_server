"""Radar's sealing key, and short-lived proof of exact OpenAlex identities resolved in preview."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from ..config_sections.research_radar import continuation_secret


def continuation_key() -> bytes:
    """Return the dedicated Fernet key, or derive one from the auth secret every process shares.

    Raises:
        ValueError: The server has no usable auth secret either.
    """
    if dedicated := continuation_secret():
        return dedicated.encode()
    from ..AuthNZ.crypto_utils import derive_hmac_key

    # Label the purpose, so this key opens nothing else that the auth secret protects.
    sealed = hmac.new(derive_hmac_key(), b"research-radar-continuation-v1", hashlib.sha256).digest()
    return base64.urlsafe_b64encode(sealed)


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
    tokens = Fernet(continuation_key())
    token: str = tokens.encrypt(_binding(owner, query, ids)).decode("ascii")
    return token


def verify(owner: str, query: dict[str, Any], ids: list[str], token: str | None) -> None:
    """Require an authenticated preview no more than one hour old for this exact scope."""
    if not token or len(token) > 4096 or not re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", token):
        raise ValueError("confirm_exact_identities")
    try:
        tokens = Fernet(continuation_key())
        proof = tokens.decrypt(token.encode("ascii"), ttl=3600)
    except (InvalidToken, ValueError):
        raise ValueError("confirm_exact_identities") from None
    if proof != _binding(owner, query, ids):
        raise ValueError("confirm_exact_identities")
