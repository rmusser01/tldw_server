from __future__ import annotations

"""
Lightweight AES-GCM helpers for field-level encryption of JSON blobs.

Uses PyCryptodome (pycryptodomex) which is already a dependency of this project.

Env:
  - WORKFLOWS_ARTIFACT_ENC_KEY: base64-encoded 32-byte write and read key (AES-256)
  - JOBS_CRYPTO_SECONDARY_KEY: optional read-only fallback during rotation
"""

import base64
import binascii
import json
import os
from typing import Any, cast

from loguru import logger

try:
    from Cryptodome.Cipher import AES
    from Cryptodome.Random import get_random_bytes

    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False

_ENVELOPE_VERSION = "aesgcm:v1"
_B64_DECODE_EXCEPTIONS = (binascii.Error, TypeError, ValueError)
_JSON_CRYPTO_DECRYPT_EXCEPTIONS = (
    json.JSONDecodeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _decode_key_b64(key_b64: str) -> bytes | None:
    try:
        raw = base64.b64decode(key_b64, validate=True)
    except _B64_DECODE_EXCEPTIONS:
        return None
    return raw if len(raw) == 32 else None


def _get_key_from_env_var(env_name: str) -> bytes | None:
    key_b64 = os.getenv(env_name, "").strip()
    if not key_b64:
        return None
    raw = _decode_key_b64(key_b64)
    if raw is None:
        logger.error(f"{env_name} is set but invalid; expected strict base64 encoding of a 32-byte AES-256 key")
    return raw


def _get_key_from_env() -> bytes | None:
    return _get_key_from_env_var("WORKFLOWS_ARTIFACT_ENC_KEY")


def _get_secondary_key_from_env() -> bytes | None:
    """Optional fallback key for dual-read stage during key rotation."""
    return _get_key_from_env_var("JOBS_CRYPTO_SECONDARY_KEY")


def encrypt_json_blob(data: dict[str, Any]) -> dict[str, Any] | None:
    """Encrypt a JSON-serializable dict and return an envelope, or None if disabled/unsupported."""
    if not _HAS_CRYPTO:
        return None
    key = _get_key_from_env()
    if not key:
        return None
    return _encrypt_envelope(data, key)


def _encrypt_envelope(data: dict[str, Any], key: bytes) -> dict[str, Any] | None:
    """Encode a v1 record with the caller's resolved write key."""
    try:
        pt = json.dumps(data, default=str).encode("utf-8")
        nonce = get_random_bytes(12)
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
        ct, tag = cipher.encrypt_and_digest(pt)
        return {
            "_enc": _ENVELOPE_VERSION,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ct": base64.b64encode(ct).decode("ascii"),
            "tag": base64.b64encode(tag).decode("ascii"),
        }
    except (TypeError, ValueError):
        return None


def decrypt_json_blob(envelope: dict[str, Any]) -> dict[str, Any] | None:
    """Attempt to decrypt an envelope back to dict; returns None on failure."""
    if not _HAS_CRYPTO:
        return None
    if not isinstance(envelope, dict) or envelope.get("_enc") != _ENVELOPE_VERSION:
        return None
    return _decrypt_envelope(envelope, (_get_key_from_env(), _get_secondary_key_from_env()))


def _decrypt_envelope(envelope: dict[str, Any], keys: tuple[bytes | None, ...]) -> dict[str, Any] | None:
    """Decode a v1 record once and try the resolved read keys in order."""
    if not any(keys):
        return None
    try:
        nonce_b = base64.b64decode(envelope.get("nonce", ""))
        ct_b = base64.b64decode(envelope.get("ct", ""))
        tag_b = base64.b64decode(envelope.get("tag", ""))
    except _B64_DECODE_EXCEPTIONS:
        return None
    for key in keys:
        if not key:
            continue
        try:
            cipher = AES.new(key, AES.MODE_GCM, nonce=nonce_b)
            pt = cipher.decrypt_and_verify(ct_b, tag_b)
            return cast(dict[str, Any], json.loads(pt.decode("utf-8")))
        except _JSON_CRYPTO_DECRYPT_EXCEPTIONS:
            continue
    return None


def rotation_changes_key(old_key_b64: str, new_key_b64: str) -> bool:
    """Check explicit AES-256 keys before a scan and compare their decoded values."""
    old_key, new_key = _decode_key_b64(old_key_b64), _decode_key_b64(new_key_b64)
    if old_key is None or new_key is None:
        raise ValueError("Rotation keys must be base64-encoded 32-byte AES keys")
    if not _HAS_CRYPTO:
        raise RuntimeError("AES-GCM is unavailable for key rotation")
    return old_key != new_key


def encrypt_json_blob_with_key(data: dict[str, Any], key_b64: str) -> dict[str, Any] | None:
    """Encrypt using an explicit base64-encoded key (AES-GCM)."""
    if not _HAS_CRYPTO:
        return None
    key = _decode_key_b64(key_b64)
    if not key:
        return None
    return _encrypt_envelope(data, key)


def decrypt_json_blob_with_key(envelope: dict[str, Any], key_b64: str) -> dict[str, Any] | None:
    """Decrypt using an explicit base64-encoded key; returns dict or None."""
    if not _HAS_CRYPTO:
        return None
    if not isinstance(envelope, dict) or envelope.get("_enc") != _ENVELOPE_VERSION:
        return None
    return _decrypt_envelope(envelope, (_decode_key_b64(key_b64),))
