"""Registered-device RSA-PSS verification for Personal Context purge and ACKs."""

from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Callable

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from tldw_profile_core.canonical import canonical_json_bytes

from tldw_Server_API.app.core.DB_Management.Personal_Context_Repository import (
    PurgeRequestIdentity,
)

_SIGNATURE_PREFIX = "rsa-pss-sha256:"
_MESSAGE_PREFIX = b"tldw:personal-context:purge:v1\n"
_ACK_MESSAGE_PREFIX = b"tldw:personal-context:purge-ack:v1\n"


def purge_signature_message(identity: PurgeRequestIdentity) -> bytes:
    """Return domain-separated canonical bytes signed by the registered device."""

    return _MESSAGE_PREFIX + identity.canonical_bytes()


def purge_ack_signature_message(
    *,
    dataset_id: str,
    device_id: str,
    client_envelope_id: str,
    server_cursor: int,
    idempotency_key: str,
    applied_at: str,
) -> bytes:
    """Return the exact, domain-separated acknowledgment bytes for this barrier."""

    body: bytes = canonical_json_bytes({
        "dataset_id": dataset_id,
        "device_id": device_id,
        "client_envelope_id": client_envelope_id,
        "server_cursor": server_cursor,
        "idempotency_key": idempotency_key,
        "applied_at": applied_at,
    })
    return _ACK_MESSAGE_PREFIX + body


def purge_signing_key_fingerprint(public_key_pem: str) -> str:
    """Identify the same RSA key across different PEM encodings."""

    try:
        public_key = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
    except (UnsupportedAlgorithm, ValueError) as exc:
        raise ValueError("personal_context_purge_signature_invalid") from exc
    if not isinstance(public_key, rsa.RSAPublicKey) or public_key.key_size < 2048:
        raise ValueError("personal_context_purge_signature_invalid")
    return hashlib.sha256(public_key.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
    )).hexdigest()


def verify_purge_signature(
    identity: PurgeRequestIdentity,
    signature: str,
    public_key_pem: str,
) -> None:
    """Reject malformed keys, signatures, and any changed request field."""

    _verify_rsa_pss_signature(
        signature,
        public_key_pem,
        lambda: purge_signature_message(identity),
        error_code="personal_context_purge_signature_invalid",
    )


def verify_purge_ack_signature(
    signature: str,
    public_key_pem: str,
    *,
    dataset_id: str,
    device_id: str,
    client_envelope_id: str,
    server_cursor: int,
    idempotency_key: str,
    applied_at: str,
) -> None:
    """Verify the registered device's signature over the exact barrier ACK."""

    _verify_rsa_pss_signature(
        signature,
        public_key_pem,
        lambda: purge_ack_signature_message(
            dataset_id=dataset_id,
            device_id=device_id,
            client_envelope_id=client_envelope_id,
            server_cursor=server_cursor,
            idempotency_key=idempotency_key,
            applied_at=applied_at,
        ),
        error_code="personal_context_purge_ack_signature_invalid",
    )


def _verify_rsa_pss_signature(
    signature: str,
    public_key_pem: str,
    message: Callable[[], bytes],
    *,
    error_code: str,
) -> None:
    invalid = ValueError(error_code)
    if not isinstance(signature, str) or not signature.startswith(_SIGNATURE_PREFIX):
        raise invalid
    try:
        encoded = signature[len(_SIGNATURE_PREFIX):].encode("ascii")
        decoded = base64.b64decode(encoded, altchars=b"-_", validate=True)
        public_key = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
        if not isinstance(public_key, rsa.RSAPublicKey) or public_key.key_size < 2048:
            raise invalid
        public_key.verify(
            decoded,
            message(),
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )
    except (InvalidSignature, UnsupportedAlgorithm, ValueError, TypeError, binascii.Error, UnicodeError):
        raise invalid from None
