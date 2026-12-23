"""JSON encoding and SigV4 signing shared by Bedrock chat and token counting."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, quote, urlparse


@dataclass(frozen=True)
class BedrockSigV4Credentials:
    """Resolved credentials for one Bedrock request."""

    access_key_id: str
    secret_access_key: str
    session_token: str | None = None


def encode_bedrock_json(payload: dict[str, Any]) -> bytes:
    """Encode the final payload once for both signing and transport."""
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _canonical_query(raw_query: str) -> str:
    if not raw_query:
        return ""
    pairs = parse_qsl(raw_query, keep_blank_values=True)
    encoded = [
        (
            quote(str(key), safe="-_.~"),
            quote(str(value), safe="-_.~"),
        )
        for key, value in pairs
    ]
    encoded.sort()
    return "&".join(f"{key}={value}" for key, value in encoded)


def _canonical_header_value(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _hmac_sha256(key: bytes, value: str) -> bytes:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).digest()


def build_sigv4_headers(
    *,
    url: str,
    payload: bytes,
    region: str,
    credentials: BedrockSigV4Credentials,
) -> dict[str, str]:
    """Sign a Bedrock POST over the exact bytes that will be sent."""
    parsed = urlparse(str(url or "").strip())
    host = str(parsed.netloc or "").strip()
    if not host:
        raise ValueError("Bedrock URL must be absolute for SigV4 signing")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_stamp = timestamp[:8]
    payload_hash = hashlib.sha256(payload).hexdigest()

    canonical_headers_map = {
        "content-type": "application/json",
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": timestamp,
    }
    if credentials.session_token:
        canonical_headers_map["x-amz-security-token"] = credentials.session_token

    signed_header_keys = sorted(canonical_headers_map.keys())
    canonical_headers = "".join(
        f"{key}:{_canonical_header_value(canonical_headers_map[key])}\n" for key in signed_header_keys
    )
    signed_headers = ";".join(signed_header_keys)
    canonical_request = "\n".join(
        (
            "POST",
            quote(str(parsed.path or "/"), safe="/-_.~%"),
            _canonical_query(str(parsed.query or "")),
            canonical_headers,
            signed_headers,
            payload_hash,
        )
    )
    scope = f"{date_stamp}/{region}/bedrock/aws4_request"
    string_to_sign = "\n".join(
        (
            "AWS4-HMAC-SHA256",
            timestamp,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        )
    )
    signing_key = _hmac_sha256(("AWS4" + credentials.secret_access_key).encode("utf-8"), date_stamp)
    signing_key = _hmac_sha256(signing_key, region)
    signing_key = _hmac_sha256(signing_key, "bedrock")
    signing_key = _hmac_sha256(signing_key, "aws4_request")
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    headers = {
        "Content-Type": "application/json",
        "X-Amz-Date": timestamp,
        "X-Amz-Content-Sha256": payload_hash,
        "Authorization": (
            "AWS4-HMAC-SHA256 "
            f"Credential={credentials.access_key_id}/{scope}, "
            f"SignedHeaders={signed_headers}, "
            f"Signature={signature}"
        ),
    }
    if credentials.session_token:
        headers["X-Amz-Security-Token"] = credentials.session_token
    return headers
