"""Wire compatibility and key rotation for signed retention previews."""
import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.services import admin_data_ops_service as service


@pytest.fixture
def signing(monkeypatch: pytest.MonkeyPatch):
    """Count expensive derivations while using the real v1 cryptography."""
    settings = SimpleNamespace(JWT_SECRET_KEY=secrets.token_hex(32), SINGLE_USER_API_KEY=None, API_KEY_PEPPER="first")
    monkeypatch.setattr(service, "get_settings", lambda: settings)
    monkeypatch.setattr(service, "_current_retention_days", AsyncMock(return_value=180))
    monkeypatch.setattr(service, "_preview_key_cache", service.LRUCache(maxsize=1))
    original = hashlib.pbkdf2_hmac
    calls = []

    def counted(*args, **kwargs):
        calls.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", counted)
    return settings, calls, original


def _preview() -> str:
    return service.build_retention_preview_signature(
        principal=SimpleNamespace(principal_id="owner"), policy_key="audit_logs", current_days=180, new_days=90,
    )


async def _verify(token: str, owner: str = "owner") -> None:
    await service.verify_retention_preview_signature(
        principal=SimpleNamespace(principal_id=owner), policy_key="audit_logs", days=90, preview_signature=token,
    )


@pytest.mark.asyncio
async def test_concurrent_previews_and_repeated_verification_derive_once(signing) -> None:
    _, calls, _ = signing
    tokens = await asyncio.gather(*(asyncio.to_thread(_preview) for _ in range(6)))
    await asyncio.gather(*(_verify(token) for token in tokens))
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_rotation_invalidates_cached_keys_without_changing_the_wire_format(signing, monkeypatch) -> None:
    settings, calls, _ = signing
    token = _preview()
    for obj, field, value in (
        (settings, "JWT_SECRET_KEY", "another-seed"),
        (settings, "API_KEY_PEPPER", "rotated"),
        (service, "_RETENTION_PREVIEW_SCHEMA_VERSION", "v2"),
    ):
        monkeypatch.setattr(obj, field, value)
        with pytest.raises(service.InvalidRetentionRangeError, match="invalid_preview_signature"):
            await _verify(token)
        token = _preview()
        await _verify(token)
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_cold_verification_of_legacy_tokens_never_blocks_event_loop(signing) -> None:
    settings, calls, derive = signing
    key = derive("sha256", settings.JWT_SECRET_KEY.encode(), b"first|retention-preview|v1", 200_000, dklen=32)

    def legacy(expires: int) -> str:
        payload = {"v": "v1", "p": "audit_logs", "c": 180, "n": 90, "a": "owner", "e": expires}
        body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()).rstrip(b"=")
        return body.decode() + "." + hmac.new(key, body, hashlib.sha256).hexdigest()

    valid = legacy(int(time.time()) + 600)
    await _verify(valid)
    for token, owner, reason in (
        (valid + "0", "owner", "invalid_preview_signature"),
        (valid, "other", "invalid_preview_signature"),
        (legacy(1), "owner", "expired_preview_signature"),
    ):
        with pytest.raises(service.InvalidRetentionRangeError, match=reason):
            await _verify(token, owner)
    assert threading.get_ident() not in calls
    assert len(calls) == 1

@pytest.mark.asyncio
async def test_seed_fallback_rotation_and_missing_configuration(signing, monkeypatch) -> None:
    settings, calls, _ = signing
    settings.SINGLE_USER_API_KEY = secrets.token_hex(32)
    original = _preview()
    settings.SINGLE_USER_API_KEY = secrets.token_hex(32)
    await _verify(original)
    assert len(calls) == 1
    settings.JWT_SECRET_KEY = None
    with pytest.raises(service.InvalidRetentionRangeError, match="invalid_preview_signature"):
        await _verify(original)
    fallback = _preview()
    await _verify(fallback)
    assert len(calls) == 2
    settings.SINGLE_USER_API_KEY = None
    monkeypatch.delenv("JWT_SECRET_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="preview_signature_secret_unavailable"):
        await _verify(fallback)
