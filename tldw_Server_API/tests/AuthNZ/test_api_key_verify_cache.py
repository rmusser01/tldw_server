"""Tests for the API-key KDF verification cache (TASK-13513, Batch 1 Stage 1).

Covers the module-level successful-verification cache in
``api_key_manager``:

- a second validation of the same key within the TTL performs zero KDF
  derivations (the first call per TTL window pays the PBKDF2 cost);
- failed compares are never cached;
- a rotated ``key_hash`` never yields a stale success;
- a cache hit is bound to the exact presented secret (a different secret
  under the same key id must still pay the KDF compare and fail);
- explicit invalidation forces the next validation back through the KDF;
- TTL expiry and the 256-entry FIFO bound behave as specified.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import pytest

pytestmark = pytest.mark.unit

# Low iteration count keeps these unit tests fast while exercising the exact
# production code path (verify_kdf_hash parses iterations from the stored
# hash; the assertions count pbkdf2_hmac invocations, not their cost).
_TEST_KDF_ITERATIONS = 1_000


class _StubKeyIdRepo:
    """Stub repo whose active key row can be swapped between validations."""

    def __init__(self, key_info: dict[str, Any]) -> None:
        self._key_info = dict(key_info)
        self.calls = 0

    def set_key_info(self, key_info: dict[str, Any]) -> None:
        self._key_info = dict(key_info)

    async def fetch_active_by_key_id(self, key_id: str) -> dict[str, Any] | None:
        self.calls += 1
        return dict(self._key_info)


async def _noop_async(*args: Any, **kwargs: Any) -> None:
    return None


@pytest.fixture(autouse=True)
def _isolated_verify_cache():
    """Start and end every test with an empty module-level verify cache."""
    from tldw_Server_API.app.core.AuthNZ import api_key_manager

    api_key_manager.invalidate_api_key_verify_cache()
    yield
    api_key_manager.invalidate_api_key_verify_cache()


class _Pbkdf2Counter:
    """Monkeypatch hashlib.pbkdf2_hmac and count derivations."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.count = 0
        real = hashlib.pbkdf2_hmac

        def counting_pbkdf2(*args: Any, **kwargs: Any) -> bytes:
            self.count += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(hashlib, "pbkdf2_hmac", counting_pbkdf2)


def _make_stored_hash(api_key: str) -> str:
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import kdf_hash_api_key

    return kdf_hash_api_key(api_key, iterations=_TEST_KDF_ITERATIONS)


def _make_manager(monkeypatch: pytest.MonkeyPatch, repo: _StubKeyIdRepo):
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    manager = APIKeyManager()
    manager.settings = Settings(
        AUTH_MODE="multi_user",
        JWT_SECRET_KEY="test-secret-api-key-verify-cache-1234567890-abcdef",
    )
    manager._initialized = True
    monkeypatch.setattr(manager, "_get_repo", lambda: repo, raising=True)
    manager._update_usage = _noop_async  # type: ignore[method-assign]  # Replace usage tracking only on the test manager while exercising its cache.
    return manager


def _make_key_row(stored_hash: str) -> dict[str, Any]:
    return {
        "id": 21,
        "user_id": 7,
        "key_hash": stored_hash,
        "expires_at": None,
        "allowed_ips": None,
        "scope": "read",
    }


@pytest.mark.asyncio
async def test_second_verify_within_ttl_skips_kdf(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key

    api_key = format_api_key("deadbeefcafe", "unit-test-secret-one")
    repo = _StubKeyIdRepo(_make_key_row(_make_stored_hash(api_key)))
    manager = _make_manager(monkeypatch, repo)
    counter = _Pbkdf2Counter(monkeypatch)

    first = await manager.validate_api_key(api_key)
    second = await manager.validate_api_key(api_key)

    assert first is not None
    assert second is not None
    # Only the first validation pays the KDF derivation.
    assert counter.count == 1
    # The cached hit path still re-reads the active repo row.
    assert repo.calls == 2


@pytest.mark.asyncio
async def test_failed_verify_never_cached(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key

    real_key = format_api_key("deadbeefcafe", "unit-test-secret-two")
    wrong_key = format_api_key("deadbeefcafe", "totally-wrong-secret")
    repo = _StubKeyIdRepo(_make_key_row(_make_stored_hash(real_key)))
    manager = _make_manager(monkeypatch, repo)
    counter = _Pbkdf2Counter(monkeypatch)

    first = await manager.validate_api_key(wrong_key)
    second = await manager.validate_api_key(wrong_key)

    assert first is None
    assert second is None
    # Every failed attempt pays the full KDF compare; nothing is cached.
    assert counter.count == 2


@pytest.mark.asyncio
async def test_rotated_hash_invalidates_cache(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key

    old_key = format_api_key("deadbeefcafe", "unit-test-secret-three")
    # Rotation will bind the row to a NEW secret; precompute its stored hash
    # before the pbkdf2 counter is installed.
    new_key = format_api_key("deadbeefcafe", "rotated-secret-four")
    rotated_hash = _make_stored_hash(new_key)
    repo = _StubKeyIdRepo(_make_key_row(_make_stored_hash(old_key)))
    manager = _make_manager(monkeypatch, repo)
    counter = _Pbkdf2Counter(monkeypatch)

    ok = await manager.validate_api_key(old_key)
    assert ok is not None
    assert counter.count == 1

    # Rotation replaces the stored hash with one bound to a NEW secret.
    repo.set_key_info(_make_key_row(rotated_hash))

    # The old key must not ride the cached success against the rotated hash.
    stale = await manager.validate_api_key(old_key)
    assert stale is None

    # The new key verifies through a fresh KDF compare.
    fresh = await manager.validate_api_key(new_key)
    assert fresh is not None
    assert counter.count == 3


@pytest.mark.asyncio
async def test_cache_hit_requires_same_secret(monkeypatch):
    """A cache hit must be bound to the exact secret that passed the KDF.

    A different secret presented under the SAME key id (same stored hash)
    must still pay the full KDF compare and fail — the cache may only ever
    authorize the key material that was actually verified.
    """
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key

    real_key = format_api_key("deadbeefcafe", "unit-test-secret-five")
    repo = _StubKeyIdRepo(_make_key_row(_make_stored_hash(real_key)))
    manager = _make_manager(monkeypatch, repo)
    counter = _Pbkdf2Counter(monkeypatch)

    ok = await manager.validate_api_key(real_key)
    assert ok is not None
    assert counter.count == 1

    forged = format_api_key("deadbeefcafe", "forged-secret-riding-the-cache")
    denied = await manager.validate_api_key(forged)

    assert denied is None
    assert counter.count == 2


@pytest.mark.asyncio
async def test_invalidate_verify_cache_forces_kdf_on_next_validate(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import api_key_manager
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import format_api_key

    api_key = format_api_key("deadbeefcafe", "unit-test-secret-six")
    repo = _StubKeyIdRepo(_make_key_row(_make_stored_hash(api_key)))
    manager = _make_manager(monkeypatch, repo)
    counter = _Pbkdf2Counter(monkeypatch)

    first = await manager.validate_api_key(api_key)
    assert first is not None
    assert counter.count == 1

    api_key_manager.invalidate_api_key_verify_cache()

    second = await manager.validate_api_key(api_key)
    assert second is not None
    assert counter.count == 2


def test_verify_cache_ttl_expiry(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import (
        _api_key_verify_cache_get,
        _api_key_verify_cache_put,
    )

    fake_now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

    cache_key = ("keyid", "storedhash", "digest")
    _api_key_verify_cache_put(cache_key)

    fake_now[0] += 29.0
    assert _api_key_verify_cache_get(cache_key) is True

    fake_now[0] += 2.0  # past the 30s TTL
    assert _api_key_verify_cache_get(cache_key) is False
    # The expired entry is dropped from the cache on read.
    assert _api_key_verify_cache_get(cache_key) is False


def test_verify_cache_max_entries_fifo_eviction():
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import (
        _API_KEY_VERIFY_CACHE_MAX_ENTRIES,
        _api_key_verify_cache_get,
        _api_key_verify_cache_put,
    )

    for index in range(_API_KEY_VERIFY_CACHE_MAX_ENTRIES + 1):
        _api_key_verify_cache_put((f"kid{index}", f"hash{index}", f"digest{index}"))

    # Oldest entry evicted once the 256-entry bound is exceeded.
    assert _api_key_verify_cache_get(("kid0", "hash0", "digest0")) is False
    # Newest entries survive.
    assert _api_key_verify_cache_get(("kid1", "hash1", "digest1")) is True
    last = _API_KEY_VERIFY_CACHE_MAX_ENTRIES
    assert _api_key_verify_cache_get((f"kid{last}", f"hash{last}", f"digest{last}")) is True


def test_verify_cache_expired_reinsert_does_not_leak_or_evict_fresh_keys(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import api_key_manager
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import (
        _API_KEY_VERIFY_CACHE_MAX_ENTRIES,
        _api_key_verify_cache_get,
        _api_key_verify_cache_put,
    )

    fake_now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

    # Repeatedly expire and re-insert the same key; no secondary structure
    # should accumulate stale entries.
    repeated_key = ("kid_repeat", "hash_repeat", "digest_repeat")
    for _ in range(_API_KEY_VERIFY_CACHE_MAX_ENTRIES * 2):
        _api_key_verify_cache_put(repeated_key)
        fake_now[0] += 31.0
        assert _api_key_verify_cache_get(repeated_key) is False

    # Now fill the cache up to the cap with fresh keys and refresh the oldest one.
    keys = [(f"fresh{i}", f"h{i}", f"d{i}") for i in range(_API_KEY_VERIFY_CACHE_MAX_ENTRIES)]
    for key in keys:
        _api_key_verify_cache_put(key)

    # Refreshing keys[0] moves it to the newest position; inserting one more key
    # must evict keys[1] (the actual oldest), NOT the refreshed keys[0].
    _api_key_verify_cache_put(keys[0])
    extra_key = ("fresh_extra", "h_extra", "d_extra")
    _api_key_verify_cache_put(extra_key)

    assert len(api_key_manager._api_key_verify_cache) == _API_KEY_VERIFY_CACHE_MAX_ENTRIES
    assert _api_key_verify_cache_get(keys[0]) is True
    assert _api_key_verify_cache_get(keys[1]) is False
    assert _api_key_verify_cache_get(extra_key) is True


@pytest.mark.asyncio
async def test_reset_api_key_manager_invalidates_verify_cache():
    from tldw_Server_API.app.core.AuthNZ import api_key_manager

    cache_key = ("reset_kid", "reset_hash", "reset_digest")
    api_key_manager._api_key_verify_cache_put(cache_key)
    assert api_key_manager._api_key_verify_cache_get(cache_key) is True

    await api_key_manager.reset_api_key_manager()

    assert api_key_manager._api_key_verify_cache_get(cache_key) is False
