"""Contracts for memoized HMAC key derivation.

The KDF is deliberately expensive -- 100,000 PBKDF2 rounds -- and API key
validation re-derived it several times per request. Memoizing it is only safe
while it stays indistinguishable from deriving every time, so these pin the
properties that make it so.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import crypto_utils
from tldw_Server_API.app.core.AuthNZ.crypto_utils import (
    derive_hmac_key_from_source,
    reset_hmac_key_cache,
)


def _uncached(source: bytes, *, legacy: bool = False) -> bytes:
    """Derive without touching the cache, the way the code used to."""
    salt = (
        crypto_utils._HMAC_KDF_SALT_LEGACY
        if legacy
        else crypto_utils._derive_hmac_kdf_salt(source)
    )
    return hashlib.pbkdf2_hmac(
        "sha256",
        source,
        salt,
        crypto_utils._HMAC_KDF_ITERATIONS,
        dklen=crypto_utils._HMAC_KDF_DKLEN,
    )


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_hmac_key_cache()
    yield
    reset_hmac_key_cache()


@pytest.mark.unit
@pytest.mark.parametrize("legacy", [False, True])
def test_cached_key_matches_deriving_every_time(legacy: bool) -> None:
    """The whole point: caching must not change the derived key."""
    secret = b"a-server-secret"

    first = derive_hmac_key_from_source(secret, legacy=legacy)
    second = derive_hmac_key_from_source(secret, legacy=legacy)

    assert first == _uncached(secret, legacy=legacy)
    assert second == first


@pytest.mark.unit
def test_different_secrets_derive_different_keys() -> None:
    """A cache that collided across secrets would be a key-confusion bug."""
    assert derive_hmac_key_from_source(b"one") != derive_hmac_key_from_source(b"two")


@pytest.mark.unit
def test_legacy_salt_is_a_separate_entry() -> None:
    """Same secret, different salt mode, different key."""
    secret = b"a-server-secret"

    assert derive_hmac_key_from_source(secret) != derive_hmac_key_from_source(
        secret, legacy=True
    )


@pytest.mark.unit
def test_cache_is_keyed_by_fingerprint_not_by_the_secret() -> None:
    """The cache must not be another long-lived copy of the configured secret."""
    secret = b"a-server-secret"
    derive_hmac_key_from_source(secret)

    keys = list(crypto_utils._HMAC_KEY_CACHE)
    assert (hashlib.sha256(secret).digest(), False) in keys
    assert all(secret != key[0] for key in keys), "the raw secret is a cache key"


@pytest.mark.unit
def test_cache_is_bounded() -> None:
    """Secret rotation and per-test settings churn must not grow it forever."""
    for index in range(crypto_utils._HMAC_KEY_CACHE_MAXSIZE * 4):
        derive_hmac_key_from_source(f"secret-{index}".encode())

    assert len(crypto_utils._HMAC_KEY_CACHE) == crypto_utils._HMAC_KEY_CACHE_MAXSIZE


@pytest.mark.unit
def test_reset_forces_the_next_derivation_to_run_again() -> None:
    """Tests that rotate a secret in place depend on this."""
    secret = b"a-server-secret"
    derive_hmac_key_from_source(secret)
    assert crypto_utils._HMAC_KEY_CACHE

    reset_hmac_key_cache()

    assert not crypto_utils._HMAC_KEY_CACHE
    assert derive_hmac_key_from_source(secret) == _uncached(secret)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_warm_fallback_cannot_escape_test_mode(monkeypatch):
    settings = SimpleNamespace(AUTH_MODE="multi_user")
    monkeypatch.setenv("TEST_MODE", "1")
    await crypto_utils.prepare_hmac_keys(settings)
    assert crypto_utils.derive_hmac_key_candidates(settings)
    monkeypatch.delenv("TEST_MODE")
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_ALLOW_TEST_FALLBACK_KEYS", raising=False)
    with pytest.raises(ValueError, match="configured secret"):
        await crypto_utils.prepare_hmac_keys(settings)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_cold_lookup_leaves_a_single_derivation_for_waiters(monkeypatch):
    """A burst must not occupy one default executor thread per waiting request."""
    settings = SimpleNamespace(AUTH_MODE="multi_user", JWT_SECRET_KEY=secrets.token_hex(32))
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    submitted = 0
    submit = loop.run_in_executor
    real_kdf = hashlib.pbkdf2_hmac
    calls = []

    def track_submission(*args, **kwargs):
        nonlocal submitted
        submitted += 1
        return submit(*args, **kwargs)

    def blocked(*args, **kwargs):
        calls.append(args[2])
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return real_kdf(*args, **kwargs)

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", blocked)
    monkeypatch.setattr(loop, "run_in_executor", track_submission)
    first = asyncio.create_task(crypto_utils.prepare_hmac_keys(settings))
    try:
        await asyncio.wait_for(started.wait(), 3)
        followers = [asyncio.create_task(crypto_utils.prepare_hmac_keys(settings)) for _ in range(8)]
        await asyncio.sleep(0)
        pending_workers = submitted
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()
    await asyncio.wait_for(asyncio.gather(*followers), 5)
    assert pending_workers == 1
    assert len(calls) == len(set(calls)) == 2
    assert len(crypto_utils.derive_hmac_key_candidates(settings)) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reset_detaches_running_derivation_and_failure_can_retry(monkeypatch):
    """No old result is retained after a reset, and no failed reservation persists."""
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    real_kdf = hashlib.pbkdf2_hmac

    def blocked(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return real_kdf(*args, **kwargs)

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic KDF failure")

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", blocked)
    old = asyncio.create_task(asyncio.to_thread(derive_hmac_key_from_source, "old"))
    try:
        await asyncio.wait_for(started.wait(), 3)
        reset_hmac_key_cache()
    finally:
        release.set()
    assert await old
    assert not crypto_utils._HMAC_KEY_CACHE
    monkeypatch.setattr(hashlib, "pbkdf2_hmac", unavailable)
    with pytest.raises(RuntimeError, match="synthetic KDF failure"):
        await asyncio.to_thread(derive_hmac_key_from_source, "old")
    monkeypatch.setattr(hashlib, "pbkdf2_hmac", real_kdf)
    assert await asyncio.to_thread(derive_hmac_key_from_source, "old") == _uncached(b"old")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_executor_rejection_releases_cold_reservation(monkeypatch):
    """A pool that is shutting down cannot strand the next caller."""
    settings = SimpleNamespace(AUTH_MODE="multi_user", JWT_SECRET_KEY=secrets.token_hex(32))

    def reject(*args, **kwargs):
        raise RuntimeError("synthetic executor rejection")

    with monkeypatch.context() as patch:
        patch.setattr(asyncio.get_running_loop(), "run_in_executor", reject)
        with pytest.raises(RuntimeError, match="synthetic executor rejection"):
            await crypto_utils.prepare_hmac_keys(settings)
    await asyncio.wait_for(crypto_utils.prepare_hmac_keys(settings), 2)
    assert len(crypto_utils.derive_hmac_key_candidates(settings)) == 2


@pytest.mark.unit
def test_sync_worker_can_finish_a_derivation_queued_behind_it(monkeypatch):
    """A synchronous caller occupying the last executor slot must be able to make progress."""
    source = b"server-configuration"
    expected = _uncached(source)
    original = hashlib.pbkdf2_hmac
    calls = 0

    def tracked(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", tracked)
    key = hashlib.sha256(source).digest(), False
    queued, owner = crypto_utils._reserve_hmac_key(key)
    assert owner
    with ThreadPoolExecutor(max_workers=1) as pool:
        reader = pool.submit(derive_hmac_key_from_source, source)
        try:
            assert reader.result(timeout=2) == expected
        finally:
            # The queued job may still start after the earlier reader finishes.
            assert crypto_utils._derive_reserved_key(source, key, queued) == expected
    assert calls == 1
