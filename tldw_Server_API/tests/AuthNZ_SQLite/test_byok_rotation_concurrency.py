"""Interleave real credential writes with a managed BYOK rotation on both engines."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from functools import partial
from io import StringIO

import pytest
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.Provider_Credentials import byok_rotation
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import (
    AuthnzOrgProviderSecretsRepo,
)
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import (
    AuthnzUserProviderSecretsRepo,
)
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import (
    build_secret_payload,
    decrypt_byok_payload,
    dumps_envelope,
    encrypt_byok_payload,
    loads_envelope,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_provider_scope_resolution_sqlite import seed_scope_state

pytestmark = [pytest.mark.integration, pytest.mark.asyncio, pytest.mark.concurrent]


def _set_keys(monkeypatch: pytest.MonkeyPatch, primary: bytes, secondary: bytes = b"") -> None:
    """Use only synthetic key material, with the old key available during rotation."""
    monkeypatch.setenv("BYOK_ENCRYPTION_KEY", base64.b64encode(primary * 32).decode())
    monkeypatch.setenv("BYOK_SECONDARY_ENCRYPTION_KEY", base64.b64encode(secondary * 32).decode())
    reset_settings()


def _encrypt(value: str) -> str:
    return dumps_envelope(encrypt_byok_payload(build_secret_payload(value)))


def _credentials(pool: DatabasePool, state: dict, scope: str):
    """Bind repository operations to one owner and use physical deletion for the purge case."""
    if scope == "user":
        users = AuthnzUserProviderSecretsRepo(pool)
        return (
            partial(users.upsert_secret, user_id=state["user"]),
            partial(users.fetch_secret_for_user, state["user"]),
            partial(users.delete_secret, state["user"]),
            "DELETE FROM user_provider_secrets WHERE id = ?",
        )
    orgs = AuthnzOrgProviderSecretsRepo(pool)
    return (
        partial(orgs.upsert_secret, scope_type="org", scope_id=state["org"]),
        partial(orgs.fetch_secret, "org", state["org"]),
        partial(orgs.delete_secret, "org", state["org"]),
        "DELETE FROM org_provider_secrets WHERE id = ?",
    )


async def _run_interleaved(
    rotate: Callable[[], Awaitable[byok_rotation.RotationSummary]],
    write: Callable[[], Awaitable[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[byok_rotation.RotationSummary, str]:
    """Pause after the page read without holding a database connection or faking a write."""
    snapshot_ready = asyncio.Event()
    committed = asyncio.Event()
    apply_update = byok_rotation._apply_update_if_unchanged

    async def pause_before_update(executor, **kwargs):
        snapshot_ready.set()
        await committed.wait()
        return await apply_update(executor, **kwargs)

    async def change_page() -> None:
        await snapshot_ready.wait()
        try:
            await write()
        finally:
            committed.set()

    logs = StringIO()
    sink = logger.add(logs, filter=byok_rotation.__name__)
    try:
        with monkeypatch.context() as racing:
            racing.setattr(byok_rotation, "_apply_update_if_unchanged", pause_before_update)
            result, _ = await asyncio.wait_for(asyncio.gather(rotate(), change_page()), timeout=20)
    finally:
        logger.remove(sink)
    return result, logs.getvalue()


async def exercise_rotation(pool: DatabasePool, scope: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A writer commits after the first page is read and before its first update."""
    state = await seed_scope_state(pool)
    upsert, fetch, revoke, purge = _credentials(pool, state, scope)
    table = f"{scope}_provider_secrets"
    rotate = partial(byok_rotation.rotate_byok_secrets, pool=pool, batch_size=3)
    _set_keys(monkeypatch, b"a")
    # A live worker may still be configured with the old primary during the rollout.
    winner = _encrypt("synthetic-replacement")
    originals = {}
    for provider in ("anthropic", "cohere", "mistral", "groq"):
        originals[provider] = _encrypt(f"synthetic-original-{provider}")
        await upsert(
            provider=provider,
            encrypted_blob=originals[provider],
            key_hint=None,
            metadata=None,
            updated_at=datetime.now(timezone.utc),
        )

    _set_keys(monkeypatch, b"b", b"a")
    preview = await rotate(dry_run=True)
    assert preview.dry_run
    assert preview.total == byok_rotation.RotationStats(processed=4, updated=4)
    for provider, original in originals.items():
        assert (await fetch(provider))["encrypted_blob"] == original

    async def change_credentials() -> None:
        await upsert(
            provider="anthropic",
            encrypted_blob=winner,
            key_hint="last",
            metadata=None,
            updated_at=datetime.now(timezone.utc),
        )
        await pool.execute(purge, (await fetch("cohere"))["id"])
        assert await revoke("mistral")

    result, logs = await _run_interleaved(rotate, change_credentials, monkeypatch)

    # Conflicts count as failures to prevent premature retirement of the secondary key.
    assert (await fetch("anthropic"))["encrypted_blob"] == winner
    assert await fetch("cohere", include_revoked=True) is None
    assert await fetch("mistral") is None
    assert result.tables[table] == result.total == byok_rotation.RotationStats(processed=4, updated=2, failed=2)
    assert logs.count("BYOK rotation CAS conflict") == 2
    assert all(value not in logs for value in ("synthetic-", winner, *originals.values()))

    # The second page is complete even though the first page had conflicts.
    _set_keys(monkeypatch, b"b")
    last = await fetch("groq")
    assert decrypt_byok_payload(loads_envelope(last["encrypted_blob"]))["api_key"] == "synthetic-original-groq"

    _set_keys(monkeypatch, b"b", b"a")
    retry = await rotate()
    assert retry.total == byok_rotation.RotationStats(processed=3, updated=3)
    _set_keys(monkeypatch, b"b")
    replacement = await fetch("anthropic")
    assert replacement["key_hint"] == "last"
    assert decrypt_byok_payload(loads_envelope(replacement["encrypted_blob"]))["api_key"] == "synthetic-replacement"
    assert await fetch("cohere", include_revoked=True) is None
    assert await fetch("mistral") is None


@pytest.mark.parametrize("scope", ["user", "org"])
async def test_rotation_preserves_concurrent_changes_sqlite(tmp_path, monkeypatch, fresh_services, scope):
    from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite

    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    try:
        await exercise_rotation(state["pool"], scope, monkeypatch)
    finally:
        reset_settings()
