"""Shared Slack/Discord mutations against real AuthNZ transactions and encrypted maps."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import discord, slack
from tldw_Server_API.app.api.v1.endpoints import integrations_control_plane as control
from tldw_Server_API.app.api.v1.utils.chatops import discord_support, slack_support
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos.workspace_provider_installations_repo import (
    WorkspaceProviderInstallationsRepo,
)
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.Provider_Credentials import user_provider_secrets as crypto
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo
from tldw_Server_API.tests._chatops_helpers.fake_oauth_repos import FakeOAuthStateRepo

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request):
    if request.param == "postgres":
        request.getfixturevalue("isolated_test_environment")
    return request.param


@pytest.fixture
async def stores(backend, tmp_path, monkeypatch):
    if backend == "sqlite":
        path = tmp_path / "auth.db"
        ensure_authnz_tables(path)
        pool = DatabasePool(get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{path}"}))
    else:
        pool = DatabasePool()
    await pool.initialize()
    try:
        assert (pool.pool is not None) == (backend == "postgres")
        users = UsersDB(pool)
        await users.initialize(ensure_schema=False)
        owners = []
        for i in range(2):
            row = await users.create_user(
                username=f"chatops-{i}",
                email=f"chatops-{i}@example.test",
                password_hash=uuid4().hex,
                role="user",
                is_active=True,
                is_verified=True,
            )
            owners.append(int(row["id"]))
        await AuthnzUserProviderSecretsRepo(pool).ensure_tables()
        await WorkspaceProviderInstallationsRepo(pool).ensure_tables()
        test_key = base64.b64encode(os.urandom(32)).decode()
        monkeypatch.setattr(crypto, "_get_byok_keys", lambda: (test_key, None))
        yield pool, owners
    finally:
        await pool.close()


@pytest.fixture(params=["slack", "discord"])
async def api(stores, request, monkeypatch):
    pool, owners = stores
    provider = request.param
    endpoint, support, entity = (
        (slack, slack_support, "team") if provider == "slack" else (discord, discord_support, "guild")
    )
    encrypt = getattr(support, f"_encrypt_{provider}_payload")
    decrypt = getattr(support, f"_decrypt_{provider}_payload")
    state = FakeOAuthStateRepo()

    async def get_state():
        return state

    async def secrets():
        return AuthnzUserProviderSecretsRepo(pool)

    async def registry():
        return WorkspaceProviderInstallationsRepo(pool)

    async def exchange(*, token_url, form_data):
        key = form_data["code"]
        return {
            "ok": True,
            entity: {"id": key, "name": f"Workspace {key}"},
            "access_token": f"private-{key}",
            "scope": f"scope-{key}",
            "authed_user": {"id": f"chat-{key}"},
            "bot_user_id": f"bot-{key}",
            "refresh_token": f"refresh-{key}",
        }

    async def resolve(_request, user_id):
        return user_id + 100

    monkeypatch.setattr(endpoint, "_oauth_client_id", lambda: "local")
    monkeypatch.setattr(endpoint, "_oauth_client_secret", lambda: uuid4().hex)
    monkeypatch.setattr(endpoint, "_get_workspace_provider_installations_repo", registry)
    monkeypatch.setattr(endpoint, "_resolve_workspace_org_id", resolve)
    monkeypatch.setattr(support, "_get_oauth_state_repo", get_state)
    monkeypatch.setattr(support, "_get_user_secret_repo", secrets)
    monkeypatch.setattr(support, f"_{provider}_oauth_token_exchange", exchange)

    async def install(key, owner=owners[0]):
        nonce = uuid4().hex
        state.states[nonce] = {
            "provider": provider,
            "user_id": owner,
            "redirect_uri": "https://example.test/redirect",
            "pkce_verifier_encrypted": encrypt({"org_id": owner + 100}),
        }
        return await getattr(endpoint, f"{provider}_oauth_callback")(key, nonce)

    async def disable(key):
        return await getattr(endpoint, f"{provider}_admin_set_installation_state")(
            None, key, {"disabled": True}, SimpleNamespace(id=owners[0])
        )

    async def delete(key):
        return await getattr(endpoint, f"{provider}_admin_delete_installation")(
            None, key, SimpleNamespace(id=owners[0])
        )

    async def read(owner=owners[0]):
        row = await (await secrets()).fetch_secret_for_user(owner, provider)
        entries = await (await registry()).list_installations(org_id=owner + 100, provider=provider)
        return row, {r["external_id"]: r["disabled"] for r in entries}

    async def check(expected, owner=owners[0]):
        row, entries = await read(owner)
        assert entries == expected
        if not expected:
            assert row is None
            return
        assert row and "private-" not in row["encrypted_blob"]
        metadata = json.loads(row["metadata"])
        assert metadata["installation_count"] == len(expected)
        assert metadata["active_installation_count"] == sum(not disabled for disabled in expected.values())
        records = decrypt(row["encrypted_blob"])["installations"]
        assert {key: bool(record["disabled"]) for key, record in records.items()} == expected
        for key, record in records.items():
            assert record["access_token"] == f"private-{key}"
            assert record["scope"] == f"scope-{key}"
            assert record["installed_by"] == owner
            if provider == "slack":
                assert record["authed_user_id"] == f"chat-{key}"
                assert record["bot_user_id"] == f"bot-{key}"
            else:
                assert record["refresh_token"] == f"refresh-{key}"
        public = await getattr(endpoint, f"{provider}_admin_list_installations")(SimpleNamespace(id=owner))
        assert "private-" not in json.dumps(public)
        assert "refresh-" not in json.dumps(public)

    return SimpleNamespace(
        install=install,
        disable=disable,
        delete=delete,
        read=read,
        check=check,
        provider=provider,
        owners=owners,
        encrypt=encrypt,
        decrypt=decrypt,
        secrets=await secrets(),
        registry=await registry(),
        entity=entity,
    )


async def test_concurrent_first_installs_then_install_disable_delete(api, monkeypatch):
    """Start independent transactions together, including the initial absent map."""
    fetch = AuthnzUserProviderSecretsRepo.fetch_secret_for_user

    async def overlap(*actions):
        ready = asyncio.Event()
        seen = 0

        async def hold_read(*args, **kwargs):
            nonlocal seen
            result = await fetch(*args, **kwargs)
            seen += 1
            if seen == len(actions):
                ready.set()
            # An unlocked read allows everyone to see the same map. A serialized
            # reader can make progress only after the first writer releases it.
            try:
                await asyncio.wait_for(ready.wait(), timeout=0.25)
            except TimeoutError:
                ready.set()
            return result

        with monkeypatch.context() as patch:
            patch.setattr(AuthnzUserProviderSecretsRepo, "fetch_secret_for_user", hold_read)
            results = await asyncio.gather(*actions)
        assert all(result["ok"] for result in results)

    await overlap(api.install("A"), api.install("B"))
    await api.check({"A": False, "B": False})
    await api.install("A", api.owners[1])
    await overlap(api.disable("A"), api.delete("B"), api.install("C"))
    await api.check({"A": True, "C": False})
    await api.check({"A": False}, api.owners[1])


async def test_registry_failure_rolls_back_and_retry_preserves_siblings(api, monkeypatch):
    await api.install("A")
    for method, action, key in [
        ("upsert_installation", api.install, "B"),
        ("set_disabled", api.disable, "A"),
        ("delete_installation", api.delete, "B"),
    ]:
        before = await api.read()
        original = getattr(WorkspaceProviderInstallationsRepo, method)

        async def fail_after_write(*args, original=original, **kwargs):
            await original(*args, **kwargs)
            raise RuntimeError("private-diagnostic")

        with monkeypatch.context() as patch:
            patch.setattr(WorkspaceProviderInstallationsRepo, method, fail_after_write)
            with pytest.raises(HTTPException) as exc:
                await action(key)
        assert exc.value.status_code == 503
        assert "private-" not in str(exc.value)
        assert await api.read() == before
        await api.install(f"sibling-{key}-{method}")
        await action(key)
    await api.check(
        {
            "A": True,
            "sibling-B-upsert_installation": False,
            "sibling-A-set_disabled": False,
            "sibling-B-delete_installation": False,
        }
    )


async def test_legacy_map_and_final_revocation(api):
    owner = api.owners[0]
    legacy = {
        "installations": {"legacy": {f"{api.entity}_id": "legacy", "access_token": uuid4().hex, "custom": "kept"}},
        "old_field": 7,
    }
    await api.secrets.upsert_secret(
        user_id=owner,
        provider=api.provider,
        encrypted_blob=api.encrypt(legacy),
        metadata=None,
        key_hint=None,
        updated_at=datetime.now(timezone.utc),
    )
    await api.registry.upsert_installation(
        org_id=owner + 100, provider=api.provider, external_id="legacy", installed_by_user_id=owner
    )
    await api.install("A")
    await api.disable("legacy")
    row, registry = await api.read()
    assert registry == {"legacy": True, "A": False}
    saved = api.decrypt(row["encrypted_blob"])
    assert saved["old_field"] == 7
    assert saved["installations"]["legacy"] == {**legacy["installations"]["legacy"], "disabled": True}
    await api.delete("legacy")
    await api.delete("A")
    await api.check({})
    with pytest.raises(HTTPException) as exc:
        await api.delete("A")
    assert exc.value.status_code == 404


async def test_unreadable_map_cannot_be_overwritten(api, monkeypatch):
    await api.install("A")
    before = await api.read()
    with monkeypatch.context() as patch:
        patch.setattr(crypto, "_get_byok_keys", lambda: (None, None))
        with pytest.raises(HTTPException) as exc:
            await api.disable("A")
        assert exc.value.status_code == 503
    assert await api.read() == before


async def test_interrupted_last_delete_and_missed_updates_keep_both_stores(api, monkeypatch):
    await api.install("A")
    before = await api.read()

    async def cancel(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(WorkspaceProviderInstallationsRepo, "delete_installation", cancel)
        with pytest.raises(asyncio.CancelledError):
            await api.delete("A")
    assert await api.read() == before

    async def no_row(*args, **kwargs):
        return False

    for repo, method in [
        (WorkspaceProviderInstallationsRepo, "set_disabled"),
        (AuthnzUserProviderSecretsRepo, "upsert_secret"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(repo, method, no_row)
            with pytest.raises(HTTPException) as exc:
                await api.disable("A")
        assert exc.value.status_code == 503
        assert await api.read() == before

    await api.delete("A")
    await api.check({})


async def _bulk_action(api, *, delete):
    owner = api.owners[0]
    service = control.IntegrationsControlPlaneService(
        user_provider_secrets_repo=api.secrets,
        workspace_installations_repo=api.registry,
        org_provider_secrets_repo=None,
    )
    args: dict[str, Any] = {
        "provider": api.provider,
        "connection_id": f"personal:{api.provider}",
        "request": None,
        "principal": SimpleNamespace(user_id=owner, active_org_id=owner + 100, org_ids=[owner + 100]),
        "user": SimpleNamespace(id=owner),
        "service": service,
    }
    if delete:
        return await control.delete_personal_integration(**args)
    return await control.update_personal_integration(
        payload=control.PersonalIntegrationUpdateRequest(enabled=False), **args
    )


async def test_bulk_mutations_serialize_with_install_and_roll_back_all_rows(api, monkeypatch):
    await api.install("A", api.owners[1])
    fetch = AuthnzUserProviderSecretsRepo.fetch_secret_for_user
    for delete, method in [(False, "set_disabled"), (True, "delete_installation")]:
        await api.install("A")
        await api.install("B")
        # A missing workspace row must also roll back changes to earlier siblings.
        assert await api.registry.delete_installation(
            org_id=api.owners[0] + 100, provider=api.provider, external_id="B"
        )
        missing = await api.read()
        with pytest.raises(HTTPException) as exc:
            await _bulk_action(api, delete=delete)
        assert exc.value.status_code == 503
        assert await api.read() == missing

        await api.install("B")
        before = await api.read()
        original = getattr(WorkspaceProviderInstallationsRepo, method)
        changed = []

        async def fail_second(*args, original=original, changed=changed, **kwargs):
            changed.append(kwargs["external_id"])
            if len(changed) == 2:
                raise RuntimeError("private-diagnostic")
            return await original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(WorkspaceProviderInstallationsRepo, method, fail_second)
            with pytest.raises(HTTPException) as exc:
                await _bulk_action(api, delete=delete)
        assert exc.value.status_code == 503
        assert "private-" not in str(exc.value)
        assert len(changed) == 2
        assert await api.read() == before

        # Start an install after the bulk read, while its transaction still owns the map.
        ready, release = asyncio.Event(), asyncio.Event()

        async def hold_bulk(*args, ready=ready, release=release, **kwargs):
            row = await fetch(*args, **kwargs)
            if not ready.is_set():
                ready.set()
                await release.wait()
            return row

        with monkeypatch.context() as patch:
            patch.setattr(AuthnzUserProviderSecretsRepo, "fetch_secret_for_user", hold_bulk)
            bulk = asyncio.create_task(_bulk_action(api, delete=delete))
            await asyncio.wait_for(ready.wait(), timeout=5)
            install = asyncio.create_task(api.install("D" if delete else "C"))
            await asyncio.wait({install}, timeout=0.25)
            release.set()
            await asyncio.gather(bulk, install)
        await api.check({"D": False} if delete else {"A": True, "B": True, "C": False})
        await api.check({"A": False}, api.owners[1])
