"""Connector writes must validate the authenticated owner in the mutation itself."""

from secrets import token_urlsafe

import aiosqlite
import pytest

from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def test_token_rotation_rechecks_account_on_write(monkeypatch):
    """An ownership change after the provider read cancels the pending write."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    async with aiosqlite.connect(":memory:") as db:
        account = await svc.create_account(
            db,
            user_id=1,
            provider="drive",
            display_name="fixture",
            email=None,
            tokens={"access_token": token_urlsafe()},
        )
        original = db.execute

        async def change_owner(sql, *args):
            if "UPDATE external_accounts" in sql and "access_token =" in sql:
                await original("UPDATE external_accounts SET user_id = 2 WHERE id = ?", (account["id"],))
            return await original(sql, *args)

        monkeypatch.setattr(db, "execute", change_owner)
        assert not await svc.update_account_tokens(db, 1, account["id"], {"access_token": token_urlsafe()})


async def test_source_insert_checks_account_and_provider(monkeypatch):
    """An authenticated creation cannot attach a source to a different account."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    async with aiosqlite.connect(":memory:") as db:
        account = await svc.create_account(
            db,
            user_id=1,
            provider="drive",
            display_name="fixture",
            email=None,
            tokens={"access_token": token_urlsafe()},
        )
        options = {"account_id": account["id"], "remote_id": "a", "type_": "file", "path": None, "options": {}}
        for user_id, provider in [(2, "drive"), (1, "onedrive")]:
            with pytest.raises(PermissionError):
                await svc.create_source(db, user_id=user_id, provider=provider, **options)
        assert not await svc.list_sources(db, 1)
        source = await svc.create_source(db, user_id=1, provider="drive", **options)
        assert source["account_id"] == account["id"]
