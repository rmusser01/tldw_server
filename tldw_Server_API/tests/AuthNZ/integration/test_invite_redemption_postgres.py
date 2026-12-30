"""Invitation redemption and timestamp binding through asyncpg."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.org_invites_repo import _postgres_expiry
from tldw_Server_API.tests.helpers import invite_redemption

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class TestPostgresInvites(invite_redemption.TestInviteRedemptionContract):
    @pytest.fixture
    async def invite_pool(self, test_db_pool):
        return test_db_pool

    @pytest.mark.parametrize("aware", [False, True])
    async def test_bindings_on_both_timestamp_schemas(self, grant: tuple, invite_pool, aware: bool) -> None:
        _, invites, _, invite, _, _ = grant
        await invite_pool.execute(
            "ALTER TABLE org_invites ALTER COLUMN expires_at TYPE TIMESTAMPTZ USING expires_at AT TIME ZONE 'UTC'"
            if aware
            else "ALTER TABLE org_invites ALTER COLUMN expires_at TYPE TIMESTAMP USING expires_at AT TIME ZONE 'UTC'"
        )
        # Reconnect after DDL so asyncpg does not reuse the original INSERT codec.
        await invite_pool.pool.expire_connections()
        async with invite_pool.transaction() as conn:
            instant = datetime(2026, 4, 1, 23, 58, tzinfo=timezone.utc)
            for offset in (-7, 9):
                local = instant.astimezone(timezone(timedelta(hours=offset)))
                bound = await _postgres_expiry(conn, local)
                assert bound == (instant if aware else instant.replace(tzinfo=None))
        options = {"org_id": invite["org_id"], "created_by": invite["created_by"]}
        metadata = {"purpose": "team"}
        created = await invites.create_invite(**options, metadata=metadata)
        assert datetime.fromisoformat(created["expires_at"]).tzinfo == timezone.utc
        assert (
            json.loads(await invite_pool.fetchval("SELECT metadata FROM org_invites WHERE id=$1", created["id"]))
            == metadata
        )
        expired = await invites.create_invite(**options, expiry_days=-1)
        rows, count = await invites.list_org_invites(invite["org_id"])
        assert count == 2
        assert {row["id"] for row in rows} == {invite["id"], created["id"]}
        assert await invites.cleanup_expired_invites() == 1
        assert (await invites.get_invite_by_id(expired["id"]))["is_active"] is False
