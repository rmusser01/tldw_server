"""TASK-15642 on PostgreSQL: the scheduler's purge deletes only token_blacklist rows that are past their expiry."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ import token_blacklist
from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler
from tldw_Server_API.tests.helpers.pg_env import get_pg_env

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_purge_deletes_only_rows_past_their_expiry_postgres(isolated_test_environment, monkeypatch) -> None:
    client, db_name = isolated_test_environment
    pg = get_pg_env()
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC, as revoke_token stores an expiry
    monkeypatch.setattr(token_blacklist, "_token_blacklist", None)
    conn = await asyncpg.connect(host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=db_name)
    try:
        await conn.executemany(
            "INSERT INTO token_blacklist (jti, token_type, expires_at) VALUES ($1, 'access', $2)",
            [("past", now - timedelta(hours=1)), ("future", now + timedelta(hours=1))],
        )
        # On the app's event loop: the purge uses the process pool, which belongs to that loop.
        client.portal.call(AuthNZScheduler()._cleanup_expired_blacklist_tokens)
        remaining = [row["jti"] for row in await conn.fetch("SELECT jti FROM token_blacklist")]
    finally:
        await conn.close()
    assert remaining == ["future"]
