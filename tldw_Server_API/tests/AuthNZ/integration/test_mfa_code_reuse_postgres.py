"""Each TOTP code signs in once, on PostgreSQL (F4).

The HTTP tests are the SQLite module's, imported below and run here through ``two_user_client`` on PostgreSQL. The
race test is PostgreSQL's own: two sign-ins that matched the same time step both reach the upsert.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
from tldw_Server_API.tests.AuthNZ.integration.test_account_lock_postgres import lock_db  # noqa: F401 - fixture
from tldw_Server_API.tests.AuthNZ.integration.test_identity_write_limits_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_mfa_code_reuse_sqlite import (  # noqa: F401 - collected here
    test_a_totp_code_signs_in_once,
    test_the_code_that_turned_mfa_on_does_not_sign_in,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_a_time_step_is_recorded_once_when_two_sign_ins_race_pg(lock_db):  # noqa: F811 - lock_db is the imported fixture
    """The second upsert waits for the first one's commit, then sees its step and writes nothing."""
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    repo = AuthnzRateLimitsRepo(lock_db.pool)
    await repo.ensure_schema()
    pg = get_pg_env()
    a = await asyncpg.connect(
        host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=lock_db.db_name
    )
    b = await asyncpg.connect(
        host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=lock_db.db_name
    )
    second = None
    try:
        a_tx = a.transaction()
        await a_tx.start()
        step = {"identifier": "user:4242", "attempt_type": "totp_step"}
        assert await repo.set_count_if_greater(**step, value=1000, now=datetime.now(timezone.utc), conn=a) is True
        second = asyncio.create_task(
            repo.set_count_if_greater(**step, value=1000, now=datetime.now(timezone.utc), conn=b)
        )
        b_pid = b.get_server_pid()
        deadline = asyncio.get_running_loop().time() + 5.0
        waiting = False
        while asyncio.get_running_loop().time() < deadline:
            waiting = bool(
                await a.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE pid = $1 AND NOT granted)",
                    b_pid,
                )
            )
            if waiting:
                break
            await asyncio.sleep(0.02)
        assert waiting, "second transaction did not block on row lock before commit"
        assert not second.done()
        await a_tx.commit()
        assert await second is False
        assert await repo.set_count_if_greater(**step, value=1001, now=datetime.now(timezone.utc), conn=b) is True
    finally:
        if second is not None and not second.done():  # a failed assert above leaves it waiting on A's row
            second.cancel()
            await asyncio.gather(second, return_exceptions=True)
        await a.close()
        await b.close()
