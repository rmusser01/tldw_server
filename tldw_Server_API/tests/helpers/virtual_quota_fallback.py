"""Verify fallback and subsequent shared accounting on an initialized test database."""

from contextlib import asynccontextmanager
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ import quotas
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def verify_quota_recovery(pool: DatabasePool, key_id: int) -> None:
    """Roll back after each real upsert, then restore the shared counter path."""
    jti = uuid4().hex
    counter = "call@" + jti

    class InterruptedPool:
        def __init__(self):
            self.pool = pool.pool
            self.completed = 0

        @asynccontextmanager
        async def transaction(self):
            async with pool.transaction() as conn:
                yield conn
                self.completed += 1
                raise OSError("simulated rollback before commit")

    unavailable = InterruptedPool()
    for consume, identifier in (
        (quotas.increment_and_check_jwt_quota, jti),
        (quotas.increment_and_check_api_key_quota, key_id),
    ):
        assert await consume(unavailable, identifier, counter, 1) == (True, 1)
        assert not (await consume(unavailable, identifier, counter, 1))[0]
        # Persistent counter wins on recovery, even with a full local bucket.
        assert await consume(pool, identifier, counter, 1) == (True, 1)
        assert await consume(pool, identifier, counter, 1) == (False, 2)
        assert not (await consume(unavailable, identifier, counter, 1))[0]
    assert unavailable.completed == 6
