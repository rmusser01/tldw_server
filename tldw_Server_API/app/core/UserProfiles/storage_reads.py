"""Command-owned discovery acquisition; supplied-connection reads stay passive."""

from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from tldw_Server_API.app.core.AuthNZ.exceptions import ConnectionPoolExhaustedError
from tldw_Server_API.app.core.AuthNZ.transaction_policy import AuthnzTransactionPolicy
from tldw_Server_API.app.core.exceptions import ProfileDatabaseBusy


@asynccontextmanager
async def acquire_command_read(pool: Any, policy: AuthnzTransactionPolicy):
    """Map acquisition exhaustion only, never retry or reclassify the read body."""
    async with AsyncExitStack() as stack:
        try:
            conn = await stack.enter_async_context(pool.acquire(timeout=policy.db_pool_acquire_timeout_seconds))
        except (TimeoutError, ConnectionPoolExhaustedError):
            raise ProfileDatabaseBusy(retry_after_seconds=policy.busy_retry_after_seconds) from None
        yield conn


class CommandMembershipReader:
    """Use the existing repository's connection-only APIs with one resolved policy."""

    def __init__(self, repo: Any, *, policy: AuthnzTransactionPolicy) -> None:
        self._repo = repo
        self._policy = policy

    async def _read(self, method: Any, identifier: int) -> Any:
        async with acquire_command_read(self._repo.db_pool, self._policy) as conn:
            return await method(identifier, conn=conn)

    async def list_org_memberships_for_user(self, user_id: int) -> list[dict[str, Any]]:
        return await self._read(self._repo.list_org_memberships_for_user, user_id)

    async def list_memberships_for_user(self, user_id: int) -> list[dict[str, Any]]:
        return await self._read(self._repo.list_memberships_for_user, user_id)

    async def get_team_parent_organization_id(self, team_id: int) -> int | None:
        return await self._read(self._repo.get_team_parent_organization_id, team_id)
