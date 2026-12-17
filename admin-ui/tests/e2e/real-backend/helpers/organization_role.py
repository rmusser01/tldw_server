"""Give the disposable owner fixture explicit directory access for a single browser test."""

import asyncio
import os
import sys
from pathlib import Path


async def main(action: str) -> None:
    """Only operate on the known owner in a temporary Playwright SQLite database."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    if os.environ.get("ENABLE_ADMIN_E2E_TEST_MODE") != "true":
        raise ValueError("Requires the admin E2E backend")
    pool = await get_db_pool()
    try:
        temporary_root = Path(os.environ["ADMIN_E2E_TEMP_ROOT"]).resolve()
        if not Path(pool.db_path).resolve().is_relative_to(temporary_root):
            raise ValueError("Expected a temporary SQLite fixture")
        repo = await AuthnzUsersRepo.from_pool()
        owner = await repo.get_user_by_username("owner")
        if not owner or owner["email"] != "owner@example.local" or owner["role"] != "owner":
            raise ValueError("Expected the seeded organization owner")
        assignment = {"user_id": int(owner["id"]), "role_name": "admin"}
        if action == "enable":
            if await repo.has_role_assignment(**assignment):
                raise ValueError("Fixture already has directory access")
            await repo.assign_role_if_missing(**assignment)
        elif action == "restore":
            await repo.remove_role_if_present(**assignment)
        else:
            raise ValueError("Unknown role fixture action")
    finally:
        await reset_db_pool()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
