"""Smart Folder rollout checks shared by HTTP requests, delivery and background work."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable

from ..AuthNZ.repos.users_repo import AuthnzUsersRepo
from ..AuthNZ.settings import get_settings, is_single_user_mode

OwnerCheck = Callable[[], Awaitable[bool]]


def rollout_enabled(owner: str) -> bool:
    """Consult the current allowlist on every attempt, including long-lived workers."""
    return bool(owner) and owner in {user.strip() for user in os.getenv("WATCHLISTS_SMART_FOLDER_USERS", "").split(",")}


async def active_owner(owner: int) -> bool:
    """Validate the configured single user or the current registered account."""
    if is_single_user_mode():
        return owner == int(get_settings().SINGLE_USER_FIXED_ID)
    user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(owner)
    return bool(user and user["is_active"])


def owner_check(owner: int) -> OwnerCheck:
    """Bind the AuthNZ event loop before a worker or HTTP handler offloads a scan."""
    loop = asyncio.get_running_loop()

    async def check() -> bool:
        """Consult live account status without moving the AuthNZ pool to the scanner thread."""
        if asyncio.get_running_loop() is loop:
            return await active_owner(owner)
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(active_owner(owner), loop))

    return check
