"""Owner iteration shared by the background workers that visit every owner's ChaChaNotes database.

The Notes Trash retention job (``notes_trash_purge_service.py``) and the Sync v2
outbox drain (``sync_outbox_drain_service.py``) walk owners the same way:

* owners come from AuthNZ, a page at a time in id order (``list_owner_ids_page``);
* each owner's database is opened the Postgres-aware way, with that owner as
  ``client_id``, so on PostgreSQL the session is scoped to the owner's rows by
  row-level security;
* on SQLite an owner who has no ChaChaNotes file is passed over without one being
  created;
* the worker sleeps between passes until its stop event is set.

Keeping these here means the two workers cannot drift apart.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

OwnerPage = Callable[[int | None, int], Awaitable[list[int]]]
OpenOwnerDatabase = Callable[[int], Awaitable[Any | None]]

OWNER_PAGE_SIZE = 100


async def iter_owner_ids(
    list_owner_page: OwnerPage,
    *,
    page_size: int,
    stop_requested: Callable[[], bool],
) -> AsyncIterator[int]:
    """Yield every owner id, a page at a time, until the pages run out or a stop is requested.

    ``stop_requested`` is checked before each page and before each owner, so a
    worker stops between owners.
    """
    after_id: int | None = None
    while not stop_requested():
        page = await list_owner_page(after_id, page_size)
        for owner in page:
            if stop_requested():
                return
            yield owner
        if len(page) < page_size:
            return
        after_id = page[-1]


async def authnz_owner_page() -> OwnerPage:
    """Return a pager over AuthNZ owner ids; raises while the AuthNZ pool is not ready."""
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    users = await AuthnzUsersRepo.from_pool()

    async def page(after_id: int | None, limit: int) -> list[int]:
        rows = await users.list_owner_ids_page(after_id=after_id, limit=limit)
        return [int(row["id"]) for row in rows]

    return page


async def open_owner_chacha_database(owner: int) -> Any | None:
    """Open the owner's ChaChaNotes database, or return ``None`` when the owner has none.

    On SQLite an owner who never used Notes or chats has no ChaChaNotes file.
    Opening it through ``get_chacha_db_for_user_id`` would create the file, seed
    the bundled character and take a slot in the instance cache, so such an owner
    is passed over.

    On PostgreSQL every owner's rows live in one shared database, so the open
    creates no database. It still seeds the bundled character, as any first open
    does. The owner is the ``client_id``, which scopes the session to the owner's
    rows under row-level security; a cheaper check would read the owner's rows
    from outside that session, which the per-owner policies scope out.
    """
    from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id

    if await asyncio.to_thread(sqlite_chacha_database_missing, int(owner)):
        return None
    return await get_chacha_db_for_user_id(int(owner), client_id=str(owner))


def sqlite_chacha_database_missing(owner: int) -> bool:
    """On SQLite, whether the owner's ChaChaNotes file does not exist; never creates a directory."""
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    if DB_Manager.content_db_settings.backend_type != BackendType.SQLITE:
        return False
    owner_dir = DatabasePaths.resolve_user_base_directory(owner)
    return not (owner_dir / DatabasePaths.CHACHA_DB_NAME).is_file()


async def wait_for_next_pass(stop_event: asyncio.Event, interval_sec: float) -> None:
    """Sleep until the next pass, or until the worker is asked to stop."""
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
    except asyncio.TimeoutError:
        pass


__all__ = [
    "OWNER_PAGE_SIZE",
    "OpenOwnerDatabase",
    "OwnerPage",
    "authnz_owner_page",
    "iter_owner_ids",
    "open_owner_chacha_database",
    "sqlite_chacha_database_missing",
    "wait_for_next_pass",
]
