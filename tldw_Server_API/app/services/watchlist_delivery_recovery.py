"""Recover acknowledged feed deliveries independently of schedules or future callbacks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, is_single_user_mode
from tldw_Server_API.app.core.Watchlists.delivery import DELIVERY_ERRORS


async def active_reader_owners(*, page_size: int = 100) -> AsyncIterator[int]:
    """Page through active accounts, or use the configured owner of a single-user server."""
    blocked = await asyncio.to_thread(blocked_owners.blocked_owner_ids)
    if is_single_user_mode():
        owner = int(get_settings().SINGLE_USER_FIXED_ID)
        if not blocked_owners.is_blocked(blocked, owner):
            yield owner
        return
    repo = await AuthnzUsersRepo.from_pool()
    offset = 0
    while True:
        users, total = await repo.list_users(offset=offset, limit=page_size, is_active=True)
        for user in users:
            owner = int(user["id"])
            if not blocked_owners.is_blocked(blocked, owner):
                yield owner
        offset += len(users)
        if not users or offset >= total:
            return


def recover_owner(owner: int, *, limit: int = 100) -> int:
    """Run one bounded owner batch on a thread, including schema setup and backfill."""
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import reader_ready
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService
    from tldw_Server_API.app.core.Watchlists.pipeline import _FEED_RETENTION_DAYS, _FEED_RETENTION_MAX_ITEMS

    db = WatchlistsDatabase.for_user(owner)
    repo = DeliveryRepository(db, None)
    feeds = repo.retention_sources(
        limit=min(10, limit), global_limits=bool(_FEED_RETENTION_DAYS or _FEED_RETENTION_MAX_ITEMS)
    )
    retired = repo.retired_sources(1)
    if not feeds and not retired and repo.migrated() and not repo.pending(1) and reader_ready(db):
        return 0
    with CollectionsDatabase.for_user(owner) as collections:
        service = DeliveryService(db, collections)
        count = service.recover(limit=limit)
        if retired:
            service.retire_sources(limit=limit)
        service.retain_idle(feeds, limit=limit)
        return count


async def run_delivery_recovery(stop_event: asyncio.Event, *, interval: float = 60.0) -> None:
    """Drain work immediately and periodically, under the content worker lifecycle."""
    while not stop_event.is_set():
        try:
            async for owner in active_reader_owners():
                if stop_event.is_set():
                    return
                try:
                    await asyncio.to_thread(recover_owner, owner)
                except DELIVERY_ERRORS as exc:
                    logger.warning("Feed recovery deferred for an owner ({})", type(exc).__name__)
        except DELIVERY_ERRORS as exc:
            logger.warning("Feed recovery owner inventory unavailable ({})", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            continue
