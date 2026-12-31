"""Drain durable reading decisions at startup and during the reading service lifetime."""

from __future__ import annotations

import asyncio
import sqlite3

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.delivery import DELIVERY_ERRORS
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.app.services.watchlist_delivery_recovery import active_reader_owners

_RECOVERY_ERRORS = (*DELIVERY_ERRORS, sqlite3.OperationalError)


def recover_owner(owner: int, *, limit: int = 100) -> int:
    """Retry bounded cross-store work for an active owner, off the event loop."""
    db = WatchlistsDatabase.for_user(owner)
    with CollectionsDatabase.for_user(owner) as collections:
        return ReadingSync(db, collections).retry_pending(limit)


async def run_reading_recovery(stop_event: asyncio.Event, *, interval: float = 60.0) -> None:
    """Run immediately and periodically until the content poller is quiesced."""
    while not stop_event.is_set():
        try:
            async for owner in active_reader_owners():
                if stop_event.is_set():
                    return
                try:
                    await asyncio.to_thread(recover_owner, owner)
                except _RECOVERY_ERRORS as exc:
                    logger.warning("Reading recovery deferred for an owner ({})", type(exc).__name__)
        except _RECOVERY_ERRORS as exc:
            logger.warning("Reading recovery owner inventory unavailable ({})", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            continue
