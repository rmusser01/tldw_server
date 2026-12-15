"""Discover existing Kanban stores and run one cancellable retention pass."""

import asyncio
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDBError
from tldw_Server_API.app.core.exceptions import StoragePathValidationError

STORE_ERRORS = (
    KanbanDBError, sqlite3.Error, StoragePathValidationError,
    AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError,
)


def existing_kanban_owners(base: Path) -> list[int]:
    """Inspect canonical positive user directories without provisioning paths or stores."""
    if not base.is_dir():
        return []
    owners = []
    for directory in base.iterdir():
        name = directory.name
        if not name.isascii() or not name.isdecimal() or name.startswith("0"):
            continue
        try:
            if (directory / DatabasePaths.KANBAN_DB_NAME).is_file():
                owners.append(int(name))
        except (OSError, ValueError) as exc:
            logger.bind(error_type=type(exc).__name__).debug("Kanban retention skipped an unreadable store")
    return sorted(owners)


async def run_retention_pass(
    discover: Callable[[], list[int]], maintain: Callable[[int], dict[str, int]], log, failure_message: str
) -> Counter[str]:
    """Run serial SQLite maintenance off-loop and join the active operation on cancellation."""
    started = threading.Event()
    stopping = threading.Event()

    def sweep() -> Counter[str]:
        started.set()
        totals: Counter[str] = Counter()
        if not stopping.is_set():
            for owner in discover():
                if stopping.is_set():
                    break
                try:
                    totals.update(maintain(owner))
                except STORE_ERRORS as exc:
                    log.bind(error_type=type(exc).__name__).debug(failure_message)
        return totals

    worker = asyncio.create_task(asyncio.to_thread(sweep))
    # Cancelling an asyncio wrapper cannot stop its SQLite thread. Repeated
    # cancellation from the lifecycle timeout must still wait for the writer.
    while not worker.done():
        try:
            await asyncio.wait({worker})
        except asyncio.CancelledError:
            stopping.set()
            if not started.is_set():
                # A queued sweep cannot touch storage after observing the stop flag.
                worker.cancel()
                raise
    if stopping.is_set():
        if not worker.cancelled():
            worker.exception()
        raise asyncio.CancelledError
    return worker.result()
