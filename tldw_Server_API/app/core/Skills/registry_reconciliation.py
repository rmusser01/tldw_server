"""Bounded process-local scan history. Registry contents remain in the owner's database."""

from __future__ import annotations

import asyncio
import contextvars
import stat
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_CAPACITY = 256
_lock = threading.Lock()
_Key = tuple[object, ...]
_Stamp = tuple[tuple[int, ...], ...]
_completed: OrderedDict[_Key, tuple[float, _Stamp]] = OrderedDict()
_pending: dict[_Key, asyncio.Task[None]] = {}


def registry_key(user_id: int, root: Path, db: CharactersRAGDB) -> _Key:
    """Distinguish owner, database replacement and isolated in-memory databases."""
    identity: object
    if db.backend_type.value == "sqlite" and not db.is_memory_db:
        path = Path(db.db_path_str).resolve()
        info = path.stat()
        identity = (path, info.st_dev, info.st_ino)
    else:
        # Never hold a pool, credentials or a request database open for debounce.
        identity = weakref.ref(db if db.is_memory_db else db.backend)
    return user_id, db.owner_user_id, db.client_id, identity, root.resolve()


def directory_stamp(root: Path) -> _Stamp:
    """Notice publication/recovery work immediately, without traversing bundles."""
    result = []
    for directory in (root, root / ".trash", root / ".trash" / ".cleanup"):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            break
        result.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))
        if not stat.S_ISDIR(info.st_mode):
            break
    return tuple(result)


def needs_scan(key: _Key, stamp: _Stamp, now: float, interval: float) -> bool:
    """Consume stale successes under the directory lock, including on forced scans."""
    with _lock:
        previous = _completed.pop(key, None)
        if previous and previous[1] == stamp and 0 <= now - previous[0] < interval:
            _completed[key] = previous
            return False
        return True


def record_success(key: _Key, stamp: _Stamp, now: float) -> None:
    """Publish only after all pages and disk updates have completed."""
    with _lock:
        _completed[key] = now, stamp
        if len(_completed) > _CAPACITY:
            _completed.popitem(last=False)


def shared_scan(key: _Key, scan: Callable[..., None], force: bool) -> asyncio.Task[None]:
    """Share same-loop work. Other loops and overflow use the directory lock."""
    flight = asyncio.get_running_loop(), key, force

    def discard(task: asyncio.Task[None]) -> None:
        with _lock:
            if _pending.get(flight) is task:
                del _pending[flight]
        if not task.cancelled():
            # Prevent "Task exception was never retrieved" if all waiters cancel.
            task.exception()

    with _lock:
        task = _pending.get(flight)
        if task is None or task.done():
            # Isolate the shared scan from the first caller's ContextVars (e.g. ChaChaOperation).
            task = asyncio.create_task(
                asyncio.to_thread(scan, force=force),
                context=contextvars.Context(),
            )
            if len(_pending) < _CAPACITY:
                _pending[flight] = task
                task.add_done_callback(discard)
        return task
