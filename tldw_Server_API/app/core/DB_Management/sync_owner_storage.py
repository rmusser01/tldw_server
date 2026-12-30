"""Shared per-owner storage for native Notes and the active Sync journal."""

from __future__ import annotations

from functools import lru_cache
from threading import RLock
from typing import TYPE_CHECKING

from cachetools import LRUCache

from .db_path_utils import DatabasePaths
from .sync_storage_target import SyncStorageTarget, sync_storage_target_for_user

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB

_sync_stores: LRUCache = LRUCache(maxsize=256)
_sync_store_lock = RLock()


def _sync_store_key(user_id: str, target: SyncStorageTarget) -> tuple[str, SyncStorageTarget]:
    return user_id, target


def sync_v2_storage_exists_for_user(user_id: str) -> bool:
    """Probe the persistent target or active memory cache without initializing either."""
    target = sync_storage_target_for_user(user_id)
    if target.in_memory:
        with _sync_store_lock:
            return _sync_store_key(user_id, target) in _sync_stores
    return target.available()


@lru_cache(maxsize=256)
def chacha_notes_db_for_user(user_id: str) -> CharactersRAGDB:
    from .ChaChaNotes_DB import CharactersRAGDB

    db_path = DatabasePaths.get_chacha_db_path(user_id)
    # lgtm[py/path-injection]: db_path is resolved through DatabasePaths user storage normalization.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return CharactersRAGDB(db_path=str(db_path), client_id=str(user_id))
