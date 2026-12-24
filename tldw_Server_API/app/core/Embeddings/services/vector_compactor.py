"""
Embeddings Vector Compactor

Periodic job to propagate soft-deletes from the Media DB into Chroma collections
by removing vectors associated with deleted documents.

Scoped per user: uses SINGLE_USER_FIXED_ID by default. For multi-user setups,
operators can run one instance per user or extend this to iterate users.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

try:
    import redis.asyncio as aioredis  # optional for distributed locks
except (ImportError, ModuleNotFoundError):  # pragma: no cover
    aioredis = None  # type: ignore

try:
    from chromadb.errors import ChromaError
except (ImportError, ModuleNotFoundError):  # pragma: no cover
    ChromaError = None  # type: ignore

from tldw_Server_API.app.core.DB_Management import media_vector_publication as publication
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import list_media_vector_tombstones, managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, MediaDatabaseFileNotFound
from tldw_Server_API.app.core.DB_Management.media_vector_proof import page_size

_PAGE_SIZE = 128

_COMPACTOR_NONCRITICAL_EXCEPTIONS = (
    BackendDatabaseError,
    sqlite3.Error,
    DatabaseError,
    KeyError,
    AttributeError,
    ConnectionError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)
if ChromaError is not None:
    _COMPACTOR_NONCRITICAL_EXCEPTIONS = (*_COMPACTOR_NONCRITICAL_EXCEPTIONS, ChromaError)


def _sanitize_media_db_path(user_id: str, db_path: str | None) -> str:
    """
    Resolve and validate the media DB path for the given user.

    Ensures that any override stays within the media DB root directory.
    """
    # Compute the default per-user database path and root directory
    if not user_id.isdecimal() or int(user_id) <= 0 or str(int(user_id)) != user_id:
        raise ValueError("Compaction requires a canonical positive user ID")
    default_path = str(DatabasePaths.get_media_db_path(user_id))
    default_path_obj = Path(default_path)
    media_root = default_path_obj.parent

    # Start from environment/default behavior if explicit path is not provided
    raw_path = db_path or os.getenv("MEDIA_DB_PATH", default_path)

    # Normalize the candidate path
    candidate = Path(raw_path).expanduser()

    # If the candidate is relative, interpret it as relative to the media root
    if not candidate.is_absolute():
        candidate = media_root / candidate

    # Resolve the final path
    try:
        candidate_resolved = candidate.resolve(strict=False)
    except TypeError:
        # Fallback for environments where strict parameter is not supported
        candidate_resolved = candidate.resolve()

    # Enforce that the final path remains within the media root directory
    try:
        candidate_resolved.relative_to(media_root)
    except ValueError:
        raise ValueError("Invalid media_db_path; must reside within the media DB root directory") from None

    return str(candidate_resolved)


@dataclass
class _CompactionPass:
    """Track verified removals separately from possibly applied writes."""

    manager: Any
    touched: set[str] = field(default_factory=set)
    attempted: bool = False

    def remove_legacy(self, name: str, media_id: int) -> None:
        """Drain pages at offset zero and detect silent or partial deletes."""
        where = {"media_id": str(media_id)}
        try:
            collection = self.manager.get_existing_collection_strict(name)
            limit = min(_PAGE_SIZE, page_size(collection))
            while ids := collection.get(where=where, include=[], limit=limit)["ids"]:
                self.attempted = True
                publication.delete_media_vector_ids(collection, ids)
                if collection.get(ids=ids, include=[])["ids"]:
                    raise RuntimeError("Vector deletion incomplete")
                self.touched.add(name)
        except _COMPACTOR_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Compactor failed in collection {} ({}), retrying next pass", name, type(exc).__name__)

    def record_deletion(self, user_id: str, config: dict[str, Any], media_id: int, revision: str) -> None:
        """Remove shared rows and fence late writers. A failure leaves the item for the next pass."""
        shared = publication.media_embedding_collection(user_id)
        try:
            if self.manager is None:
                publication.fence_absent_media(user_id, config, media_id, sweep=True, deletion_revision=revision)
            elif publication.delete_media_generation(self.manager, media_id, sweep=True, deletion_revision=revision):
                self.attempted = True
                self.touched.add(shared)
        except _COMPACTOR_NONCRITICAL_EXCEPTIONS as exc:
            self.attempted = True
            logger.warning("Compactor failed in collection {} ({}), retrying next pass", shared, type(exc).__name__)

    def run(self, db: Any, user_id: str, config: dict[str, Any]) -> int:
        """Recheck eligibility under the same storage lock used by publication."""
        names = set()
        try:
            if self.manager is not None:
                names = {getattr(c, "name", c) for c in self.manager.list_collections()}
        except _COMPACTOR_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Compactor catalog unavailable ({}), retrying legacy stores next pass", type(exc).__name__)
        after_id = 0
        while True:
            # For absent stores existing_media_writer already holds the guard.
            with self.manager.storage_access() if self.manager is not None else nullcontext():
                tombstones = list_media_vector_tombstones(
                    db, owner_id=int(user_id), after_id=after_id, limit=_PAGE_SIZE, include_revisions=True
                )
                try:
                    unsettled = publication.unsettled_tombstones(self.manager, user_id, config, tombstones)
                except _COMPACTOR_NONCRITICAL_EXCEPTIONS:
                    unsettled = tombstones  # Each deletion below reports its own failure.
                for mid, revision in tombstones:
                    if (mid, revision) in unsettled:
                        self.record_deletion(user_id, config, mid, revision)
                    legacy = f"user_{user_id}_media_{mid}"
                    if legacy in names:
                        self.remove_legacy(legacy, mid)
            if len(tombstones) < _PAGE_SIZE:
                return len(self.touched)
            after_id = tombstones[-1][0]


def _compact_owner(user_id: str, db_path: str) -> int:
    """Keep Media DB and Chroma operations on a single worker thread."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
    from tldw_Server_API.app.core.Embeddings.media_embeddings import _user_embedding_config
    from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import invalidate_rag_caches

    with managed_media_database(
        client_id="embeddings_vector_compactor",
        db_path=db_path,
        initialize=False,
        existing_only=True,
        suppress_close_exceptions=_COMPACTOR_NONCRITICAL_EXCEPTIONS,
    ) as db:
        if not list_media_vector_tombstones(db, owner_id=int(user_id), after_id=0, limit=1):
            return 0
        config = _user_embedding_config()
        with ChromaDBManager.existing_media_writer(user_id, config) as manager:
            work = _CompactionPass(manager)
            try:
                return work.run(db, user_id, config)
            finally:
                if work.attempted:
                    invalidate_rag_caches(None, namespaces=[user_id])


def _compact_once(user_id: str, db_path: str | None) -> int:
    """Resolve the owner's database before opening the matching vector store."""
    try:
        dbp = _sanitize_media_db_path(user_id, db_path)
    except ValueError:
        logger.error("Compactor received an invalid user or Media DB path")
        return 0
    try:
        return _compact_owner(user_id, dbp)
    except MediaDatabaseFileNotFound:
        return 0


async def compact_once(user_id: str, db_path: str | None = None) -> int:
    """Count distinct owner collections with verified removals. Retry unresolved rows next pass."""
    return await asyncio.to_thread(_compact_once, user_id, db_path)


async def run(stop_event: asyncio.Event | None = None) -> None:
    """Run the periodic compactor loop.

    Environment variables:
    - EMBEDDINGS_COMPACTOR_INTERVAL_SECONDS (default: 1800)
    - COMPACTOR_USER_ID (required in multi-user mode; defaults to SINGLE_USER_FIXED_ID in single-user)
    - MEDIA_DB_PATH (optional)
    """
    try:
        from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import is_single_user_mode
        from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    except _COMPACTOR_NONCRITICAL_EXCEPTIONS as e:  # pragma: no cover
        logger.error(f"Compactor settings load failed: {e}")
        return

    interval = int(os.getenv("EMBEDDINGS_COMPACTOR_INTERVAL_SECONDS", "1800") or 1800)
    user_id = os.getenv("COMPACTOR_USER_ID")
    if not user_id:
        if is_single_user_mode():
            user_id = str(DatabasePaths.get_single_user_id())
        else:
            logger.error("Compactor requires COMPACTOR_USER_ID in multi-user mode; exiting")
            return
    logger.info(f"Starting Embeddings Vector Compactor for user_id={user_id}, interval={interval}s")

    while True:
        try:
            touched = await compact_once(user_id)
            logger.debug(f"Compactor pass complete at {datetime.utcnow().isoformat()} - touched={touched}")
        except _COMPACTOR_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Compactor pass error: {e}")

        if stop_event is not None and stop_event.is_set():
            logger.info("Compactor stop requested; exiting")
            break
        try:
            await asyncio.wait_for(asyncio.sleep(max(1, interval)), timeout=None)
        except asyncio.CancelledError:
            logger.info("Compactor cancelled; exiting")
            break
