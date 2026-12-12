"""Active-source checks shared by document insights and references."""

import asyncio
import hashlib
import json
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db.api import get_document_source_revision
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession


def _read_revision(db: MediaDbSession, media_id: int) -> dict[str, Any] | None:
    """Keep the request's visibility while releasing the worker's database connection."""
    with db.worker_connection_scope():
        return get_document_source_revision(db, media_id)


async def active_document_cache_scope(db: Any, media_id: int) -> str:
    """Bind a response to an active revision in the authenticated caller's Media DB."""
    try:
        if isinstance(db, MediaDbSession):
            revision = await asyncio.to_thread(_read_revision, db, media_id)
        else:
            revision = get_document_source_revision(db, media_id)
    except Exception as exc:
        logger.error("Database error fetching document revision")
        raise HTTPException(status_code=500, detail="Database error while fetching media item") from exc

    if not revision:
        raise HTTPException(status_code=404, detail="Media not found or is inactive/trashed")

    path = getattr(db, "db_path_str", None) or str(getattr(db, "db_path", ""))
    identity = json.dumps([path, revision], sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()
