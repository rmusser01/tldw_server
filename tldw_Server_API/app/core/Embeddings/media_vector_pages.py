"""Owner-scoped status and verified deletion for the shared media collection."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from chromadb.errors import ChromaError, NotFoundError
from loguru import logger

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.Embeddings import media_embeddings

PAGE_SIZE = 1024


class VectorUnavailable(RuntimeError):
    """The backend did not establish a complete result."""


@contextmanager
def _collection(user_id: str) -> Iterator[tuple[Any, Any] | None]:
    """Pin the native SDK for all pages and only interpret a strict missing lookup as absence."""
    try:
        with chroma.open_media_store(user_id, media_embeddings._user_embedding_config()) as manager:
            if manager is None:
                yield None
                return
            with manager.storage_access():
                try:
                    collection = manager.get_existing_collection_strict(f"user_{user_id}_media_embeddings")
                except NotFoundError:
                    yield None
                    return
                yield collection, manager.client
    except Exception as exc:
        raise VectorUnavailable("Chroma media operation failed") from exc


def _limit(client: Any) -> int:
    """Respect the native write batch limit even when a where-delete partially succeeded."""
    maximum = getattr(client, "get_max_batch_size", None)
    ceiling = maximum() if maximum else getattr(client, "max_batch_size", PAGE_SIZE)
    if type(ceiling) is not int or ceiling < 1:
        raise VectorUnavailable("Invalid batch limit")
    return min(PAGE_SIZE, ceiling)


def _get(collection: Any, where: dict[str, str], limit: int, *, offset: int = 0, sample: bool = False) -> dict:
    """Reject malformed responses instead of mistaking missing IDs for a verified empty page."""
    page = collection.get(where=where, include=["metadatas"] if sample else [], limit=limit, offset=offset)
    if not isinstance(page, dict):
        raise VectorUnavailable("Invalid vector page")
    ids = page.get("ids")
    if not isinstance(ids, list) or len(ids) > limit or any(not isinstance(key, str) or not key for key in ids):
        raise VectorUnavailable("Invalid vector page")
    return page


def _scan(collection: Any, client: Any, where: dict[str, str], *, delete: bool) -> int:
    """Count forwards or repeatedly drain offset zero until the filter returns no IDs."""
    limit = _limit(client)
    # Unfiltered count is only a progress ceiling. The publication journal misses direct upserts.
    ceiling = collection.count()
    if type(ceiling) is not int or ceiling < 0:
        raise VectorUnavailable("Invalid vector count")
    count = 0
    first = None
    while True:
        ids = _get(collection, where, limit, offset=0 if delete else count)["ids"]
        if not ids:
            return count
        count += len(ids)
        if ids[0] == first or count > ceiling:
            raise VectorUnavailable("Vector scan did not advance")
        first = ids[0]
        if delete:
            collection.delete(ids=ids)
        del ids


def status(user_id: str, media_id: int) -> tuple[str, int, str | None]:
    """Return an exact filtered count and at most one model sample within the same session."""
    with _collection(user_id) as target:
        if target is None:
            return "absent", 0, None
        collection, client = target
        where = {"media_id": str(media_id)}
        count = _scan(collection, client, where, delete=False)
        if not count:
            return "empty", 0, None
        sample = _get(collection, where, 1, sample=True)
        if not sample["ids"]:
            raise VectorUnavailable("Inconsistent vector sample")
        metadata = (sample.get("metadatas") or [None])[0]
        model = metadata.get("embedding_model") if isinstance(metadata, dict) else None
        return "ready", count, model if isinstance(model, str) else None


def delete(user_id: str, media_id: int) -> None:
    """Verify even a successful where-delete and drain any remaining matches by bounded ID pages."""
    with _collection(user_id) as target:
        if target is None:
            return
        collection, client = target
        where = {"media_id": str(media_id)}
        try:
            collection.delete(where=where)
        except (ChromaError, *media_embeddings._MEDIA_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            logger.warning("Where-delete failed for media embeddings, falling back to id delete")
        _scan(collection, client, where, delete=True)
