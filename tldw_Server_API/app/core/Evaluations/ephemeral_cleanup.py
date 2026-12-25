"""Converge vector collection deletion and its owning evaluation registry."""

import asyncio
from typing import Any

_COLLECTION_ABSENT: tuple[type[Exception], ...]
try:
    from chromadb.errors import NotFoundError
except ImportError:  # PostgreSQL vector installations may omit Chroma.
    _COLLECTION_ABSENT = ()
else:
    _COLLECTION_ABSENT = (NotFoundError,)


async def delete_ephemeral_collection(db: Any, adapter: Any, name: str, *, user_id: str) -> None:
    """Mark a collection complete after deletion or confirmed prior absence."""
    try:
        await adapter.delete_collection(name)
    except _COLLECTION_ABSENT:
        pass
    await asyncio.to_thread(db.mark_ephemeral_deleted, name, user_id=user_id)
