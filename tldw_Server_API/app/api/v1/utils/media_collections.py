"""Media Collection helpers shared by media endpoints."""

from __future__ import annotations

from fastapi import HTTPException, status

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


def resolve_collection_media_ids(current_user: User, collection_id: int) -> list[int]:
    """Resolve ordered unique saved media IDs belonging to a user-owned Media Collection."""
    user_id = getattr(current_user, "id", None)
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User identification required for collection filtering.",
        )
    try:
        collections_db = CollectionsDatabase.for_user(user_id=user_id)
        collection = collections_db.get_media_collection(int(collection_id), include_items=True)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media collection not found",
        ) from exc
    seen: set[int] = set()
    ordered_ids: list[int] = []
    for item in collection.items or []:
        mid = getattr(item, "media_id", None)
        if isinstance(mid, int) and mid > 0 and mid not in seen:
            seen.add(mid)
            ordered_ids.append(mid)
    return ordered_ids
