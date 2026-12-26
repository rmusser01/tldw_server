from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_url, get_media_repository


def _require_change_text(change: dict[str, Any]) -> str:
    text = change.get("text")
    if text is None:
        raise ValueError("Change text is required for media create/update events.")
    return str(text)


class IngestionSourceUrlOccupiedError(ValueError):
    """Raised when a source-managed URL is already bound to another (or trashed) media record."""


def _title_from_relative_path(relative_path: str) -> str:
    name = PurePosixPath(relative_path).name
    return name or relative_path or "synced-document"


def apply_media_change(
    media_db,
    *,
    binding: dict[str, Any] | None,
    change: dict[str, Any],
    policy: str,
) -> dict[str, Any]:
    event_type = str(change.get("event_type") or "").strip().lower()
    relative_path = str(change.get("relative_path") or "").strip()

    shared = bool(binding and change.get("shared_media_binding"))
    if event_type == "deleted":
        if binding and policy == "canonical":
            media_id = int(binding["media_id"])
            if shared:
                return {"action": "detached_shared", "media_id": media_id}
            media_db.mark_as_trash(media_id)
            return {"action": "archived", "media_id": media_id}
        return {"action": "ignored_delete", "media_id": None if not binding else int(binding["media_id"])}

    text = _require_change_text(change)
    prompt = change.get("prompt")
    analysis_content = change.get("analysis_content")
    safe_metadata = change.get("safe_metadata")

    if binding and not shared:
        media_id = int(binding["media_id"])
        update_result = media_db.apply_synced_document_content_update(
            media_id=media_id,
            content=text,
            prompt=prompt,
            analysis_content=analysis_content,
            safe_metadata=safe_metadata,
        )
        return {
            "action": "version_created",
            "media_id": media_id,
            "version_number": update_result.get("document_version_number"),
        }

    source_id = change.get("source_id")
    url = f"ingestion://{relative_path or 'document'}"
    if source_id is not None:
        url = f"ingestion-source://{source_id}/{relative_path}"
        # The worker holds the source guard and has replayed committed receipts.
        # An occupied URL can outlive a detached binding. The repository would
        # return the old ID without writing this file, even for a trashed row.
        if get_media_by_url(media_db, url, include_trash=True) is not None:
            raise IngestionSourceUrlOccupiedError("The source URL is already bound to a media record.")

    create_kwargs: dict[str, Any] = {}
    if source_id is not None:
        create_kwargs["deduplicate_content"] = False
        create_kwargs["touch_existing"] = False
    elif shared:
        create_kwargs["touch_existing"] = False

    title = _title_from_relative_path(relative_path)
    create_result = get_media_repository(media_db).add_media_with_keywords(
        url=url,
        title=title,
        media_type="document",
        content=text,
        keywords=[],
        prompt=prompt,
        analysis_content=analysis_content,
        safe_metadata=safe_metadata,
        overwrite=False,
        **create_kwargs,
    )
    media_id = create_result[0] if isinstance(create_result, tuple) else create_result
    message = str(create_result[2]) if isinstance(create_result, tuple) and len(create_result) >= 3 else ""
    if (source_id is not None or shared) and message.startswith(f"Media '{title}' already exists"):
        raise IngestionSourceUrlOccupiedError("The source URL is already bound to a media record.")
    if shared and binding and int(media_id) == int(binding["media_id"]):
        raise IngestionSourceUrlOccupiedError("The source URL is still bound to a shared media record.")
    return {"action": "created", "media_id": int(media_id)}
