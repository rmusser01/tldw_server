"""Validate and retain owned original images without text-processing hooks."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import require_media_database_like
from tldw_Server_API.app.core.Image_Generation.reference_images import _validate_owned_media_storage_path
from tldw_Server_API.app.core.Image_Search.contracts import ImageLimits, ImageSearchError
from tldw_Server_API.app.core.Image_Search.images import image_stream, validate_image
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


async def persist_original_image(
    *,
    user_id: str,
    filename: str,
    data: bytes,
    mime_type: str,
    media_db: MediaDatabase,
    storage: StorageBackend,
    limits: ImageLimits,
    quota_service: Any | None = None,
) -> tuple[int, int]:
    """Return owned media/file row IDs only after the original is durably readable.

    Each storage operation settles before cancellation cleanup. Database transactions
    stay synchronous and short; compensation retires only this call's newly created
    rows and unique blob. Readback precedes file publication; after publication,
    cancellation cannot revoke an adoptable original. A pending or broken original
    fails closed.
    """
    image = validate_image(data, mime_type, limits)
    digest = hashlib.sha256(data).hexdigest()
    owner_user_id = int(user_id)
    creation_url = f"local://image/{uuid.uuid4().hex}"
    repository = MediaRepository(
        require_media_database_like(media_db, error_message="Image upload requires a media database")
    )
    media_id: int | None = None
    created = False
    published = False
    cancellation_requested = False
    storage_path = None

    async def compensate() -> None:
        """Attempt both owned cleanup operations, never touching existing originals."""
        nonlocal created
        if not created or published or media_id is None:
            return
        cleanup_failed = False
        try:
            repository.compensate_original_image_creation(
                media_id=media_id,
                creation_url=creation_url,
                owner_user_id=owner_user_id,
            )
        except Exception as exc:  # noqa: BLE001 - compensation must still attempt blob cleanup
            cleanup_failed = True
            logger.warning("Image record compensation failed ({})", type(exc).__name__)
        if storage_path is not None:
            try:
                await storage.delete(storage_path)
            except Exception as exc:  # noqa: BLE001 - public errors exclude storage details
                cleanup_failed = True
                logger.warning("Image blob compensation failed ({})", type(exc).__name__)
        if cleanup_failed:
            raise ImageSearchError("storage_unavailable", "Original image cleanup unavailable")
        created = False

    async def persist() -> tuple[int, int]:
        """Execute ingestion while keeping cancellation outside storage operations."""
        nonlocal media_id, created, storage_path, published
        try:
            with media_db.transaction():
                media_id, _, _ = repository.add_media_with_keywords(
                    url=creation_url,
                    title=filename,
                    media_type="image",
                    content="",
                    source_hash=digest,
                    owner_user_id=owner_user_id,
                    visibility="personal",
                    chunks=[],
                )
                media = media_db.get_media_by_id(media_id, include_trash=True)
                created = media is not None and media["url"] == creation_url
            if (
                media is None
                or media.get("deleted")
                or media.get("is_trash")
                or media["type"] != "image"
                or str(media.get("owner_user_id")) != user_id
            ):
                raise ImageSearchError("image_not_found", "Original image unavailable")
            row = media_db.get_media_file(media_id, "original")
            if not created:
                if row is None:
                    raise ImageSearchError("storage_unavailable", "Original image unavailable")
                existing_path = row["storage_path"]
                _validate_owned_media_storage_path(user_id=user_id, media_id=media_id, storage_path=existing_path)
                if row["mime_type"] != image.mime_type or row["file_size"] != len(data):
                    raise ImageSearchError("storage_unavailable", "Original image unavailable")
                result = int(media_id), int(row["id"])
                path_to_read = existing_path
            else:
                extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[image.mime_type]
                blob_name = f"original-{uuid.uuid4().hex}{extension}"
                storage_path = f"{user_id}/media/{media_id}/{blob_name}"
                stored_path = await storage.store(
                    user_id=user_id,
                    media_id=media_id,
                    filename=blob_name,
                    data=data,
                    mime_type=image.mime_type,
                )
                _validate_owned_media_storage_path(user_id=user_id, media_id=media_id, storage_path=stored_path)
                storage_path = stored_path
                path_to_read = storage_path
            if not await storage.exists(path_to_read):
                raise ImageSearchError("storage_unavailable", "Original image unavailable")
            read_data = bytearray()
            async with image_stream(storage.retrieve_stream(path_to_read)) as stream:
                async for chunk in stream:
                    if len(read_data) + len(chunk) > len(data):
                        raise ImageSearchError("storage_unavailable", "Original image unavailable")
                    read_data.extend(chunk)
            if read_data != data:
                raise ImageSearchError("storage_unavailable", "Original image unavailable")
            if created:
                if cancellation_requested:
                    raise ImageSearchError("storage_unavailable", "Original image upload cancelled")
                if quota_service is not None:
                    try:
                        await quota_service.register_media_original(
                            owner_user_id,
                            media_db,
                            media_id=media_id,
                            storage_path=path_to_read,
                            original_filename=filename,
                            file_size=len(data),
                            mime_type=image.mime_type,
                            checksum=digest,
                        )
                    except QuotaExceededError:
                        raise
                    except (Exception, asyncio.CancelledError) as registration_error:
                        if any(
                            existing_row.get("storage_path") == path_to_read
                            for existing_row in media_db.get_media_files(media_id)
                        ):
                            if isinstance(registration_error, asyncio.CancelledError):
                                raise
                            await quota_service.reconcile_media_originals(owner_user_id, media_db)
                        else:
                            raise
                    row = media_db.get_media_file(media_id, "original")
                    if row is None or row["storage_path"] != storage_path:
                        raise RuntimeError("Original image was not registered")
                    result = int(media_id), int(row["id"])
                else:
                    with media_db.transaction():
                        media_db.insert_media_file(
                            media_id,
                            "original",
                            path_to_read,
                            original_filename=filename,
                            file_size=len(data),
                            mime_type=image.mime_type,
                            checksum=digest,
                        )
                        row = media_db.get_media_file(media_id, "original")
                        if row is None or row["storage_path"] != storage_path:
                            raise RuntimeError("Original image was not registered")
                        result = int(media_id), int(row["id"])
                # No await or fallible work between commit and ownership finalization.
                published = True
            return result
        except Exception as exc:  # noqa: BLE001 - ingestion boundary sanitizes all dependency failures
            await compensate()
            if isinstance(exc, (ImageSearchError, QuotaExceededError)):
                raise
            raise ImageSearchError("storage_unavailable", "Original image storage unavailable") from None

    async def settle_owned(task: asyncio.Task) -> None:
        """Retain ownership until completion, even under repeated caller cancellation."""
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                logger.debug("Image upload cancellation deferred until owned work settles")
        task.result()

    task = asyncio.create_task(persist())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancellation_requested = True
        try:
            await settle_owned(task)
        except Exception as exc:  # noqa: BLE001 - persist already sanitizes and compensates failure
            logger.debug("Cancelled image upload settled with failure ({})", type(exc).__name__)
        await settle_owned(asyncio.create_task(compensate()))
        raise
