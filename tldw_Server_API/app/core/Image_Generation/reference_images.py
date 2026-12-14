"""Durable managed reference image resolution for image generation."""

from __future__ import annotations

import asyncio
import io
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from threading import Lock

from PIL import Image

from tldw_Server_API.app.core.DB_Management.media_db.repositories.reference_image_repository import (
    ManagedReferenceImageRepository,
    ManagedReferenceImageRow,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.exceptions import FileArtifactsValidationError
from tldw_Server_API.app.core.Image_Generation.capabilities import ResolvedReferenceImage
from tldw_Server_API.app.core.Image_Generation.config import get_image_generation_config
from tldw_Server_API.app.core.Image_Generation.request_validation import (
    effective_inline_max_bytes,
    effective_max_pixels,
)
from tldw_Server_API.app.core.Storage import get_storage_backend
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError

_REFERENCE_IMAGE_SCAN_LIMIT = 200
# Only dimensions are retained. Each worker can discard these at any time.
_CACHE_LIMIT = 2048
_dimensions_cache: OrderedDict[tuple[str, str, Hashable, int, int], tuple[int, int]] = OrderedDict()
_cache_lock = Lock()


@dataclass(frozen=True)
class ReferenceImageCandidate:
    """Picker-safe metadata for a durable managed reference image."""

    file_id: int
    title: str
    mime_type: str
    width: int | None
    height: int | None
    created_at: str


class ReferenceImagePage(list[ReferenceImageCandidate]):
    """A picker list with an exclusive continuation after the last inspected row."""

    next_before_file_id: int | None = None


class ReferenceImageOperationalError(RuntimeError):
    """Operational failure while accessing durable reference-image storage."""


def _probe_dimensions(image_bytes: bytes, max_pixels: int) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
            if width * height > max_pixels:
                raise ValueError("reference image exceeds pixel budget")
            image.verify()
            return int(width), int(height)
    except Exception as exc:
        raise FileArtifactsValidationError("reference_image_invalid") from exc


def _is_known_oversized(row: ManagedReferenceImageRow, max_bytes: int) -> bool:
    return row.file_size is not None and row.file_size > max_bytes


def _sanitize_path_component(component: str) -> str:
    sanitized = component.replace("/", "_").replace("\\", "_")
    sanitized = sanitized.replace("..", "_")
    sanitized = sanitized.strip().strip(".")
    if not sanitized:
        sanitized = "unnamed"
    return sanitized


def _validate_owned_media_storage_path(*, user_id: str | int, media_id: int, storage_path: str) -> None:
    normalized = storage_path.replace("\\", "/").strip("/")
    parts = normalized.split("/")
    if len(parts) < 4:
        raise FileArtifactsValidationError("reference_image_invalid")
    if any(part in {"", ".", ".."} for part in parts):
        raise FileArtifactsValidationError("reference_image_invalid")
    expected_user = _sanitize_path_component(str(user_id))
    expected_prefix = (expected_user, "media", str(media_id))
    if tuple(parts[:3]) != expected_prefix:
        raise FileArtifactsValidationError("reference_image_invalid")
    if len(parts) <= 3:
        raise FileArtifactsValidationError("reference_image_invalid")


async def _load_durable_bytes(storage: StorageBackend, path: str, max_bytes: int) -> bytes:
    """Read through the first excess byte without materializing the full object."""
    try:
        if not await storage.exists(path):
            raise FileArtifactsValidationError("reference_image_invalid")
        read_range = getattr(storage, "retrieve_range", None)
        if read_range is None:
            # A legacy whole-object-only backend cannot honor this read budget.
            raise ReferenceImageOperationalError("reference_image_storage_unavailable")
        stream = read_range(path, 0, max_bytes + 1)
        data = io.BytesIO()
        try:
            async for chunk in stream:
                if not isinstance(chunk, bytes) or data.tell() + len(chunk) > max_bytes:
                    raise FileArtifactsValidationError("reference_image_invalid")
                data.write(chunk)
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
    except FileNotFoundError as exc:
        raise FileArtifactsValidationError("reference_image_invalid") from exc
    except (OSError, StorageError) as exc:
        raise ReferenceImageOperationalError("reference_image_storage_unavailable") from exc
    if not data.tell():
        raise FileArtifactsValidationError("reference_image_invalid")
    return data.getvalue()


async def _picker_dimensions(
    storage: StorageBackend,
    row: ManagedReferenceImageRow,
    *,
    user_id: str | int,
    max_bytes: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Reuse verified dimensions only for the same owner's unchanged object and limits."""
    path = row.storage_path
    _validate_owned_media_storage_path(user_id=user_id, media_id=row.media_id, storage_path=path)
    get_version = getattr(storage, "get_object_version", None)
    try:
        version = await get_version(path) if get_version else None
        key = (str(user_id), path, version, max_bytes, max_pixels)
        if version is not None:
            with _cache_lock:
                cached = _dimensions_cache.get(key)
                if cached is not None:
                    _dimensions_cache.move_to_end(key)
                    return cached

        content = await _load_durable_bytes(storage, path, max_bytes)
        dimensions = await asyncio.to_thread(_probe_dimensions, content, max_pixels)
        # A replacement during the read must never inherit the old dimensions.
        if get_version is not None and version is not None and await get_version(path) == version:
            with _cache_lock:
                _dimensions_cache[key] = dimensions
                _dimensions_cache.move_to_end(key)
                if len(_dimensions_cache) > _CACHE_LIMIT:
                    _dimensions_cache.popitem(last=False)
        return dimensions
    except FileNotFoundError as exc:
        raise FileArtifactsValidationError("reference_image_invalid") from exc
    except (OSError, StorageError) as exc:
        raise ReferenceImageOperationalError("reference_image_storage_unavailable") from exc


async def resolve_reference_image(
    media_db: MediaDbLike,
    *,
    user_id: str | int,
    file_id: int,
    storage: StorageBackend | None = None,
) -> ResolvedReferenceImage:
    """Resolve a durable managed reference image into the shared contract."""

    repo = ManagedReferenceImageRepository(media_db, user_id=user_id)
    row = repo.get_candidate_row(file_id)
    config = get_image_generation_config()
    max_bytes = effective_inline_max_bytes(config)
    if _is_known_oversized(row, max_bytes):
        raise FileArtifactsValidationError("reference_image_invalid")
    storage_backend = storage or get_storage_backend()
    _validate_owned_media_storage_path(user_id=user_id, media_id=row.media_id, storage_path=row.storage_path)
    content = await _load_durable_bytes(storage_backend, row.storage_path, max_bytes)
    width, height = await asyncio.to_thread(_probe_dimensions, content, effective_max_pixels(config))
    return ResolvedReferenceImage(
        file_id=row.file_id,
        filename=row.filename,
        mime_type=row.mime_type,
        width=width,
        height=height,
        bytes_len=len(content),
        content=content,
        temp_path=None,
    )


async def list_reference_image_candidates(
    media_db: MediaDbLike,
    *,
    user_id: str | int,
    limit: int = 100,
    before_file_id: int | None = None,
    storage: StorageBackend | None = None,
) -> ReferenceImagePage:
    """List picker-safe durable managed image candidates."""

    repo = ManagedReferenceImageRepository(media_db, user_id=user_id)
    storage_backend = storage or get_storage_backend()
    config = get_image_generation_config()
    max_bytes = effective_inline_max_bytes(config)
    max_pixels = effective_max_pixels(config)
    items = ReferenceImagePage()
    if limit <= 0:
        return items
    # One lookahead row tells the caller whether another request can make progress.
    rows = await asyncio.to_thread(
        repo.list_candidate_rows,
        limit=_REFERENCE_IMAGE_SCAN_LIMIT + 1,
        before_file_id=before_file_id,
    )
    for index, row in enumerate(rows):
        if index == _REFERENCE_IMAGE_SCAN_LIMIT or len(items) >= limit:
            items.next_before_file_id = rows[index - 1].file_id
            break
        if _is_known_oversized(row, max_bytes):
            continue
        try:
            width, height = await _picker_dimensions(
                storage_backend,
                row,
                user_id=user_id,
                max_bytes=max_bytes,
                max_pixels=max_pixels,
            )
        except FileArtifactsValidationError:
            continue
        items.append(
            ReferenceImageCandidate(
                file_id=row.file_id,
                title=row.title,
                mime_type=row.mime_type,
                width=width,
                height=height,
                created_at=row.created_at,
            )
        )
    return items
