"""Resolve original PDFs for Document Workspace readers and navigation."""

from __future__ import annotations

import inspect
from io import BytesIO
from typing import Any, BinaryIO, Protocol

from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.Storage.storage_interface import StorageError

MAX_PDF_FILE_SIZE = 500 * 1024 * 1024


class MediaFileReader(Protocol):
    """The caller supplies the media database for the current user."""

    def get_media_file(self, media_id: int, file_type: str) -> dict[str, Any] | None: ...


class OriginalLookupError(Exception):
    """The database could not resolve the original file record."""


class OriginalTooLarge(Exception):
    """The original exceeds the shared in-memory extraction limit."""

    def __init__(self, limit: int = MAX_PDF_FILE_SIZE) -> None:
        self.limit = limit
        super().__init__(f"Original PDF exceeds limit of {limit} bytes")


def pymupdf_available() -> bool:
    """Check the optional parser before doing any file I/O."""
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_original_storage(path: str, *, media_id: int, user_id: int | str | None) -> Any:
    if path.startswith("imported_media/"):
        if user_id is None or not str(user_id).strip():
            raise StorageError("User context required to resolve imported media original")
        from tldw_Server_API.app.core.Sync.v2.media_originals import storage_for

        try:
            return storage_for(str(user_id), media_id, "", path)
        except StorageError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise StorageError("Failed to resolve imported media storage backend") from exc
    try:
        return Storage.get_storage_backend()
    except StorageError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise StorageError("Failed to initialize storage backend") from exc


async def _read_bounded_original(storage: Any, path: str, *, limit: int) -> BinaryIO:
    retrieve_stream = getattr(type(storage), "retrieve_stream", None)
    if callable(retrieve_stream) and not inspect.iscoroutinefunction(retrieve_stream):
        stream = storage.retrieve_stream(path)
        if hasattr(stream, "__aiter__"):
            buffer = BytesIO()
            total = 0
            try:
                async for chunk in stream:
                    total += len(chunk)
                    if total > limit:
                        raise OriginalTooLarge(limit)
                    buffer.write(chunk)
            except BaseException:
                buffer.close()
                raise
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    await aclose()
            buffer.seek(0)
            return buffer

    handle: BinaryIO = await storage.retrieve(path)
    try:
        if hasattr(handle, "seek") and hasattr(handle, "tell"):
            pos = handle.tell()
            handle.seek(0, 2)
            actual_size = handle.tell()
            handle.seek(pos)
            if actual_size > limit:
                handle.close()
                raise OriginalTooLarge(limit)
    except OriginalTooLarge:
        raise
    except OSError:
        pass
    return handle


async def load_pdf_original(
    db: MediaFileReader,
    media_id: int,
    media: dict[str, Any],
    *,
    user_id: int | str | None = None,
    max_size: int | None = None,
) -> BinaryIO | None:
    """Return an open PDF for the caller to close, or None for missing or non-PDF originals."""
    if str(media.get("type") or "").strip().lower() not in ("pdf", "document"):
        return None
    try:
        record = db.get_media_file(media_id, "original")
    except Exception as exc:
        raise OriginalLookupError from exc

    if not record:
        return None
    raw_path = record.get("storage_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    path = raw_path.strip()
    mime = str(record.get("mime_type") or "").split(";", 1)[0].strip().lower()
    if mime != "application/pdf" and not path.lower().endswith(".pdf"):
        return None

    limit = MAX_PDF_FILE_SIZE if max_size is None else max_size
    storage = _resolve_original_storage(path, media_id=media_id, user_id=user_id)
    try:
        if await storage.get_size(path) > limit:
            raise OriginalTooLarge(limit)
        return await _read_bounded_original(storage, path, limit=limit)
    except FileNotFoundError:
        # The file can disappear between any two storage operations.
        return None
