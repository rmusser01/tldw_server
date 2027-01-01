"""Resolve original PDFs for Document Workspace readers and navigation."""

from typing import Any, BinaryIO, Protocol

from tldw_Server_API.app.core import Storage

MAX_PDF_FILE_SIZE = 500 * 1024 * 1024


class MediaFileReader(Protocol):
    """The caller supplies the media database for the current user."""

    def get_media_file(self, media_id: int, file_type: str) -> dict[str, Any] | None: ...


class OriginalLookupError(Exception):
    """The database could not resolve the original file record."""


class OriginalTooLarge(Exception):
    """The original exceeds the shared in-memory extraction limit."""


def pymupdf_available() -> bool:
    """Check the optional parser before doing any file I/O."""
    try:
        import pymupdf  # noqa: F401 -- probe the optional parser before opening a PDF
    except ImportError:
        return False
    return True


async def load_pdf_original(db: MediaFileReader, media_id: int, media: dict[str, Any]) -> BinaryIO | None:
    """Return an open PDF for the caller to close, or None for missing or non-PDF originals."""
    if str(media.get("type") or "").strip().lower() not in ("pdf", "document"):
        return None
    try:
        record = db.get_media_file(media_id, "original")
    except Exception as exc:
        raise OriginalLookupError from exc

    if not record or not (path := record.get("storage_path")):
        return None
    mime = str(record.get("mime_type") or "").lower()
    if mime != "application/pdf" and not str(path).lower().endswith(".pdf"):
        return None

    storage = Storage.get_storage_backend()
    try:
        if not await storage.exists(path):
            return None
        if await storage.get_size(path) > MAX_PDF_FILE_SIZE:
            raise OriginalTooLarge
        return await storage.retrieve(path)
    except FileNotFoundError:
        # The file can disappear between any two storage operations.
        return None
