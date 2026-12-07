# Media File Serving Endpoint
# Serves original files (PDFs, documents) stored for media items
#
from __future__ import annotations

from builtins import anext
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Response, status
from fastapi.responses import StreamingResponse
from loguru import logger
from starlette.types import Receive, Scope, Send

import tldw_Server_API.app.core.Storage as _Storage
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError

router = APIRouter(tags=["Media Files"])


def _build_content_disposition(disposition_type: str, filename: str) -> str:
    """
    Build RFC 5987 compliant Content-Disposition header.

    Handles both ASCII-safe fallback and UTF-8 encoded filename for
    proper handling of international characters and special characters.

    Args:
        disposition_type: Either "inline" or "attachment"
        filename: The original filename (may contain unicode/special chars)

    Returns:
        Properly formatted Content-Disposition header value
    """
    # ASCII-safe filename (fallback for older browsers)
    ascii_filename = filename.encode('ascii', 'ignore').decode('ascii')
    # Escape quotes in the ASCII filename
    ascii_filename = ascii_filename.replace('"', '\\"')
    # Remove any remaining problematic characters
    ascii_filename = ''.join(c for c in ascii_filename if c.isprintable() and c not in '\r\n')
    if not ascii_filename:
        ascii_filename = "file"

    # UTF-8 encoded filename for modern browsers (RFC 5987)
    utf8_filename = quote(filename, safe='')

    return f'{disposition_type}; filename="{ascii_filename}"; filename*=UTF-8\'\'{utf8_filename}'


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int] | None:
    """
    Parse RFC 7233 Range header.

    Supports single byte ranges only (no multipart ranges).

    Args:
        range_header: The Range header value (e.g., "bytes=0-1023")
        file_size: Total file size in bytes

    Returns:
        Tuple of (start, end) byte positions, or None if invalid
    """
    if not range_header or not range_header.startswith("bytes="):
        return None

    try:
        range_spec = range_header[6:]  # Remove "bytes="

        # Multiple ranges not supported
        if "," in range_spec:
            return None

        parts = range_spec.split("-", 1)
        if len(parts) != 2:
            return None

        start_str, end_str = parts

        if start_str == "":
            # Suffix range: bytes=-N (last N bytes)
            if not end_str:
                return None
            n = int(end_str)
            if n <= 0:
                return None
            start = max(0, file_size - n)
            end = file_size - 1
        else:
            start = int(start_str)
            if end_str:
                end = int(end_str)
            else:
                # Open-ended range: bytes=N-
                end = file_size - 1

        # Validate range
        if start < 0 or end < start or start >= file_size:
            return None

        # Clamp end to file size
        end = min(end, file_size - 1)

        return (start, end)

    except (ValueError, TypeError):
        return None


class _OpenedFileResponse(StreamingResponse):
    """Own the opened representation until ASGI finishes sending or disconnects."""

    def __init__(self, stream: AsyncIterator[bytes], first: bytes | None, **kwargs: Any) -> None:
        self.stream = stream

        async def body() -> AsyncIterator[bytes]:
            if first is not None:
                yield first
                async for chunk in stream:
                    yield chunk

        super().__init__(body(), **kwargs)

    @staticmethod
    async def _close(stream: AsyncIterator[bytes]) -> None:
        close = getattr(stream, "aclose", None)
        if close is not None:
            with anyio.CancelScope(shield=True):
                await close()

    @classmethod
    async def open(cls, stream: AsyncIterator[bytes], **kwargs: Any) -> _OpenedFileResponse:
        # Before publishing headers acquire the exact iterator that will serve the body.
        try:
            first = await anext(stream, None)
            return cls(stream, first, **kwargs)
        except BaseException:
            await cls._close(stream)
            raise

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._close(self.stream)


async def _file_response(
    db: Any, media_id: int, file_type: str, *, head: bool = False,
    range_header: str | None = None, if_none_match: str | None = None,
) -> Response:
    record = db.get_media_file(media_id, file_type)
    if not record:
        detail = "File not found" if head else f"No {file_type} file available for this media item"
        raise HTTPException(404, detail)
    storage = _Storage.get_storage_backend()
    for attempt in range(2):
        path = record.get("storage_path")
        if not path:
            if head:
                raise HTTPException(404, "File record corrupted")
            logger.error("File record has empty storage path")
            raise HTTPException(500, "File record is corrupted")
        try:
            exists = await storage.exists(path)
        except StorageError as exc:
            logger.error("Storage error checking file existence")
            raise HTTPException(500, "Storage error" if head else "Error accessing file storage") from exc
        try:
            if not exists:
                raise FileNotFoundError(path)
            mime = record.get("mime_type") or "application/octet-stream"
            filename = record.get("original_filename") or f"file_{media_id}"
            disposition = "inline" if head or mime == "application/pdf" else "attachment"
            headers = {
                "Content-Disposition": _build_content_disposition(disposition, filename),
                "Cache-Control": "private, max-age=3600",
                "Accept-Ranges": "bytes",
            }
            if checksum := record.get("checksum"):
                headers["ETag"] = f'"{checksum}"'
                if if_none_match and if_none_match.strip().strip('"') == checksum:
                    return Response(status_code=304, headers={"ETag": headers["ETag"]})
            size = record.get("file_size")
            if head or size is None:
                size = await storage.get_size(path)
            headers["Content-Length"] = str(size)
            if head:
                headers["Content-Type"] = mime
                return Response(headers=headers)
            headers["X-Content-Type-Options"] = "nosniff"
            status_code = 200
            if range_header:
                extent = _parse_range_header(range_header, size)
                if extent is None:
                    return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
                start, end = extent
                length = end - start + 1
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                headers["Content-Length"] = str(length)
                # Third-party backends implementing only the old stream contract
                # retain its sequential fallback.
                read_range = getattr(type(storage), "retrieve_range", StorageBackend.retrieve_range)
                stream = read_range(storage, path, start, length)
                status_code = 206
            else:
                stream = storage.retrieve_stream(path)
            return await _OpenedFileResponse.open(stream, status_code=status_code, media_type=mime, headers=headers)
        except FileNotFoundError:
            if not attempt:
                latest = db.get_media_file(media_id, file_type)
                if latest and latest.get("storage_path") != path:
                    record = latest
                    continue
            break
        except StorageError as exc:
            logger.warning("Storage failed for media_id={} ({})", media_id, type(exc).__name__)
            raise HTTPException(500, "Storage error" if head else "Error retrieving file from storage") from exc
        except Exception as exc:
            logger.error("Could not open file for media_id={} ({})", media_id, type(exc).__name__)
            raise HTTPException(500, "Unexpected error streaming file") from exc
    raise HTTPException(404, "File not found on storage")


@router.get(
    "/{media_id:int}/file",
    status_code=status.HTTP_200_OK,
    summary="Get Original File for Media Item",
    responses={
        200: {
            "description": "File content streamed successfully",
            "content": {
                "application/pdf": {},
                "application/octet-stream": {},
            },
        },
        206: {
            "description": "Partial content (Range request)",
            "content": {
                "application/pdf": {},
                "application/octet-stream": {},
            },
        },
        304: {"description": "Not modified (ETag match)"},
        404: {"description": "Media item or file not found"},
        416: {"description": "Range not satisfiable"},
        500: {"description": "Storage error retrieving file"},
    },
)
async def get_media_file(
    media_id: int = Path(..., description="The ID of the media item"),
    file_type: str = Query(
        "original",
        description="Type of file to retrieve (e.g., 'original', 'thumbnail')",
    ),
    range_header: str | None = Header(None, alias="Range"),
    if_none_match: str | None = Header(None, alias="If-None-Match"),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """
    Retrieve the original file associated with a media item.

    This endpoint streams the original uploaded file (e.g., PDF, document)
    that was stored when the media item was ingested with `keep_original_file=True`.

    The file is streamed directly to the client for efficient handling of
    large files without loading them entirely into memory.
    """
    logger.debug(
        "Fetching file for media_id={}, file_type={}, user_id={}",
        media_id,
        file_type,
        getattr(current_user, "id", "?"),
    )

    # 1. Verify media item exists and is accessible
    media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        logger.warning(
            "Media not found or not accessible for ID: {} (user: {})",
            media_id,
            getattr(current_user, "id", "?"),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found or is inactive/trashed",
        )

    return await _file_response(db, media_id, file_type, range_header=range_header, if_none_match=if_none_match)


@router.head(
    "/{media_id:int}/file",
    status_code=status.HTTP_200_OK,
    summary="Check if Original File Exists",
)
async def head_media_file(
    media_id: int = Path(..., description="The ID of the media item"),
    file_type: str = Query(
        "original",
        description="Type of file to check (e.g., 'original', 'thumbnail')",
    ),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """
    Check if an original file exists for a media item without downloading it.

    Returns HTTP 200 with headers if file exists, 404 if not.
    Useful for checking file availability before attempting download.
    """
    # Verify media item exists
    media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found",
        )

    return await _file_response(db, media_id, file_type, head=True)


__all__ = ["router"]
