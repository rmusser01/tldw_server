# Media File Serving Endpoint
# Serves original files (PDFs, documents) stored for media items
#
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from builtins import anext
from collections.abc import AsyncIterator
from typing import Any, Literal
from urllib.parse import quote

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Response, status
from fastapi.responses import StreamingResponse
from loguru import logger
from starlette.types import Receive, Scope, Send

import tldw_Server_API.app.core.Storage as _Storage
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.utils.download_headers import content_disposition
from tldw_Server_API.app.core.config_sections.auth import jwt_secret_key_env, single_user_api_key_env
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError

router = APIRouter(tags=["Media Files"])

_STREAM_TOKEN_TTL_SECONDS = 300
_INSECURE_SECRET_PLACEHOLDERS = frozenset(
    {
        "a_very_insecure_default_secret_key_for_dev_only",
        "your-secret-key-change-in-production",
        "change-me-in-production",
        "changeme",
        "secret",
    }
)


def _original_storage(storage_path: str, media_id: int, user: User):
    """Imported archives keep their checked original under this user's data directory."""
    if storage_path.startswith("imported_media/"):
        from tldw_Server_API.app.core.Sync.v2.media_originals import storage_for

        try:
            return storage_for(str(_resolve_authenticated_user_id(user)), media_id, "", storage_path)
        except ValueError as error:
            raise HTTPException(404, "Original file is unavailable.") from error
    return _Storage.get_storage_backend()



def _resolve_authenticated_user_id(current_user: User) -> int:
    """Resolve a strictly positive integer user ID from the authenticated principal."""
    raw_id = getattr(current_user, "id_int", None)
    if raw_id is None:
        raw_id = getattr(current_user, "id", None)
    if raw_id is None or isinstance(raw_id, bool):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user identity is invalid",
        )
    try:
        user_id = int(raw_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user identity is invalid",
        ) from exc
    if user_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user identity is invalid",
        )
    return user_id


_resolve_user_id_int = _resolve_authenticated_user_id


def _get_stream_token_secret() -> bytes:
    """Derive a multi-worker consistent HMAC key or fail closed with 503."""
    auth_settings = None
    try:
        from tldw_Server_API.app.core.AuthNZ.settings import get_settings as get_auth_settings

        auth_settings = get_auth_settings()
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Auth settings unavailable when resolving stream token secret: {}", type(exc).__name__)
        auth_settings = None

    candidates: tuple[Any, ...] = (
        getattr(auth_settings, "JWT_SECRET_KEY", None) if auth_settings is not None else None,
        jwt_secret_key_env(),
        getattr(auth_settings, "SINGLE_USER_API_KEY", None) if auth_settings is not None else None,
        single_user_api_key_env(),
    )
    for configured in candidates:
        if isinstance(configured, str):
            stripped = configured.strip()
            if stripped and stripped.lower() not in _INSECURE_SECRET_PLACEHOLDERS:
                return hashlib.sha256(f"media-stream:{stripped}".encode()).digest()
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Media stream signing secret is not configured",
    )


def _create_stream_token(*, user_id: int, media_id: int, file_type: str, ttl_seconds: int = _STREAM_TOKEN_TTL_SECONDS) -> str:
    payload = {
        "u": int(user_id),
        "m": int(media_id),
        "t": str(file_type or "original"),
        "exp": int(time.time()) + int(ttl_seconds),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_stream_token_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{encoded}.{sig_b64}"


def _verify_stream_token(
    token: str,
    *,
    expected_media_id: int,
    expected_file_type: str,
    expected_user_id: int | None = None,
) -> int:
    if not token or "." not in token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid stream token")
    encoded, sig_b64 = token.split(".", 1)
    expected_sig = hmac.new(
        _get_stream_token_secret(), encoded.encode("ascii"), hashlib.sha256
    ).digest()
    expected_sig_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
    if not hmac.compare_digest(sig_b64, expected_sig_b64):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid stream token")
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        user_id = int(payload["u"])
        media_id = int(payload["m"])
        file_type = str(payload["t"])
        exp = int(payload["exp"])
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed stream token") from exc
    if exp < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Stream token expired")
    if media_id != int(expected_media_id) or file_type != str(expected_file_type or "original"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Stream token scope mismatch")
    if user_id <= 0:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid stream token owner")
    if expected_user_id is not None and user_id != int(expected_user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Stream token owner mismatch")
    return user_id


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
    db: Any, media_id: int, file_type: str, *, user: User, head: bool = False,
    range_header: str | None = None, if_none_match: str | None = None,
    allow_inline_media: bool = False,
) -> Response:
    record = db.get_media_file(media_id, file_type)
    if not record:
        detail = "File not found" if head else f"No {file_type} file available for this media item"
        raise HTTPException(404, detail)
    for attempt in range(2):
        path = record.get("storage_path")
        if not path:
            if head:
                raise HTTPException(404, "File record corrupted")
            logger.error("File record has empty storage path")
            raise HTTPException(500, "File record is corrupted")
        storage = _original_storage(path, media_id, user)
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
            is_inline_mime = mime == "application/pdf" or (
                allow_inline_media and (mime.startswith("audio/") or mime.startswith("video/"))
            )
            disposition: Literal["inline", "attachment"] = "inline" if head or is_inline_mime else "attachment"
            headers = {
                "Content-Disposition": content_disposition(disposition, filename),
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

    return await _file_response(db, media_id, file_type, user=current_user, range_header=range_header, if_none_match=if_none_match)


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

    return await _file_response(db, media_id, file_type, user=current_user, head=True)


@router.post(
    "/{media_id:int}/file-token",
    status_code=status.HTTP_200_OK,
    summary="Issue short-lived Range-capable stream token for media file",
)
async def create_media_file_stream_token(
    response: Response,
    media_id: int = Path(..., description="The ID of the media item"),
    file_type: str = Query(
        "original",
        description="Type of file to stream (e.g., 'original', 'thumbnail')",
    ),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Issue a short-lived HMAC-signed stream token for Range streaming."""
    user_id = _resolve_authenticated_user_id(current_user)
    media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found or is inactive/trashed",
        )
    file_record = db.get_media_file(media_id, file_type)
    if not file_record or not file_record.get("storage_path"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No {file_type} file available for this media item",
        )
    token = _create_stream_token(user_id=user_id, media_id=media_id, file_type=file_type)
    stream_url = f"/api/v1/media/{media_id}/stream?token={quote(token, safe='')}&file_type={quote(file_type, safe='')}"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return {
        "token": token,
        "stream_url": stream_url,
        "url": stream_url,
        "expires_in": _STREAM_TOKEN_TTL_SECONDS,
    }


@router.get(
    "/{media_id:int}/stream",
    status_code=status.HTTP_200_OK,
    summary="Stream media file using short-lived signed token with HTTP Range support",
)
async def stream_media_file_with_token(
    media_id: int = Path(..., description="The ID of the media item"),
    token: str = Query(..., description="Short-lived stream token from POST /{media_id}/file-token"),
    file_type: str = Query("original", description="Type of file to stream"),
    range_header: str | None = Header(None, alias="Range"),
    if_none_match: str | None = Header(None, alias="If-None-Match"),
    db: Any = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """Stream media bytes with HTTP Range support using a verified single-resource token."""
    current_user_id = _resolve_authenticated_user_id(current_user)
    _verify_stream_token(
        token,
        expected_media_id=media_id,
        expected_file_type=file_type,
        expected_user_id=current_user_id,
    )
    media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
    if not media:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media not found or is inactive/trashed",
        )
    stream_response = await _file_response(
        db,
        media_id,
        file_type,
        range_header=range_header,
        if_none_match=if_none_match,
        user=current_user,
        allow_inline_media=True,
    )
    stream_response.headers["Cache-Control"] = "no-store"
    stream_response.headers["Pragma"] = "no-cache"
    stream_response.headers["Referrer-Policy"] = "no-referrer"
    return stream_response


__all__ = ["router"]
