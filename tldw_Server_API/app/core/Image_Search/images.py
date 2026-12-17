"""Static JPEG/PNG/WebP validation under selected byte and decode limits."""

import asyncio
import base64
import io
import warnings
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from urllib.parse import unquote, urljoin, urlsplit

import httpx
from PIL import Image, UnidentifiedImageError

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError
from tldw_Server_API.app.core.Utils.egress import public_url_policy_scope

from .contracts import (
    IMAGE_MIME_TYPES,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    BackendSelection,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    ResolvedImage,
    SearchContext,
    _public_url,
    managed_image_url_prefixes,
)


@asynccontextmanager
async def image_stream(stream: AsyncIterator[bytes]) -> AsyncIterator[AsyncIterator[bytes]]:
    """Close resource-owning streams while supporting plain storage iterators."""
    try:
        yield stream
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


async def require_url_permission(url: str, context: SearchContext) -> None:
    """Apply trusted request policy before contacting each public source hop."""
    if context is None or not callable(context.check_url):
        raise ImageSearchError("permission_denied", "Trusted URL permission context required")
    decision = await context.check_url(url)
    if decision == "ask":
        raise ImageSearchError("permission_required", "URL permission is required")
    if decision != "allow":
        raise ImageSearchError("permission_denied", "URL permission was denied")


class _ImageRedirect(Exception):
    """Stop reading a redirect body before checking the next source."""

    def __init__(self, location: str) -> None:
        self.location = location


def _validate_source_url(url: str, context: SearchContext) -> None:
    """Reject private provenance and malformed URLs before policy or network I/O."""
    try:
        _public_url(url)
        parts = urlsplit(url)
        path = unquote(parts.path).replace("\\", "/")
        if len(url) > 8192 or any(part in {".", ".."} for part in path.split("/")):
            raise ValueError("Invalid source URL")
        prefixes = context.managed_url_prefixes or managed_image_url_prefixes(f"{parts.scheme}://{parts.netloc}")
        for prefix in prefixes:
            managed = urlsplit(prefix)
            origin = (parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))
            managed_origin = (
                managed.scheme,
                managed.hostname,
                managed.port or (443 if managed.scheme == "https" else 80),
            )
            boundary = unquote(managed.path).rstrip("/")
            if origin == managed_origin and (path == boundary or path.startswith(boundary + "/")):
                raise ValueError("Managed sources require an upload reference")
    except ValueError:
        raise ImageSearchError("outbound_policy_denied", "Public image source required") from None


async def _read_public_image(
    url: str,
    context: SearchContext,
    client: httpx.AsyncClient,
    limits: ImageLimits,
) -> ResolvedImage:
    """Follow at most five authorized redirects using public pinned streaming."""
    maximum = min(limits.max_bytes, MAX_IMAGE_BYTES)
    for redirect in range(6):
        if (
            client.auth is not None
            or client.cookies
            or any(key in client.headers for key in ("authorization", "cookie", "proxy-authorization", "x-api-key"))
        ):
            raise ImageSearchError("outbound_policy_denied", "Image source client must not carry credentials")
        _validate_source_url(url, context)
        await require_url_permission(url, context)
        mime = None

        def check_response(status, headers, *, source_url=url, hop=redirect):
            nonlocal mime
            if status in {301, 302, 303, 307, 308}:
                location = headers.get("location")
                if not location or hop == 5:
                    raise ImageSearchError("image_fetch_failed", "Image redirect limit or location invalid")
                try:
                    target = urljoin(source_url, location)
                except ValueError:
                    raise ImageSearchError("image_fetch_failed", "Invalid image redirect location") from None
                raise _ImageRedirect(target)
            if status != 200:
                raise ImageSearchError("image_fetch_failed", "Image source returned an unsuccessful status")
            # HTTPX decodes a raw chunk before applying chunk_size; reject coding before iteration.
            if headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise ImageSearchError("image_fetch_failed", "HTTP-coded image sources are unsupported")
            mime = headers.get("content-type", "").split(";", 1)[0].strip().lower() or None
            if mime not in limits.mime_types:
                raise ImageSearchError("unsupported_image", "Unsupported image content type")
            length = headers.get("content-length")
            if length is not None:
                try:
                    size = int(length)
                except ValueError:
                    raise ImageSearchError("image_fetch_failed", "Invalid image content length") from None
                if size < 0 or size > maximum:
                    raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")

        try:
            data = bytearray()
            with public_url_policy_scope(), http_client.sensitive_http_observability_context():
                async with aclosing(
                    http_client.astream_bytes(
                        method="GET",
                        url=url,
                        headers={"Accept-Encoding": "identity"},
                        client=client,
                        timeout=60,
                        retry=http_client.RetryPolicy(attempts=1),
                        on_response=check_response,
                        raise_for_status=False,
                        chunk_size=min(65536, maximum + 1),
                        sensitive_observability=True,
                    )
                ) as stream:
                    async for chunk in stream:
                        if len(data) + len(chunk) > maximum:
                            raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")
                        data.extend(chunk)
            return replace(validate_image(bytes(data), mime, limits), public_url=url)
        except _ImageRedirect as exc:
            url = exc.location
        except http_client.EgressPolicyError:
            raise ImageSearchError("outbound_policy_denied", "Image source denied by outbound policy") from None
        except (http_client.NetworkError, httpx.HTTPError):
            raise ImageSearchError("image_fetch_failed", "Unable to fetch image source") from None
    raise ImageSearchError("image_fetch_failed", "Image redirect limit exceeded")


async def resolve_image(
    request: ImageSearchRequest,
    selection: BackendSelection,
    context: SearchContext,
    *,
    client: httpx.AsyncClient,
    media_db: MediaDbLike | None,
    storage: StorageBackend,
) -> ResolvedImage:
    """Acquire bounded original bytes using selected limits and owned storage."""
    if not context or not context.user_id:
        raise ImageSearchError("permission_denied", "Authenticated image context required")
    if request.image_url is not None:
        return await _read_public_image(request.image_url, context, client, selection.limits)
    if request.image_base64 is not None:
        padding = len(request.image_base64) - len(request.image_base64.rstrip("="))
        decoded_size = (len(request.image_base64) - padding) * 6 // 8
        if decoded_size > min(selection.limits.max_bytes, MAX_IMAGE_BYTES):
            raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")
        return validate_image(
            base64.b64decode(request.image_base64, validate=True), request.mime_type, selection.limits
        )
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import MediaFilesRepository
    from tldw_Server_API.app.core.exceptions import FileArtifactsValidationError
    from tldw_Server_API.app.core.Image_Generation.reference_images import _validate_owned_media_storage_path

    if media_db is None:
        raise ImageSearchError("storage_unavailable", "Image database unavailable")
    rows = await asyncio.to_thread(
        MediaFilesRepository(media_db).list_owned_images,
        user_id=context.user_id,
        file_id=request.upload_id,
        limit=1,
    )
    if not rows:
        raise ImageSearchError("image_not_found", "Image not found")
    row = rows[0]
    maximum = min(selection.limits.max_bytes, MAX_IMAGE_BYTES)
    try:
        _validate_owned_media_storage_path(
            user_id=context.user_id, media_id=row["media_id"], storage_path=row["storage_path"]
        )
        if row["file_size"] is not None and row["file_size"] > maximum:
            raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")
        # The optional interface fallback buffers retrieve(); it cannot satisfy this boundary.
        if type(storage).retrieve_stream is StorageBackend.retrieve_stream:
            raise ImageSearchError("storage_unavailable", "Bounded image storage streaming required")
        data = bytearray()
        chunks = storage.retrieve_stream(row["storage_path"], chunk_size=min(65536, maximum + 1))
        async with image_stream(chunks) as stream:
            async for chunk in stream:
                if len(data) + len(chunk) > maximum:
                    raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")
                data.extend(chunk)
    except (FileNotFoundError, FileArtifactsValidationError):
        raise ImageSearchError("image_not_found", "Image not found") from None
    except (StorageError, OSError):
        raise ImageSearchError("storage_unavailable", "Image storage unavailable") from None
    return validate_image(bytes(data), row["mime_type"], selection.limits)


def validate_image(data: bytes, declared_mime: str | None, limits: ImageLimits) -> ResolvedImage:
    """Validate original bytes without conversion or provenance changes."""
    if not isinstance(data, bytes) or not data:
        raise ImageSearchError("unsupported_image", "Non-empty image bytes required")
    if len(data) > min(limits.max_bytes, MAX_IMAGE_BYTES):
        raise ImageSearchError("image_limit_exceeded", "Selected method image byte limit exceeded")
    if declared_mime is not None and declared_mime not in IMAGE_MIME_TYPES:
        raise ImageSearchError("unsupported_image", "Unsupported declared image format")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(image.format)
                if (
                    mime is None
                    or mime not in limits.mime_types
                    or (declared_mime is not None and declared_mime != mime)
                ):
                    raise ImageSearchError("unsupported_image", "Image MIME type is unsupported or mismatched")
                width, height = image.size
                if width < 1 or height < 1:
                    raise ImageSearchError("unsupported_image", "Invalid image dimensions")
                if (
                    width * height > min(limits.max_pixels, MAX_IMAGE_PIXELS)
                    or (limits.max_width is not None and width > limits.max_width)
                    or (limits.max_height is not None and height > limits.max_height)
                ):
                    raise ImageSearchError(
                        "image_limit_exceeded", "Selected method image dimension or pixel limit exceeded"
                    )
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageSearchError("unsupported_image", "Only static single-frame images are supported")
                image.verify()
            # verify() checks structure; a bounded load catches truncated pixel streams.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ImageSearchError("image_limit_exceeded", "Image decompression limit exceeded") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
        raise ImageSearchError("unsupported_image", "Image is invalid or corrupt") from exc
    return ResolvedImage(data, mime, width, height, None)
