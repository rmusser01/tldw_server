"""Explicit ten-minute transient publication with shared authoritative records."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

from loguru import logger
from pydantic import TypeAdapter

from tldw_Server_API.app.core.DB_Management.image_search_staging import StagingDAL, StagingQuotaExceeded
from tldw_Server_API.app.core.Image_Search.contracts import (
    IMAGE_MIME_TYPES,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    BackendConfig,
    ImageSearchError,
    PublicURL,
    ResolvedImage,
    SearchContext,
)
from tldw_Server_API.app.core.Image_Search.images import image_stream
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError


@dataclass(frozen=True)
class StagedImage:
    """Scoped bearer URL; never include these fields in operational logging."""

    token: str
    url: str
    expires_at: datetime


def require_staging_permission(private_submission: str) -> None:
    """Direct private submission does not grant permission to publish bytes."""
    if private_submission != "staged":
        raise ImageSearchError("private_submission_denied", "Public staging is disabled")


def _not_found() -> ImageSearchError:
    return ImageSearchError("staging_not_found", "Staged image not found")


class StagingService:
    """Own transient writes; Task8 supplies the configured application instance.

    Cancellation stops the caller, never the owned storage critical section.
    Cleanup has no independent timeout: orchestrators own their total budget;
    unfinished reclamation remains in shared records for lifecycle sweeps.
    """

    def __init__(
        self,
        storage: StorageBackend,
        dal: StagingDAL,
        base_url: str,
        topology: str = "single_worker",
        quota_bytes: int = 64 * 1024 * 1024,
        private_submission: str = "disabled",
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        try:
            TypeAdapter(PublicURL).validate_python(base_url)
            if urlsplit(base_url).scheme != "https":
                raise ValueError("Staging base URL must use HTTPS")
            if urlsplit(base_url).query or urlsplit(base_url).fragment:
                raise ValueError("Base URL must not contain a query")
            if type(quota_bytes) is not int or quota_bytes < 1:
                raise ValueError("Quota must be a positive integer")
            if topology not in {"single_worker", "distributed"}:
                raise ValueError("Invalid staging topology")
            if topology == "distributed" and not (dal.shared_records and storage.shared_transient_bytes):
                raise ValueError("Staging needs shared records and bytes")
            for name in ("transient_key", "store_transient", "delete_transient", "retrieve_stream"):
                if getattr(type(storage), name, None) in (None, getattr(StorageBackend, name)):
                    raise ValueError("Storage does not support bounded recoverable staging")
            storage.transient_key("0" * 64)
        except (AttributeError, ValueError, TypeError, OSError, NotImplementedError, StorageError):
            raise ImageSearchError("staging_unavailable", "Image staging is unavailable") from None
        self.storage = storage
        self.dal = dal
        self.base_url = base_url.rstrip("/")
        self.private_submission = private_submission
        self.quota_bytes = quota_bytes
        self.clock = clock
        self._operations: set[asyncio.Task] = set()

    def _own(self, operation: Coroutine[Any, Any, Any]) -> asyncio.Task:
        """Retain operations beyond request cancellation and consume their failures."""
        task = asyncio.create_task(operation)
        self._operations.add(task)

        def finished(done: asyncio.Task) -> None:
            self._operations.discard(done)
            if not done.cancelled():
                done.exception()  # Retrieve owned failures without exposing private values.

        task.add_done_callback(finished)
        return task

    async def create(self, image: ResolvedImage, context: SearchContext, config: BackendConfig) -> StagedImage:
        """Recheck publication policy and recipient grants before any reservation."""
        require_staging_permission(self.private_submission)
        if not (context.user_id in config.allowed_user_ids or context.roles.intersection(config.allowed_roles)):
            raise ImageSearchError("backend_unavailable", "Image-search backend unavailable")
        if config.provider == "custom_http" and not config.allow_private_images:
            raise ImageSearchError("private_submission_denied", "Backend disallows private images")
        limits = config.input_limits.get("image_url")
        if limits is None:
            raise ImageSearchError("staging_unavailable", "Backend cannot accept image URLs")
        if (
            not image.data
            or len(image.data) > min(MAX_IMAGE_BYTES, limits.max_image_bytes)
            or image.mime_type not in IMAGE_MIME_TYPES.intersection(limits.mime_types)
            or image.width < 1
            or image.height < 1
            or image.width * image.height > min(MAX_IMAGE_PIXELS, limits.max_image_pixels)
            or (limits.max_width is not None and image.width > limits.max_width)
            or (limits.max_height is not None and image.height > limits.max_height)
        ):
            raise ImageSearchError("image_limit_exceeded", "Image exceeds staging limits")
        token = secrets.token_urlsafe(32)
        abandoned = asyncio.Event()
        task = self._own(self._create(token, image, context, abandoned))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            abandoned.set()
            self._own(self._abandon(task, token))
            raise

    async def _abandon(self, task: asyncio.Task, token: str) -> None:
        """Wait for an owned write before revocation; late writers cannot escape GC."""
        try:
            await task
        except Exception:  # noqa: BLE001 - sanitize an owned operation's failure
            logger.debug("Abandoned image staging operation failed")
        try:
            await self._revoke(self._digest(token))
        except Exception:  # noqa: BLE001 - preserve retryable cleanup custody
            logger.warning("Image staging cleanup remains pending")

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    async def _create(
        self, token: str, image: ResolvedImage, context: SearchContext, abandoned: asyncio.Event
    ) -> StagedImage:
        digest = self._digest(token)
        expiry = self.clock() + timedelta(minutes=10)
        key = self.storage.transient_key(secrets.token_hex(32))
        fields = (digest, context.user_id, context.request_id, key, image.mime_type, len(image.data), expiry)
        try:
            await self.dal.reserve_record(*fields, self.quota_bytes)
            actual = await self.storage.store_transient(key, image.data, image.mime_type, expiry)
            if actual != key or self.clock() >= expiry or abandoned.is_set():
                raise ValueError("Transient write did not match reservation")
            await self.dal.create_record(*fields)
        except StagingQuotaExceeded:
            raise ImageSearchError("staging_quota_exceeded", "Transient image quota exhausted") from None
        except Exception:  # noqa: BLE001 - storage/DB outcomes can be unknown; compensate
            try:
                await self._revoke(digest)
            except Exception:  # noqa: BLE001 - retain the record on any reclamation failure
                logger.warning("Image staging cleanup remains pending")
            raise ImageSearchError("staging_unavailable", "Image staging is unavailable") from None
        return StagedImage(token, f"{self.base_url}/api/v1/research/image-staging/{token}", expiry)

    async def revoke(self, token: str) -> None:
        """Persist revocation first, with reclamation owned beyond cancellation."""
        try:
            await asyncio.shield(self._own(self._revoke(self._digest(token))))
        except Exception:  # noqa: BLE001 - public errors must not contain storage/token details
            raise ImageSearchError("staging_unavailable", "Image staging cleanup remains pending") from None

    async def _revoke(self, digest: str) -> None:
        await self.dal.revoke_record(digest)
        row = await self.dal.get_record(digest)
        if row is not None:
            await self.storage.delete_transient(row["storage_path"])
            await self.dal.retire_record(digest)

    async def read(self, token: str) -> tuple[bytes, str]:
        """Bound bytes before accumulation, and recheck revocation after I/O."""
        if not isinstance(token, str) or len(token) != 43:
            raise _not_found()
        digest = self._digest(token)
        try:
            row = await self.dal.get_live_record(digest, self.clock())
            if row is None or not 0 < row["byte_size"] <= MAX_IMAGE_BYTES or row["mime_type"] not in IMAGE_MIME_TYPES:
                raise _not_found()
            data = bytearray()
            chunks = self.storage.retrieve_stream(row["storage_path"], chunk_size=65536)
            async with image_stream(chunks) as stream:
                async for chunk in stream:
                    if len(data) + len(chunk) > row["byte_size"]:
                        raise _not_found()
                    data.extend(chunk)
            if len(data) != row["byte_size"] or await self.dal.get_live_record(digest, self.clock()) is None:
                raise _not_found()
            return bytes(data), row["mime_type"]
        except Exception:  # noqa: BLE001 - missing, revoked and broken reads are indistinguishable
            raise _not_found() from None

    async def sweep(self, now: datetime) -> int:
        """Retry expired/crashed/revoked objects; retain quota on any uncertainty."""
        count = 0
        for row in await self.dal.expired_records(now):
            try:
                await self._revoke(row["token_digest"])
                count += 1
            except Exception:  # noqa: BLE001 - one failed object must not stop retrying others
                logger.warning("Image staging cleanup remains pending")
        return count
