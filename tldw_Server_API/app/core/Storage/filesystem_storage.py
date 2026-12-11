# Filesystem Storage Backend
# Implementation of StorageBackend for local filesystem storage
#
# Stores files in a directory structure:
#   {base_path}/{user_id}/media/{media_id}/{filename}

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path, PurePath, PureWindowsPath
from typing import BinaryIO

import aiofiles
import aiofiles.os
import anyio
from loguru import logger

from tldw_Server_API.app.core.Storage.storage_interface import (
    PublishedFileCancelled,
    StorageBackend,
    StorageError,
)
from tldw_Server_API.app.core.Utils.path_utils import safe_join


def _ordinary_windows_path(path: PurePath) -> PurePath:
    """Use one Windows spelling when comparing resolved storage paths."""
    if isinstance(path, PureWindowsPath):
        raw = str(path)
        if raw.startswith("\\\\?\\UNC\\"):
            return type(path)("\\\\" + raw[8:])
        if raw.startswith("\\\\?\\"):
            return type(path)(raw[4:])
    return path


class FileSystemStorage(StorageBackend):
    """
    Filesystem-based storage backend.

    Stores files in a hierarchical directory structure organized by
    user_id and media_id for efficient lookup and isolation.
    """

    def __init__(self, base_path: str | Path):
        """
        Initialize the filesystem storage backend.

        Args:
            base_path: The root directory for file storage
        """
        self.base_path = Path(base_path).resolve()
        logger.info(f"FileSystemStorage initialized with base_path: {self.base_path}")

    def _build_path(self, user_id: str, media_id: int, filename: str) -> Path:
        """
        Build the full filesystem path for a file.

        Args:
            user_id: User ID
            media_id: Media ID
            filename: File name

        Returns:
            Full path to the file
        """
        # Sanitize inputs to prevent directory traversal
        safe_user_id = self._sanitize_path_component(str(user_id))
        safe_filename = self._sanitize_path_component(filename)

        return self.base_path / safe_user_id / "media" / str(media_id) / safe_filename

    def transient_key(self, object_id: str) -> str:
        """Choose a recoverable key isolated from all original media objects."""
        if os.name != "posix" or not re.fullmatch(r"[a-f0-9]{64}", object_id):
            raise StorageError("Transient storage is unavailable")
        return f".image-search-staging/{object_id}.blob"

    async def store_transient(self, key: str, data: bytes, mime_type: str, expires_at: datetime) -> str:
        """Keep the entire locked write in one thread, even after cancellation."""
        await asyncio.to_thread(self._transient_operation, key, data, expires_at)
        return key

    async def delete_transient(self, key: str) -> None:
        """Delete only the exact final and interrupted temporary staging files."""
        await asyncio.to_thread(self._transient_operation, key, None, None)

    def _transient_operation(self, key: str, data: bytes | None, expires_at: datetime | None) -> None:
        """Fence sweeps against writes with one stable POSIX directory lock."""
        if os.name != "posix" or not re.fullmatch(r"\.image-search-staging/[a-f0-9]{64}\.blob", key):
            raise StorageError("Invalid transient storage key")
        import fcntl

        directory = self._validate_path(self.base_path / ".image-search-staging")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self._validate_path(self.base_path / key)
        temporary = path.with_suffix(".tmp")
        # ponytail: one staging lock limits throughput; use per-object locks if measured contention warrants it.
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            if data is None:
                path.unlink(missing_ok=True)
                temporary.unlink(missing_ok=True)
            else:
                if expires_at is None or expires_at.utcoffset() != timedelta(0):
                    raise StorageError("Transient expiry requires UTC")
                if datetime.now(timezone.utc) >= expires_at:
                    raise StorageError("Transient write expired")
                with temporary.open("xb") as output:
                    output.write(data)
                temporary.replace(path)
        finally:
            os.close(descriptor)

    def _sanitize_path_component(self, component: str) -> str:
        """
        Sanitize a path component to prevent directory traversal attacks.

        Args:
            component: The path component to sanitize

        Returns:
            Sanitized path component
        """
        # Remove any path separators and parent directory references
        sanitized = component.replace("/", "_").replace("\\", "_")
        sanitized = sanitized.replace("..", "_")
        # Remove any leading/trailing whitespace and dots
        sanitized = sanitized.strip().strip(".")
        if not sanitized:
            sanitized = "unnamed"
        return sanitized

    def _validate_path(self, path: Path) -> Path:
        """
        Validate that a path is within the base directory.

        Args:
            path: Path to validate

        Returns:
            Resolved path if valid, raises StorageError otherwise
        """
        try:
            resolved = _ordinary_windows_path(path.resolve())
            try:
                resolved.relative_to(_ordinary_windows_path(self.base_path))
            except ValueError as exc:
                raise StorageError(
                    f"Path escapes base directory: {path}",
                    path=str(path),
                ) from exc
            return resolved
        except Exception as e:
            if isinstance(e, StorageError):
                raise
            raise StorageError(f"Invalid path: {e}", path=str(path)) from e

    def _key_path(self, key: str) -> Path:
        """Require an ordinary relative key before resolving any stored metadata."""
        if not isinstance(key, (str, Path)):
            raise StorageError("Invalid path: expected a storage key")
        key = str(key)
        relative = Path(key)
        candidate = self.base_path / relative
        if "\x00" in key:
            raise StorageError("Invalid path: embedded null byte", path=str(candidate))
        if not relative.parts or relative.anchor or ".." in relative.parts:
            raise StorageError(f"Path escapes base directory: {candidate}", path=str(candidate))
        # Reject symlinks, including aliases to other files within this store.
        # Otherwise deletion could affect a different entry than retrieval.
        try:
            validated = safe_join(str(self.base_path), key)
        except (OSError, ValueError) as exc:
            raise StorageError("Invalid path", path=str(candidate)) from exc
        if validated is None:
            raise StorageError(f"Path escapes base directory: {candidate}", path=str(candidate))
        return Path(validated)

    async def store(
        self,
        user_id: str,
        media_id: int,
        filename: str,
        data: BinaryIO | bytes,
        mime_type: str | None = None,
    ) -> str:
        """
        Store a file in the filesystem.

        Args:
            user_id: The ID of the user who owns this file
            media_id: The ID of the media item this file belongs to
            filename: The name to store the file as
            data: File content as bytes or file-like object
            mime_type: Optional MIME type (not used for filesystem storage)

        Returns:
            The storage path relative to base_path
        """
        key = self._build_path(user_id, media_id, filename).relative_to(self.base_path)
        file_path = self._key_path(str(key))
        temp_path = self._key_path(str(key.with_name(f".{key.name}.{uuid.uuid4().hex}.tmp")))

        try:
            # Ensure parent directory exists
            await aiofiles.os.makedirs(file_path.parent, exist_ok=True)

            # Get bytes from data
            total_bytes = 0
            if isinstance(data, bytes):
                file_bytes = data
                async with aiofiles.open(temp_path, 'wb') as f:
                    await f.write(file_bytes)
                total_bytes = len(file_bytes)
            else:
                # Stream from file-like object to avoid loading into memory
                async with aiofiles.open(temp_path, 'wb') as f:
                    while True:
                        chunk = await asyncio.to_thread(data.read, 1024 * 1024)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        await f.write(chunk)
                if hasattr(data, 'seek'):
                    data.seek(0)  # Reset position for potential re-use

            relative_path = str(file_path.relative_to(self.base_path))
            # An executor rename keeps running if its awaiter is cancelled. Settle
            # that operation so the caller knows whether its new key needs cleanup.
            publish = asyncio.create_task(aiofiles.os.replace(temp_path, file_path))
            try:
                await asyncio.shield(publish)
            except asyncio.CancelledError as cancelled:
                with anyio.CancelScope(shield=True):
                    try:
                        await publish
                    except OSError:
                        raise cancelled from None
                raise PublishedFileCancelled(relative_path) from cancelled

            logger.info("Stored file ({} bytes)", total_bytes)
            return relative_path

        except (Exception, asyncio.CancelledError) as e:
            with anyio.CancelScope(shield=True), contextlib.suppress(OSError):
                await aiofiles.os.remove(temp_path)
            if isinstance(e, asyncio.CancelledError):
                raise
            logger.error("Failed to store file ({})", type(e).__name__)
            raise StorageError(f"Failed to store file: {e}", path=str(file_path)) from e

    async def retrieve(self, path: str) -> BinaryIO:
        """
        Retrieve a file from the filesystem.

        Args:
            path: The storage path (relative to base_path)

        Returns:
            A BytesIO object containing the file data
        """
        full_path = self._key_path(path)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            async with aiofiles.open(full_path, 'rb') as f:
                content = await f.read()
            return BytesIO(content)
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error("Failed to retrieve file ({})", type(e).__name__)
            raise StorageError(f"Failed to retrieve file: {e}", path=path) from e

    def retrieve_stream(self, path: str, chunk_size: int = 65536) -> AsyncIterator[bytes]:
        """Read a file sequentially in bounded chunks."""
        return self._stream_file(path, None, None, chunk_size)

    def retrieve_range(
        self, path: str, start: int, length: int, chunk_size: int = 65536
    ) -> AsyncIterator[bytes]:
        """Seek directly to the requested extent and read at most its length."""
        return self._stream_file(path, start, length, chunk_size)

    async def _stream_file(
        self, path: str, start: int | None, remaining: int | None, chunk_size: int
    ) -> AsyncIterator[bytes]:
        full_path = self._key_path(path)
        try:
            async with aiofiles.open(full_path, "rb") as handle:
                if start is not None:
                    await handle.seek(start)
                while remaining is None or remaining > 0:
                    chunk = await handle.read(chunk_size if remaining is None else min(chunk_size, remaining))
                    if not chunk:
                        break
                    if remaining is not None:
                        remaining -= len(chunk)
                    yield chunk
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error(f"Failed to stream file {path}: {e}")
            raise StorageError(f"Failed to stream file: {e}", path=path) from e

    async def retrieve_range_stream(
        self, path: str, start: int, end: int, chunk_size: int = 65536
    ) -> AsyncIterator[bytes]:
        """Stream an inclusive [start, end] byte range by seeking directly on disk."""
        full_path = self._key_path(path)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        remaining = max(0, int(end) - int(start) + 1)
        if remaining == 0:
            return

        try:
            async with aiofiles.open(full_path, "rb") as f:
                await f.seek(int(start))
                while remaining > 0:
                    chunk = await f.read(min(chunk_size, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error("Failed to stream file ({})", type(e).__name__)
            raise StorageError(f"Failed to stream file: {e}", path=path) from e

    async def delete(self, path: str) -> bool:
        """
        Delete a file from the filesystem.

        Args:
            path: The storage path (relative to base_path)

        Returns:
            True if the file was deleted, False if it didn't exist
        """
        try:
            full_path = self._key_path(path)
        except StorageError:
            # Windows can resolve a concurrently unlinked leaf to an NTFS tombstone.
            if isinstance(path, (str, Path)):
                key_str = str(path)
                relative = Path(key_str)
                if "\x00" not in key_str and relative.parts and not relative.anchor and ".." not in relative.parts:
                    try:
                        parent = (
                            self._key_path(str(relative.parent))
                            if relative.parent.parts
                            else self._validate_path(self.base_path)
                        )
                        (parent / relative.name).lstat()
                    except FileNotFoundError:
                        return False
                    except (StorageError, OSError, ValueError):
                        pass
            raise

        if not full_path.exists():
            logger.debug("File already deleted or not found")
            return False

        try:
            await aiofiles.os.remove(full_path)
            logger.info("Deleted file")

            # Try to clean up empty parent directories
            await self._cleanup_empty_dirs(full_path.parent)

            return True
        except FileNotFoundError:
            # Another cleanup attempt may remove it after the existence check.
            return False
        except Exception as e:
            logger.error("Failed to delete file ({})", type(e).__name__)
            raise StorageError(f"Failed to delete file: {e}", path=path) from e

    async def _cleanup_empty_dirs(self, dir_path: Path) -> None:
        """
        Remove empty parent directories up to base_path.

        Args:
            dir_path: Starting directory to check
        """
        try:
            key = dir_path.relative_to(self.base_path)
            while key.parts:
                current = self._key_path(str(key))
                if current.exists() and not any(current.iterdir()):
                    await aiofiles.os.rmdir(current)
                    logger.debug("Removed empty storage directory")
                else:
                    break
                key = key.parent
        except Exception as e:
            # Non-critical, just log
            logger.debug("Could not clean up storage directories ({})", type(e).__name__)

    async def exists(self, path: str) -> bool:
        """
        Check if a file exists.

        Args:
            path: The storage path (relative to base_path)

        Returns:
            True if the file exists
        """
        try:
            full_path = self._key_path(path)
            return full_path.exists() and full_path.is_file()
        except StorageError:
            return False

    async def get_size(self, path: str) -> int:
        """
        Get the size of a file in bytes.

        Args:
            path: The storage path (relative to base_path)

        Returns:
            File size in bytes
        """
        full_path = self._key_path(path)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            stat = await aiofiles.os.stat(full_path)
            return stat.st_size
        except FileNotFoundError:
            raise
        except Exception as e:
            logger.error("Failed to get file size ({})", type(e).__name__)
            raise StorageError(f"Failed to get file size: {e}", path=path) from e

    def get_url(self, path: str) -> str | None:
        """
        Get a public URL for the file.

        Filesystem storage doesn't support public URLs, so this returns None.
        Files should be served through the API endpoint.

        Args:
            path: The storage path

        Returns:
            None (filesystem storage doesn't support public URLs)
        """
        return None

    async def compute_checksum(self, path: str, algorithm: str = "sha256") -> str:
        """
        Compute a checksum for a stored file.

        Args:
            path: The storage path (relative to base_path)
            algorithm: Hash algorithm to use (default: sha256)

        Returns:
            Hex-encoded checksum string
        """
        full_path = self._key_path(path)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        hasher = hashlib.new(algorithm)
        chunk_size = 1024 * 1024  # 1MB chunks

        try:
            async with aiofiles.open(full_path, 'rb') as f:
                while True:
                    chunk = await f.read(chunk_size)
                    if not chunk:
                        break
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception as e:
            logger.error("Failed to compute checksum ({})", type(e).__name__)
            raise StorageError(f"Failed to compute checksum: {e}", path=path) from e

    def get_full_path(self, path: str) -> Path:
        """
        Get the full filesystem path for a storage path.

        This is useful for debugging and direct file access.

        Args:
            path: The storage path (relative to base_path)

        Returns:
            Full filesystem Path object
        """
        return self._key_path(path)
