"""Manage pre-claim multipart staging under the API's configured temporary root."""

import asyncio
import errno
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any
from uuid import UUID

from loguru import logger

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]  # Windows protects an open source handle without fcntl.

_pending_cleanup: dict[tuple[asyncio.AbstractEventLoop, Path, bool], asyncio.Task[None]] = {}


def upload_staging_directory(job_uuid: UUID) -> Path:
    """Derive the private upload directory solely from the server-issued Jobs UUID."""
    return Path(tempfile.gettempdir()) / f"media_ingest_job_{job_uuid}"


def bound_upload_source(job: dict[str, Any], payload: dict[str, Any]) -> Path | None:
    """Resolve only the multipart source belonging to this server-issued Jobs UUID."""
    if (
        job.get("domain") != "media_ingest"
        or job.get("job_type") != "media_ingest_item"
        or payload.get("cleanup_temp_dir") is not True
        or payload.get("source_kind") != "file"
        or not isinstance(payload.get("source"), str)
    ):
        return None
    try:
        directory = upload_staging_directory(UUID(str(job.get("uuid"))))
    except ValueError:
        return None
    source = Path(payload["source"])
    if (
        payload.get("temp_dir") != str(directory)
        or source.parent != directory
        or source.name in {"", ".", ".."}
        or "\0" in source.name
    ):
        return None
    return source


@contextmanager
def _open_directory(directory: Path) -> Iterator[int]:
    """Pin the original directory without following a replacement symlink."""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def hold_staged_upload(job: dict[str, Any], payload: dict[str, Any]) -> Iterator[None]:
    """Protect the parser's source until it finishes, even if Jobs recovers its lease."""
    source = bound_upload_source(job, payload)
    with ExitStack() as handles:
        if source is not None:
            # Queued cancellation can already have removed the source. The handler
            # checks the cancelled row before processing it.
            with suppress(FileNotFoundError):
                if fcntl is not None:
                    fd = handles.enter_context(_open_directory(source.parent))
                    fcntl.flock(fd, fcntl.LOCK_SH)
                else:
                    handles.enter_context(source.open("rb"))
        yield


def _try_cleanup(source: Path, job_id: Any, remove_worker_files: Callable[[str], None] | None = None) -> bool:
    """Return False only when a reader still holds the staging directory or file."""
    directory = source.parent
    try:
        with ExitStack() as handles:
            if fcntl is not None:
                fd = handles.enter_context(_open_directory(directory))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with suppress(FileNotFoundError):
                    os.unlink(source.name, dir_fd=fd)
            else:
                # Windows also supports junctions, which Path.is_symlink alone misses.
                if directory.resolve() != directory.parent.resolve() / directory.name:
                    return True
                source.unlink(missing_ok=True)
            if remove_worker_files is None:
                directory.rmdir()
            else:
                remove_worker_files(str(directory))
    except FileNotFoundError:
        pass
    except BlockingIOError:
        return False
    except OSError as exc:
        if getattr(exc, "winerror", None) == 32:  # ERROR_SHARING_VIOLATION
            return False
        if exc.errno not in {errno.ENOTEMPTY, errno.EEXIST}:
            logger.warning("Could not release staged media upload for job {} (errno={})", job_id, exc.errno)
    return True


def cleanup_worker_staging(
    job: dict[str, Any], payload: dict[str, Any], temp_dir: str, remove_directory: Callable[[str], None],
) -> None:
    """Let the last active parser clean its working files using the same reader guard as cancellation."""
    source = bound_upload_source(job, payload)
    if source is None:
        remove_directory(temp_dir)
    else:
        _cleanup_when_readers_exit(source, job.get("id"), remove_directory)


def cleanup_cancelled_upload(job: dict[str, Any], payload: dict[str, Any]) -> None:
    """Release a cancelled upload, retrying after a still-running reader exits."""
    source = bound_upload_source(job, payload)
    if source is not None:
        _cleanup_when_readers_exit(source, job.get("id"))


def erase_staged_upload(job_uuid: str) -> None:
    """Remove an erased job's upload. A worker that is still reading removes it when it stops.

    Raises:
        OSError: The files are still there and no worker is reading them.
    """
    try:
        directory = upload_staging_directory(UUID(job_uuid))
    except ValueError:
        return
    if not directory.exists():
        return
    # The whole directory belongs to this job, so the name of the uploaded file is not needed.
    if _try_cleanup(directory / "upload", job_uuid, shutil.rmtree) and directory.exists():
        raise OSError("Staged media upload could not be removed")


def _cleanup_when_readers_exit(
    source: Path, job_id: Any, remove_worker_files: Callable[[str], None] | None = None,
) -> None:
    """Keep a worker cleanup request even if the API is already waiting on the same reader."""
    if _try_cleanup(source, job_id, remove_worker_files):
        return
    loop = asyncio.get_running_loop()
    key = (loop, source, remove_worker_files is not None)
    if key in _pending_cleanup:
        return

    async def wait_for_reader() -> None:
        delay = 0.25
        try:
            while True:
                await asyncio.sleep(delay)
                if _try_cleanup(source, job_id, remove_worker_files):
                    return
                delay = min(delay * 2, 30.0)
        finally:
            _pending_cleanup.pop(key, None)

    _pending_cleanup[key] = loop.create_task(wait_for_reader())
