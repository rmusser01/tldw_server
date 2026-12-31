"""Bound workspace archive metadata before publishing any of its members."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import lzma
import os
import struct
import tarfile
import tempfile
import threading
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Self

from tldw_Server_API.app.core.config_sections.sandbox import (
    sandbox_archive_max_entries,
    sandbox_archive_max_metadata_bytes,
)

_MAX_TAR_EXTENSION_CHAIN = 16


class ArchiveLimitError(ValueError):
    """A request exhausted its archive entry or metadata budget."""


@dataclass
class ArchiveBudget:
    """Remaining capacity shared by all archives in one upload request."""

    entries: int
    metadata: int

    @classmethod
    def configured(cls) -> Self:
        """Read workspace limits once for the entire multipart request."""
        return cls(
            sandbox_archive_max_entries(),
            sandbox_archive_max_metadata_bytes(),
        )

    def charge(self, *, entries: int = 0, metadata: int = 0) -> None:
        """Account for directories and skipped entries as well as regular files."""
        if entries > self.entries:
            raise ArchiveLimitError("archive_entry_limit_exceeded")
        if metadata < 0 or metadata > self.metadata:
            raise ArchiveLimitError("archive_metadata_limit_exceeded")
        self.entries -= entries
        self.metadata -= metadata


# Fixed ZIP central directory header, including the three variable field lengths.
_CENTRAL = struct.Struct("<4s24xHHH12x")
_ZIP64_EOCD_SIG = b"PK\x06\x06"
_ZIP64_EOCD_AND_LOCATOR_SIZE = 56 + 20  # ZIP64 EOCD fixed header (56) + ZIP64 EOCD locator (20)


def check_zip_directory(source: BinaryIO, budget: ArchiveBudget) -> None:
    """Check both advertised and observed counts before ZipFile allocates ZipInfo objects."""
    # Use the same bounded end-record reader as ZipFile, including ZIP64 and comments.
    read_end_record = getattr(zipfile, "_EndRecData", None)
    if read_end_record is None:
        raise zipfile.BadZipFile("ZIP directory inspection unavailable")
    try:
        record = read_end_record(source)
    except OSError as exc:
        raise zipfile.BadZipFile("Malformed ZIP end record") from exc
    if not record:
        raise zipfile.BadZipFile("Missing central directory")
    declared, size, _offset = record[4:7]
    if max(record[3], declared) > budget.entries:
        raise ArchiveLimitError("archive_entry_limit_exceeded")
    budget.charge(metadata=size + len(record[8]))
    # Python 3.13+ sets endrec[_ECD_LOCATION] to the ZIP64 EOCD record, whereas older 3.12 releases
    # leave it at the classic EOCD record (76 bytes later). Probe record[9] so both work identically.
    start = record[9] - size
    if record[0] == _ZIP64_EOCD_SIG:
        source.seek(record[9])
        if source.read(4) != _ZIP64_EOCD_SIG:
            start -= _ZIP64_EOCD_AND_LOCATOR_SIZE
    if start < 0:
        raise zipfile.BadZipFile("Invalid directory offset")
    source.seek(start)
    remaining = size
    count = 0
    while remaining:
        header = source.read(_CENTRAL.size)
        if len(header) != _CENTRAL.size:
            raise zipfile.BadZipFile("Incomplete directory")
        marker, name, extra, comment = _CENTRAL.unpack(header)
        remaining -= _CENTRAL.size + name + extra + comment
        if marker != b"PK\x01\x02" or remaining < 0:
            raise zipfile.BadZipFile("Invalid directory entry")
        budget.charge(entries=1)
        count += 1
        source.seek(name + extra + comment, os.SEEK_CUR)
    if count != declared:
        raise zipfile.BadZipFile("Incorrect directory count")


@contextmanager
def checked_tar(source: BinaryIO, budget: ArchiveBudget, cap_bytes: int) -> Iterator[tarfile.TarFile]:
    """Charge raw headers before tarfile reads extension bodies or caches members."""
    chained_extensions = 0

    class LimitedInfo(tarfile.TarInfo):
        @classmethod
        def frombuf(cls, buf: bytes | bytearray, encoding: str, errors: str) -> Self:
            nonlocal chained_extensions
            info = super().frombuf(buf, encoding, errors)
            budget.charge(metadata=tarfile.BLOCKSIZE)
            if info.type in (
                tarfile.GNUTYPE_LONGNAME,
                tarfile.GNUTYPE_LONGLINK,
                tarfile.XHDTYPE,
                tarfile.XGLTYPE,
                tarfile.SOLARIS_XHDTYPE,
            ):
                chained_extensions += 1
                if chained_extensions > _MAX_TAR_EXTENSION_CHAIN:
                    raise tarfile.ReadError("Too many consecutive tar extension headers")
                budget.charge(metadata=info.size)
            elif info.type == tarfile.GNUTYPE_SPARSE:
                raise tarfile.ReadError("Sparse workspace members are unsupported")
            else:
                chained_extensions = 0
                budget.charge(entries=1)
            return info

    try:
        archive = tarfile.open(fileobj=source, mode="r:*", tarinfo=LimitedInfo)
    except (gzip.BadGzipFile, lzma.LZMAError, NotImplementedError, OSError) as exc:
        raise tarfile.ReadError("Invalid tar archive") from exc
    with archive:
        try:
            for member in archive:
                if member.size < 0 or member.sparse is not None:
                    raise tarfile.ReadError("Invalid workspace member")
                if member.size > cap_bytes:
                    raise ArchiveLimitError("workspace_cap_exceeded")
        except (gzip.BadGzipFile, lzma.LZMAError, NotImplementedError, OSError) as exc:
            raise tarfile.ReadError("Invalid tar archive") from exc
        yield archive


def _existing_file_size_sync(target: str) -> int:
    try:
        if os.path.isfile(target):
            return int(os.path.getsize(target))
    except OSError:
        return 0
    return 0


def _prepare_temp_target_sync(target: str) -> tuple[int, str, int]:
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    existing_size = _existing_file_size_sync(target)
    fd, temp_path = tempfile.mkstemp(
        dir=parent,
        prefix=f".{os.path.basename(target)}.",
        suffix=".upload",
    )
    return fd, temp_path, existing_size


def _write_fd_chunk_sync(fd: int, chunk: bytes) -> None:
    """Write the complete chunk before either upload path can credit its length."""
    remaining = memoryview(chunk)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("Upload write made no progress")
        remaining = remaining[written:]


def _close_fd_sync(fd: int) -> None:
    os.close(fd)


def _finalize_temp_target_sync(
    fd: int, temp_path: str, target: str, *, cancelled: threading.Event | None = None
) -> None:
    """Own the descriptor and check for cancellation after close, just before publication."""
    try:
        _close_fd_sync(fd)
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError
        os.replace(temp_path, target)
    except (OSError, asyncio.CancelledError):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_path)
        raise


def _cleanup_temp_target_sync(fd: int, temp_path: str) -> None:
    with contextlib.suppress(OSError):
        _close_fd_sync(fd)
    with contextlib.suppress(OSError):
        os.unlink(temp_path)


def _stream_reader_to_target_sync(
    target: str,
    read_chunk: Callable[[int], bytes],
    *,
    chunk_size: int,
    workspace_used: int,
    cap_bytes: int,
    cancelled: threading.Event | None = None,
) -> tuple[int, int]:
    """Stage an archive member in one worker and discard staged data on cancellation."""
    if cancelled is not None and cancelled.is_set():
        raise asyncio.CancelledError
    fd, temp_path, existing_size = _prepare_temp_target_sync(target)
    file_bytes = 0
    try:
        while True:
            if cancelled is not None and cancelled.is_set():
                raise asyncio.CancelledError
            chunk = read_chunk(chunk_size)
            if not chunk:
                break
            next_total = workspace_used - existing_size + file_bytes + len(chunk)
            if next_total > cap_bytes:
                raise ArchiveLimitError("workspace_cap_exceeded")
            _write_fd_chunk_sync(fd, chunk)
            file_bytes += len(chunk)
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError
    except BaseException:
        _cleanup_temp_target_sync(fd, temp_path)
        raise
    _finalize_temp_target_sync(fd, temp_path, target, cancelled=cancelled)
    return file_bytes, workspace_used - existing_size + file_bytes
