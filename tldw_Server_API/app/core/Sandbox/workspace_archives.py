"""Bound workspace archive metadata before publishing any of its members."""

from __future__ import annotations

import os
import struct
import tarfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO, Self


class ArchiveLimitError(ValueError):
    """A request exhausted its archive entry or metadata budget."""


def _positive_limit(name: str, default: int) -> int:
    """A missing or invalid setting must not disable the bound."""
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass
class ArchiveBudget:
    """Remaining capacity shared by all archives in one upload request."""

    entries: int
    metadata: int

    @classmethod
    def configured(cls) -> Self:
        """Read workspace limits once for the entire multipart request."""
        return cls(
            _positive_limit("SANDBOX_ARCHIVE_MAX_ENTRIES", 4096),
            _positive_limit("SANDBOX_ARCHIVE_MAX_METADATA_BYTES", 8 * 1024 * 1024),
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


def check_zip_directory(source: BinaryIO, budget: ArchiveBudget) -> None:
    """Check both advertised and observed counts before ZipFile allocates ZipInfo objects."""
    # Use the same bounded end-record reader as ZipFile, including ZIP64 and comments.
    read_end_record = getattr(zipfile, "_EndRecData", None)
    if read_end_record is None:
        raise zipfile.BadZipFile("ZIP directory inspection unavailable")
    record = read_end_record(source)
    if not record:
        raise zipfile.BadZipFile("Missing central directory")
    declared, size, offset = record[4:7]
    if max(record[3], declared) > budget.entries:
        raise ArchiveLimitError("archive_entry_limit_exceeded")
    budget.charge(metadata=size + len(record[8]))
    # Ordinary ZIPs may have prepended data. ZIP64 stores the full directory offset.
    start = offset if record[0] == b"PK\x06\x06" else record[9] - size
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

    class LimitedInfo(tarfile.TarInfo):
        @classmethod
        def frombuf(cls, buf: bytes, encoding: str, errors: str) -> Self:
            info = super().frombuf(buf, encoding, errors)
            budget.charge(metadata=tarfile.BLOCKSIZE)
            if info.type in (
                tarfile.GNUTYPE_LONGNAME,
                tarfile.GNUTYPE_LONGLINK,
                tarfile.XHDTYPE,
                tarfile.XGLTYPE,
                tarfile.SOLARIS_XHDTYPE,
            ):
                budget.charge(metadata=info.size)
            elif info.type == tarfile.GNUTYPE_SPARSE:
                raise tarfile.ReadError("Sparse workspace members are unsupported")
            else:
                budget.charge(entries=1)
            return info

    with tarfile.open(fileobj=source, mode="r:*", tarinfo=LimitedInfo) as archive:
        for member in archive:
            if member.size < 0 or member.sparse is not None:
                raise tarfile.ReadError("Invalid workspace member")
            if member.size > cap_bytes:
                raise ArchiveLimitError("workspace_cap_exceeded")
        yield archive
