"""Inspect local ZIP and npm TGZ files without extracting named paths."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import tarfile
import zipfile
import zlib
from collections.abc import Callable, Collection, Generator, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import BinaryIO, Literal, Protocol

from .archive import DEFAULT_MAX_ARCHIVE_SIZE_BYTES, normalize_member_name

ARCHIVE_CHUNK_BYTES = 64 * 1024
_ZIP_TAIL_BYTES = 65_557
_MAX_PATH_BYTES = 4096
_MAX_PAX_BYTES = 16 * 1024
_TAR_END = bytes(tarfile.BLOCKSIZE)
_ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06")
_GZIP_SIGNATURE = b"\x1f\x8b\x08"
_NESTED_SIGNATURES = _ZIP_SIGNATURES + (
    b"PK\x07\x08",
    b"\x1f\x8b",
    b"BZh",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!\x1a\x07",
    b"\xfd7zXZ\x00",
    b"\x28\xb5\x2f\xfd",
)
_ARCHIVE_SUFFIXES = frozenset(
    {
        ".zip",
        ".tar",
        ".tgz",
        ".gz",
        ".bz2",
        ".tbz",
        ".tbz2",
        ".rar",
        ".7z",
        ".xz",
        ".txz",
        ".zst",
        ".tzst",
        ".jar",
        ".apk",
        ".whl",
        ".epub",
        ".tldw-persona-vpack",
    }
)
_PAX_KEYS = frozenset(
    {
        b"path",
        b"size",
        b"atime",
        b"mtime",
        b"ctime",
        b"uid",
        b"gid",
        b"uname",
        b"gname",
        b"charset",
        b"comment",
        b"SCHILY.dev",
        b"SCHILY.ino",
        b"SCHILY.nlink",
    }
)
_INVALID_FORMAT = (
    OSError,
    EOFError,
    UnicodeError,
    NotImplementedError,
    struct.error,
    tarfile.HeaderError,
    zipfile.BadZipFile,
    zlib.error,
)


class SafeArchiveError(ValueError):
    """A local archive fails the supported format or resource policy."""


@dataclass(frozen=True)
class SafeArchiveLimits:
    """Limits on compressed data, entries, and expansion."""

    max_members: int = 512
    max_member_bytes: int = 64 * 1024 * 1024
    max_total_expanded_bytes: int = 256 * 1024 * 1024
    max_compression_ratio: float = 100.0
    max_archive_bytes: int = DEFAULT_MAX_ARCHIVE_SIZE_BYTES


@dataclass(frozen=True)
class SafeArchiveMember:
    """A regular member's normalized name and expanded byte count."""

    name: str
    size: int


@dataclass(frozen=True)
class SafeArchiveIndex:
    """Keep only the validated member metadata and source identity."""

    path: Path
    format: Literal["zip", "tgz"]
    members: Mapping[str, SafeArchiveMember]
    sha256: str
    _identity: tuple[int, int, int, int, int]
    _limits: SafeArchiveLimits


def _never_cancelled() -> bool:
    return False


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise SafeArchiveError("archive_inspection_cancelled")


def _file_identity(handle: BinaryIO) -> tuple[int, int, int, int, int]:
    source = os.fstat(handle.fileno())
    if not stat.S_ISREG(source.st_mode):
        raise SafeArchiveError("invalid_archive: expected a regular file")
    return source.st_dev, source.st_ino, source.st_size, source.st_mtime_ns, source.st_ctime_ns


def inspect_safe_archive(
    path: Path,
    limits: SafeArchiveLimits = SafeArchiveLimits(),
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> SafeArchiveIndex:
    """Verify every entry in bounded reads and fingerprint the compressed source."""
    path = path.absolute()
    members: dict[str, SafeArchiveMember] = {}
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            identity = _file_identity(handle)
            if identity[2] > limits.max_archive_bytes:
                raise SafeArchiveError("archive_size_exceeded")
            archive_format: Literal["zip", "tgz"]
            signature = handle.read(4)
            if signature.startswith(_ZIP_SIGNATURES):
                archive_format = "zip"
            elif signature.startswith(_GZIP_SIGNATURE):
                archive_format = "tgz"
            else:
                raise SafeArchiveError("unsupported_archive_signature")
            handle.seek(0)
            for chunk in iter(lambda: handle.read(ARCHIVE_CHUNK_BYTES), b""):
                _check_cancelled(cancelled)
                digest.update(chunk)
                if handle.tell() > identity[2]:
                    raise SafeArchiveError("archive_changed")
            handle.seek(0)
            with closing(_validated_members(handle, archive_format, identity[2], limits, cancelled)) as entries:
                for member, content in entries:
                    header = content.read(tarfile.BLOCKSIZE)
                    if PurePosixPath(member.name).suffix.lower() in _ARCHIVE_SUFFIXES or _is_archive_header(header):
                        raise SafeArchiveError("nested_archive_member")
                    _drain(content, cancelled)
                    members[member.name] = member
            if _file_identity(handle) != identity:
                raise SafeArchiveError("archive_changed")
    except _INVALID_FORMAT as exc:
        raise SafeArchiveError("invalid_archive") from exc
    return SafeArchiveIndex(path, archive_format, MappingProxyType(members), digest.hexdigest(), identity, limits)


def _is_archive_header(header: bytes) -> bool:
    if header.startswith(_NESTED_SIGNATURES):
        return True
    if len(header) == tarfile.BLOCKSIZE:
        try:
            tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        except tarfile.HeaderError:
            return False
        return True
    return False


class _Readable(Protocol):
    def read(self, size: int) -> bytes: ...


class _MemberReader:
    """Expose at most the checked member size, one bounded chunk at a time."""

    def __init__(self, source: _Readable, size: int) -> None:
        self._source = source
        self._remaining = size

    def read(self, size: int) -> bytes:
        if size < 0:
            raise ValueError("archive_member_read_requires_a_size")
        size = min(size, self._remaining, ARCHIVE_CHUNK_BYTES)
        if size == 0:
            return b""
        try:
            data = self._source.read(size)
        except _INVALID_FORMAT as exc:
            raise SafeArchiveError("invalid_archive") from exc
        if len(data) != size:
            raise SafeArchiveError("invalid_archive: truncated member")
        self._remaining -= size
        return data


def _drain(content: _MemberReader, cancelled: Callable[[], bool]) -> None:
    while content.read(ARCHIVE_CHUNK_BYTES):
        _check_cancelled(cancelled)


@contextmanager
def open_archive_members(
    index: SafeArchiveIndex,
    names: Collection[str],
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> Iterator[Iterator[tuple[SafeArchiveMember, _MemberReader]]]:
    """Open selected regular members in archive order, in a single pass."""
    wanted = set(names)
    if not index.members.keys() >= wanted:
        raise SafeArchiveError("archive_member_missing")
    try:
        handle = index.path.open("rb")
    except OSError as exc:
        raise SafeArchiveError("archive_changed") from exc
    with handle:
        identity = index._identity
        if _file_identity(handle) != identity:
            raise SafeArchiveError("archive_changed")
        entries = _validated_members(handle, index.format, identity[2], index._limits, cancelled)
        with closing(entries):
            yield ((member, content) for member, content in entries if member.name in wanted)
        if _file_identity(handle) != identity:
            raise SafeArchiveError("archive_changed")


@contextmanager
def open_archive_member(
    index: SafeArchiveIndex,
    name: str,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> Iterator[_MemberReader]:
    """Read a checked member by normalized name within a context manager."""
    with open_archive_members(index, {name}, cancelled=cancelled) as entries:
        entry = next(entries, None)
        if entry is None:
            raise SafeArchiveError("archive_changed")
        yield entry[1]


@dataclass(frozen=True)
class _ArchiveEntry:
    name: str
    size: int
    directory: bool
    compressed_size: int | None = None


def _validated_members(
    handle: BinaryIO,
    archive_format: Literal["zip", "tgz"],
    size: int,
    limits: SafeArchiveLimits,
    cancelled: Callable[[], bool],
) -> Generator[tuple[SafeArchiveMember, _MemberReader], None, None]:
    seen: set[str] = set()
    expanded = 0
    source = _zip_entries(handle, size, limits) if archive_format == "zip" else _tar_entries(handle, size, cancelled)
    try:
        with closing(source):
            for entry, content in source:
                _check_cancelled(cancelled)
                if len(seen) >= limits.max_members:
                    raise SafeArchiveError("too_many_archive_members")
                try:
                    name = normalize_member_name(entry.name)
                except ValueError as exc:
                    raise SafeArchiveError(str(exc)) from exc
                if len(name.encode("utf-8")) > _MAX_PATH_BYTES or any(
                    ord(char) < 32 or char == "\x7f" for char in name
                ):
                    raise SafeArchiveError("unsafe_archive_member: invalid name")
                if name in seen:
                    raise SafeArchiveError("duplicate_archive_member")
                seen.add(name)
                if entry.size < 0 or (entry.directory and entry.size != 0):
                    raise SafeArchiveError("unsupported_archive_member: invalid size")
                if entry.size > limits.max_member_bytes:
                    raise SafeArchiveError("archive_member_too_large")
                expanded += entry.size
                if expanded > limits.max_total_expanded_bytes:
                    raise SafeArchiveError("archive_expanded_size_exceeded")
                if expanded > size * limits.max_compression_ratio or (
                    entry.compressed_size is not None
                    and entry.size > entry.compressed_size * limits.max_compression_ratio
                ):
                    raise SafeArchiveError("archive_compression_ratio_exceeded")
                if not entry.directory:
                    yield SafeArchiveMember(name, entry.size), content
    except _INVALID_FORMAT as exc:
        raise SafeArchiveError("invalid_archive") from exc


class _ZipReader:
    """Bound ZipFile's central-directory allocation and end-record scan."""

    def __init__(self, handle: BinaryIO, size: int, limits: SafeArchiveLimits) -> None:
        self._handle = handle
        self._size = size
        self._read_limit = max(_ZIP_TAIL_BYTES, limits.max_members * _MAX_PATH_BYTES)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._handle.seek(offset, whence)

    def tell(self) -> int:
        return self._handle.tell()

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self._size - self.tell()
            if size > _ZIP_TAIL_BYTES:
                raise SafeArchiveError("invalid_archive: oversized ZIP tail")
        if not 0 <= size <= self._read_limit:
            raise SafeArchiveError("invalid_archive: oversized ZIP metadata")
        return self._handle.read(min(size, max(0, self._size - self.tell())))


def _zip_entries(
    handle: BinaryIO,
    size: int,
    limits: SafeArchiveLimits,
) -> Generator[tuple[_ArchiveEntry, _MemberReader], None, None]:
    with zipfile.ZipFile(_ZipReader(handle, size, limits)) as archive:
        infos = archive.infolist()
        if len(infos) > limits.max_members:
            raise SafeArchiveError("too_many_archive_members")
        for info in infos:
            directory = info.is_dir()
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if file_type not in {0, stat.S_IFDIR if directory else stat.S_IFREG} or (
                not directory and info.external_attr & 0x10
            ):
                raise SafeArchiveError("unsafe_archive_member: non-regular ZIP member")
            if info.flag_bits & 1:
                raise SafeArchiveError("unsupported_archive_member: encrypted")
            if info.volume or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                raise SafeArchiveError("unsupported_archive_member: ZIP compression or volume")
            _check_zip_extra(info.extra)
            name = info.orig_filename.removesuffix("/") if directory else info.orig_filename
            with archive.open(info) as stream:
                if info.file_size == 0:
                    stream.read(1)  # Make ZipFile check even an empty member's CRC.
                yield _ArchiveEntry(name, info.file_size, directory, info.compress_size), _MemberReader(
                    stream, info.file_size
                )


def _check_zip_extra(extra: bytes) -> None:
    offset = 0
    while offset < len(extra):
        field, length = struct.unpack_from("<HH", extra, offset)
        offset += 4 + length
        if offset > len(extra):
            raise SafeArchiveError("invalid_archive: malformed ZIP extra field")
        # ASi UNIX and PKWARE UNIX variable data can carry a special file or link target.
        if field == 0x756E or (field == 0x000D and length > 12):
            raise SafeArchiveError("unsafe_archive_member: special ZIP metadata")


class _GzipReader:
    """Decode one gzip stream with bounded input and output, including its CRC."""

    def __init__(self, handle: BinaryIO, size: int, cancelled: Callable[[], bool]) -> None:
        self._handle = handle
        self._unread = size
        self._cancelled = cancelled
        self._decoder = zlib.decompressobj(wbits=31)

    def read(self, size: int) -> bytes:
        output = bytearray()
        while len(output) < size and not self._decoder.eof:
            _check_cancelled(self._cancelled)
            chunk = self._decoder.unconsumed_tail
            if not chunk:
                chunk = self._handle.read(min(ARCHIVE_CHUNK_BYTES, self._unread))
                self._unread -= len(chunk)
            if not chunk:
                raise SafeArchiveError("invalid_archive: truncated gzip")
            output.extend(self._decoder.decompress(chunk, size - len(output)))
        return bytes(output)

    def verify_end(self) -> None:
        if not self._decoder.eof or self._decoder.unused_data or self._unread:
            raise SafeArchiveError("invalid_archive: trailing gzip data")


def _tar_entries(
    handle: BinaryIO,
    size: int,
    cancelled: Callable[[], bool],
) -> Generator[tuple[_ArchiveEntry, _MemberReader], None, None]:
    # TarFile applies and recursively follows extended headers before yielding a member.
    stream = _GzipReader(handle, size, cancelled)
    pax = None
    while (header := stream.read(tarfile.BLOCKSIZE)) != _TAR_END:
        info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        if info.type == tarfile.XHDTYPE:
            if pax is not None or not 0 < info.size <= _MAX_PAX_BYTES:
                raise SafeArchiveError("unsupported_archive_member: TAR extended header")
            pax = _read_pax(stream.read(info.size))
            _read_tar_padding(stream, info.size)
            continue
        if info.type not in {tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE} or info.linkname:
            raise SafeArchiveError("unsafe_archive_member: non-regular TAR member")
        name = info.name
        if pax is not None:
            if pax.get(b"size", str(info.size).encode()) != str(info.size).encode():
                raise SafeArchiveError("unsupported_archive_member: TAR extended size")
            name = pax.get(b"path", name.encode()).decode("utf-8")
            if info.isdir():
                name = name.removesuffix("/")
            pax = None
        content = _MemberReader(stream, info.size)
        yield _ArchiveEntry(name, info.size, info.isdir()), content
        _drain(content, cancelled)
        _read_tar_padding(stream, info.size)
    if pax is not None or stream.read(tarfile.BLOCKSIZE) != _TAR_END:
        raise SafeArchiveError("invalid_archive: incomplete TAR terminator")
    padding = stream.read(ARCHIVE_CHUNK_BYTES)
    if len(padding) % tarfile.BLOCKSIZE or padding.strip(b"\0"):
        raise SafeArchiveError("invalid_archive: trailing TAR data")
    stream.verify_end()


def _read_tar_padding(stream: _GzipReader, size: int) -> None:
    padding = (-size) % tarfile.BLOCKSIZE
    if stream.read(padding) != bytes(padding):
        raise SafeArchiveError("invalid_archive: invalid TAR padding")


def _read_pax(data: bytes) -> dict[bytes, bytes]:
    """Read one bounded per-entry POSIX header without applying metadata."""
    fields: dict[bytes, bytes] = {}
    offset = 0
    while offset < len(data):
        space = data.find(b" ", offset, offset + 6)
        length = data[offset:space] if space != -1 else b""
        if not length.isdigit():
            raise SafeArchiveError("invalid_archive: invalid PAX length")
        end = offset + int(length)
        if not space + 2 < end <= len(data) or data[end - 1 : end] != b"\n":
            raise SafeArchiveError("invalid_archive: invalid PAX record")
        key, separator, value = data[space + 1 : end - 1].partition(b"=")
        if not separator or key not in _PAX_KEYS or key in fields:
            raise SafeArchiveError("unsupported_archive_member: PAX metadata")
        if key == b"SCHILY.nlink" and value not in {b"0", b"1"}:
            raise SafeArchiveError("unsafe_archive_member: TAR hard link metadata")
        fields[key] = value
        offset = end
    return fields
