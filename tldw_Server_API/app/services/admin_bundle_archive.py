"""Bound the bytes read from admin backup archives before publishing any data."""

from __future__ import annotations

import io
import json
import os
import stat
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import PurePosixPath, PureWindowsPath
from typing import IO, Any

from tldw_Server_API.app.core.exceptions import BundleImportError

_CHUNK_BYTES = 1024 * 1024


def _limit(suffix: str, default: int) -> int:
    """Read a positive operator limit, retaining finite defaults on bad settings."""
    try:
        value = int(os.environ.get("TLDW_BUNDLE_MAX_" + suffix, default))
    except ValueError:
        return default
    return value if value > 0 else default


def upload_limit() -> int:
    """Allow large database snapshots, including the documented 10 GB exports."""
    return _limit("UPLOAD_BYTES", 16 * 1024**3)


def check_budget(size: int, limit: int) -> None:
    """Reject a limit violation before writing the offending bytes."""
    if size > limit:
        raise BundleImportError("bundle_limit_exceeded", error_code="bundle_limit_exceeded")


class _ArchiveReader(io.BufferedReader):
    """Bound ZipFile's directory allocation before infolist can count the entries."""

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            size = max(0, os.fstat(self.fileno()).st_size - self.tell())
        check_budget(size, _CHUNK_BYTES)
        return super().read(size)


def validate_name(name: str) -> None:
    """Bundle exports have one flat namespace, independent of the host OS."""
    if (
        not name
        or name in {".", ".."}
        or name.endswith((" ", "."))
        or ":" in name
        or "\x00" in name
        or PurePosixPath(name).name != name
        or PureWindowsPath(name).name != name
    ):
        raise BundleImportError("path_traversal_detected", error_code="path_traversal_detected")


def _validate_members(archive: zipfile.ZipFile, *, importing: bool) -> None:
    members = archive.infolist()
    check_budget(len(members), _limit("MEMBERS", 7) if importing else 7)
    if importing:
        check_budget(sum(member.file_size for member in members), _limit("EXPANDED_BYTES", 32 * 1024**3))
    names: set[str] = set()
    for member in members:
        validate_name(member.orig_filename)
        name = member.filename.casefold()
        if (
            name in names
            or member.orig_filename != member.filename
            or stat.S_IFMT(member.external_attr >> 16) not in {0, stat.S_IFREG}
            or member.external_attr & 0x10
            or member.flag_bits & 1
            or member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
        ):
            raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
        names.add(name)
    if "manifest.json" not in archive.namelist():
        raise BundleImportError("missing_manifest", error_code="missing_manifest")
    manifest_limit = _limit("MANIFEST_BYTES", _CHUNK_BYTES) if importing else _CHUNK_BYTES
    check_budget(archive.getinfo("manifest.json").file_size, manifest_limit)


@contextmanager
def open_bundle(path: str, *, importing: bool = True) -> Iterator[zipfile.ZipFile]:
    """Check the upload and expanded budgets on the same handle used for reads."""
    try:
        with _ArchiveReader(io.FileIO(path, "rb")) as source:
            if importing:
                check_budget(os.fstat(source.fileno()).st_size, upload_limit())
            with zipfile.ZipFile(source) as archive:
                _validate_members(archive, importing=importing)
                yield archive
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, UnicodeDecodeError) as exc:
        raise BundleImportError("invalid_bundle", error_code="invalid_bundle") from exc


def chunks(source: IO[bytes], size: int) -> Iterator[bytes]:
    """Enforce each member's allocation, whose sum has already passed admission."""
    remaining = size
    while block := source.read(min(_CHUNK_BYTES, remaining + 1)):
        check_budget(len(block), remaining)
        remaining -= len(block)
        yield block
    if remaining:
        raise BundleImportError("size_verification_failed", error_code="size_verification_failed")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Do not let the JSON decoder silently discard a conflicting declaration."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    return result


def read_manifest(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Read a bounded manifest without trusting the ZIP header alone."""
    member = archive.getinfo("manifest.json")
    with archive.open(member) as source:
        try:
            manifest = json.loads(b"".join(chunks(source, member.file_size)), object_pairs_hook=_unique_object)
        except (ValueError, RecursionError) as exc:
            raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest") from exc
    if not isinstance(manifest, dict):
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    return manifest
