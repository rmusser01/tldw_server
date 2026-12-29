"""Safe ZIP member validation for persona visual pack archives."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import BinaryIO

from tldw_Server_API.app.core.Persona.visual_video import MAX_VISUAL_VIDEO_BYTES

from .constants import (
    ALLOWED_TOP_LEVEL_DIRS,
    ALLOWED_TOP_LEVEL_FILES,
    REQUIRED_MEMBERS,
)

DEFAULT_MAX_MEMBER_SIZE_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_SIZE_BYTES = 500 * 1024 * 1024


def validate_archive_members(
    archive_path: Path | BinaryIO,
    *,
    max_member_size_bytes: int = DEFAULT_MAX_MEMBER_SIZE_BYTES,
    max_archive_size_bytes: int = DEFAULT_MAX_ARCHIVE_SIZE_BYTES,
    max_members: int | None = None,
    allow_video_members: bool = False,
) -> list[str]:
    """Validate archive member names and size limits without extracting files."""
    with open_visual_archive(archive_path) as archive:
        return list(
            index_archive_members(
                archive,
                native=True,
                max_member_size_bytes=max_member_size_bytes,
                max_archive_size_bytes=max_archive_size_bytes,
                max_members=max_members,
                allow_video_members=allow_video_members,
            )
        )


@contextmanager
def open_visual_archive(archive_path: Path | BinaryIO) -> Iterator[zipfile.ZipFile]:
    """Translate ZIP errors consistently for both visual formats."""
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            yield archive
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid_archive: bad_zip_file") from exc


def index_archive_members(
    archive: zipfile.ZipFile,
    *,
    native: bool,
    max_member_size_bytes: int = DEFAULT_MAX_MEMBER_SIZE_BYTES,
    max_archive_size_bytes: int = DEFAULT_MAX_ARCHIVE_SIZE_BYTES,
    max_members: int | None = None,
    allow_video_members: bool = False,
) -> dict[str, zipfile.ZipInfo]:
    """Validate each original name once and retain its exact entry for reads."""
    entries = archive.infolist()
    if max_members is not None and len(entries) > max_members:
        raise ValueError("too_many_archive_members")
    members: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for info in entries:
        raw = getattr(info, "orig_filename", info.filename)
        if info.is_dir():
            _validate_directory_member_name(raw, native=native)
            continue
        name = normalize_member_name(raw)
        if name in members:
            raise ValueError(f"duplicate_archive_member: {name}")
        if _is_zip_symlink(info):
            raise ValueError(f"unsafe_archive_member: symlink:{name}")
        if info.flag_bits & 0x1:
            raise ValueError(f"unsupported_archive_member: encrypted:{name}")
        if native:
            _validate_top_level_member(name)
        limit = max_member_size_bytes
        if (
            native
            and allow_video_members
            and limit == DEFAULT_MAX_MEMBER_SIZE_BYTES
            and name.startswith("assets/persona_visuals/")
            and name.endswith(".webm")
        ):
            limit = MAX_VISUAL_VIDEO_BYTES
        if info.file_size > limit:
            raise ValueError(f"archive_member_too_large: {name}")
        total += info.file_size
        if total > max_archive_size_bytes:
            raise ValueError("archive_too_large")
        members[name] = info

    if native:
        missing = REQUIRED_MEMBERS - members.keys()
        if missing:
            raise ValueError(f"missing_required_archive_member: {sorted(missing)[0]}")
    return members


@contextmanager
def staged_video_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> Iterator[Path]:
    """Stream one bounded member into private local scratch for video validation."""
    if not 0 < info.file_size <= MAX_VISUAL_VIDEO_BYTES:
        raise ValueError("invalid_archive_video_size")
    with TemporaryDirectory(prefix="persona-native-video-") as directory:
        path = Path(directory) / "clip.webm"
        size = 0
        with archive.open(info) as source, path.open("xb") as target:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                if size > info.file_size:
                    raise ValueError("invalid_archive_video_size")
                target.write(chunk)
        if size != info.file_size:
            raise ValueError("invalid_archive_video_size")
        yield path


def _validate_directory_member_name(member_name: str, *, native: bool) -> None:
    if not member_name.endswith("/"):
        raise ValueError("unsafe_archive_member: invalid_directory")
    normalized_name = normalize_member_name(member_name[:-1])
    parts = PurePosixPath(normalized_name).parts
    if native and (not parts or parts[0] not in ALLOWED_TOP_LEVEL_DIRS):
        raise ValueError(f"unexpected_archive_member: {normalized_name}")


def normalize_member_name(member_name: str) -> str:
    """Return a normalized POSIX archive member name or raise ValueError."""
    if not member_name:
        raise ValueError("unsafe_archive_member: empty_name")
    if "\x00" in member_name:
        raise ValueError("unsafe_archive_member: null_byte")
    if "\\" in member_name:
        raise ValueError("unsafe_archive_member: backslash")
    if member_name.startswith("/"):
        raise ValueError("unsafe_archive_member: absolute_path")

    raw_parts = member_name.split("/")
    if any(part == "" for part in raw_parts):
        raise ValueError("unsafe_archive_member: empty_part")
    if any(_has_windows_drive_letter(part) for part in raw_parts):
        raise ValueError("unsafe_archive_member: drive_letter")

    normalized_path = PurePosixPath(member_name)
    if normalized_path.is_absolute():
        raise ValueError("unsafe_archive_member: absolute_path")

    normalized_parts = normalized_path.parts
    if not normalized_parts:
        raise ValueError("unsafe_archive_member: empty_name")
    if any(part == ".." for part in normalized_parts):
        raise ValueError("unsafe_archive_member: parent_reference")
    if any(_has_windows_drive_letter(part) for part in normalized_parts):
        raise ValueError("unsafe_archive_member: drive_letter")

    normalized_name = normalized_path.as_posix()
    if normalized_name in {"", "."}:
        raise ValueError("unsafe_archive_member: empty_name")
    return normalized_name


def _validate_top_level_member(normalized_name: str) -> None:
    parts = PurePosixPath(normalized_name).parts
    if len(parts) == 1:
        if parts[0] not in ALLOWED_TOP_LEVEL_FILES:
            raise ValueError(f"unexpected_archive_member: {normalized_name}")
        return

    if parts[0] not in ALLOWED_TOP_LEVEL_DIRS:
        raise ValueError(f"unexpected_archive_member: {normalized_name}")


def _has_windows_drive_letter(part: str) -> bool:
    return len(part) >= 2 and part[0].isalpha() and part[1] == ":"


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_file_type = (info.external_attr >> 16) & 0o170000
    return unix_file_type == 0o120000
