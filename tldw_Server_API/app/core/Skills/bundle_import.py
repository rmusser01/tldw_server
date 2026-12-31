"""Bounded readers for UTF-8 skill uploads and flat ZIP bundles."""

from __future__ import annotations

import zipfile
import zlib
from contextlib import suppress
from io import BytesIO
from pathlib import PurePosixPath

from tldw_Server_API.app.core.skill_bundle_format import (
    MAX_SKILL_MD_CHARACTERS,
    MAX_SKILL_UPLOAD_BYTES,
    MAX_SUPPORTING_FILE_BYTES,
    MAX_SUPPORTING_FILES_COUNT,
    MAX_SUPPORTING_FILES_TOTAL_BYTES,
    SUPPORTING_FILE_NAME_PATTERN,
)
from tldw_Server_API.app.core.Skills.exceptions import SkillValidationError

_ARCHIVE_ERRORS: tuple[type[Exception], ...] = (
    zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error, UnicodeDecodeError,
)
with suppress(ImportError):  # ZIP support for LZMA is optional in Python.
    import lzma

    _ARCHIVE_ERRORS += (lzma.LZMAError,)

MAX_ZIP_IMPORT_ENTRIES = 100
# UTF-8 needs at most four bytes per character. Check decoded length as well.
_MAX_MARKDOWN_BYTES = MAX_SKILL_MD_CHARACTERS * 4
_MARKDOWN_LIMIT = "SKILL.md exceeds 500,000 characters (500KB for ASCII)"


def validate_supporting_filename(filename: str) -> str:
    """Accept one flat filename regardless of suffix."""
    normalized = (filename or "").strip()
    if not normalized:
        raise SkillValidationError("Supporting file name cannot be empty", field="supporting_files")
    if normalized.lower() == "skill.md":
        raise SkillValidationError("SKILL.md cannot be a supporting file", field="supporting_files")
    if not SUPPORTING_FILE_NAME_PATTERN.fullmatch(normalized):
        raise SkillValidationError(f"Invalid supporting file name: {filename}", field="supporting_files")
    return normalized


def validate_markdown(content: str) -> None:
    """Apply the JSON field's character limit to submitted and rewritten Markdown."""
    if len(content) > MAX_SKILL_MD_CHARACTERS:
        raise SkillValidationError(_MARKDOWN_LIMIT, field="content")


def decode_markdown(data: bytes, *, zipped: bool = False) -> str:
    """Reject oversize input before decoding, then validate the character count."""
    if len(data) > _MAX_MARKDOWN_BYTES:
        raise SkillValidationError(_MARKDOWN_LIMIT)
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError:
        message = (
            "SKILL.md in zip must be UTF-8 encoded text"
            if zipped else "File must be UTF-8 encoded text or a zip archive"
        )
        raise SkillValidationError(message) from None
    validate_markdown(content)
    return content


def _markdown_entry(entries: list[zipfile.ZipInfo]) -> zipfile.ZipInfo:
    """Choose one unambiguous SKILL.md and validate its declared bounds."""
    if len(entries) > MAX_ZIP_IMPORT_ENTRIES:
        raise SkillValidationError(f"Zip file contains too many entries: maximum {MAX_ZIP_IMPORT_ENTRIES} allowed")
    candidates = [entry for entry in entries if entry.filename.split("/")[-1] == "SKILL.md"]
    if not candidates:
        raise SkillValidationError("Zip file does not contain SKILL.md")
    if len(candidates) != 1:
        raise SkillValidationError("Zip file must contain exactly one SKILL.md")
    entry = candidates[0]
    path = PurePosixPath(entry.filename)
    if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
        raise SkillValidationError(f"Invalid SKILL.md path in zip: '{entry.filename}'")
    if entry.file_size > _MAX_MARKDOWN_BYTES:
        raise SkillValidationError(_MARKDOWN_LIMIT)
    return entry


def _supporting_entries(
    entries: list[zipfile.ZipInfo], main: zipfile.ZipInfo, prefix: str,
) -> dict[str, zipfile.ZipInfo]:
    """Check every selected member and the aggregate before decompressing any."""
    selected: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for entry in entries:
        if entry is main or entry.is_dir() or not entry.filename.startswith(prefix):
            continue
        relative = entry.filename[len(prefix):]
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts:
            raise SkillValidationError(f"Zip contains path traversal entry: '{entry.filename}'")
        if path.name != relative:
            continue  # Only flat supporting files are imported.
        name = validate_supporting_filename(relative)
        if name in selected:
            raise SkillValidationError(f"Duplicate supporting file: {name}", field="supporting_files")
        if len(selected) >= MAX_SUPPORTING_FILES_COUNT:
            raise SkillValidationError("Too many supporting files: maximum 20 allowed", field="supporting_files")
        if entry.file_size > MAX_SUPPORTING_FILE_BYTES:
            raise SkillValidationError(f"Supporting file '{name}' exceeds 500KB limit", field="supporting_files")
        total += entry.file_size
        if total > MAX_SUPPORTING_FILES_TOTAL_BYTES:
            raise SkillValidationError("Supporting files exceed 5MB limit", field="supporting_files")
        selected[name] = entry
    return selected


def _read_member(archive: zipfile.ZipFile, entry: zipfile.ZipInfo, limit: int) -> bytes:
    """Read by entry identity, never by a potentially shadowed member name."""
    with archive.open(entry) as stream:
        data = stream.read(min(limit, entry.file_size) + 1)
    if len(data) != entry.file_size or len(data) > limit:
        raise SkillValidationError("Invalid zip member size")
    return data


def extract_zip(data: bytes) -> tuple[str, str | None, dict[str, str] | None]:
    """Read one skill without writing any archive paths to disk."""
    if len(data) > MAX_SKILL_UPLOAD_BYTES:
        raise SkillValidationError("Skill import file exceeds 6MB limit")
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            main = _markdown_entry(entries)
            prefix = main.filename.removesuffix("SKILL.md")
            selected = _supporting_entries(entries, main, prefix)
            content = decode_markdown(_read_member(archive, main, _MAX_MARKDOWN_BYTES), zipped=True)
            supporting = {}
            for name, entry in selected.items():
                raw = _read_member(archive, entry, MAX_SUPPORTING_FILE_BYTES)
                try:
                    supporting[name] = raw.decode("utf-8")
                except UnicodeDecodeError:
                    raise SkillValidationError(
                        f"Supporting file '{name}' must be UTF-8 encoded text", field="supporting_files",
                    ) from None
            return content, prefix.rstrip("/").split("/")[-1] or None, supporting or None
    except _ARCHIVE_ERRORS:
        raise SkillValidationError("Invalid zip file") from None
