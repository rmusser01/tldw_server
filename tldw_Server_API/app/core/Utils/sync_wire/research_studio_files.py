"""Verified original files for enrolled Research Studio workspaces."""

import hashlib
import io
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Protocol


class StudioSourceUnavailable(Exception):
    """The owner's presentation revision cannot be read from its native store."""


class StudioSources(Protocol):
    """Read-only product operations required to export a native Studio revision."""

    async def storage_record(self, file_id: int) -> dict[str, Any] | None: ...

    def presentation_snapshot(self, owner: int, path: Path, key: str, number: int) -> dict[str, Any]: ...

    def output_id(self, reference: object) -> int: ...

    def slide_body(self, content: str, metadata: dict[str, Any]) -> str: ...

    def export_json(self, deck: dict[str, Any]) -> str: ...


FEATURE = "research_workspace_studio_files_v2"
ROUTE = "/api/v1/sync/research-workspace-studio-files"
CHUNK_BYTES = 512 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024
_FORMATS = {
    "audio_overview": {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "aac": "audio/aac",
        "ogg": "audio/ogg",
        "opus": "audio/opus",
        "flac": "audio/flac",
        "m4a": "audio/mp4",
    },
    "video_overview": {"mp4": "video/mp4", "webm": "video/webm"},
    "slides": {
        "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "pdf": "application/pdf",
        "json": "application/json",
    },
    "infographic": {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"},
}
FILE_TYPES = tuple(_FORMATS)


def _format(kind: str, name: str) -> tuple[str, str]:
    if (
        not isinstance(kind, str)
        or not isinstance(name, str)
        or not name
        or len(name.encode()) > 255
        or name != name.strip()
        or name.startswith(".")
        or any(ch in '/\\:<>"|?*' or unicodedata.category(ch).startswith("C") for ch in name)
    ):
        raise ValueError("Invalid Studio display name")
    stem, _, extension = name.lower().rpartition(".")
    mime = _FORMATS.get(kind, {}).get(extension)
    device = re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", stem.split(".")[0].rstrip())
    if not stem or not mime or device or ".." in name:
        raise ValueError("Unsupported Studio format")
    return extension, mime


def validate_file(kind: str, descriptor: dict) -> dict:
    """Check a passive manifest without trusting a path, URL or storage handle."""
    if not isinstance(descriptor, dict) or descriptor.keys() != {"display_name", "mime_type", "size_bytes", "sha256"}:
        raise ValueError("Invalid Studio file manifest")
    _, mime = _format(kind, descriptor["display_name"])
    size, digest = descriptor["size_bytes"], descriptor["sha256"]
    if (
        type(size) is not int
        or not 0 < size <= MAX_FILE_BYTES
        or descriptor["mime_type"] != mime
        or not isinstance(digest, str)
        or not re.fullmatch("[a-f0-9]{64}", digest)
    ):
        raise ValueError("Invalid Studio file manifest")
    return descriptor


def _presentation(data: bytes) -> bool:
    # Inspect the directory only. Never extract or execute embedded content.
    # Cap the ZIP directory before allocating one ZipInfo object per entry.
    # Studio does not need ZIP64 for a single bounded presentation.
    end = data.rfind(b"PK\x05\x06", -65557)
    if (
        end < 0
        or end + 22 > len(data)
        or int.from_bytes(data[end + 12 : end + 16], "little") > 4 * 1024 * 1024
        or data[end - 20 : end - 16] == b"PK\x06\x07"
    ):
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            return (
                {"[Content_Types].xml", "ppt/presentation.xml"} <= names
                and any(re.fullmatch(r"ppt/slides/slide\d+\.xml", name) for name in names)
                and all(not name.lower().endswith("vbaproject.bin") for name in names)
            )
    except (zipfile.BadZipFile, NotImplementedError, ValueError):
        return False


def _matches(ext: str, data: bytes) -> bool:
    if ext == "pptx":
        return data.startswith(b"PK\x03\x04") and _presentation(data)
    if ext in ("mp4", "m4a"):
        return len(data) >= 12 and data[4:8] == b"ftyp"
    if ext in ("wav", "webp"):
        return data.startswith(b"RIFF") and data[8:12] == (b"WAVE" if ext == "wav" else b"WEBP")
    if ext == "json":
        from .research_studio_deck import read_deck

        read_deck(data)
        return True
    signatures: dict[str, bytes | tuple[bytes, ...]] = {
        "pdf": b"%PDF-",
        "mp3": (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xfa"),
        "flac": b"fLaC",
        "ogg": b"OggS",
        "opus": b"OggS",
        "aac": (b"\xff\xf1", b"\xff\xf9", b"ADIF"),
        "webm": b"\x1aE\xdf\xa3",
        "png": b"\x89PNG\r\n\x1a\n",
        "jpg": b"\xff\xd8\xff",
        "jpeg": b"\xff\xd8\xff",
    }
    return data.startswith(signatures[ext])


def describe_file(kind: str, name: str, data: bytes) -> dict:
    """Describe a bounded, recognized original without opening it in a viewer."""
    ext, mime = _format(kind, name)
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_FILE_BYTES or not _matches(ext, data):
        raise ValueError("Unsupported or invalid Studio file")
    return _descriptor(name, mime, data)


def describe_project(name: str, data: bytes) -> tuple[str, dict]:
    """Validate the first workspace revision and derive its card title and manifest."""
    from .research_studio_deck import read_deck

    ext, mime = _format("slides", name)
    if ext != "json":
        raise ValueError("A workspace presentation requires a structured deck")
    title = read_deck(data)["title"]
    if not title.strip() or "\0" in title or len(title) > 1024:
        raise ValueError("Invalid workspace presentation title")
    title.encode("utf-8")  # Reject unpaired surrogates before writing a database text column.
    return title, _descriptor(name, mime, data)


def _descriptor(name: str, mime: str, data: bytes) -> dict:
    return {
        "display_name": name,
        "mime_type": mime,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def verify_file(kind: str, descriptor: dict, data: bytes) -> None:
    """Verify format, length and digest before committing a revision."""
    validate_file(kind, descriptor)
    if describe_file(kind, descriptor["display_name"], data) != descriptor:
        raise ValueError("Studio file verification failed")
