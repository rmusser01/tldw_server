"""Verified original files for enrolled Research Studio workspaces."""

import hashlib
import io
import json
import re
import unicodedata
import zipfile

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
        if len(data) > 4 * 1024 * 1024:
            return False
        try:
            deck = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            return False
        return (
            isinstance(deck, dict)
            and deck.keys() <= {"title", "theme", "description", "slides"}
            and isinstance(deck.get("title"), str)
            and all(deck.get(k) is None or isinstance(deck[k], str) for k in ("theme", "description"))
            and isinstance(deck.get("slides"), list)
            and bool(deck["slides"])
            and all(
                isinstance(slide, dict)
                and slide.keys() <= {"order", "layout", "title", "content", "speaker_notes"}
                and isinstance(slide.get("content"), str)
                and type(slide.get("order", 0)) is int
                and all(slide.get(k) is None or isinstance(slide[k], str) for k in ("layout", "title", "speaker_notes"))
                for slide in deck["slides"]
            )
        )
    signatures = {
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
