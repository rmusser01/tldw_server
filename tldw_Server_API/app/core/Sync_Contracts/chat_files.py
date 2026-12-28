"""Versioned ordered original-file descriptors for personal Chat messages."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid

MAX_FILES = 16
MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
_FIELDS = {"attachment_id", "display_name", "mime_type", "size_bytes", "sha256"}
_MIME = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+\-]*/[a-z0-9][a-z0-9!#$&^_.+\-]*")
_RESERVED = re.compile(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", re.I)


def validate_image(file: dict) -> None:
    if file["mime_type"].startswith("image/"):
        # Use the same decoder and image limits that normal saved history uses to render it.
        from tldw_Server_API.app.core.Chat.saved_images import InvalidSavedImage, validate_saved_image
        from tldw_Server_API.app.core.config import settings

        try:
            validate_saved_image(
                file["data"], file["mime_type"], max_bytes=int(settings.get("MAX_MESSAGE_IMAGE_BYTES", 5 * 1024 * 1024))
            )
        except InvalidSavedImage as exc:
            raise ValueError("Invalid saved Chat image") from exc


def validate_file_info(mime: str, name: str | None, size: int) -> None:
    """Validate portable metadata and the native message read budget."""
    if not isinstance(mime, str) or len(mime) > 127 or not _MIME.fullmatch(mime):
        raise ValueError("Invalid Chat attachment media type")
    if name is not None and (
        not isinstance(name, str)
        or not name.strip()
        or len(name) > 255
        or name.endswith((" ", "."))
        or any(c in '<>:"/\\|?*' or unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in name)
        or _RESERVED.fullmatch(name)
    ):
        raise ValueError("Invalid Chat attachment name")
    if (
        type(size) is not int
        or not 0 <= size <= MAX_TOTAL_BYTES
        or (mime.startswith("image/") and not 0 < size <= MAX_IMAGE_BYTES)
    ):
        raise ValueError("Invalid Chat attachment size")


def attachment_id(dataset_id: str, message_id: str, position: int, sha256: str) -> str:
    key = json.dumps(
        [dataset_id, "chat.message", message_id, position, sha256], ensure_ascii=False, separators=(",", ":")
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def descriptors(dataset_id: str, message_id: str, files: list[dict]) -> list[dict]:
    result = []
    for index, item in enumerate(files):
        digest = hashlib.sha256(item["data"]).hexdigest()
        result.append(
            {
                "attachment_id": attachment_id(dataset_id, message_id, index, digest),
                "display_name": item["display_name"],
                "mime_type": item["mime_type"],
                "size_bytes": len(item["data"]),
                "sha256": digest,
            }
        )
    return validate_descriptors(dataset_id, message_id, result)


def validate_descriptor(dataset_id: str, message_id: str, index: int, item: object) -> None:
    """Check the identity and metadata of one ordered slot before staging its bytes."""
    if type(index) is not int or not 0 <= index < MAX_FILES:
        raise ValueError("Invalid Chat attachment position")
    if not isinstance(item, dict) or item.keys() != _FIELDS:
        raise ValueError("Invalid Chat attachment descriptor")
    validate_file_info(item["mime_type"], item["display_name"], item["size_bytes"])
    digest = item["sha256"]
    if (
        not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or item["attachment_id"] != attachment_id(dataset_id, message_id, index, digest)
    ):
        raise ValueError("Invalid Chat attachment identity")


def validate_descriptors(dataset_id: str, message_id: str, value: object) -> list[dict]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_FILES:
        raise ValueError("Invalid Chat attachment count")
    size = 0
    for index, item in enumerate(value):
        validate_descriptor(dataset_id, message_id, index, item)
        size += item["size_bytes"]
    if size > MAX_TOTAL_BYTES:
        raise ValueError("Chat attachments exceed the message byte limit")
    return value
