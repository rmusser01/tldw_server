"""Portable fields for the Library original protocol. Host locators have no wire representation."""

import hashlib
import json
import re
from uuid import UUID, uuid5

_HASH = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MIME = re.compile(r"[a-z0-9][a-z0-9.+_-]*/[a-z0-9][a-z0-9.+_-]*\Z")
_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/]|~[\\/]|[a-zA-Z][a-zA-Z0-9+.-]*://)")


def fingerprint(value: dict) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def attachment_identity(media_uuid: str, payload_hash: str, content_type: str) -> str:
    return str(uuid5(UUID(media_uuid), f"managed-original/v1/{payload_hash}/{content_type}"))


def _text(value, maximum: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value.encode("utf-8")) <= maximum
        and all(ord(c) >= 32 and ord(c) != 127 for c in value)
    )


def validate_record(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Invalid Library original")
    uid, state = value.get("media_uuid"), value.get("state")
    if not isinstance(uid, str) or str(UUID(uid)) != uid or state not in ("active", "trash", "purged"):
        raise ValueError("Invalid Library identity")
    if state == "purged":
        if set(value) != {"media_uuid", "state"}:
            raise ValueError("Invalid Library deletion")
        return value
    if set(value) != {"media_uuid", "state", "title", "media_type", "author", "original"}:
        raise ValueError("Invalid Library fields")
    for key, maximum in (("title", 4096), ("media_type", 128), ("author", 1024)):
        content = value[key]
        if key == "author" and content is None:
            continue
        if not _text(content, maximum) or _PATH.match(content):
            raise ValueError("Invalid Library label")
    item = value["original"]
    if not isinstance(item, dict) or set(item) != {
        "filename",
        "content_type",
        "size_bytes",
        "payload_hash",
        "attachment_id",
    }:
        raise ValueError("Invalid Library original fields")
    name, mime, size, digest = (item[k] for k in ("filename", "content_type", "size_bytes", "payload_hash"))
    if (
        not _text(name, 255)
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ":" in name
        or not _text(mime, 255)
        or not _MIME.fullmatch(mime)
        or type(size) is not int
        or not 0 <= size < 2**63
        or not isinstance(digest, str)
        or not _HASH.fullmatch(digest)
        or item["attachment_id"] != attachment_identity(uid, digest, mime)
    ):
        raise ValueError("Invalid Library original descriptor")
    return value


def validate_head(entry: dict) -> dict:
    if (
        not isinstance(entry, dict)
        or set(entry) != {"seq", "record", "head"}
        or type(entry["seq"]) is not int
        or entry["seq"] <= 0
    ):
        raise ValueError("Invalid Library change")
    validate_record(entry["record"])
    if entry["head"] != fingerprint({"seq": entry["seq"], "record": entry["record"]}):
        raise ValueError("Invalid Library change receipt")
    return entry
