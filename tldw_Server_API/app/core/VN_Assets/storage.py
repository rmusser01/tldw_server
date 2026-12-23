"""Storage helpers for VN asset pack generated files."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import (
    SOURCE_FEATURE_VN_ASSETS,
    AuthnzGeneratedFilesRepo,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import ITEM_REVIEW_STATUS_APPROVED
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import VNAssetItemResponse
from tldw_Server_API.app.core.VN_Platform.errors import ERROR_POLICY_BLOCKED

VN_ASSET_CONTENT_NOT_FOUND = "vn_asset_content_not_found"
VN_ASSET_REGISTRATION_UNAVAILABLE = "vn_asset_registration_unavailable"
VN_ASSET_CONTENT_METADATA_INVALID = "vn_asset_content_metadata_invalid"
VN_ASSET_INVALID_IMAGE = "vn_asset_invalid_image"
VN_ASSET_UNSUPPORTED_IMAGE_MIME = "vn_asset_unsupported_image_mime"
VN_ASSET_IMAGE_MIME_TYPES = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}


def vn_asset_source_ref(item_id: int) -> str:
    """Return the generated-file source reference for a VN asset item."""
    return f"vn_asset_item:{item_id}"


def generated_file_matches_vn_asset(
    record: dict[str, Any], *, user_id: int, item_id: int, include_deleted: bool = False,
) -> bool:
    """Check AuthNZ generated-file metadata against the expected VN asset owner/item."""
    return (
        int(record.get("user_id") or 0) == user_id
        and record.get("source_feature") == SOURCE_FEATURE_VN_ASSETS
        and record.get("source_ref") == vn_asset_source_ref(item_id)
        and (include_deleted or not bool(record.get("is_deleted")))
    )


def resolve_vn_asset_storage_path(*, user_id: int, storage_path: str) -> Path:
    """Resolve a VN asset storage path under the user's generated outputs directory."""
    relative_path = Path(storage_path)
    if not storage_path or relative_path.is_absolute():
        raise ValueError(VN_ASSET_CONTENT_NOT_FOUND)

    # lgtm[py/path-injection]: user_id is normalized by DatabasePaths and storage_path is checked by safe_join.
    base_dir = DatabasePaths.get_user_outputs_dir(user_id).resolve()
    full_path_str = safe_join(str(base_dir), storage_path)
    if full_path_str is None:
        raise ValueError(VN_ASSET_CONTENT_NOT_FOUND)
    full_path = Path(full_path_str)

    try:
        full_path.relative_to(base_dir)
    except ValueError as exc:
        raise ValueError(VN_ASSET_CONTENT_NOT_FOUND) from exc

    return full_path


def resolve_registered_vn_asset_content(
    record: dict[str, Any] | None,
    *,
    user_id: int,
    item_id: int,
    fallback_mime_type: str | None,
    require_image: bool = False,
) -> tuple[Path, str]:
    """Resolve a live, accessible VN registration to its owner-local file."""
    if not record:
        raise ValueError(VN_ASSET_REGISTRATION_UNAVAILABLE)
    try:
        matches_owner_and_item = generated_file_matches_vn_asset(record, user_id=user_id, item_id=item_id)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(VN_ASSET_REGISTRATION_UNAVAILABLE) from exc
    if not matches_owner_and_item:
        raise ValueError(VN_ASSET_REGISTRATION_UNAVAILABLE)

    media_type = str(record.get("mime_type") or fallback_mime_type or "")
    normalized = media_type.split(";", 1)[0].strip().lower()
    file_category = str(record.get("file_category") or "").strip().lower()
    is_binary_fallback = not require_image and normalized == "application/octet-stream"
    if (normalized not in VN_ASSET_IMAGE_MIME_TYPES and not is_binary_fallback) or file_category not in {"", "image"}:
        raise ValueError(VN_ASSET_CONTENT_METADATA_INVALID)
    if _truthy_policy_flag(record.get("policy_blocked")):
        raise ValueError(ERROR_POLICY_BLOCKED)

    try:
        full_path = resolve_vn_asset_storage_path(user_id=user_id, storage_path=str(record.get("storage_path") or ""))
        # lgtm[py/path-injection]: full_path is contained by resolve_vn_asset_storage_path.
        if full_path.is_file():
            return full_path, media_type
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(VN_ASSET_CONTENT_NOT_FOUND) from exc
    raise ValueError(VN_ASSET_CONTENT_NOT_FOUND)


def _truthy_policy_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "blocked", "policy_blocked"}
    if isinstance(value, (int, float)):
        return value != 0
    return False


def image_format_from_mime_type(mime_type: str) -> str:
    """Return the storage image extension for an allowed uploaded VN asset MIME type."""
    image_format = VN_ASSET_IMAGE_MIME_TYPES.get(mime_type.lower())
    if image_format is None:
        raise ValueError(VN_ASSET_UNSUPPORTED_IMAGE_MIME)
    return image_format


def detect_image_dimensions(image_bytes: bytes, mime_type: str) -> tuple[int, int]:
    """Detect dimensions for supported VN asset upload images without decoding pixels."""
    normalized_mime = mime_type.lower()
    if normalized_mime == "image/png":
        return _detect_png_dimensions(image_bytes)
    if normalized_mime == "image/jpeg":
        return _detect_jpeg_dimensions(image_bytes)
    if normalized_mime == "image/webp":
        return _detect_webp_dimensions(image_bytes)
    raise ValueError(VN_ASSET_UNSUPPORTED_IMAGE_MIME)


def unlink_vn_asset_storage_file(*, user_id: int, storage_path: str) -> bool:
    """Remove a VN asset storage file from disk if it exists under the user's outputs dir."""
    full_path = resolve_vn_asset_storage_path(user_id=user_id, storage_path=storage_path)
    if not full_path.exists():
        return False
    if not full_path.is_file():
        raise ValueError(VN_ASSET_CONTENT_NOT_FOUND)
    try:
        full_path.unlink()
    except FileNotFoundError:
        return False
    return True


def generated_file_size_bytes(record: dict[str, Any], fallback: int | None = None) -> int:
    """Extract a non-negative generated-file byte count from AuthNZ metadata."""
    raw_size = record.get("file_size_bytes")
    if raw_size is None:
        raw_size = fallback
    try:
        size = int(raw_size or 0)
    except (TypeError, ValueError):
        return 0
    return max(size, 0)


async def registered_pack_storage(
    files_repo: AuthnzGeneratedFilesRepo,
    items: Sequence[VNAssetItemResponse],
    *,
    owner_user_id: int,
) -> tuple[int, int]:
    """Count live registrations attributed to pack items, including the approved subset."""
    references = {vn_asset_source_ref(item.id): item for item in items if item.generated_file_id is not None}
    file_ids = sorted({item.generated_file_id for item in items if item.generated_file_id is not None})
    approved_ids = {item.generated_file_id for item in items if item.review_status == ITEM_REVIEW_STATUS_APPROVED}
    registered_bytes = 0
    approved_bytes = 0
    # Bound the AuthNZ query even for packs above the current item limit.
    for offset in range(0, len(file_ids), 500):
        for record in await files_repo.get_files_by_ids(file_ids[offset:offset + 500]):
            file_id = int(record["id"])
            source_ref = record.get("source_ref")
            item = references.get(source_ref) if isinstance(source_ref, str) else None
            if item is None or item.generated_file_id != file_id or not generated_file_matches_vn_asset(
                record, user_id=owner_user_id, item_id=item.id,
            ):
                continue
            size = generated_file_size_bytes(record)
            registered_bytes += size
            if file_id in approved_ids:
                approved_bytes += size
    return registered_bytes, approved_bytes


def _detect_png_dimensions(image_bytes: bytes) -> tuple[int, int]:
    if len(image_bytes) < 24 or not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(VN_ASSET_INVALID_IMAGE)
    width, height = struct.unpack(">II", image_bytes[16:24])
    return _validate_dimensions(width, height)


def _detect_jpeg_dimensions(image_bytes: bytes) -> tuple[int, int]:
    if len(image_bytes) < 4 or not image_bytes.startswith(b"\xff\xd8"):
        raise ValueError(VN_ASSET_INVALID_IMAGE)

    index = 2
    while index + 9 < len(image_bytes):
        if image_bytes[index] != 0xFF:
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        marker = image_bytes[index + 1]
        index += 2
        while marker == 0xFF and index < len(image_bytes):
            marker = image_bytes[index]
            index += 1
        if marker in {0xD8, 0xD9}:
            continue
        if index + 2 > len(image_bytes):
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        segment_length = struct.unpack(">H", image_bytes[index:index + 2])[0]
        if segment_length < 2 or index + segment_length > len(image_bytes):
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        if marker in {
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        }:
            if segment_length < 7:
                raise ValueError(VN_ASSET_INVALID_IMAGE)
            height = struct.unpack(">H", image_bytes[index + 3:index + 5])[0]
            width = struct.unpack(">H", image_bytes[index + 5:index + 7])[0]
            return _validate_dimensions(width, height)
        index += segment_length
    raise ValueError(VN_ASSET_INVALID_IMAGE)


def _detect_webp_dimensions(image_bytes: bytes) -> tuple[int, int]:
    if len(image_bytes) < 30 or image_bytes[:4] != b"RIFF" or image_bytes[8:12] != b"WEBP":
        raise ValueError(VN_ASSET_INVALID_IMAGE)
    chunk_type = image_bytes[12:16]
    if chunk_type == b"VP8 ":
        if len(image_bytes) < 30 or image_bytes[23:26] != b"\x9d\x01\x2a":
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        width = struct.unpack("<H", image_bytes[26:28])[0] & 0x3FFF
        height = struct.unpack("<H", image_bytes[28:30])[0] & 0x3FFF
        return _validate_dimensions(width, height)
    if chunk_type == b"VP8L":
        if len(image_bytes) < 25 or image_bytes[20] != 0x2F:
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        bits = image_bytes[21] | (image_bytes[22] << 8) | (image_bytes[23] << 16) | (image_bytes[24] << 24)
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return _validate_dimensions(width, height)
    if chunk_type == b"VP8X":
        if len(image_bytes) < 30:
            raise ValueError(VN_ASSET_INVALID_IMAGE)
        width = int.from_bytes(image_bytes[24:27], "little") + 1
        height = int.from_bytes(image_bytes[27:30], "little") + 1
        return _validate_dimensions(width, height)
    raise ValueError(VN_ASSET_INVALID_IMAGE)


def _validate_dimensions(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(VN_ASSET_INVALID_IMAGE)
    return width, height
