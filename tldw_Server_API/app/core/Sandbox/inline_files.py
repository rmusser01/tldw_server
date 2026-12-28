"""Bound small run inputs before allocating decoded buffers on either transport."""

from __future__ import annotations

import base64
import binascii
import re
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .policy import SandboxPolicyConfig

MAX_FILES = 32
MAX_PATH_LENGTH = 4096
_MIB = 1024 * 1024
MAX_FILE_BYTES = _MIB
MAX_ENCODED_LENGTH = 4 * ((MAX_FILE_BYTES + 2) // 3)
MAX_TOTAL_BYTES = 4 * _MIB
_BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")


def _relative_path(path: object) -> str | None:
    """Return the path's relative components for every runner, or None when it could escape."""
    if not isinstance(path, str) or not path or len(path) > MAX_PATH_LENGTH:
        return None
    if PureWindowsPath(path).anchor or any(ord(c) < 32 or ord(c) == 127 for c in path):
        return None
    # "./main.py" and "a//b" name a file in the workspace; ".." could leave it.
    parts = [part for part in path.replace("\\", "/").split("/") if part not in {"", "."}]
    if not parts or ".." in parts or any(PureWindowsPath(part).anchor for part in parts):
        return None
    return "/".join(parts)


def _invalid(index: int, mcp: bool) -> ValueError:
    if mcp:
        return ValueError(f"files[{index}].content_b64 must be valid base64")
    return ValueError(f"invalid inline file at index {index}")


def validate_inline_files(
    files: Any, cfg: SandboxPolicyConfig, *, mcp: bool = False
) -> list[tuple[str, str]]:
    """Snapshot immutable strings and check the entire batch without decoding any file."""
    if files is None:
        return []
    if not isinstance(files, list):
        raise ValueError("files must be an array when provided")
    if len(files) > MAX_FILES:
        raise ValueError(f"at most {MAX_FILES} inline files are allowed")

    # All runtime profiles allow at least 64 MiB. A smaller positive operator cap still applies;
    # a non-positive cap means unset, as in runners/resource_limits.py.
    caps = (cfg.workspace_cap_mb, cfg.max_upload_mb)
    limit = min([MAX_TOTAL_BYTES] + [cap * _MIB for cap in caps if cap > 0])
    total = 0
    prepared: list[tuple[str, str]] = []
    for index, item in enumerate(files):
        if not isinstance(item, dict) or "content_b64" not in item or not item.get("path"):
            if mcp:
                raise ValueError(f"files[{index}] must include path and content_b64")
            raise _invalid(index, mcp)
        path, encoded = _relative_path(item["path"]), item["content_b64"]
        if path is None:
            if mcp:
                raise ValueError(
                    f"files[{index}].path must be a relative path of at most {MAX_PATH_LENGTH} characters"
                    " without '..' or control characters"
                )
            raise _invalid(index, mcp)
        if mcp and encoded is None:
            raise ValueError(f"files[{index}] must include path and content_b64")
        if not isinstance(encoded, str) or len(encoded) % 4:
            raise _invalid(index, mcp)
        padding = 2 if encoded.endswith("==") else int(encoded.endswith("="))
        size = len(encoded) // 4 * 3 - padding
        total += size
        if len(encoded) > MAX_ENCODED_LENGTH or size > MAX_FILE_BYTES or total > limit:
            raise ValueError(
                f"inline files exceed the byte limit at index {index}"
                f" ({MAX_FILE_BYTES} bytes per file, {limit} bytes in total)"
            )
        if _BASE64.fullmatch(encoded) is None:
            raise _invalid(index, mcp)
        prepared.append((path, encoded))
    return prepared


def decode_inline_files(
    files: Any, cfg: SandboxPolicyConfig, *, mcp: bool = False
) -> list[tuple[str, bytes]]:
    """Decode each validated payload once, on the caller's worker thread."""
    prepared = validate_inline_files(files, cfg, mcp=mcp)
    decoded: list[tuple[str, bytes]] = []
    for index, (path, encoded) in enumerate(prepared):
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise _invalid(index, mcp) from exc
        decoded.append((path, data))
    return decoded
