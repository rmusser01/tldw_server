"""Bounded traversal of provider-specific generated image envelopes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import (
    content_type_for_format,
    decode_base64_image,
    decode_data_url,
    format_from_bytes,
    maybe_decode_base64_image,
)
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError

_MAX_DEPTH = 32
_MAX_NODES = 4096
_BASE64_KEYS = ("b64_json", "image_base64", "base64", "image_b64")
_NESTED_LINK_KEYS = ("url", "image_url", "b64_json", "base64", "image")


def extract_image_content(
    data: Any,
    *,
    provider: str,
    containers: tuple[str, ...],
    fetch_url: Callable[[str], tuple[bytes, str]],
    max_bytes: int,
    link_keys: tuple[str, ...] = ("image_url", "url", "image"),
) -> tuple[bytes, str]:
    """Choose the first image in provider order, only descending into known fields."""
    remaining = _MAX_NODES

    def visit(node: Any, depth: int, *, link: bool = False) -> tuple[bytes, str] | None:
        nonlocal remaining
        remaining -= 1
        if depth > _MAX_DEPTH or remaining < 0:
            raise ImageGenerationError(f"{provider} image response too complex")

        if isinstance(node, dict):
            if not link:
                for key in _BASE64_KEYS:
                    value = node.get(key)
                    if isinstance(value, str) and value.strip():
                        content = decode_base64_image(value.strip(), max_bytes=max_bytes)
                        return content, content_type_for_format(format_from_bytes(content) or "")
            for key in _NESTED_LINK_KEYS if link else link_keys:
                if key in node and (found := visit(node[key], depth + 1, link=True)):
                    return found
            if not link:
                for key in containers:
                    if key in node and (found := visit(node[key], depth + 1)):
                        return found
        elif isinstance(node, list) and not link:
            for item in node:
                if found := visit(item, depth + 1):
                    return found
        elif isinstance(node, str):
            raw = node.strip()
            if raw.startswith("data:"):
                return decode_data_url(raw, max_bytes=max_bytes)
            if raw.startswith(("http://", "https://")) and not any(ch.isspace() for ch in raw):
                return fetch_url(raw)
            # Text such as "test" is valid base64 in mixed chat content.
            decoded = maybe_decode_base64_image(raw, max_bytes=max_bytes)
            if decoded and (fmt := format_from_bytes(decoded)):
                return decoded, content_type_for_format(fmt)
        return None

    result = visit(data, 0)
    if result is None:
        raise ImageGenerationError(f"{provider} did not return image content")
    return result
