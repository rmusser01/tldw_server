"""HTTP response headers for named downloads."""

from pathlib import PureWindowsPath
from typing import Literal
from unicodedata import category
from urllib.parse import quote


def content_disposition(
    disposition: Literal["inline", "attachment"],
    filename: str,
    *,
    unicode_fallback: str | None = None,
) -> str:
    """Quote a safe ASCII fallback and encode the UTF-8 basename per RFC 5987."""
    basename = PureWindowsPath(filename).name
    name = "".join(ch for ch in basename if category(ch) not in {"Cc", "Cs"})
    if name in {"", ".", ".."}:
        name = unicode_fallback or "file"
    ascii_name = name if name.isascii() else (unicode_fallback or name.encode("ascii", "ignore").decode())
    escaped = (ascii_name or "file").replace("\\", "\\\\").replace('"', '\\"')
    return f"""{disposition}; filename="{escaped}"; filename*=UTF-8''{quote(name, safe="")}"""
