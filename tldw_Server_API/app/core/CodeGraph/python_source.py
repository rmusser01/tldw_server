"""Python source decoding for CodeGraph extraction and context snippets."""

from __future__ import annotations

import tokenize
from codecs import BOM_UTF8
from io import BytesIO, TextIOWrapper


def read_python_lines(source: bytes) -> list[str]:
    """Decode Python physical lines, keeping their normalized newline terminators."""
    # Only ASCII characters can form the cookie. Some supported Python versions
    # reject non-UTF-8 header comments before looking for a second-line cookie.
    with TextIOWrapper(BytesIO(source), encoding="utf-8-sig", errors="replace") as header:
        first = header.readline().encode("ascii", errors="replace")
        second = header.readline().encode("ascii", errors="replace")
    if source.startswith(BOM_UTF8):
        first = BOM_UTF8 + first
    encoding, _ = tokenize.detect_encoding(iter((first, second)).__next__)

    with TextIOWrapper(BytesIO(source), encoding=encoding) as decoded:
        return decoded.readlines()
