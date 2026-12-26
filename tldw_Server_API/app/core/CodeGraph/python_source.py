"""Python source decoding for CodeGraph extraction and context snippets."""

from __future__ import annotations

import re
import tokenize
from codecs import BOM_UTF8
from io import BytesIO, TextIOWrapper
from typing import BinaryIO

_HEADER_BLOCK = 8192
_COOKIE = re.compile(r"coding[:=][ \t]*([-\w.]+)", re.ASCII)


def _header_line(header: TextIOWrapper) -> bytes:
    """Keep only the PEP 263 declaration from an unusually long header line."""
    # Only ASCII characters can form the cookie. Some supported Python versions
    # reject non-UTF-8 comments before looking for a second-line declaration.
    line = header.readline(_HEADER_BLOCK)
    if len(line) < _HEADER_BLOCK or line.endswith("\n"):
        return line.encode("ascii", errors="replace")

    while not line.strip(" \t\f"):
        line = header.readline(_HEADER_BLOCK)
        if not line:
            return b"\n"
    line = line.lstrip(" \t\f")
    if not line.startswith("#"):
        return line[:1].encode("ascii", errors="replace")

    # A comment can span the entire file. Preserve a split marker, spaces
    # following the marker, or a split codec name across block boundaries.
    while True:
        match = _COOKIE.search(line)
        if match and match.end(1) - match.start(1) > _HEADER_BLOCK:
            raise SyntaxError("Python encoding name exceeds 8192 characters")
        if match and match.end() < len(line):
            return b"# coding: " + match[1].encode("ascii")
        if line.endswith("\n"):
            return b"#\n"
        block = header.readline(_HEADER_BLOCK)
        if not block:
            return b"# coding: " + match[1].encode("ascii") if match else b"#"
        if match:
            line = "coding:" + match[1] + block
        else:
            marker = line.rstrip(" \t")
            line = (marker[-7:] if marker.endswith(("coding:", "coding=")) else line[-6:]) + block


def python_source_encoding(source: BinaryIO, *, for_context: bool) -> str:
    """Inspect the Python header on demand and rewind for physical-line decoding."""
    bom = source.read(len(BOM_UTF8)) == BOM_UTF8
    source.seek(0)
    header = TextIOWrapper(source, encoding="utf-8-sig", errors="replace")

    def readline() -> bytes:
        """Restore a BOM only on the first line passed to the tokenizer."""
        nonlocal bom
        prefix = BOM_UTF8 if bom else b""
        bom = False
        # Extraction already holds the full module. Keep its tokenizer behavior
        # unchanged so existing cached graphs and fresh indexes stay equivalent.
        line = _header_line(header) if for_context else header.readline().encode("ascii", errors="replace")
        return prefix + line

    try:
        encoding, _ = tokenize.detect_encoding(readline)
        return encoding
    finally:
        header.detach()
        source.seek(0)


def read_python_lines(source: bytes) -> list[str]:
    """Decode Python physical lines, keeping their normalized newline terminators."""
    with BytesIO(source) as raw:
        with TextIOWrapper(raw, encoding=python_source_encoding(raw, for_context=False)) as decoded:
            return decoded.readlines()
