"""Shared JSON cell limits for SQLite and service-level projection."""

from __future__ import annotations

import base64
from typing import Any

MAX_CELL_CHARS = 512
# Four Base64 characters encode each three-byte group.
MAX_BLOB_BYTES = MAX_CELL_CHARS // 4 * 3


def normalize_budgeted_row(row: Any) -> tuple[Any, int]:
    """Bound text and binary cells and count only cells that lost content."""
    truncated_cells = 0

    def _trim(value: Any) -> Any:
        nonlocal truncated_cells
        if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
            truncated_cells += 1
            return value[:MAX_CELL_CHARS]
        if isinstance(value, bytes):
            truncated_cells += int(len(value) > MAX_BLOB_BYTES)
            return {"base64": base64.b64encode(value[:MAX_BLOB_BYTES]).decode("ascii")}
        return value

    if isinstance(row, dict):
        return ({str(key): _trim(value) for key, value in row.items()}, truncated_cells)
    if isinstance(row, list):
        return ([_trim(value) for value in row], truncated_cells)
    if isinstance(row, tuple):
        return (tuple(_trim(value) for value in row), truncated_cells)
    return (_trim(row), truncated_cells)
