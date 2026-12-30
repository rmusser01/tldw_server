"""Literal text handling for spreadsheet-facing exports."""

from typing import Any


def spreadsheet_safe(value: Any) -> Any:
    """Protect formula-like text while leaving native numbers and nulls intact."""
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    return value
