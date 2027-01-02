"""JSON conversion and filter bounds for research discovery payloads."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

MAX_DISCOVERY_FILTER_KEYS = 50
MAX_DISCOVERY_FILTER_DEPTH = 6
MAX_DISCOVERY_FILTER_BYTES = 8192


class FilterBoundsError(ValueError):
    """A stable filter validation reason for API and direct service callers."""


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses and JSON-like values into snapshot-safe values."""
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def validate_filter_bounds(value: Mapping[str, Any]) -> bool:
    """Check raw bounds and return whether sanitization could expand this tree.

    For plain JSON, sanitization only removes entries. Internal values such as
    ranges may serialize as short strings but expand into lists in metadata.
    """
    plain_json = True

    def count_keys(item: Any, depth: int) -> int:
        nonlocal plain_json
        if depth > MAX_DISCOVERY_FILTER_DEPTH:
            raise FilterBoundsError("research_discovery_filters_too_deep")
        if isinstance(item, Mapping):
            if type(item) is not dict or any(type(key) is not str for key in item):
                plain_json = False
            return len(item) + sum(count_keys(child, depth + 1) for child in item.values())
        if isinstance(item, (list, tuple)):
            if type(item) is not list:
                plain_json = False
            return sum(count_keys(child, depth + 1) for child in item)
        if item is not None and type(item) not in (str, int, float, bool):
            plain_json = False
        return 0

    if count_keys(value, 1) > MAX_DISCOVERY_FILTER_KEYS:
        raise FilterBoundsError("research_discovery_filters_too_many_keys")
    serialized = json.dumps(value if plain_json else to_jsonable(value), sort_keys=True, separators=(",", ":"))
    if len(serialized.encode("utf-8")) > MAX_DISCOVERY_FILTER_BYTES:
        raise FilterBoundsError("research_discovery_filters_too_large")
    return not plain_json
