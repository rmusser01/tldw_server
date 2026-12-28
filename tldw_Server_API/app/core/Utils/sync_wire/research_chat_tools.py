"""Project completed Research Chat tool history without transferring replay state."""

import json
import math
import re

_MAX_CALLS = 128
_MAX_JSON_BYTES = 1024 * 1024
_MAX_DEPTH = 32
_NAME = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")
_INVALID = "Invalid recorded Research Chat tool history"


def _object(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError(_INVALID)
    return data


def _validate_json(value: object, depth: int = 0) -> None:
    """Admit only bounded portable JSON, including inside encoded arguments."""
    if depth > _MAX_DEPTH:
        raise ValueError(_INVALID)
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(_INVALID)
            _validate_json(key, depth + 1)
            _validate_json(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _validate_json(child, depth + 1)
    elif isinstance(value, str):
        if "\0" in value or len(value.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError(_INVALID)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(_INVALID)
    elif value is not None and not isinstance(value, int):
        raise ValueError(_INVALID)


def _call(call: dict) -> tuple[str, str]:
    if not isinstance(call, dict) or call.keys() != {"id", "type", "function"} or call["type"] != "function":
        raise ValueError(_INVALID)
    key, function = call["id"], call["function"]
    if (
        not isinstance(key, str)
        or not 0 < len(key) <= 1024
        or not key.isprintable()
        or key != key.strip()
        or not isinstance(function, dict)
        or function.keys() != {"name", "arguments"}
        or not isinstance(function["name"], str)
        or not _NAME.fullmatch(function["name"])
    ):
        raise ValueError(_INVALID)
    args = function["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args, object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise ValueError(_INVALID) from None
        _validate_json(args)
    if not isinstance(args, dict):
        raise ValueError(_INVALID)
    return key, function["name"]


def _calls(tools: dict) -> dict[str, str]:
    if (
        tools.keys() - {"calls", "results", "failed", "content_placeholder_reason"}
        or tools.get("content_placeholder_reason", "tool_calls") != "tool_calls"
        or not isinstance(tools.get("calls"), list)
        or not 0 < len(tools["calls"]) <= _MAX_CALLS
    ):
        raise ValueError(_INVALID)
    calls = dict(_call(item) for item in tools["calls"])
    if len(calls) != len(tools["calls"]):
        raise ValueError(_INVALID)
    if "results" in tools and (not isinstance(tools["results"], dict) or tools["results"].keys() != calls.keys()):
        raise ValueError(_INVALID)
    if "failed" in tools:
        failed = tools["failed"]
        if (
            "results" not in tools
            or not isinstance(failed, list)
            or not failed
            or not all(isinstance(key, str) and key in calls for key in failed)
            or len(set(failed)) != len(failed)
        ):
            raise ValueError(_INVALID)
    return calls


def validate_tools(messages: list[dict]) -> None:
    """Check inline results or pair each separate result with one call in this graph."""
    pending = {}
    results = {}
    inline: set[str] = set()
    for row in messages:
        role = row["sender"].casefold()
        if row["deleted"]:
            if "tools" in row:
                raise ValueError(_INVALID)
            continue
        if role == "function":
            raise ValueError(_INVALID)
        if "tools" not in row and role != "tool":
            continue
        tools = row.get("tools")
        if not isinstance(tools, dict):
            raise ValueError(_INVALID)
        _validate_json(tools)
        if role == "tool":
            key = tools.get("tool_call_id")
            if (
                tools.keys() - {"tool_call_id", "tool_name", "content_placeholder_reason"}
                or tools.get("content_placeholder_reason", "empty_tool_result") != "empty_tool_result"
                or not isinstance(key, str)
                or key in results
            ):
                raise ValueError(_INVALID)
            results[key] = row
        elif role in {"assistant", "ai", "bot"}:
            calls = _calls(tools)
            if "results" in tools:
                inline.update(calls)
            else:
                for key, name in calls.items():
                    if key in pending:
                        raise ValueError(_INVALID)
                    pending[key] = row, name
        else:
            raise ValueError(_INVALID)

    # Native server tool replies can be roots, direct children, or a chain
    # following the assistant row. Parent IDs can sort after their children.
    if pending.keys() != results.keys() or not inline.isdisjoint(pending):
        raise ValueError(_INVALID)
    owners = {reply["id"]: pending[key][0]["id"] for key, reply in results.items()}
    for key, reply in results.items():
        assistant, name = pending[key]
        parent = reply["parent_message_id"]
        if (
            reply["tools"].get("tool_name", name) != name
            or reply.get("timestamp", "") < assistant.get("timestamp", "")
            or (parent is not None and owners.get(parent, parent) != assistant["id"])
        ):
            raise ValueError(_INVALID)


_EXTRA_FIELDS = {
    "tool_results": "results",
    "research_failed_tool_ids": "failed",
    "tool_call_id": "tool_call_id",
    "tool_name": "tool_name",
}


def capture_tools(calls: list | None, extra: dict) -> dict | None:
    """Extract native call data only, leaving unrelated metadata for its owners."""
    tools = {field: extra.pop(key) for key, field in _EXTRA_FIELDS.items() if key in extra}
    if calls is not None:
        tools["calls"] = calls
    if extra.get("content_placeholder_reason") in ("tool_calls", "empty_tool_result"):
        tools["content_placeholder_reason"] = extra.pop("content_placeholder_reason")
    return tools or None


def restore_tools(tools: dict | None, extra: dict) -> list | None:
    """Rebuild native saved message metadata after validating the complete graph."""
    if tools is None:
        return None
    for key, field in _EXTRA_FIELDS.items():
        if field in tools:
            extra[key] = tools[field]
    if "content_placeholder_reason" in tools:
        extra["content_placeholder_reason"] = tools["content_placeholder_reason"]
    return tools.get("calls")
