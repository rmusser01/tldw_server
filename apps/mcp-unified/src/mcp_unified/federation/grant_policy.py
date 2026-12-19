"""Pure grant checks shared by federation and gateway runtimes."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from mcp_unified.storage.models import ExternalServerDefinition

from .models import VirtualExternalTool


def has_server_grant(
    grants: Iterable[dict[str, Any]],
    virtual_tool: VirtualExternalTool,
) -> bool:
    """Match an enabled server grant and any tool restrictions it supplies."""
    for grant in grants:
        if not grant_matches_server(grant, virtual_tool.server_id):
            continue
        tool_patterns = _grant_tool_patterns(grant)
        if tool_patterns and not tool_matches_any(virtual_tool, tool_patterns):
            continue
        return True
    return False


def required_credential_slots(server: ExternalServerDefinition) -> list[str]:
    """Normalize the slots required by the registered server."""
    return sorted({str(slot).strip() for slot in server.credential_slots if str(slot).strip()})


def missing_credential_slots(
    *,
    server: ExternalServerDefinition,
    grants: Iterable[dict[str, Any]],
) -> list[str]:
    """Return the registered slots absent from enabled grants."""
    required_slots = set(required_credential_slots(server))
    if not required_slots:
        return []
    granted_slots: set[str] = set()
    for grant in grants:
        if not grant_matches_server(grant, server.id):
            continue
        granted_slots.update(_credential_slots_for_grant(grant))
    return sorted(required_slots - granted_slots)


def _credential_slots_for_grant(grant: dict[str, Any]) -> set[str]:
    """Read singular and plural aliases from one grant."""
    slots: set[str] = set()
    for key in ("credential_slot", "slot"):
        value = str(grant.get(key) or "").strip()
        if value:
            slots.add(value)
    for key in ("credential_slots", "slots"):
        raw = grant.get(key)
        if isinstance(raw, str):
            values: Iterable[Any] = [raw]
        elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, dict)):
            values = raw
        else:
            values = []
        slots.update(str(value).strip() for value in values if str(value).strip())
    return slots


def grant_matches_server(grant: dict[str, Any], server_id: str) -> bool:
    """Match enabled grants across the supported server identifier aliases."""
    if grant.get("enabled") is False:
        return False
    raw_server_id = grant.get("server_id") or grant.get("external_server_id") or grant.get("id")
    return str(raw_server_id or "").strip() == server_id


def _grant_tool_patterns(grant: dict[str, Any]) -> list[str]:
    """Collect the supported tool scope aliases."""
    patterns: list[str] = []
    for key in ("tools", "tool_names", "allowed_tools"):
        raw = grant.get(key)
        if isinstance(raw, str):
            patterns.append(raw)
        elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, dict)):
            patterns.extend(str(item) for item in raw)
    return [pattern for pattern in patterns if pattern.strip()]


def tool_matches_any(
    virtual_tool: VirtualExternalTool,
    patterns: list[str],
) -> bool:
    """Match virtual or upstream names against the policy patterns."""
    return any(_tool_matches_pattern(virtual_tool, pattern) for pattern in patterns)


def _tool_matches_pattern(
    virtual_tool: VirtualExternalTool,
    pattern: str,
) -> bool:
    """Support exact names, wildcards and prefix patterns."""
    candidate = str(pattern or "").strip()
    if candidate in {"*", "ext.*"}:
        return True
    if candidate.endswith("*"):
        prefix = candidate[:-1]
        return virtual_tool.virtual_name.startswith(prefix) or virtual_tool.upstream_tool_name.startswith(prefix)
    return candidate in {
        virtual_tool.virtual_name,
        virtual_tool.upstream_tool_name,
    }


def is_write_tool(tool_name: str, metadata: dict[str, Any]) -> bool:
    """Prefer explicit read-only metadata over the tool name heuristic."""
    annotations = metadata.get("annotations")
    if isinstance(annotations, dict) and isinstance(annotations.get("readOnlyHint"), bool):
        return not annotations["readOnlyHint"]
    for key in ("read_only", "readOnly", "is_read_only"):
        value = metadata.get(key)
        if isinstance(value, bool):
            return not value
    lowered = tool_name.lower()
    return any(token in lowered for token in ("create", "update", "delete", "write", "patch", "import"))
