"""Read bounded, complete upstream MCP tool catalogs before publishing them."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from mcp_unified.federation.models import ExternalToolDefinition


class IncompleteToolCatalog(RuntimeError):
    """A failed traversal whose partial catalog must never replace a complete one."""


def _limit(name: str, default: int) -> int:
    """Read a positive operator-configured discovery ceiling."""
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


async def collect_tool_pages(
    fetch: Callable[[dict[str, Any]], Awaitable[Any]], *, allow_bare_list: bool = True
) -> list[Any]:
    """Collect every page and reject partial, malformed, cyclic or oversized catalogs."""
    max_pages = _limit("MCP_EXTERNAL_TOOL_LIST_MAX_PAGES", 256)
    max_tools = _limit("MCP_EXTERNAL_TOOL_LIST_MAX_TOOLS", 10_000)
    tools: list[Any] = []
    seen: set[str] = set()
    params: dict[str, Any] = {}
    for _ in range(max_pages):
        try:
            result = await fetch(params)
        except Exception as exc:
            if not seen:
                raise
            raise IncompleteToolCatalog("Tool catalog continuation failed") from exc

        if allow_bare_list and isinstance(result, list):
            page, cursor = result, None
        elif isinstance(result, dict) and isinstance(result.get("tools"), list):
            page, cursor = result["tools"], result.get("nextCursor")
        else:
            raise IncompleteToolCatalog("Invalid tools/list result")
        if len(tools) + len(page) > max_tools:
            raise IncompleteToolCatalog("Tool catalog exceeded its descriptor limit")
        tools.extend(page)
        if cursor is None:
            return tools
        if not isinstance(cursor, str) or not cursor or cursor in seen:
            raise IncompleteToolCatalog("Invalid or repeated tools/list cursor")
        seen.add(cursor)
        params = {"cursor": cursor}
    raise IncompleteToolCatalog("Tool catalog exceeded its page limit")


async def discover_tools(
    request: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
) -> list[ExternalToolDefinition]:
    """Normalize a complete catalog. As in the registry, the last descriptor for a name wins."""

    async def fetch(params: dict[str, Any]) -> Any:
        response = await request("tools/list", params)
        if response.get("error") is not None:
            raise RuntimeError("Upstream tools/list failed")
        return response.get("result")

    tools: dict[str, ExternalToolDefinition] = {}
    for item in await collect_tool_pages(fetch):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        description = item.get("description")
        schema = item.get("inputSchema")
        metadata = item.get("metadata")
        tools[name] = ExternalToolDefinition(
            name=name,
            description=description if isinstance(description, str) else "",
            input_schema=deepcopy(schema) if isinstance(schema, dict) else {"type": "object"},
            metadata=deepcopy(metadata) if isinstance(metadata, dict) else {},
        )
    return list(tools.values())
