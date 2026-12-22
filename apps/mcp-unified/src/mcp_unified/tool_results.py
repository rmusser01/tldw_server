"""MCP tools/call result semantics shared by the gateway and smoke client."""

from collections.abc import Mapping

TOOL_RESULT_ERROR = "tool_result_error"


def is_tool_result_error(result: object) -> bool:
    """Only a literal true on the outer MCP result signals a tool error."""
    return isinstance(result, Mapping) and result.get("isError") is True
