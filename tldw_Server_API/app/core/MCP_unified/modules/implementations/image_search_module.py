"""Strict image-search tools over the application-owned shared service."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal

from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search.contracts import (
    ImageSearchError,
    ImageSearchRequest,
    Operation,
    SearchContext,
)
from tldw_Server_API.app.core.Image_Search.service import ImageSearchService
from tldw_Server_API.app.core.MCP_unified.tool_observability import build_tool_eval_metadata

from ..base import ModuleConfig, create_tool_definition
from .web_tool_base import WebToolBase

TOOLS: dict[str, Operation] = {"web.image_sources": "sources", "web.image_similar": "similar", "web.image_identify": "identify"}
BACKENDS_URI = "image-search://backends"


class ImageSearchModule(WebToolBase):
    """Keep argument validation independent from permissive sibling web sanitizers."""

    _ACTION_FAMILY = "image_search"
    _RESULT_KIND = "bounded_image_search_results"
    _TOOL_PROMPT_VERSION = "2026.10.02"
    _SENSITIVE_IMAGE_ARGUMENTS = True

    def __init__(self, config: ModuleConfig, *, service: ImageSearchService, authorize_context: Any = None) -> None:
        # The shared service owns admission and the 60s + 10s cleanup budget.
        super().__init__(replace(config, timeout_seconds=70, max_retries=0, max_concurrent=0))
        self.service = service
        self.authorize_context = authorize_context

    async def on_initialize(self) -> None:
        """The application owns all service dependencies."""

    async def on_shutdown(self) -> None:
        """Application shutdown closes the shared service's clients."""

    async def check_health(self) -> dict[str, bool]:
        return {"service": self.service is not None}

    def sanitize_input(self, input_data: Any, _depth: int = 0) -> Any:
        ImageSearchRequest.model_validate(input_data)
        return input_data

    async def get_tools(self) -> list[dict[str, Any]]:
        tools = []
        for name in TOOLS:
            tool = create_tool_definition(
                name=name,
                description=f"Search a configured image backend for {TOOLS[name]} using one original image.",
                parameters=ImageSearchRequest.model_json_schema(),
                metadata={
                    "category": "web",
                    "readOnlyHint": True,
                    "uses_network": True,
                    "sensitive_image_arguments": True,
                    "capabilities": ["research.web", "external.network"],
                    **build_tool_eval_metadata(
                        tool_prompt_id=f"mcp.{name}.v1",
                        tool_prompt_version=self._TOOL_PROMPT_VERSION,
                        task_families=["image_research"],
                        expected_result_kind=self._RESULT_KIND,
                        success_signals=["bounded_results", "current_backend_grants", "normalized_result_shape"],
                    ),
                },
            )
            tool["inputSchema"] = ImageSearchRequest.model_json_schema()
            tools.append(tool)
        return tools

    @staticmethod
    def search_context(context: Any, tool_name: str) -> SearchContext:
        """Only authenticated identity and nonserializable server URL authority cross."""
        if context is None or not context.user_id:
            raise ImageSearchError("permission_denied", "Authenticated image context required")
        callback = getattr(context, "server_url_permission", None)

        async def check_url(url: str) -> Literal["allow", "ask", "deny"]:
            decision = await callback(tool_name, url) if callback is not None else "deny"
            if decision == "allow":
                return "allow"
            return "ask" if decision == "ask" else "deny"

        return SearchContext(
            str(context.user_id),
            frozenset(),
            str(context.request_id),
            check_url,
            getattr(context, "server_managed_url_prefixes", ()),
        )

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> dict[str, Any]:
        if tool_name not in TOOLS:
            return self._structured_error(
                tool_name, "unsupported_capability", "Unknown image operation", context=context
            )
        try:
            request = ImageSearchRequest.model_validate(arguments)
            result = await self.service.search(TOOLS[tool_name], request, self.search_context(context, tool_name))
        except ValidationError:
            return self._structured_error(
                tool_name,
                "invalid_arguments",
                "Invalid image search arguments",
                context=context,
                operation=TOOLS[tool_name],
            )
        except ImageSearchError as exc:
            return self._structured_error(
                tool_name,
                exc.reason_code,
                exc.message,
                context=context,
                operation=TOOLS[tool_name],
                retry_after_seconds=exc.retry_after_seconds,
            )
        return {
            **result.model_dump(),
            "eval": self._eval_metadata(tool_name, reason_code=None, truncated=result.truncated, context=context),
        }

    async def get_resources(self) -> list[dict[str, Any]]:
        return [{"uri": BACKENDS_URI, "name": "Image search backends", "mimeType": "application/json"}]

    async def get_resources_for_context(self, context: Any) -> list[dict[str, Any]]:
        inventory = await self._inventory(context)
        return await self.get_resources() if inventory else []

    async def _inventory(self, context: Any) -> list[Any]:
        if self.authorize_context is None:
            return []
        allowed = {
            operation
            for tool, operation in TOOLS.items()
            if await self.authorize_context(context, tool, is_write=False)
        }
        inventory = await self.service.backends(self.search_context(context, "web.image_sources"))
        filtered = []
        for entry in inventory:
            entry.operations = [operation for operation in entry.operations if operation in allowed]
            entry.default_operations = [operation for operation in entry.default_operations if operation in allowed]
            entry.options = {operation: options for operation, options in entry.options.items() if operation in allowed}
            if entry.operations:
                filtered.append(entry)
        return filtered

    async def read_resource(self, uri: str, context: Any = None) -> dict[str, Any]:
        if uri != BACKENDS_URI:
            raise ValueError("Unknown image resource")
        inventory = await self._inventory(context)
        if not inventory:
            raise PermissionError("Image backends are unavailable")
        return {
            "uri": uri,
            "mimeType": "application/json",
            "text": json.dumps([entry.model_dump() for entry in inventory]),
        }
