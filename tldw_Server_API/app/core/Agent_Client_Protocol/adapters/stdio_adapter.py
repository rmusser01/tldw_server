"""Single-session adapter for a dedicated, already initialized ACP transport."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

from loguru import logger

from ..events import AgentEvent, AgentEventKind
from ..permission_tiers import determine_permission_tier
from ..prompt_utils import normalize_prompt_content
from ..runner_client import ActivePrompt
from ..stdio_client import ACPMessage, ACPResponseError, ACPStdioClient
from .base import AdapterConfig, PromptOptions, ProtocolAdapter


class StdioAdapter(ProtocolAdapter):
    """Stream one existing ACP session without taking over its request handler."""

    protocol_name = "stdio"

    def __init__(self) -> None:
        self._client: ACPStdioClient | None = None
        self._config: AdapterConfig | None = None
        self._active: ActivePrompt | None = None
        self._generation = 0

    async def connect(self, config: AdapterConfig) -> None:
        if self._client is not None:
            raise RuntimeError("Already connected")
        if not isinstance(config.session_id, str) or not config.session_id.strip():
            raise ValueError("An existing ACP session ID is required")
        client: ACPStdioClient = config.protocol_config["client"]
        if not client.is_running:
            raise RuntimeError("ACPStdioClient process is not running — call client.start() first")
        client.set_notification_handler(self._handle_notification)
        self._client = client
        # Keep Stop and updates bound to the session selected at connect time.
        self._config = replace(config)

    async def disconnect(self) -> None:
        client = self._client
        operation = self._active
        if client is not None:
            client.set_notification_handler(None)
            try:
                await client.close()
            finally:
                self._client = None
                self._config = None
            if operation is not None and operation.task is not None:
                await asyncio.gather(operation.task, return_exceptions=True)

    async def send_prompt(self, messages: list[dict], options: PromptOptions | None = None) -> None:
        client, config = self._client, self._config
        if client is None or config is None:
            raise RuntimeError("Not connected")
        if options and (options.max_tokens is not None or options.extra):
            raise NotImplementedError("StdioAdapter only supports timeout_sec")
        if self._active is not None:
            raise ACPResponseError("A prompt is already active for this session")
        blocks = normalize_prompt_content(messages)
        timeout = options.timeout_sec if options and options.timeout_sec is not None else client.rpc_timeout_sec
        self._generation += 1
        operation = ActivePrompt(generation=self._generation)
        self._active = operation

        async def run() -> ACPMessage:
            try:
                return await operation.call_prompt(client, config.session_id, blocks)
            finally:
                if operation.stop_task is not None:
                    await asyncio.gather(operation.stop_task, return_exceptions=True)
                if self._active is operation:
                    self._active = None

        operation.task = asyncio.create_task(run())
        # A timed-out caller can leave an actual reply or error to be drained.
        operation.task.add_done_callback(operation.observe_reply)
        try:
            async with asyncio.timeout(timeout if timeout is not None and timeout > 0 else None):
                await asyncio.shield(operation.task)
        except (TimeoutError, asyncio.CancelledError):
            if self._active is operation and self._client is not None:
                try:
                    await self.cancel()
                except (ACPResponseError, RuntimeError):
                    logger.warning("Could not stop interrupted ACP adapter prompt")
            raise

    async def send_tool_result(self, tool_id: str, output: str, is_error: bool = False) -> None:
        raise NotImplementedError("ACP tools return results through their original JSON-RPC request handler")

    async def cancel(self) -> None:
        if self._client is None or self._config is None:
            raise RuntimeError("Not connected")
        operation = self._active
        if operation is None:
            return
        operation.cancelled = True
        if operation.stop_task is None:
            operation.stop_task = asyncio.create_task(operation.notify_cancel(self._client, self._config.session_id))
        await asyncio.shield(operation.stop_task)

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_running

    @property
    def supports_streaming(self) -> bool:
        return True

    async def _handle_notification(self, msg: ACPMessage) -> None:
        """Deliver only session-scoped notifications through the transport's ordered callbacks."""
        config = self._config
        params = msg.params
        if config is None or msg.method != "session/update" or not isinstance(params, dict):
            return
        if params.get("sessionId") != config.session_id:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            update = params
        name = update.get("sessionUpdate") or params.get("type") or params.get("event")
        if not isinstance(name, str) or not name:
            return
        content = update.get("content")
        payload: dict[str, Any] = dict(update)
        if name in ("agent_message_chunk", "message", "agent_thought_chunk", "thinking"):
            text = content.get("text") if isinstance(content, dict) else content
            if not isinstance(text, str):
                return
            payload["text"] = text
            payload["is_partial"] = name in ("agent_message_chunk", "agent_thought_chunk")
            kind = AgentEventKind.THINKING if name in ("agent_thought_chunk", "thinking") else AgentEventKind.COMPLETION
        elif name in ("tool_call", "tool_call_update", "tool_result"):
            payload["tool_id"] = update.get("toolCallId", "")
            if name == "tool_call":
                kind = AgentEventKind.TOOL_CALL
                title = update.get("title")
                tool_name = title if isinstance(title, str) else ""
                payload.update(
                    tool_name=tool_name,
                    arguments=update.get("rawInput", {}),
                    permission_tier=determine_permission_tier(tool_name),
                )
            else:
                kind = AgentEventKind.TOOL_RESULT
                payload.update(output=update.get("rawOutput", content), is_error=update.get("status") == "failed")
        elif name in ("usage_update", "token_usage"):
            kind = AgentEventKind.TOKEN_USAGE
        elif name == "error":
            kind = AgentEventKind.ERROR
        else:
            kind = AgentEventKind.LIFECYCLE
        await config.event_callback(AgentEvent(session_id=config.session_id, kind=kind, payload=payload))
