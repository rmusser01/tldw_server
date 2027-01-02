from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.exceptions import ChatAPIError
from tldw_Server_API.app.core.LLM_Calls.anthropic_model_ids import canonical_anthropic_model_id
from tldw_Server_API.app.core.LLM_Calls.cache_intents import (
    apply_billing_prompt_cache_intent,
    attach_cache_intent_metadata,
)
from tldw_Server_API.app.core.LLM_Calls.capability_registry import validate_payload
from tldw_Server_API.app.core.LLM_Calls.payload_utils import merge_extra_body, merge_extra_headers
from tldw_Server_API.app.core.LLM_Calls.sse import (
    finalize_stream,
    is_done_line,
    normalize_provider_line,
    sse_data,
)
from tldw_Server_API.app.core.LLM_Calls.streaming import wrap_sync_stream
from tldw_Server_API.app.core.testing import is_truthy

from .base import ChatProvider

_ANTHROPIC_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    EOFError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)

try:
    import httpx as _httpx  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _httpx = None  # type: ignore
else:
    _ANTHROPIC_NONCRITICAL_EXCEPTIONS = _ANTHROPIC_NONCRITICAL_EXCEPTIONS + (
        _httpx.DecodingError,
        _httpx.HTTPError,
        _httpx.ProtocolError,
        _httpx.TimeoutException,
        _httpx.TransportError,
    )


from tldw_Server_API.app.core.http_client import (
    create_client as _hc_create_client,
)

http_client_factory = _hc_create_client


@dataclass
class _ToolBlock:
    """Track the OpenAI call index and any complete input awaiting block completion."""

    position: int
    name: str | None
    fallback_input: Any

    def chunk(
        self,
        arguments: str,
        *,
        tool_id: str | None = None,
        name: str | None = None,
        provider_response: dict[str, Any] | None = None,
    ) -> str:
        """Emit only the metadata and arguments introduced by this delta."""
        function = {"arguments": arguments}
        if name is not None:
            function["name"] = name
        call: dict[str, Any] = {"index": self.position, "function": function}
        if tool_id is not None:
            call.update(id=tool_id, type="function")
        payload: dict[str, Any] = {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
        if provider_response is not None:
            payload["provider_response"] = provider_response
        return sse_data(payload)

    def finish(self, provider_response: dict[str, Any] | None = None) -> Iterable[str]:
        """Emit a complete input only if no incremental arguments were sent."""
        if self.fallback_input is not None:
            yield self.chunk(json.dumps(self.fallback_input), provider_response=provider_response)


class AnthropicAdapter(ChatProvider):
    name = "anthropic"

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_streaming": True,
            "supports_tools": True,
            "response_format_types": [],
            "default_timeout_seconds": 60,
            "max_output_tokens_default": 8192,
        }

    def _use_native_http(self) -> bool:
        v = (os.getenv("LLM_ADAPTERS_NATIVE_HTTP_ANTHROPIC") or "").strip().lower()
        if v in {"0", "false", "no", "off"}:
            return False
        if is_truthy(v):
            return True
        return True

    def _anthropic_base_url(self) -> str:
        return os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")

    def _resolve_base_url(self, request: dict[str, Any]) -> str:
        """Resolve API base URL with precedence: app_config -> env -> default."""
        override = (request or {}).get("base_url")
        if isinstance(override, str) and override.strip():
            return override.strip()
        try:
            cfg = (request or {}).get("app_config") or {}
            anth_cfg = cfg.get("anthropic_api") or {}
            base = anth_cfg.get("api_base_url")
            if isinstance(base, str) and base.strip():
                return base.strip()
        except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
            pass
        if request.get("credentials_resolved") is True:
            return "https://api.anthropic.com/v1"
        return self._anthropic_base_url()

    def _resolve_timeout(self, request: dict[str, Any], fallback: float | None) -> float:
        """Resolve request timeout seconds from request/app_config, else fallback/capability default."""
        try:
            cfg = (request or {}).get("app_config") or {}
            anth_cfg = cfg.get("anthropic_api") or {}
            t = anth_cfg.get("api_timeout")
            if t is not None:
                # Accept int/float/str that can be cast to float
                try:
                    return float(t)
                except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                    pass
        except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
            pass
        if fallback is not None:
            return float(fallback)
        # Use adapter capability default
        try:
            return float(self.capabilities().get("default_timeout_seconds", 60))
        except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
            return 60.0

    def _headers(self, api_key: str | None) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": api_key or "",
            "anthropic-version": "2023-06-01",
        }

    @staticmethod
    def _system_content(
        explicit: str | list[dict[str, Any]] | None, roles: list[Any]
    ) -> str | list[dict[str, Any]] | None:
        """Put explicit instructions first, then distinct system text in conversation order.

        Keep typed text blocks (including cache metadata) when a caller supplied
        them. The native API accepts a single string for plain text instructions.
        """
        if not roles:
            return explicit

        blocks: list[dict[str, Any]] = []
        positions: dict[str, int] = {}
        structured = False
        for content in (explicit, *roles):
            for part in content if isinstance(content, list) else [content]:
                if isinstance(part, str):
                    block = {"type": "text", "text": part}
                elif isinstance(part, dict) and part.get("type") == "text":
                    block = part
                else:
                    continue
                text = block.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                structured |= isinstance(part, dict)
                if text in positions:
                    # Prefer explicit metadata, filling in fields missing from plain text.
                    index = positions[text]
                    blocks[index] = {**block, **blocks[index]}
                    continue
                positions[text] = len(blocks)
                blocks.append(block)
        if structured:
            return blocks
        return "\n\n".join(block["text"] for block in blocks)

    def _parse_data_url_for_multimodal(self, url: str) -> tuple[str, str] | None:
        try:
            if not isinstance(url, str) or not url.startswith("data:"):
                return None
            # Format: data:<mime>;base64,<data>
            head, b64 = url.split(",", 1)
            mime = head[5:]  # strip 'data:'
            if ";base64" in mime:
                mime = mime.replace(";base64", "").strip()
            return mime, b64
        except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
            return None

    def _anthropic_image_source_from_part(self, image_url: dict[str, Any]) -> dict[str, Any] | None:
        url_str = (image_url or {}).get("url")
        if not url_str:
            return None
        parsed = self._parse_data_url_for_multimodal(url_str)
        if parsed:
            mime_type, b64 = parsed
            return {"type": "base64", "media_type": mime_type, "data": b64}
        if isinstance(url_str, str) and url_str.startswith(("http://", "https://")):
            return {"type": "url", "url": url_str}
        return None

    def _build_payload(self, request: dict[str, Any]) -> dict[str, Any]:
        raw_messages = request.get("messages") or []
        system_roles: list[Any] = []

        # Convert OpenAI-style messages to Anthropic messages format
        messages: list[dict[str, Any]] = []
        tool_result_counter = 0
        tool_use_counter = 0

        def _tool_result_content(value: Any) -> str:
            if value is None:
                return ""
            if isinstance(value, str):
                return value
            if isinstance(value, list):
                text_parts: list[str] = []
                for item in value:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(str(item.get("text", "")))
                    elif isinstance(item, str):
                        text_parts.append(item)
                if text_parts:
                    return "".join(text_parts)
            try:
                return json.dumps(value, ensure_ascii=True)
            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                return str(value)

        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "system":
                system_roles.append(msg.get("content"))
                continue
            if role == "tool":
                tool_use_id = msg.get("tool_call_id") or msg.get("tool_use_id") or msg.get("id")
                if not tool_use_id:
                    tool_use_id = f"tool_result_{tool_result_counter}"
                    tool_result_counter += 1
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": _tool_result_content(msg.get("content")),
                }
                if isinstance(msg.get("is_error"), bool):
                    block["is_error"] = msg.get("is_error")
                messages.append({"role": "user", "content": [block]})
                continue
            if role not in ("user", "assistant"):
                continue
            content = msg.get("content")
            parts: list[dict[str, Any]] = []
            has_thinking_parts = False
            if isinstance(content, str) and content:
                parts.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for p in content:
                    if not isinstance(p, dict):
                        continue
                    pt = p.get("type")
                    if pt == "text":
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif pt == "image_url":
                        src = self._anthropic_image_source_from_part(p.get("image_url", {}))
                        if src:
                            parts.append({"type": "image", "source": src})
                    elif role == "assistant" and pt == "thinking":
                        t_block: dict[str, Any] = {
                            "type": "thinking",
                            "thinking": str(p.get("thinking") if p.get("thinking") is not None else p.get("text", "")),
                        }
                        if isinstance(p.get("signature"), str) and p["signature"]:
                            t_block["signature"] = p["signature"]
                        parts.append(t_block)
                        has_thinking_parts = True
                    elif role == "assistant" and pt == "redacted_thinking" and isinstance(p.get("data"), str):
                        parts.append({"type": "redacted_thinking", "data": p["data"]})
                        has_thinking_parts = True
            if role == "assistant":
                if not has_thinking_parts and isinstance(msg.get("reasoning_details"), list):
                    thinking_prefix: list[dict[str, Any]] = []
                    for detail in msg["reasoning_details"]:
                        if not isinstance(detail, dict):
                            continue
                        dtype = str(detail.get("type") or "").strip().lower()
                        if dtype == "redacted_thinking" and isinstance(detail.get("data"), str) and detail["data"]:
                            thinking_prefix.append({"type": "redacted_thinking", "data": detail["data"]})
                        elif dtype in {"thinking", "reasoning"}:
                            t_text = detail.get("thinking") if isinstance(detail.get("thinking"), str) else detail.get("text")
                            sig = detail.get("signature")
                            if isinstance(t_text, str) and isinstance(sig, str) and sig:
                                thinking_prefix.append(
                                    {"type": "thinking", "thinking": t_text, "signature": sig}
                                )
                    if thinking_prefix:
                        parts = thinking_prefix + parts
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        func = tc.get("function") or {}
                        name = func.get("name") or tc.get("name")
                        if not isinstance(name, str) or not name.strip():
                            continue
                        args = func.get("arguments")
                        input_obj: Any = {}
                        if isinstance(args, str):
                            try:
                                input_obj = json.loads(args)
                            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                                input_obj = args
                        elif args is not None:
                            input_obj = args
                        tool_id = tc.get("id") or f"tool_{tool_use_counter}"
                        tool_use_counter += 1
                        parts.append({"type": "tool_use", "id": tool_id, "name": name, "input": input_obj})
            if parts:
                messages.append({"role": role, "content": parts})

        model = canonical_anthropic_model_id(request["model"]) if request.get("model") else None
        if model == "claude-sonnet-4-6" and messages and messages[-1]["role"] == "assistant":
            from tldw_Server_API.app.core.LLM_Calls.commercial_model_defaults import is_bundled_model_endpoint

            if all(part.get("type") == "text" for part in messages[-1]["content"]) and is_bundled_model_endpoint(
                self.name, model, self._resolve_base_url(request)
            ):
                messages.append({
                    "role": "user",
                    "content": "Continue from where your previous response ended. Return only the continuation.",
                })
        extra_body = request.get("extra_body")
        extra_max_tokens = extra_body.get("max_tokens") if isinstance(extra_body, dict) else None
        thinking_cfg = request.get("thinking")
        effective_thinking = thinking_cfg if isinstance(thinking_cfg, dict) else (
            extra_body.get("thinking")
            if isinstance(extra_body, dict) and isinstance(extra_body.get("thinking"), dict)
            else None
        )
        resolved_max_tokens = request.get("max_tokens")
        if resolved_max_tokens is None:
            resolved_max_tokens = extra_max_tokens
        if resolved_max_tokens is None:
            budget_tokens = (
                effective_thinking.get("budget_tokens")
                if isinstance(effective_thinking, dict)
                else None
            )
            if isinstance(budget_tokens, int) and not isinstance(budget_tokens, bool) and budget_tokens > 0:
                resolved_max_tokens = max(8192, budget_tokens + 1024)
            else:
                resolved_max_tokens = 8192
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": resolved_max_tokens,
        }
        system_message = self._system_content(request.get("system_message"), system_roles)
        if system_message:
            payload["system"] = system_message
        if thinking_cfg is not None:
            payload["thinking"] = thinking_cfg
        if request.get("temperature") is not None:
            payload["temperature"] = request.get("temperature")
        if request.get("top_p") is not None:
            payload["top_p"] = request.get("top_p")
        if request.get("top_k") is not None:
            payload["top_k"] = request.get("top_k")
        stop_val = request.get("stop")
        if stop_val is not None:
            if isinstance(stop_val, (list, tuple)):
                payload["stop_sequences"] = list(stop_val)
            else:
                payload["stop_sequences"] = [stop_val]
        # Tools mapping (OpenAI-style → Anthropic)
        tool_choice = request.get("tool_choice")
        tools = request.get("tools")
        if tool_choice == "none":
            # Honor explicit none by omitting tools entirely
            tools = None
        if isinstance(tools, list) and tools:
            converted: list[dict[str, Any]] = []
            for t in tools:
                try:
                    if isinstance(t, dict) and (t.get("type") == "function") and isinstance(t.get("function"), dict):
                        fn = t["function"]
                        # Require a non-empty string function name; otherwise skip as malformed.
                        name_raw = fn.get("name")
                        if not isinstance(name_raw, str):
                            continue
                        name = name_raw.strip()
                        if not name:
                            continue
                        desc_val = fn.get("description")
                        desc = str(desc_val) if isinstance(desc_val, (str, int, float)) else (desc_val or "")
                        schema = fn.get("parameters") or {}
                        if not isinstance(schema, dict):
                            schema = {}
                        converted.append({
                            "name": name,
                            "description": desc,
                            "input_schema": schema,
                        })
                except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                    continue
            # Only include tools if at least one valid entry exists.
            # Valid means function name is a non-empty string; malformed entries are skipped.
            # This ensures tests like malformed-tools expect 'tools' to be omitted entirely.
            # Filter again defensively in case prior logic added any invalid entries.
            converted = [
                t for t in converted
                if isinstance(t.get("name"), str) and t.get("name", "").strip()
            ]
            if converted:
                payload["tools"] = converted
        if tool_choice == "required" and payload.get("tools"):
            payload["tool_choice"] = {"type": "any"}
        elif isinstance(tool_choice, dict):
            try:
                if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
                    name = tool_choice["function"].get("name")
                    if name:
                        payload["tool_choice"] = {"type": "tool", "name": str(name)}
            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                pass
        return self._strip_incompatible_thinking_sampling_params(payload)

    @staticmethod
    def _strip_incompatible_thinking_sampling_params(payload: dict[str, Any]) -> dict[str, Any]:
        """Strip sampling parameters Anthropic rejects when extended/adaptive thinking is enabled."""
        thinking = payload.get("thinking")
        if isinstance(thinking, dict) and thinking.get("type") in {"enabled", "adaptive"}:
            for incompatible in ("temperature", "top_p", "top_k"):
                payload.pop(incompatible, None)
        return payload

    def _finalize_payload(self, payload: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        payload = merge_extra_body(payload, request)
        return self._strip_incompatible_thinking_sampling_params(payload)

    @staticmethod
    def _usage_block(usage: dict[str, Any]) -> dict[str, Any]:
        """Use the full prompt for both streaming and non-streaming completions."""
        # Native input_tokens excludes cache reads and writes (ADR-075).
        counts = {
            key: value
            for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            if isinstance(value := usage.get(key), int) and not isinstance(value, bool) and value >= 0
        }
        prompt_tokens = counts.pop("input_tokens", None)
        completion_tokens = counts.pop("output_tokens", None)
        if counts:
            prompt_tokens = (prompt_tokens or 0) + sum(counts.values())
        # Billing facts the cost uses: the 5-minute / 1-hour split of the writes (TASK-13878), fast mode and
        # US-only inference (TASK-13885). Not token counts, so not part of prompt_tokens.
        breakdown = {key: usage[key] for key in ("cache_creation", "speed", "inference_geo") if usage.get(key)}
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (prompt_tokens or 0) + (completion_tokens or 0),
            **counts,
            **breakdown,
        }

    @staticmethod
    def _usage_chunk(usage: dict[str, Any]) -> Iterable[str]:
        """Emit the cumulative usage once, even when an upstream error ends the stream."""
        if usage:
            block = AnthropicAdapter._usage_block(usage)
            usage.clear()
            if block["prompt_tokens"] is not None or block["completion_tokens"] is not None:
                yield sse_data({"choices": [], "usage": block})

    @staticmethod
    def _normalize_to_openai_shape(data: dict[str, Any]) -> dict[str, Any]:
        # Best-effort shaping of Anthropic "message" into OpenAI-like chat completion
        if not (isinstance(data, dict) and data.get("type") == "message"):
            return data
        parts = data.get("content") or []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        reasoning_details: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    text_parts.append(p.get("text", ""))
                elif p.get("type") == "thinking":
                    thinking_text = p.get("thinking")
                    if isinstance(thinking_text, str):
                        if thinking_text:
                            thinking_parts.append(thinking_text)
                        detail: dict[str, Any] = {"type": "thinking", "text": thinking_text}
                        sig = p.get("signature")
                        if isinstance(sig, str) and sig:
                            detail["signature"] = sig
                        reasoning_details.append(detail)
                elif p.get("type") == "redacted_thinking":
                    redacted_data = p.get("data")
                    if isinstance(redacted_data, str) and redacted_data:
                        reasoning_details.append({"type": "redacted_thinking", "data": redacted_data})
                elif p.get("type") == "tool_use":
                    tool_id = p.get("id") or f"anthropic_tool_{len(tool_calls)}"
                    name = p.get("name") or ""
                    try:
                        args = __import__("json").dumps(p.get("input", {}))
                    except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                        args = str(p.get("input"))
                    tool_calls.append({
                        "id": tool_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    })
        message_payload: dict[str, Any] = {"role": "assistant", "content": None}
        content_text = "\n".join([t for t in text_parts if t]).strip()
        if content_text:
            message_payload["content"] = content_text
        reasoning_text = "\n".join(thinking_parts)
        if reasoning_text:
            message_payload["reasoning_content"] = reasoning_text
        if reasoning_details:
            message_payload["reasoning_details"] = reasoning_details
        if tool_calls:
            message_payload["tool_calls"] = tool_calls
        finish_reason_map = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop", "tool_use": "tool_calls"}
        shaped = {
            "id": data.get("id"),
            "object": "chat.completion",
            "model": data.get("model"),
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
                    "finish_reason": finish_reason_map.get(data.get("stop_reason"), data.get("stop_reason")),
                }
            ],
        }
        usage = data.get("usage") or {}
        if isinstance(usage, dict):
            shaped["usage"] = AnthropicAdapter._usage_block(usage)
        shaped["provider_response"] = data
        return shaped

    def chat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request = self._bind_request_credentials(request)
        request = validate_payload(self.name, request or {})
        if self._use_native_http():
            api_key = request.get("api_key")
            url = f"{self._resolve_base_url(request).rstrip('/')}/messages"
            headers = self._headers(api_key)
            payload = self._build_payload(request)
            payload["stream"] = False
            payload, cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
            payload = self._finalize_payload(payload, request)
            headers = merge_extra_headers(headers, request)
            try:
                resolved_timeout = self._resolve_timeout(request, timeout)
                with http_client_factory(timeout=resolved_timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    self._raise_if_in_band_provider_error(data, phase="chat_response")
                    return attach_cache_intent_metadata(
                        self._normalize_to_openai_shape(data),
                        cache_intent_diagnostic,
                    )
            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS as e:
                self._raise_sanitized_provider_failure(e, phase="chat")
        # If native HTTP is explicitly disabled, raise a clear error rather than
        # delegating to legacy paths to avoid recursion and mixed behaviors.
        raise RuntimeError("AnthropicAdapter native HTTP disabled by configuration")

    def stream(self, request: dict[str, Any], *, timeout: float | None = None) -> Iterable[str]:
        request = self._bind_request_credentials({**request, "stream": True})
        request = validate_payload(self.name, request or {})
        if self._use_native_http():
            api_key = request.get("api_key")
            url = f"{self._resolve_base_url(request).rstrip('/')}/messages"
            headers = self._headers(api_key)
            payload = self._build_payload(request)
            payload["stream"] = True
            payload, _cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
            payload = self._finalize_payload(payload, request)
            headers = merge_extra_headers(headers, request)
            usage: dict[str, Any] = {}
            try:
                resolved_timeout = self._resolve_timeout(request, timeout)
                with http_client_factory(timeout=resolved_timeout) as client:
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        resp.raise_for_status()
                        tool_states: dict[int, _ToolBlock] = {}
                        tool_counter = 0
                        # Own loop (TASK-13373): translates Anthropic events into OpenAI deltas;
                        # the shared SSE helpers only pass lines through.
                        for raw in resp.iter_lines():
                            if not raw:
                                continue
                            try:
                                line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
                            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                                line = str(raw)
                            self._raise_if_in_band_provider_error(
                                line,
                                phase="stream_response",
                            )
                            if is_done_line(line):
                                break
                            ls = line.strip()
                            if not ls or not ls.startswith("data:"):
                                # Drop provider control lines/comments by default
                                normalized = normalize_provider_line(ls)
                                if normalized is not None:
                                    yield normalized
                                continue
                            event_data = ls[len("data:"):].strip()
                            if not event_data:
                                continue
                            try:
                                ev = json.loads(event_data)
                            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS:
                                continue
                            ev_type = ev.get("type")
                            if ev_type in {"message_start", "message_delta"}:
                                # Input arrives on message_start. Deltas carry cumulative output.
                                source = ev.get("message") if ev_type == "message_start" else ev
                                counts = source.get("usage") if isinstance(source, dict) else None
                                if isinstance(counts, dict):
                                    usage.update({k: v for k, v in counts.items() if v is not None})
                            if ev_type == "content_block_start":
                                cb = ev.get("content_block", {})
                                cb_type = cb.get("type")
                                if cb_type == "tool_use":
                                    idx = int(ev.get("index", 0))
                                    tool_id = cb.get("id") or f"anthropic_tool_{tool_counter}"
                                    tool_name = cb.get("name") or None
                                    # A start object (usually {}) is a fallback when no JSON fragments arrive.
                                    block = _ToolBlock(tool_counter, tool_name, cb.get("input") or {})
                                    tool_states[idx] = block
                                    tool_counter += 1
                                    yield block.chunk("", tool_id=tool_id, name=tool_name, provider_response=ev)
                                elif cb_type == "thinking":
                                    initial_thinking = cb.get("thinking")
                                    if isinstance(initial_thinking, str) and initial_thinking:
                                        yield sse_data({
                                            "choices": [{"index": 0, "delta": {"reasoning_content": initial_thinking}}],
                                            "provider_response": ev,
                                        })
                                elif cb_type == "redacted_thinking":
                                    redacted_data = cb.get("data")
                                    if isinstance(redacted_data, str) and redacted_data:
                                        yield sse_data({
                                            "choices": [{
                                                "index": 0,
                                                "delta": {
                                                    "reasoning_details": [{"type": "redacted_thinking", "data": redacted_data}]
                                                },
                                            }],
                                            "provider_response": ev,
                                        })
                            elif ev_type == "content_block_delta":
                                delta = ev.get("delta", {})
                                idx = int(ev.get("index", 0))
                                dt = delta.get("type")
                                if dt == "text_delta" and "text" in delta:
                                    text = delta.get("text") or ""
                                    yield sse_data({
                                        "choices": [{"delta": {"content": text}}],
                                        "provider_response": ev,
                                    })
                                elif dt == "thinking_delta" and "thinking" in delta:
                                    thinking_text = delta.get("thinking") or ""
                                    if thinking_text:
                                        yield sse_data({
                                            "choices": [{"index": 0, "delta": {"reasoning_content": thinking_text}}],
                                            "provider_response": ev,
                                        })
                                elif dt == "signature_delta" and "signature" in delta:
                                    signature = delta.get("signature") or ""
                                    if signature:
                                        yield sse_data({
                                            "choices": [{
                                                "index": 0,
                                                "delta": {
                                                    "reasoning_details": [{"type": "thinking", "signature": signature}]
                                                },
                                            }],
                                            "provider_response": ev,
                                        })
                                elif dt == "input_json_delta" and idx in tool_states:
                                    partial = delta.get("partial_json", "")
                                    if partial:
                                        if not isinstance(partial, str):
                                            raise TypeError("Expected a string partial_json in Anthropic tool delta")
                                        block = tool_states[idx]
                                        block.fallback_input = None
                                        yield block.chunk(partial, provider_response=ev)
                                elif dt == "tool_use_delta" and idx in tool_states:
                                    block = tool_states[idx]
                                    if block.fallback_input is not None and delta.get("input") is not None:
                                        block.fallback_input = delta["input"]
                                    if not block.name and delta.get("name"):
                                        block.name = delta["name"]
                                        yield block.chunk("", name=block.name, provider_response=ev)
                            elif ev_type == "content_block_stop":
                                completed_block = tool_states.pop(int(ev.get("index", 0)), None)
                                if completed_block is not None:
                                    yield from completed_block.finish(ev)
                            elif ev_type == "message_delta":
                                stop_reason = (ev.get("delta") or {}).get("stop_reason")
                                if stop_reason:
                                    # Compatible peers may omit individual content_block_stop events.
                                    for block in tool_states.values():
                                        yield from block.finish()
                                    tool_states.clear()
                                    fr_map = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop", "tool_use": "tool_calls"}
                                    finish_reason = fr_map.get(stop_reason, stop_reason)
                                    yield sse_data({
                                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                        "provider_response": ev,
                                    })
                        for block in tool_states.values():
                            yield from block.finish()
                        yield from self._usage_chunk(usage)
                        yield from finalize_stream(response=resp)
                return
            except ChatAPIError:
                yield from self._usage_chunk(usage)
                raise
            except _ANTHROPIC_NONCRITICAL_EXCEPTIONS as e:
                yield from self._usage_chunk(usage)
                self._raise_sanitized_provider_failure(e, phase="stream")
        # If native HTTP is explicitly disabled, raise a clear error rather than
        # delegating to legacy paths to avoid recursion and mixed behaviors.
        raise RuntimeError("AnthropicAdapter native HTTP disabled by configuration")

    async def achat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.chat, request, timeout=timeout)

    async def astream(self, request: dict[str, Any], *, timeout: float | None = None) -> AsyncIterator[str]:
        async for item in wrap_sync_stream(self.stream(request, timeout=timeout)):
            yield item

    def normalize_error(self, exc: Exception):  # type: ignore[override]
        """Delegate to the shared bounded error policy."""
        return super().normalize_error(exc)
