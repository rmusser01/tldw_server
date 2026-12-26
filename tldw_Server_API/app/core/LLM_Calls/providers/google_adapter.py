from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import ChatAPIError, ChatBadRequestError
from tldw_Server_API.app.core.http_client import (
    create_client as _hc_create_client,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import _safe_cast, split_system_message
from tldw_Server_API.app.core.LLM_Calls.cache_intents import (
    apply_billing_prompt_cache_intent,
    attach_cache_intent_metadata,
)
from tldw_Server_API.app.core.LLM_Calls.capability_registry import normalize_payload, validate_payload
from tldw_Server_API.app.core.LLM_Calls.payload_utils import (
    encode_google_model_path,
    merge_extra_body,
    merge_extra_headers,
)
from tldw_Server_API.app.core.LLM_Calls.sse import (
    finalize_stream,
    is_done_line,
    normalize_provider_line,
    sse_data,
    sse_done,
)
from tldw_Server_API.app.core.LLM_Calls.streaming import wrap_sync_stream
from tldw_Server_API.app.core.Utils.coercion import env_bool

from .base import ChatProvider

# Expose a patchable factory for tests; production uses the centralized client
http_client_factory = _hc_create_client

_GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)

try:
    import httpx as _google_httpx  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _google_httpx = None
else:
    _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS = _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS + (
        _google_httpx.HTTPError,
    )


def _stream_debug_enabled(provider: str) -> bool:
    value = (os.getenv("LLM_ADAPTERS_STREAM_DEBUG") or "").strip().lower()
    if not value:
        return False
    if value in {"1", "true", "yes", "on", "all"}:
        return True
    providers = {p.strip() for p in value.split(",") if p.strip()}
    return provider.lower() in providers


def _env_flag(name: str) -> bool:
    """Beta URL/tool flags: off unless explicitly enabled; unrecognised values stay off."""
    return env_bool(name, default=False)


class GoogleAdapter(ChatProvider):
    name = "google"

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_streaming": True,
            "supports_tools": True,
            "supports_json_object": True,
            "default_timeout_seconds": 90,
            "max_output_tokens_default": None,
        }

    def _to_handler_args(self, request: dict[str, Any]) -> dict[str, Any]:
        streaming_raw = request.get("stream")
        if streaming_raw is None:
            streaming_raw = request.get("streaming")
        return {
            "input_data": request.get("messages") or [],
            "model": request.get("model"),
            "api_key": request.get("api_key"),
            "system_message": request.get("system_message"),
            "temp": request.get("temperature"),
            "streaming": streaming_raw,
            "topp": request.get("top_p"),
            "topk": request.get("top_k"),
            "max_output_tokens": request.get("max_tokens"),
            "stop_sequences": request.get("stop"),
            "candidate_count": request.get("n"),
            "response_format": request.get("response_format"),
            "tools": request.get("tools"),
            "custom_prompt_arg": request.get("custom_prompt_arg"),
            "app_config": request.get("app_config"),
        }

    def _apply_config_defaults(self, request: dict[str, Any]) -> dict[str, Any]:
        merged = dict(request)
        cfg = (merged.get("app_config") or {}).get("google_api", {})

        def _annotate_gemini_native_tools(tools_value: Any) -> Any:
            """Add a benign type marker so provider-agnostic validation can pass."""
            if not isinstance(tools_value, list):
                return tools_value
            annotated: list[Any] = []
            for tool in tools_value:
                if not isinstance(tool, dict):
                    annotated.append(tool)
                    continue
                has_native_keys = any(
                    key in tool for key in ("function_declarations", "functionDeclarations")
                )
                tool_type = tool.get("type")
                if (not isinstance(tool_type, str) or not tool_type.strip()) and has_native_keys:
                    tool_copy = dict(tool)
                    tool_copy["type"] = "gemini_native"
                    annotated.append(tool_copy)
                else:
                    annotated.append(tool)
            return annotated
        if merged.get("api_key") is None and cfg.get("api_key") is not None:
            merged["api_key"] = cfg.get("api_key")
        if merged.get("model") is None:
            merged["model"] = cfg.get("model") or "gemini-3.5-flash-lite"
        if merged.get("temperature") is None and cfg.get("temperature") is not None:
            cast_temp = _safe_cast(cfg.get("temperature"), float, None)
            if cast_temp is not None:
                merged["temperature"] = cast_temp
        if merged.get("top_p") is None:
            raw_top_p = cfg.get("top_p", cfg.get("topP"))
            if raw_top_p is not None:
                cast_top_p = _safe_cast(raw_top_p, float, None)
                if cast_top_p is not None:
                    merged["top_p"] = cast_top_p
        if merged.get("top_k") is None:
            raw_top_k = cfg.get("top_k", cfg.get("topK"))
            if raw_top_k is not None:
                cast_top_k = _safe_cast(raw_top_k, int, None)
                if cast_top_k is not None:
                    merged["top_k"] = cast_top_k
        if merged.get("max_tokens") is None:
            raw_max = cfg.get("max_output_tokens", cfg.get("max_tokens"))
            if raw_max is not None:
                cast_max = _safe_cast(raw_max, int, None)
                if cast_max is not None:
                    merged["max_tokens"] = cast_max
        if merged.get("stop") is None and cfg.get("stop_sequences") is not None:
            merged["stop"] = cfg.get("stop_sequences")
        if merged.get("n") is None:
            raw_n = cfg.get("candidate_count", cfg.get("n"))
            if raw_n is not None:
                cast_n = _safe_cast(raw_n, int, None)
                if cast_n is not None:
                    merged["n"] = cast_n
        if merged.get("response_format") is None and cfg.get("response_format") is not None:
            merged["response_format"] = cfg.get("response_format")
        if merged.get("tools") is None and cfg.get("tools") is not None:
            merged["tools"] = cfg.get("tools")
        # Ensure Gemini-native tools (without a type) can pass validation.
        merged["tools"] = _annotate_gemini_native_tools(merged.get("tools"))
        return merged

    def _base_url(self, request: dict[str, Any] | None = None) -> str:
        override = (request or {}).get("base_url")
        if isinstance(override, str) and override.strip():
            return override.strip().rstrip("/")
        try:
            cfg = (request or {}).get("app_config") or {}
            gcfg = cfg.get("google_api") or {}
            base = gcfg.get("api_base_url") or gcfg.get("api_base")
            if isinstance(base, str) and base.strip():
                return base.strip().rstrip("/")
        except _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS:
            pass
        if (request or {}).get("credentials_resolved") is True:
            return "https://generativelanguage.googleapis.com/v1beta"
        return os.getenv("GOOGLE_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")

    def _headers(self, api_key: str | None) -> dict[str, str]:
        # Gemini typically accepts API key via header or query param. Prefer header here.
        h = {"Content-Type": "application/json"}
        if api_key:
            h["x-goog-api-key"] = api_key
        return h

    def _model_path(self, model: Any) -> str:
        """Return one bounded, URL-safe Google model resource tail."""
        try:
            return encode_google_model_path(model)
        except ValueError:
            raise ChatBadRequestError(
                provider=self.name,
                message="Invalid provider model identifier.",
            ) from None

    def _resolve_timeout(self, request: dict[str, Any], fallback: float | None) -> float:
        try:
            cfg = (request.get("app_config") or {}).get("google_api", {})
            t = cfg.get("api_timeout")
            if t is not None:
                try:
                    return float(t)
                except (TypeError, ValueError):
                    pass
        except (AttributeError, TypeError, ValueError):
            pass
        if fallback is not None:
            return float(fallback)
        return float(self.capabilities().get("default_timeout_seconds", 90))

    @staticmethod
    def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        tool_names: dict[str, str] = {}
        allow_image_urls = _env_flag("LLM_ADAPTERS_GEMINI_IMAGE_URLS_BETA")
        allow_audio_urls = _env_flag("LLM_ADAPTERS_GEMINI_AUDIO_URLS_BETA")
        allow_video_urls = _env_flag("LLM_ADAPTERS_GEMINI_VIDEO_URLS_BETA")
        for m in messages:
            role = m.get("role") or "user"
            # Gemini handles system via systemInstruction; skip system messages here.
            if role == "system":
                continue
            tool_call_id = m.get("tool_call_id")
            if role == "tool" and isinstance(tool_call_id, str) and (name := tool_names.get(tool_call_id)):
                output = m.get("content")
                try:
                    result = json.loads(output) if isinstance(output, str) else output
                except ValueError:
                    result = output
                response = result if isinstance(result, dict) else {"output": result}
                response_part = {"functionResponse": {"name": name, "response": response}}
                if contents and "functionResponse" in contents[-1]["parts"][-1]:
                    contents[-1]["parts"].append(response_part)
                else:
                    contents.append({"role": "user", "parts": [response_part]})
                continue
            # Gemini uses "model" instead of "assistant"
            if role == "assistant":
                role = "model"
            elif role not in {"user", "model"}:
                role = "user"
            content = m.get("content")
            parts: list[dict[str, Any]] = []
            if isinstance(content, str):
                parts.append({"text": content})
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text" and "text" in part:
                        parts.append({"text": str(part.get("text", ""))})
                    elif ptype in {"image", "image_url"}:
                        # OpenAI-style image parts: {"type":"image_url","image_url": {"url": "..."}}
                        url_obj = part.get("image_url")
                        u = None
                        if isinstance(url_obj, dict):
                            u = url_obj.get("url")
                        elif isinstance(url_obj, str):
                            u = url_obj
                        if isinstance(u, str) and u:
                            if u.startswith("data:") and ";base64," in u:
                                try:
                                    header, b64 = u.split(",", 1)
                                    mime = header.split(":", 1)[1].split(";", 1)[0] or "application/octet-stream"
                                    parts.append({"inlineData": {"mimeType": mime, "data": b64}})
                                except (AttributeError, IndexError, TypeError, ValueError):
                                    parts.append({"text": "[image: unsupported data URI]"})
                            elif allow_image_urls and (u.startswith("http://") or u.startswith("https://")):
                                parts.append({"fileData": {"mimeType": "image/*", "fileUri": u}})
                            else:
                                parts.append({"text": f"Image: {u}"})
                    elif ptype in {"audio", "audio_url", "input_audio"}:
                        aobj = part.get("audio_url") or part.get("audio")
                        u = None
                        if isinstance(aobj, dict):
                            u = aobj.get("url")
                        elif isinstance(aobj, str):
                            u = aobj
                        if isinstance(u, str) and u:
                            if u.startswith("data:") and ";base64," in u:
                                try:
                                    header, b64 = u.split(",", 1)
                                    mime = header.split(":", 1)[1].split(";", 1)[0] or "audio/*"
                                    parts.append({"inlineData": {"mimeType": mime, "data": b64}})
                                except (AttributeError, IndexError, TypeError, ValueError):
                                    parts.append({"text": "[audio: unsupported data URI]"})
                            elif allow_audio_urls and (u.startswith("http://") or u.startswith("https://")):
                                parts.append({"fileData": {"mimeType": "audio/*", "fileUri": u}})
                            else:
                                parts.append({"text": f"Audio: {u}"})
                    elif ptype in {"video", "video_url", "input_video"}:
                        vobj = part.get("video_url") or part.get("video")
                        u = None
                        if isinstance(vobj, dict):
                            u = vobj.get("url")
                        elif isinstance(vobj, str):
                            u = vobj
                        if isinstance(u, str) and u:
                            if u.startswith("data:") and ";base64," in u:
                                try:
                                    header, b64 = u.split(",", 1)
                                    mime = header.split(":", 1)[1].split(";", 1)[0] or "video/*"
                                    parts.append({"inlineData": {"mimeType": mime, "data": b64}})
                                except (AttributeError, IndexError, TypeError, ValueError):
                                    parts.append({"text": "[video: unsupported data URI]"})
                            elif allow_video_urls and (u.startswith("http://") or u.startswith("https://")):
                                parts.append({"fileData": {"mimeType": "video/*", "fileUri": u}})
                            else:
                                parts.append({"text": f"Video: {u}"})
            if role == "model":
                for call in m.get("tool_calls") or []:
                    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                        continue
                    function = call["function"]
                    name = function.get("name")
                    call_id = call.get("id")
                    if not isinstance(name, str) or not isinstance(call_id, str):
                        continue
                    try:
                        args = json.loads(function.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        args = {}
                    call_part: dict[str, object] = {"functionCall": {"name": name, "args": args if isinstance(args, dict) else {}}}
                    extra = call.get("extra_content")
                    google = extra.get("google") if isinstance(extra, dict) else None
                    signature = google.get("thought_signature") if isinstance(google, dict) else None
                    if isinstance(signature, str) and signature:
                        call_part["thoughtSignature"] = signature
                    parts.append(call_part)
                    tool_names[call_id] = name
            contents.append({"role": role, "parts": parts or [{"text": ""}]})
        return contents

    def _build_payload(self, request: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = request.get("messages") or []
        system_message = request.get("system_message")
        if not system_message:
            system_message, messages = split_system_message(messages)
        payload: dict[str, Any] = {
            "contents": self._to_gemini_contents(messages),
            "generationConfig": {}
        }
        gc = payload["generationConfig"]
        if request.get("temperature") is not None:
            gc["temperature"] = request.get("temperature")
        if request.get("top_p") is not None:
            gc["topP"] = request.get("top_p")
        if request.get("top_k") is not None:
            gc["topK"] = request.get("top_k")
        if request.get("max_tokens") is not None:
            gc["maxOutputTokens"] = request.get("max_tokens")
        # Support multi-candidate responses when n is provided (Gemini expects this in generationConfig)
        if request.get("n") is not None:
            gc["candidateCount"] = request.get("n")
        # Stop sequences belong to generationConfig for the models API
        stop_val = request.get("stop")
        if stop_val is not None:
            if isinstance(stop_val, (list, tuple)):
                gc["stopSequences"] = list(stop_val)
            else:
                gc["stopSequences"] = [stop_val]
        response_format = request.get("response_format")
        if isinstance(response_format, dict):
            rf_type = response_format.get("type")
            if rf_type == "json_object":
                gc["responseMimeType"] = "application/json"
            elif rf_type == "json_schema":
                gc["responseMimeType"] = "application/json"
                schema_spec = response_format.get("json_schema")
                if isinstance(schema_spec, dict) and isinstance(schema_spec.get("schema"), dict):
                    gc["responseJsonSchema"] = schema_spec["schema"]
        # Best-effort system instruction
        if system_message:
            payload["systemInstruction"] = {"parts": [{"text": system_message}]}
        tools = request.get("tools")
        tools_enabled = _env_flag("LLM_ADAPTERS_GEMINI_TOOLS_BETA")

        def _is_openai_tools(value: Any) -> bool:
            if not isinstance(value, list):
                return False
            for item in value:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "function"
                    and isinstance(item.get("function"), dict)
                ):
                    return True
            return False

        openai_tools = _is_openai_tools(tools)
        if tools and openai_tools and not tools_enabled:
            raise ChatBadRequestError(
                provider=self.name,
                message=(
                    "Gemini tools require LLM_ADAPTERS_GEMINI_TOOLS_BETA or passing "
                    "Gemini-native tools via extra_body."
                ),
            )
        # Optional: map OpenAI-style tools to Gemini functionDeclarations behind a flag
        if tools and openai_tools and tools_enabled:
            try:
                fdecls: list[dict[str, Any]] = []
                for t in tools:
                    if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
                        fn = t["function"]
                        name = str(fn.get("name", ""))
                        if not name:
                            continue
                        # Pass OpenAI JSON Schema through as-is; callers can supply Gemini-flavored schema if needed
                        params = fn.get("parameters")
                        fdecl = {"name": name}
                        if params is not None:
                            fdecl["parameters"] = params
                        if fn.get("description"):
                            fdecl["description"] = str(fn.get("description"))
                        fdecls.append(fdecl)
                if fdecls:
                    payload["tools"] = [{"functionDeclarations": fdecls}]
            except _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS:
                # tools mapping is best-effort and optional
                pass
        elif tools and not openai_tools:
            # Assume tools are already Gemini-native; pass through as-is.
            cleaned_tools: Any = tools
            if isinstance(tools, list):
                cleaned_list: list[Any] = []
                for item in tools:
                    if not isinstance(item, dict):
                        cleaned_list.append(item)
                        continue
                    tool_type = str(item.get("type") or "").strip().lower()
                    if tool_type in {"gemini_native", "gemini-native", "gemini"}:
                        item_copy = dict(item)
                        item_copy.pop("type", None)
                        cleaned_list.append(item_copy)
                    else:
                        cleaned_list.append(item)
                cleaned_tools = cleaned_list
            payload["tools"] = cleaned_tools
        return payload

    @staticmethod
    def _normalize_to_openai_shape(data: dict[str, Any]) -> dict[str, Any]:
        try:
            cands = data.get("candidates") or []
            choices: list[dict[str, Any]] = []
            for idx, cand in enumerate(cands):
                content = (cand or {}).get("content") or {}
                parts = content.get("parts") or []
                text_accum = ""
                reasoning_accum = ""
                tool_calls: list[dict[str, Any]] = []
                if parts:
                    tc_idx = 0
                    for p in parts:
                        if not isinstance(p, dict):
                            continue
                        if isinstance(p.get("text"), str):
                            if p.get("thought") is True:
                                reasoning_accum += p.get("text") or ""
                            else:
                                text_accum += p.get("text") or ""
                        elif isinstance(p.get("functionCall"), dict):
                            fc = p["functionCall"]
                            name = str(fc.get("name", ""))
                            args = fc.get("args")
                            try:
                                import json as _json
                                arg_str = _json.dumps(args if args is not None else {})
                            except (TypeError, ValueError):
                                arg_str = "{}"
                            signature = p.get("thoughtSignature")
                            tool_calls.append({
                                "id": f"call_{tc_idx}",
                                "type": "function",
                                "function": {"name": name, "arguments": arg_str},
                                **({"extra_content": {"google": {"thought_signature": signature}}}
                                   if isinstance(signature, str) and signature else {}),
                            })
                            tc_idx += 1
                message: dict[str, Any] = {"role": "assistant", "content": text_accum or None}
                if reasoning_accum:
                    message["reasoning_content"] = reasoning_accum
                if tool_calls:
                    message["tool_calls"] = tool_calls
                finish_reason_raw = cand.get("finishReason")
                finish_map = {"STOP": "stop", "MAX_TOKENS": "length"}
                finish_reason = finish_map.get(str(finish_reason_raw).upper(), finish_reason_raw)
                choices.append({
                    "index": idx,
                    "message": message,
                    "finish_reason": finish_reason,
                })

            return {
                "id": data.get("id") or data.get("responseId"),
                "object": "chat.completion",
                "choices": choices or [{"index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": None}],
                "usage": GoogleAdapter._usage_block(data.get("usageMetadata")),
                "provider_response": data,
            }
        except _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS:
            return data

    @staticmethod
    def _usage_block(usage_src: Any) -> dict[str, Any]:
        """The OpenAI-shaped usage block of one Gemini ``usageMetadata``; the reply's and the stream's (TASK-13952).

        Thinking tokens (``thoughtsTokenCount``) are billed as output and counted apart from the candidates, so they
        are in ``completion_tokens``; tool-use prompt tokens are outside ``promptTokenCount`` and join ``prompt_tokens``.
        Both keep their Gemini name too (the row's ``reasoning_tokens``; the audit JSON). ``total_tokens`` is Gemini's
        ``totalTokenCount``, which sums all four. ``cachedContentTokenCount`` is the cached share of ``prompt_tokens``,
        costed at the cache-read rate (TASK-13936), and ``service_tier`` the tier the call ran on (``flex``, ``priority``).
        """
        src = usage_src if isinstance(usage_src, dict) else {}

        def _count(key: str) -> int | None:
            value = src.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        usage: dict[str, Any] = {
            "prompt_tokens": src.get("promptTokenCount"),
            "completion_tokens": src.get("candidatesTokenCount"),
            "total_tokens": src.get("totalTokenCount"),
        }
        for extra, side in (("thoughtsTokenCount", "completion_tokens"), ("toolUsePromptTokenCount", "prompt_tokens")):
            count = _count(extra)
            if count is not None:
                usage[side] = (_count("promptTokenCount" if side == "prompt_tokens" else "candidatesTokenCount") or 0) + count
                usage[extra] = count
        if _count("cachedContentTokenCount") is not None:
            usage["cachedContentTokenCount"] = src["cachedContentTokenCount"]
        tier = src.get("serviceTier")
        if isinstance(tier, str) and tier.strip():
            usage["service_tier"] = tier.strip().lower().removeprefix("service_tier_")
        return usage

    @staticmethod
    def _usage_chunk(state: dict[str, Any]) -> Iterable[str]:
        """The stream's one usage chunk, from the last ``usageMetadata`` seen: Gemini's counts are cumulative.
        An empty ``usageMetadata`` (every count ``None``) sends none."""
        usage = state.pop("usage", None) or {}
        if any(value is not None for value in usage.values()):
            yield sse_data({"choices": [], "usage": usage})

    @staticmethod
    def _stream_event_deltas(event: Any, state: dict[str, Any] | None = None) -> Iterable[str]:
        if state is None:
            state = {}
        if isinstance(event, list):
            for item in event:
                yield from GoogleAdapter._stream_event_deltas(item, state)
            return
        if not isinstance(event, dict):
            return
        if isinstance(event.get("usageMetadata"), dict):
            state["usage"] = GoogleAdapter._usage_block(event["usageMetadata"])
        cands = event.get("candidates") or []
        tool_index = int(state.get("tool_index", 0))
        for idx, cand in enumerate(cands):
            emitted = False
            content = (cand or {}).get("content") or {}
            parts = content.get("parts") or []
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("text"), str):
                    text = part.get("text") or ""
                    if text:
                        delta_field = "reasoning_content" if part.get("thought") is True else "content"
                        yield sse_data({
                            "choices": [{"delta": {delta_field: text}}],
                            "provider_response": event,
                        })
                        emitted = True
                elif isinstance(part.get("functionCall"), dict):
                    fc = part.get("functionCall") or {}
                    name = str(fc.get("name") or "")
                    args = fc.get("args")
                    try:
                        arg_str = json.dumps(args if args is not None else {})
                    except (TypeError, ValueError):
                        arg_str = "{}"
                    signature = part.get("thoughtSignature")
                    yield sse_data({
                        "choices": [{
                            "index": idx,
                            "delta": {
                                "tool_calls": [{
                                    "index": tool_index,
                                    "id": f"call_{tool_index}",
                                    "type": "function",
                                    "function": {"name": name, "arguments": arg_str},
                                    **({"extra_content": {"google": {"thought_signature": signature}}}
                                       if isinstance(signature, str) and signature else {}),
                                }]
                            },
                        }],
                        "provider_response": event,
                    })
                    tool_index += 1
                    emitted = True
            finish_reason_raw = cand.get("finishReason")
            if finish_reason_raw and not emitted:
                finish_map = {"STOP": "stop", "MAX_TOKENS": "length"}
                finish_reason = finish_map.get(str(finish_reason_raw).upper(), finish_reason_raw)
                yield sse_data({
                    "choices": [{
                        "index": idx,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }],
                    "provider_response": event,
                })
        state["tool_index"] = tool_index

    def normalize_error(self, exc: Exception):  # type: ignore[override]
        """Delegate to the shared bounded error policy."""
        return super().normalize_error(exc)

        from tldw_Server_API.app.core.LLM_Calls.error_utils import (
            get_http_error_text,
            get_http_status_from_exception,
            is_http_status_error,
            log_http_400_body,
        )
        if is_http_status_error(exc):
            from tldw_Server_API.app.core.exceptions import (
                ChatAPIError,
                ChatAuthenticationError,
                ChatBadRequestError,
                ChatProviderError,
                ChatRateLimitError,
            )
            resp = getattr(exc, "response", None)
            status = get_http_status_from_exception(exc)
            body = None
            try:
                body = resp.json()
            except (TypeError, ValueError, json.JSONDecodeError):
                body = None
            log_http_400_body(self.name, exc, body)
            detail = None
            if isinstance(body, dict) and isinstance(body.get("error"), dict):
                err = body["error"]
                msg = (err.get("message") or "").strip()
                st = (err.get("status") or "").strip()
                err.get("code")
                detail = (f"{st} {msg}" if st else msg) or str(exc)
            else:
                detail = get_http_error_text(exc)
            if status in (400, 404, 422):
                return ChatBadRequestError(provider=self.name, message=str(detail))
            if status in (401, 403):
                return ChatAuthenticationError(provider=self.name, message=str(detail))
            if status == 429:
                return ChatRateLimitError(provider=self.name, message=str(detail))
            if status and 500 <= status < 600:
                return ChatProviderError(provider=self.name, message=str(detail), status_code=status)
            return ChatAPIError(provider=self.name, message=str(detail), status_code=status or 500)
        return super().normalize_error(exc)

    def chat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request = self._bind_request_credentials(request)
        request = normalize_payload(self.name, request or {})
        request = self._apply_config_defaults(request)
        request = validate_payload(self.name, request)
        api_key = request.get("api_key")
        model = request.get("model")
        if not api_key:
            from tldw_Server_API.app.core.exceptions import ChatConfigurationError
            raise ChatConfigurationError(provider=self.name, message="Google API Key required.")
        url = f"{self._base_url(request)}/models/{self._model_path(model)}:generateContent"
        headers = self._headers(api_key)
        payload = self._build_payload(request)
        payload, cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
        payload = merge_extra_body(payload, request, deep_merge_keys=("generationConfig",))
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
        except _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS as e:
            self._raise_sanitized_provider_failure(e, phase="chat")

    def stream(self, request: dict[str, Any], *, timeout: float | None = None) -> Iterable[str]:
        request = self._bind_request_credentials(request)
        request = normalize_payload(self.name, request or {})
        request = self._apply_config_defaults(request)
        request = validate_payload(self.name, request)
        api_key = request.get("api_key")
        model = request.get("model")
        if not api_key:
            from tldw_Server_API.app.core.exceptions import ChatConfigurationError
            raise ChatConfigurationError(provider=self.name, message="Google API Key required.")
        url = (
            f"{self._base_url(request)}/models/"
            f"{self._model_path(model)}:streamGenerateContent?alt=sse"
        )
        headers = self._headers(api_key)
        payload = self._build_payload(request)
        payload, _cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
        payload = merge_extra_body(payload, request, deep_merge_keys=("generationConfig",))
        headers = merge_extra_headers(headers, request)
        tool_state: dict[str, Any] = {"tool_index": 0}  # the next tool-call index and the last usage block
        try:
            resolved_timeout = self._resolve_timeout(request, timeout)
            with http_client_factory(timeout=resolved_timeout) as client:
                with client.stream("POST", url, headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    debug_stream = _stream_debug_enabled(self.name)
                    buffer = ""
                    # Own loop (TASK-13373): translates Gemini events and JSON arrays into
                    # OpenAI deltas; the shared SSE helpers only pass lines through.
                    for raw in resp.iter_lines():
                        if not raw:
                            continue
                        if debug_stream:
                            logger.debug("{} stream chunk received", self.name)
                        try:
                            line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
                        except (TypeError, UnicodeDecodeError, ValueError):
                            line = str(raw)
                        self._raise_if_in_band_provider_error(
                            line,
                            phase="stream_response",
                        )
                        if is_done_line(line):
                            # A proxy's [DONE] ends the stream: the usage chunk, then [DONE], once (TASK-13952).
                            yield from self._usage_chunk(tool_state)
                            yield sse_done()
                            return
                        stripped = line.strip()
                        if stripped.startswith("data:"):
                            payload_text = stripped[len("data:"):].strip()
                            try:
                                event = json.loads(payload_text)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                normalized = normalize_provider_line(line)
                                if normalized is not None:
                                    yield normalized
                                continue
                            for delta in self._stream_event_deltas(event, tool_state):
                                yield delta
                            continue
                        if stripped and (stripped.startswith("{") or stripped.startswith("[")):
                            buffer += stripped
                            try:
                                event = json.loads(buffer)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                continue
                            buffer = ""
                            yielded = False
                            for delta in self._stream_event_deltas(event, tool_state):
                                yielded = True
                                yield delta
                            if yielded:
                                continue
                        normalized = normalize_provider_line(line)
                        if normalized is not None:
                            yield normalized
                    # Gemini sends no [DONE]: the usage chunk goes out here, before finalize_stream's (TASK-13952).
                    yield from self._usage_chunk(tool_state)
                    yield from finalize_stream(response=resp)
            return
        except ChatAPIError:
            # An in-band error event mid-way: the usage seen so far goes out first, so the stream is recorded from
            # it, thinking tokens included (TASK-13952).
            yield from self._usage_chunk(tool_state)
            raise
        except _GOOGLE_ADAPTER_RUNTIME_EXCEPTIONS as e:
            yield from self._usage_chunk(tool_state)  # a transport error mid-way: likewise
            self._raise_sanitized_provider_failure(e, phase="stream")

    async def achat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.chat, request, timeout=timeout)

    async def astream(self, request: dict[str, Any], *, timeout: float | None = None) -> AsyncIterator[str]:
        async for item in wrap_sync_stream(self.stream(request, timeout=timeout)):
            yield item
