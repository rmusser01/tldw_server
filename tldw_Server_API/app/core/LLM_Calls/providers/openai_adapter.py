from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator, Iterable
from typing import Any
from urllib.parse import urlparse

try:
    import httpx
except ImportError:  # pragma: no cover - optional for static analysis
    httpx = None

from tldw_Server_API.app.core.http_client import (
    RetryPolicy,
)
from tldw_Server_API.app.core.http_client import (
    create_client as _hc_create_client,
)
from tldw_Server_API.app.core.http_client import (
    fetch as _hc_fetch,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import _safe_cast
from tldw_Server_API.app.core.LLM_Calls.cache_intents import (
    apply_billing_prompt_cache_intent,
    attach_cache_intent_metadata,
)
from tldw_Server_API.app.core.LLM_Calls.capability_registry import (
    ProviderCallPolicy,
    normalize_payload,
    validate_payload,
)
from tldw_Server_API.app.core.LLM_Calls.openai_credentials import (
    openai_credential_headers,
)
from tldw_Server_API.app.core.LLM_Calls.payload_utils import (
    build_openai_chat_payload,
    merge_extra_body,
    merge_extra_headers,
)
from tldw_Server_API.app.core.LLM_Calls.streaming import (
    iter_sse_lines_raising,
    wrap_sync_stream,
)

from .base import ChatProvider

# Expose a patchable factory for tests; production uses the centralized client
http_client_factory = _hc_create_client

_OPENAI_HTTP_EXCEPTIONS: tuple[type[BaseException], ...] = ()
if httpx is not None:
    _OPENAI_HTTP_EXCEPTIONS = (httpx.HTTPError,)

_OPENAI_ADAPTER_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeError,
    ValueError,
) + _OPENAI_HTTP_EXCEPTIONS

# Reuse the existing, stable implementation to ensure behavior parity during migration
# Do not import legacy handler at module import time to keep tests patchable.
# Resolve the function from the module at call time so monkeypatching
# tldw_Server_API.app.core.LLM_Calls.chat_calls.chat_with_openai works.


class OpenAIAdapter(ChatProvider):
    name = "openai"
    http_fetcher = staticmethod(_hc_fetch)

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_streaming": True,
            "supports_tools": True,
            "supports_json_object": True,
            "default_timeout_seconds": 90,
            "max_output_tokens_default": 4096,
        }

    def _apply_config_defaults(self, request: dict[str, Any]) -> dict[str, Any]:
        cfg = (request or {}).get("app_config") or {}
        oa = cfg.get("openai_api") or {}
        numeric_casts = {
            "temperature": float,
            "top_p": float,
            "max_tokens": int,
            "max_completion_tokens": int,
            "n": int,
            "seed": int,
            "presence_penalty": float,
            "frequency_penalty": float,
        }
        for key in (
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "n",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "response_format",
            "stop",
        ):
            if key == "max_completion_tokens" and request.get("max_tokens") is not None:
                continue
            if key == "max_tokens" and request.get("max_completion_tokens") is not None:
                continue
            if request.get(key) is None and oa.get(key) is not None:
                value = oa.get(key)
                caster = numeric_casts.get(key)
                if caster is not None:
                    value = _safe_cast(value, caster, None)
                    if value is None:
                        continue
                request[key] = value
        return request

    def _to_handler_args(self, request: dict[str, Any]) -> dict[str, Any]:
        """Translate OpenAI-like request dict to chat_with_openai kwargs."""
        messages = request.get("messages") or []
        model = request.get("model")
        api_key = request.get("api_key")
        system_message = request.get("system_message")
        temperature = request.get("temperature")
        top_p = request.get("top_p")
        # Preserve None to allow legacy default-from-config behavior
        streaming_raw = request.get("stream")
        if streaming_raw is None:
            streaming_raw = request.get("streaming")

        args: dict[str, Any] = {
            "input_data": messages,
            "model": model,
            "api_key": api_key,
            "system_message": system_message,
            "temp": temperature,
            "maxp": top_p,
            "streaming": streaming_raw,
            "frequency_penalty": request.get("frequency_penalty"),
            "logit_bias": request.get("logit_bias"),
            "logprobs": request.get("logprobs"),
            "top_logprobs": request.get("top_logprobs"),
            "max_tokens": request.get("max_tokens"),
            "n": request.get("n"),
            "presence_penalty": request.get("presence_penalty"),
            "response_format": request.get("response_format"),
            "seed": request.get("seed"),
            "stop": request.get("stop"),
            "tools": request.get("tools"),
            "tool_choice": request.get("tool_choice"),
            "user": request.get("user"),
            "custom_prompt_arg": request.get("custom_prompt_arg"),
            "app_config": request.get("app_config"),
        }
        return args

    def _use_native_http(self) -> bool:
        # Always use native HTTP for OpenAI adapter unless explicitly disabled
        v = (os.getenv("LLM_ADAPTERS_NATIVE_HTTP_OPENAI") or "").lower()
        return v not in {"0", "false", "no", "off"}

    @staticmethod
    def _is_o_series_reasoning_model(model: Any) -> bool:
        if not isinstance(model, str):
            return False
        lowered = model.strip().lower()
        return lowered in {"o1", "o3"} or lowered.startswith(("o1-", "o3-", "o4-"))

    @staticmethod
    def _is_gpt5_chat_model(model: Any) -> bool:
        if not isinstance(model, str):
            return False
        lowered = model.strip().lower()
        return lowered == "gpt-5-chat-latest" or lowered.startswith("gpt-5-chat-")

    @staticmethod
    def _is_gpt5_model(model: Any) -> bool:
        return (
            isinstance(model, str)
            and model.strip().lower().startswith("gpt-5")
            and not OpenAIAdapter._is_gpt5_chat_model(model)
        )

    @staticmethod
    def _is_gpt5_1_or_later_model(model: Any) -> bool:
        if not isinstance(model, str):
            return False
        return bool(re.match(r"^gpt-5\.[1-9]", model.strip().lower()))

    def _normalize_openai_model_payload(
        self,
        payload: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        from tldw_Server_API.app.core.LLM_Calls.commercial_model_defaults import is_bundled_model_endpoint

        model = payload.get("model")
        bundled = model == "gpt-6-luna" and is_bundled_model_endpoint(
            self.name, model, self._resolve_base_url(request)
        )
        is_o_series = self._is_o_series_reasoning_model(model)
        is_gpt5_chat = self._is_gpt5_chat_model(model)
        is_gpt5 = self._is_gpt5_model(model)
        is_gpt5_1_plus = is_gpt5 and self._is_gpt5_1_or_later_model(model)
        supports_reasoning_effort = bundled or is_o_series or is_gpt5

        if bundled or is_o_series or is_gpt5 or is_gpt5_chat:
            if "max_tokens" in payload and "max_completion_tokens" not in payload:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
            else:
                payload.pop("max_tokens", None)

        extra_body = request.get("extra_body")
        extra_dict = extra_body if isinstance(extra_body, dict) else {}
        if not supports_reasoning_effort:
            payload.pop("reasoning_effort", None)
        elif bundled and payload.get("reasoning_effort") is None and "reasoning_effort" not in extra_dict:
            payload["reasoning_effort"] = "none"

        if is_o_series:
            for key in ("temperature", "top_p", "logprobs", "top_logprobs"):
                payload.pop(key, None)
        elif is_gpt5:
            payload.pop("top_p", None)
            effective_effort = payload.get("reasoning_effort")
            if effective_effort is None:
                effective_effort = extra_dict.get("reasoning_effort")
            reasoning_active = (
                effective_effort not in (None, "none")
                if is_gpt5_1_plus
                else effective_effort != "none"
            )
            if reasoning_active:
                if payload.get("temperature") != 1.0:
                    payload.pop("temperature", None)
                for key in ("logprobs", "top_logprobs"):
                    payload.pop(key, None)
        elif bundled and payload.get("reasoning_effort") not in (None, "none"):
            for key in ("temperature", "top_p", "logprobs", "top_logprobs"):
                payload.pop(key, None)
        return payload

    def _build_openai_payload(self, request: dict[str, Any]) -> dict[str, Any]:
        payload = build_openai_chat_payload(request)
        return self._normalize_openai_model_payload(payload, request)

    def _finalize_openai_payload(self, payload: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        payload = merge_extra_body(payload, request)
        return self._normalize_openai_model_payload(payload, request)

    def _openai_base_url(self) -> str:
        import os
        # Match legacy resolution precedence used by chat_calls._resolve_openai_api_base
        env_api_base = (
            os.getenv("OPENAI_API_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("MOCK_OPENAI_BASE_URL")
        )
        return env_api_base or "https://api.openai.com/v1"

    def _resolve_base_url(self, request: dict[str, Any]) -> str:
        """Resolve API base URL: app_config.openai_api.api_base_url -> env -> default."""
        override = (request or {}).get("base_url")
        if isinstance(override, str) and override.strip():
            return override.strip()
        try:
            cfg = (request or {}).get("app_config") or {}
            oa = cfg.get("openai_api") or {}
            base = oa.get("api_base_url") or oa.get("api_base") or oa.get("base_url")
            if isinstance(base, str) and base.strip():
                return base.strip()
        except (AttributeError, LookupError, TypeError):
            pass
        if request.get("credentials_resolved") is True:
            return "https://api.openai.com/v1"
        return self._openai_base_url()

    def _resolve_timeout(self, request: dict[str, Any], fallback: float | None) -> float:
        try:
            cfg = (request or {}).get("app_config") or {}
            oa = cfg.get("openai_api") or {}
            t = oa.get("api_timeout")
            if t is not None:
                try:
                    return float(t)
                except (TypeError, ValueError):
                    pass
        except (AttributeError, LookupError, TypeError):
            pass
        if fallback is not None:
            return float(fallback)
        return float(self.capabilities().get("default_timeout_seconds", 60))

    def _strict_call_policy(self, request: dict[str, Any]) -> ProviderCallPolicy | None:
        policy = request.get("call_policy")
        if (
            isinstance(policy, ProviderCallPolicy)
            and policy.maximum_timeout_seconds is not None
            and policy.required_endpoint_scope is not None
        ):
            return policy
        return None

    def _openai_headers(
        self,
        api_key: str | None,
        request: dict[str, Any],
    ) -> dict[str, str]:
        return openai_credential_headers(
            api_key,
            request.get("app_config"),
            provider=self.name,
        )

    def chat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        request = self._bind_request_credentials(request)
        request = normalize_payload(self.name, request or {})
        request = self._apply_config_defaults(request)
        request = validate_payload(self.name, request)
        if self._use_native_http():
            api_key = request.get("api_key")
            payload = self._build_openai_payload(request)
            payload["stream"] = False
            url = f"{self._resolve_base_url(request).rstrip('/')}/chat/completions"
            payload, cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
            payload = self._finalize_openai_payload(payload, request)
            headers = merge_extra_headers(self._openai_headers(api_key, request), request)
            try:
                resolved_timeout = self._resolve_timeout(request, timeout)
                strict_policy = self._strict_call_policy(request)
                if strict_policy is not None:
                    scope = strict_policy.required_endpoint_scope
                    if scope is None or not scope.matches(url):
                        raise ValueError("Configured endpoint scope mismatch")
                    resolved_timeout = min(
                        resolved_timeout,
                        float(strict_policy.maximum_timeout_seconds),
                    )
                    resp = self.http_fetcher(
                        method="POST",
                        url=url,
                        headers=headers,
                        json=payload,
                        timeout=resolved_timeout,
                        allow_redirects=True,
                        retry=RetryPolicy(attempts=1),
                        configured_endpoint=scope,
                        sensitive_observability=True,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    self._raise_if_in_band_provider_error(data, phase="chat_response")
                    return attach_cache_intent_metadata(data, cache_intent_diagnostic)
                with http_client_factory(timeout=resolved_timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    self._raise_if_in_band_provider_error(data, phase="chat_response")
                    return attach_cache_intent_metadata(data, cache_intent_diagnostic)
            except _OPENAI_ADAPTER_NONCRITICAL_EXCEPTIONS as e:
                self._raise_sanitized_provider_failure(e, phase="chat")

        # If disabled explicitly, raise clear error rather than falling back
        raise RuntimeError("OpenAIAdapter native HTTP disabled by configuration")

    def stream(self, request: dict[str, Any], *, timeout: float | None = None) -> Iterable[str]:
        request = self._bind_request_credentials(request)
        request = normalize_payload(self.name, request or {})
        request = self._apply_config_defaults(request)
        request = validate_payload(self.name, request)
        if self._use_native_http():
            api_key = request.get("api_key")
            payload = self._build_openai_payload(request)
            payload["stream"] = True
            url = f"{self._resolve_base_url(request).rstrip('/')}/chat/completions"
            payload, _cache_intent_diagnostic = apply_billing_prompt_cache_intent(self.name, payload, request)
            payload = self._finalize_openai_payload(payload, request)
            headers = merge_extra_headers(self._openai_headers(api_key, request), request)
            try:
                # Inside the try: a malformed base URL (``http://[::1``) fails as a sanitized provider error.
                host = urlparse(url).hostname or ""
                if host == "api.openai.com" or host.endswith(".api.openai.com"):
                    # OpenAI sends a stream's usage only when asked: a last chunk with empty choices, which the
                    # usage record reads (TASK-13951). OpenAI's data-residency hosts (eu.api.openai.com, ...) are
                    # asked too. The caller's own stream_options win. Another server behind this provider is not
                    # asked, as it may reject the field.
                    caller_options = payload.get("stream_options")
                    payload["stream_options"] = {
                        "include_usage": True,
                        **(caller_options if isinstance(caller_options, dict) else {}),
                    }
                resolved_timeout = self._resolve_timeout(request, timeout)
                with http_client_factory(timeout=resolved_timeout) as client:
                    with client.stream("POST", url, headers=headers, json=payload) as resp:
                        resp.raise_for_status()
                        yield from iter_sse_lines_raising(resp, provider=self.name)
                return
            except _OPENAI_ADAPTER_NONCRITICAL_EXCEPTIONS as e:
                self._raise_sanitized_provider_failure(
                    e,
                    phase="stream",
                    credential_refresh_retry_safe=True,
                )

        # If disabled explicitly, raise clear error rather than falling back
        raise RuntimeError("OpenAIAdapter native HTTP disabled by configuration")

    async def achat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.chat, request, timeout=timeout)

    async def astream(self, request: dict[str, Any], *, timeout: float | None = None) -> AsyncIterator[str]:
        async for item in wrap_sync_stream(self.stream(request, timeout=timeout)):
            yield item

    def normalize_error(self, exc: Exception):  # type: ignore[override]
        """Delegate to the shared bounded error policy."""
        return super().normalize_error(exc)
