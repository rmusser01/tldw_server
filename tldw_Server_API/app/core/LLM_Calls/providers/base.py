"""
Base interfaces and helpers for LLM provider adapters.

Adapters implement a unified ChatProvider interface and are responsible for:
- Auth + base URL resolution
- Request payload shaping (OpenAI-like input)
- Streaming normalization via shared SSE helpers
- Error mapping to Chat*Error types

Adapters should return OpenAI-compatible chat completion JSON for non-streaming
and yield OpenAI-compatible SSE lines for streaming.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from typing import Any, NoReturn

from loguru import logger

from tldw_Server_API.app.core.exceptions import ChatAPIError


def raise_if_in_band_provider_error(
    provider: str,
    value: Any,
    *,
    phase: str,
) -> None:
    """Reject structured HTTP-200 and SSE error envelopes safely."""

    from tldw_Server_API.app.core.exceptions import raise_detached_error
    from tldw_Server_API.app.core.LLM_Calls.error_utils import (
        build_sanitized_chat_error,
        log_provider_failure,
    )
    from tldw_Server_API.app.core.LLM_Calls.provider_results import (
        normalize_provider_stream_error,
    )

    normalized = normalize_provider_stream_error(value)
    if normalized is None:
        return
    error = build_sanitized_chat_error(
        provider,
        status_code=normalized.status_code,
    )
    log_provider_failure(
        provider,
        error,
        phase=phase,
        status_code=normalized.status_code,
    )
    raise_detached_error(error)


class ChatProvider(ABC):
    """Abstract base for LLM chat providers."""

    name: str = "provider"
    async_chat_is_native: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Record usage for every call a provider subclass makes (LLM usage accounting spec §2)."""
        super().__init_subclass__(**kwargs)
        from tldw_Server_API.app.core.LLM_Calls.usage_accounting import instrument_provider_class

        instrument_provider_class(cls)

    def _bind_request_credentials(
        self,
        request: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Consume one authentic runtime capability before payload validation."""

        bound, _credentials = self._bind_request_credentials_with_handle(request)
        return bound

    def _bind_request_credentials_with_handle(
        self,
        request: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], Any | None]:
        """Bind credentials while retaining the handle for scoped transports."""

        from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
            bind_provider_call_credentials,
        )

        bound, credentials = bind_provider_call_credentials(self.name, request, consume=True)
        self._validate_model_inventory(bound, getattr(credentials, "auth_source", None) == "oauth")
        from tldw_Server_API.app.core.LLM_Calls.commercial_model_defaults import apply_commercial_output_default

        apply_commercial_output_default(self.name, bound)
        return bound, credentials

    def _validate_model_inventory(self, request: dict[str, Any], refreshable_oauth: bool = False) -> None:
        """Cover direct adapter callers as well as the ordinary Chat dispatcher."""
        from tldw_Server_API.app.core.LLM_Calls.gateway import (
            _call_policy_after_model_discovery,
            _validate_provider_model_selection,
        )
        from tldw_Server_API.app.core.LLM_Calls.provider_model_inventory import has_model_listing

        if not has_model_listing(self.name):
            return  # local, or a cloud provider with no listing: the provider itself rejects a bad model
        if self.name in {"cohere", "moonshot"}:
            from importlib import import_module

            config = request.get("app_config")
            if not config and request.get("credentials_resolved") is not True:
                module = import_module(f"tldw_Server_API.app.core.LLM_Calls.providers.{self.name}_adapter")
                config = module.load_and_log_configs() or {}
            request["app_config"] = config if isinstance(config, dict) else {}
            section = request["app_config"].get(f"{self.name}_api")
            if section is None and self.name == "cohere":
                section = request["app_config"].get("API", {}).get("cohere", {})
                request["app_config"] = {**request["app_config"], "cohere_api": section}
            section = section or {}
            request["api_key"] = request.get("api_key") or section.get("api_key")
            if request.get("model") is None or (self.name == "cohere" and not request.get("model")):
                request["model"] = section.get("model")
        elif request.get("app_config") is None:
            request["app_config"] = {}
        started_at = time.monotonic()
        _validate_provider_model_selection(self.name, request, refreshable_oauth=refreshable_oauth)
        _call_policy_after_model_discovery(self.name, request, started_at)

    def _raise_sanitized_provider_failure(
        self,
        exc: Exception,
        *,
        phase: str,
        credential_refresh_retry_safe: bool = False,
    ) -> NoReturn:
        """Raise one detached typed error without upstream body, URL, or cause."""

        from tldw_Server_API.app.core.exceptions import raise_detached_error
        from tldw_Server_API.app.core.LLM_Calls.error_utils import (
            build_sanitized_chat_error,
            get_http_status_from_exception,
            log_provider_failure,
        )

        status = get_http_status_from_exception(exc)
        log_provider_failure(self.name, exc, phase=phase, status_code=status)
        error = build_sanitized_chat_error(self.name, status_code=status, upstream=exc)
        if status is not None:
            error.upstream_status_code = status
        if credential_refresh_retry_safe and status == 401:
            error.credential_refresh_retry_safe = True
        raise_detached_error(error)

    def _raise_if_in_band_provider_error(
        self,
        value: Any,
        *,
        phase: str,
    ) -> None:
        """Reject structured HTTP-200 and SSE error envelopes safely."""

        raise_if_in_band_provider_error(self.name, value, phase=phase)

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return provider capability flags and hints.

        Example keys:
        - supports_streaming: bool
        - supports_tools: bool
        - json_mode: bool
        - default_timeout_seconds: int
        - max_output_tokens_default: Optional[int]
        """

    @abstractmethod
    def chat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Non-streaming chat completion (OpenAI-compatible response)."""

    @abstractmethod
    def stream(self, request: dict[str, Any], *, timeout: float | None = None) -> Iterable[str]:
        """Streaming chat completion.

        Yields OpenAI-compatible SSE lines. Callers are responsible for emitting a
        final [DONE] using sse.finalize_stream() to avoid duplicates.
        """

    async def achat(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Async variant; adapters may override for native async paths.

        Native async implementations must also set ``async_chat_is_native`` to
        true. The default raises instead of silently running sync work inline.
        """
        raise NotImplementedError("Async chat not implemented for this provider")

    async def astream(self, request: dict[str, Any], *, timeout: float | None = None) -> AsyncIterator[str]:
        """Async streaming variant; adapters may override for native async paths."""
        raise NotImplementedError("Async stream not implemented for this provider")

    def normalize_error(self, exc: Exception) -> ChatAPIError:
        """Map arbitrary exceptions to project Chat*Error classes.

        Adapters may override for provider-specific error shapes. This default
        provides a conservative mapping for common HTTP exceptions if available,
        falling back to ChatProviderError.
        """
        from tldw_Server_API.app.core.LLM_Calls.error_utils import (
            build_sanitized_chat_error,
            get_http_status_from_exception,
            is_http_status_error,
            log_provider_failure,
            log_provider_failure_metadata,
            privacy_safe_chat_error,
            provider_errors_are_privacy_safe,
        )

        if provider_errors_are_privacy_safe():
            log_provider_failure_metadata(self.name, exc, phase="normalization")
            return privacy_safe_chat_error(self.name, exc)

        if is_http_status_error(exc):
            status = get_http_status_from_exception(exc)
            log_provider_failure(
                self.name,
                exc,
                phase="normalize_http_error",
                status_code=status,
            )
            return build_sanitized_chat_error(self.name, status_code=status, upstream=exc)

        # Fallback
        log_provider_failure(
            self.name,
            exc,
            phase="normalize_generic_error",
        )
        return build_sanitized_chat_error(self.name)


def apply_tool_choice(payload: dict[str, Any], tools: list | None, tool_choice: Any | None) -> None:
    """Safely set tool_choice only when supported.

    - Always honor explicit "none" to disable tools.
    - Apply tool_choice only if provided and tools list is present.
    """
    try:
        if tool_choice == "none":
            payload["tool_choice"] = "none"
        elif tool_choice is not None and tools:
            payload["tool_choice"] = tool_choice
    except Exception as payload_error:
        # Never fail due to helper
        logger.debug(
            "Provider payload helper failed while attaching tool metadata error_type={}",
            type(payload_error).__name__,
        )


class EmbeddingsAdapterUnavailableError(NotImplementedError):
    """Signal that an embedding adapter declined before any provider dispatch."""


class EmbeddingsUpstreamError(Exception):
    """An embeddings upstream refused or returned an unusable reply.

    Deliberately not a ``RuntimeError``: noncritical-exception tuples must not
    swallow it. ``message`` is fixed text and never carries upstream content.
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class EmbeddingsProvider(ABC):
    """Abstract base for embeddings providers.

    Implementations should return OpenAI-compatible embeddings responses or
    a plain list/array of floats when used as a library.
    """

    name: str = "embeddings_provider"
    # False: the adapter has no usable synchronous ``embed`` (the flagged path skips it).
    supports_sync_embed: bool = True

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        """Async entry the endpoint's default path calls; runs ``embed`` in the default executor."""
        return await asyncio.get_running_loop().run_in_executor(None, self.embed, request)

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return provider capability flags and hints.

        Example keys:
        - dimensions_default: Optional[int]
        - max_batch_size: Optional[int]
        - default_timeout_seconds: int
        """

    @abstractmethod
    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """Create embeddings for given input(s).

        Request shape should accept keys similar to OpenAI's API:
        - input: Union[str, List[str]]
        - model: str
        - api_key: Optional[str]
        - user: Optional[str]
        - encoding_format: Optional[str]
        """
