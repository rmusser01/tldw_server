from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatModelNotAvailableError,
    ChatProviderError,
    ChatRateLimitError,
    raise_detached_error,
)

# Transport-exception classification now lives in core/Utils/http_status_extraction.py
# so TTS, Local_LLM and Embeddings can use it without depending on LLM_Calls.
# Re-exported here because 14 modules already import these names from this module.
from tldw_Server_API.app.core.Utils.http_status_extraction import (  # noqa: F401
    get_http_error_text,
    get_http_status_from_exception,
    is_chunked_encoding_error,
    is_http_status_error,
    is_network_error,
)

_ERROR_UTILS_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    json.JSONDecodeError,
    OSError,
    RuntimeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    re.error,
)

_PRIVACY_SAFE_PROVIDER_ERRORS: ContextVar[bool] = ContextVar(
    "privacy_safe_provider_errors",
    default=False,
)


@contextmanager
def provider_error_privacy_scope(enabled: bool) -> Iterator[None]:
    """Temporarily select metadata-only provider error handling for this call."""

    token = _PRIVACY_SAFE_PROVIDER_ERRORS.set(bool(enabled))
    try:
        yield
    finally:
        _PRIVACY_SAFE_PROVIDER_ERRORS.reset(token)


def provider_errors_are_privacy_safe() -> bool:
    """Return whether the current provider call must avoid upstream detail."""

    return _PRIVACY_SAFE_PROVIDER_ERRORS.get()


def _bounded_log_label(value: Any) -> str:
    """Return a bounded label safe for provider-failure metadata."""

    normalized = "".join(
        character
        for character in str(value or "").strip().lower()
        if character.isalnum() or character in ".-_"
    )[:64]
    return normalized or "unknown"


def log_provider_failure(
    provider: Any,
    exc: BaseException,
    *,
    phase: str,
    status_code: int | None = None,
) -> None:
    """Log bounded upstream failure metadata without URLs, bodies, or exception text."""

    if status_code is None and isinstance(exc, Exception):
        try:
            status_code = get_http_status_from_exception(exc)
        except Exception:  # noqa: BLE001 - logging must never replace the provider failure
            status_code = None
    logger.error(
        "{} provider failure phase={} error_type={} upstream_status={}",
        _bounded_log_label(provider),
        _bounded_log_label(phase),
        _bounded_log_label(type(exc).__name__),
        status_code if isinstance(status_code, int) else "unknown",
    )


# Upstream error codes that mean the account's billing quota is spent, not a rate limit.
_SPENT_QUOTA_ERROR_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted"})


def upstream_quota_exhausted(exc: BaseException | None) -> bool:
    """Whether a failed upstream reply says the billing quota is spent (OpenAI ``insufficient_quota``).

    Only the body's ``error.type`` and ``error.code`` are compared with a fixed allowlist, and only
    a bool comes back, so no upstream text is kept. No reply, an unread (streamed) body, or a body
    that is not JSON gives False.
    """

    try:
        body = exc.response.json()
    except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
        return False
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return any(
        isinstance(error.get(key), str) and error.get(key) in _SPENT_QUOTA_ERROR_CODES
        for key in ("type", "code")
    )


def build_sanitized_chat_error(
    provider: str,
    *,
    status_code: int | None = None,
    auth_statuses: tuple[int, ...] = (401, 403),
    rate_limit_statuses: tuple[int, ...] = (429,),
    bad_request_statuses: tuple[int, ...] = (400, 404, 422),
    treat_other_4xx_as_bad_request: bool = True,
    upstream: BaseException | None = None,
) -> ChatAPIError:
    """Build one typed public error without reflecting untrusted upstream text.

    ``upstream`` is the failed upstream call's exception. It is read only to tell a spent
    billing quota from a rate limit (``upstream_quota_exhausted``).
    """

    safe_provider = _bounded_log_label(provider)
    if status_code in auth_statuses:
        return ChatAuthenticationError(
            provider=safe_provider,
            status_code=status_code or 401,
        )
    if status_code in rate_limit_statuses:
        return ChatRateLimitError(
            provider=safe_provider,
            quota_exhausted=upstream_quota_exhausted(upstream),
        )
    if status_code in bad_request_statuses or (
        treat_other_4xx_as_bad_request
        and status_code is not None
        and 400 <= status_code < 500
    ):
        return ChatBadRequestError(provider=safe_provider)
    if status_code is not None and 500 <= status_code < 600:
        return ChatProviderError(provider=safe_provider, status_code=status_code)
    if status_code is None:
        return ChatProviderError(provider=safe_provider)
    return ChatAPIError(provider=safe_provider, status_code=status_code)


def _redact_sensitive_text(text: str) -> str:
    if not text:
        return text
    try:
        text = re.sub(r"(?i)(authorization\s*:\s*bearer)\s+[^\s,;]+", r"\1 [REDACTED]", text)
        text = re.sub(r"(?i)(bearer)\s+[^\s,;]+", r"\1 [REDACTED]", text)
        text = re.sub(r'(?i)("api[_ -]?key"\s*:\s*)"[^"]+"', r'\1"[REDACTED]"', text)
        text = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)([^\s,;]+)", r"\1[REDACTED]", text)
    except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
        return text
    return text


def _safe_http_error_metadata(body_json: Any = None, body_text: str | None = None) -> dict[str, Any]:
    """Build log-safe metadata for upstream error payloads without body content."""
    metadata: dict[str, Any] = {}
    if isinstance(body_json, dict):
        metadata["body_shape"] = "object"
        err_obj = body_json.get("error")
        if isinstance(err_obj, dict):
            for key in ("type", "code", "param", "status"):
                value = err_obj.get(key)
                if isinstance(value, (str, int, float, bool)):
                    metadata[f"error_{key}"] = _redact_sensitive_text(str(value))[:160]
            message = err_obj.get("message")
            if isinstance(message, str):
                metadata["error_message_chars"] = len(message)
        elif isinstance(err_obj, str):
            metadata["error_chars"] = len(err_obj)
        for key in ("type", "code", "param", "status"):
            value = body_json.get(key)
            if isinstance(value, (str, int, float, bool)) and f"error_{key}" not in metadata:
                metadata[f"error_{key}"] = _redact_sensitive_text(str(value))[:160]
        metadata["top_level_key_count"] = len(body_json)
    elif body_json is not None:
        metadata["body_shape"] = type(body_json).__name__
    elif body_text:
        metadata["body_shape"] = "raw_text"
        metadata["raw_body_chars"] = len(body_text)
    return metadata


def log_http_400_body(provider: str, exc: Exception, parsed_body: Any = None, max_chars: int = 2000) -> None:
    try:
        status = get_http_status_from_exception(exc)
    except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
        status = None
    if status != 400:
        return
    body_json = None
    body_text = None
    if parsed_body is not None:
        body_json = parsed_body
    else:
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                body_json = resp.json()
            except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
                body_json = None
    if body_json is not None:
        try:
            body_text = json.dumps(body_json, ensure_ascii=True)
        except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
            body_text = str(body_json)
    else:
        try:
            body_text = get_http_error_text(exc)
        except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
            body_text = None
    if body_json is None and not body_text:
        return
    metadata = _safe_http_error_metadata(body_json, str(body_text) if body_text else None)
    try:
        metadata_text = json.dumps(metadata, ensure_ascii=True, sort_keys=True)
    except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
        metadata_text = "{}"
    if max_chars is not None and len(metadata_text) > max_chars:
        metadata_text = metadata_text[:max_chars] + "...(truncated)"
    logger.warning(f"{provider or 'unknown'}: upstream 400 response metadata: {metadata_text}")


def log_provider_failure_metadata(
    provider: str,
    exc: Exception,
    *,
    phase: str = "request",
) -> None:
    """Log an upstream failure without response or exception text."""

    try:
        status = get_http_status_from_exception(exc)
    except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
        status = None
    logger.error(
        "{} provider {} failed: status={} error_type={}",
        provider or "unknown",
        phase,
        status,
        type(exc).__name__,
    )


def privacy_safe_chat_error(provider: str, exc: Exception) -> ChatAPIError:
    """Return a typed provider error containing no upstream body or exception text."""

    resolved_provider = str(getattr(exc, "provider", None) or provider or "unknown")
    status_code = get_http_status_from_exception(exc)
    if isinstance(exc, ChatModelNotAvailableError):
        return exc  # built from the request's provider and model, never upstream text
    if isinstance(exc, ChatAuthenticationError) or status_code in {401, 403}:
        safe: ChatAPIError = ChatAuthenticationError(
            provider=resolved_provider,
            message="Provider authentication failed.",
        )
        if getattr(exc, "credential_refresh_retry_safe", None) is True:
            safe.credential_refresh_retry_safe = True
    elif isinstance(exc, ChatRateLimitError) or status_code == 429:
        safe = ChatRateLimitError(
            provider=resolved_provider,
            message="Provider rate limit exceeded.",
            quota_exhausted=exc.quota_exhausted if isinstance(exc, ChatRateLimitError) else upstream_quota_exhausted(exc),
        )
    elif isinstance(exc, ChatBadRequestError) or status_code in {400, 404, 422}:
        safe = ChatBadRequestError(
            provider=resolved_provider,
            message="Provider rejected the request.",
        )
    elif isinstance(exc, ChatConfigurationError):
        safe = ChatConfigurationError(
            provider=resolved_provider,
            message="Provider configuration is unavailable.",
            error_code=getattr(exc, "error_code", "provider_configuration_invalid"),
        )
    elif isinstance(exc, ChatProviderError) or (
        status_code is not None and status_code >= 500
    ):
        safe = ChatProviderError(
            provider=resolved_provider,
            message="Provider request failed.",
            status_code=status_code or 502,
        )
    else:
        safe = ChatAPIError(
            provider=resolved_provider,
            message="Provider request failed.",
            status_code=status_code or 500,
        )

    retry_after = getattr(exc, "retry_after", None)
    if retry_after is None:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if isinstance(headers, Mapping):
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
    if retry_after is not None:
        safe.retry_after = retry_after
    return safe


def raise_chat_error_from_http(
    provider: str,
    exc: Exception,
    *,
    auth_statuses: tuple[int, ...] = (401, 403),
    rate_limit_statuses: tuple[int, ...] = (429,),
    bad_request_statuses: tuple[int, ...] = (400, 404, 422),
    treat_other_4xx_as_bad_request: bool = True,
) -> None:
    """Raise a detached, typed error without reflecting upstream response text."""
    status_code = get_http_status_from_exception(exc)
    response = getattr(exc, "response", None)
    parsed_body = None

    if response is not None:
        try:
            parsed_body = response.json()
        except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
            parsed_body = None
        log_http_400_body(provider, exc, parsed_body)
        metadata = _safe_http_error_metadata(parsed_body)
        try:
            metadata_text = json.dumps(metadata, ensure_ascii=True, sort_keys=True)
        except _ERROR_UTILS_NONCRITICAL_EXCEPTIONS:
            metadata_text = "{}"
        logger.error(
            f"{_bounded_log_label(provider)} HTTP error response "
            f"status={status_code if isinstance(status_code, int) else 'unknown'} "
            f"metadata={metadata_text}"
        )
    else:
        log_provider_failure(
            provider,
            exc,
            phase="http_response",
            status_code=status_code,
        )

    raise_detached_error(
        build_sanitized_chat_error(
            provider,
            status_code=status_code,
            auth_statuses=auth_statuses,
            rate_limit_statuses=rate_limit_statuses,
            bad_request_statuses=bad_request_statuses,
            treat_other_4xx_as_bad_request=treat_other_4xx_as_bad_request,
            upstream=exc,
        )
    )


def exception_summary(exc: BaseException) -> dict[str, Any]:
    """Summarize exception metadata without rendering the exception message."""
    summary: dict[str, Any] = {"type": type(exc).__name__}
    for attr in ("status_code", "status", "provider"):
        value = getattr(exc, attr, None)
        if value is not None:
            summary[attr] = value
    response = getattr(exc, "response", None)
    if response is not None:
        status_code = getattr(response, "status_code", None)
        if status_code is None:
            status_code = getattr(response, "status", None)
        if status_code is not None:
            summary["response_status_code"] = status_code
    return summary
