from __future__ import annotations

"""
Centralized HTTP client factories and helpers with safe defaults.

Implements:
- Client factories (sync/async) with HTTP/2 by default and trust_env=False
- Egress policy enforcement for original URL, redirects, and proxies
- Retry policy with decorrelated jitter and Retry-After handling
- JSON helpers with content-type validation and max_bytes guard
- Streaming helpers: bytes and SSE, with retry handling for SSE disconnects
- Download helpers with atomic rename and optional checksum/length validation
- Structured logging and metrics hooks; optional trace header injection
"""

import asyncio  # noqa: E402
import contextvars  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import ssl  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zlib
from collections.abc import (  # noqa: E402
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import (  # noqa: E402
    AbstractContextManager,
    AsyncExitStack,
    ExitStack,
    asynccontextmanager,
    contextmanager,
    nullcontext,
    suppress,
)
from copy import copy
from dataclasses import dataclass  # noqa: E402
from functools import partial, wraps
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, Protocol, TypedDict, TypeVar, Unpack, overload
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit  # noqa: E402

from loguru import logger  # noqa: E402

# Retry delay computation and HTTP retriability classification moved to
# core/Utils/backoff.py so they are reusable and so this module shrinks. Bound to the
# original private names: tests monkeypatch the delay helpers, and the call sites
# below resolve all of them as module globals.
from tldw_Server_API.app.core.Utils.backoff import (  # noqa: E402,F401
    classify_http_retry as _should_retry,
)
from tldw_Server_API.app.core.Utils.backoff import (
    decorrelated_jitter_delay as _decorrelated_jitter_sleep,
)
from tldw_Server_API.app.core.Utils.backoff import (
    is_dns_resolution_error as _is_dns_resolution_error,
)
from tldw_Server_API.app.core.Utils.backoff import (
    parse_retry_after_seconds as _parse_retry_after_delay_seconds,
)
from tldw_Server_API.app.core.Utils.download_integrity import DownloadTransfer, strong_etag

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency
    httpx = None  # type: ignore

try:
    import aiohttp
except ImportError:  # pragma: no cover - optional dependency
    aiohttp = None  # type: ignore

if sys.version_info >= (3, 11):
    from asyncio import timeout as _stream_timeout
else:  # pragma: no cover - Python 3.10 compatibility
    from async_timeout import timeout as _legacy_stream_timeout

    _stream_timeout = _legacy_stream_timeout

try:  # Optional OpenTelemetry traceparent injection
    from opentelemetry import trace as _otel_trace

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OTEL_AVAILABLE = False
    _otel_trace = None  # type: ignore

try:  # Optional OpenTelemetry HTTP auto-instrumentation suppression
    from opentelemetry import context as _otel_context
except ImportError:  # pragma: no cover
    _otel_context = None  # type: ignore

_OTEL_HTTP_SUPPRESSION_KEY = getattr(
    _otel_context,
    "_SUPPRESS_HTTP_INSTRUMENTATION_KEY",
    None,
)

_StreamItem = TypeVar("_StreamItem")
_Client = TypeVar("_Client")
_Result = TypeVar("_Result")
_Params = ParamSpec("_Params")

try:  # Optional public OpenTelemetry suppression helper
    from opentelemetry.instrumentation.utils import (
        suppress_http_instrumentation as _suppress_http_instrumentation,
    )
except ImportError:  # pragma: no cover - optional dependency
    _suppress_http_instrumentation = nullcontext

from tldw_Server_API.app.core.exceptions import (  # noqa: E402
    DownloadError,
    DownloadQuotaError,
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    ResponseTooLargeError,
    RetryExhaustedError,
    StreamingProtocolError,
    raise_detached_error,
)
from tldw_Server_API.app.core.Logging.stt_observability_context import (
    OPAQUE_STT_ENDPOINT_ID as _OPAQUE_STT_ENDPOINT_ID,
)
from tldw_Server_API.app.core.Logging.stt_observability_context import (
    get_opaque_stt_endpoint_id,
)
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Utils.egress import ConfiguredEndpointScope  # noqa: E402


class _TerminalHTTPStatusError(Exception):
    """Carry an already-classified terminal HTTP status past transport retry logic."""

    def __init__(self, status_code: int) -> None:
        self.status_code = int(status_code)
        super().__init__(f"HTTP {self.status_code}")


def _terminal_status_network_error(error: _TerminalHTTPStatusError) -> NetworkError:
    """Return a detached-safe error without propagating an invalid HTTP status."""
    status_code = error.status_code if 100 <= error.status_code <= 599 else None
    return NetworkError(str(error), status_code=status_code)


class _ResponseConsumerFailure(Exception):
    """Keep local validation and disk failures out of the transport retry classifier."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        super().__init__(type(error).__name__)


ResponseConsumer = Callable[["AsyncResponseLike"], Awaitable[None]]


class _AsyncResponseOptions(TypedDict, total=False):
    """Body handling options shared by the async transports and HEAD fallbacks."""

    max_response_bytes: int | None
    on_response_chunk: Callable[[int], None] | None
    consume_response: ResponseConsumer | None


def _response_options(
    limit: int | None,
    on_chunk: Callable[[int], None] | None,
    consume: ResponseConsumer | None,
) -> _AsyncResponseOptions:
    """Forward only configured hooks so older transports can omit them."""
    options: _AsyncResponseOptions = {"max_response_bytes": limit}
    if on_chunk is not None:
        options["on_response_chunk"] = on_chunk
    if consume is not None:
        options["consume_response"] = consume
    return options


ResponseHeadersCallback = Callable[[int, Mapping[str, str]], Awaitable[None] | None]
NativeReadyCallback = Callable[[], Awaitable[None]]

_HTTPCLIENT_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    ConnectionError,
    DownloadError,
    EgressPolicyError,
    JSONDecodeError,
    NetworkError,
    RetryExhaustedError,
    StreamingProtocolError,
    TimeoutError,
    OSError,
    RuntimeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
)
_HTTPX_REQUEST_EXCEPTIONS: tuple[type[BaseException], ...] = ()
if httpx is not None:
    _HTTPX_REQUEST_EXCEPTIONS = tuple(
        cls
        for cls in (
            getattr(httpx, "HTTPError", None),
            getattr(httpx, "TransportError", None),
            getattr(httpx, "TimeoutException", None),
        )
        if isinstance(cls, type)
    )
_AIOHTTP_REQUEST_EXCEPTIONS: tuple[type[BaseException], ...] = ()
if aiohttp is not None:
    _AIOHTTP_REQUEST_EXCEPTIONS = tuple(
        cls
        for cls in (getattr(aiohttp, "ClientError", None),)
        if isinstance(cls, type)
    )
_HTTPCLIENT_REQUEST_EXCEPTIONS = (
    _HTTPCLIENT_NONCRITICAL_EXCEPTIONS
    + _HTTPX_REQUEST_EXCEPTIONS
    + _AIOHTTP_REQUEST_EXCEPTIONS
)
_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS = (
    NetworkError,
    OSError,
) + _HTTPX_REQUEST_EXCEPTIONS + _AIOHTTP_REQUEST_EXCEPTIONS

try:
    # Python 3.8+/backport safe import
    from importlib import metadata as _importlib_metadata
except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:  # pragma: no cover
    _importlib_metadata = None  # type: ignore


def _resolve_httpx():
    """Return the current `httpx` module, honoring test stubs in sys.modules.

    Falls back to the module imported at file import time if dynamic import fails.
    """
    try:
        import importlib
        return importlib.import_module("httpx")
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return httpx


def _resolve_curl_session():
    """Return curl_cffi Session class if available, otherwise None."""
    try:
        import importlib
        mod = importlib.import_module("curl_cffi.requests")
        return getattr(mod, "Session", None)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None


# --------------------------------------------------------------------------------------
# Defaults & env config
# --------------------------------------------------------------------------------------

DEFAULT_CONNECT_TIMEOUT = float(os.getenv("HTTP_CONNECT_TIMEOUT", "5"))
DEFAULT_READ_TIMEOUT = float(os.getenv("HTTP_READ_TIMEOUT", "30"))
DEFAULT_WRITE_TIMEOUT = float(os.getenv("HTTP_WRITE_TIMEOUT", "30"))
DEFAULT_POOL_TIMEOUT = float(os.getenv("HTTP_POOL_TIMEOUT", "30"))
DEFAULT_ATTEMPTS = int(os.getenv("HTTP_RETRY_ATTEMPTS", "3"))
DEFAULT_BACKOFF_BASE_MS = int(os.getenv("HTTP_BACKOFF_BASE_MS", "250"))
DEFAULT_BACKOFF_CAP_S = int(os.getenv("HTTP_BACKOFF_CAP_S", "30"))
DEFAULT_MAX_REDIRECTS = int(os.getenv("HTTP_MAX_REDIRECTS", "5"))
DEFAULT_TRUST_ENV = is_truthy(os.getenv("HTTP_TRUST_ENV", "false"))
DEFAULT_USER_AGENT = os.getenv("HTTP_DEFAULT_USER_AGENT", "tldw_server httpx")
PROXY_ALLOWLIST = {h.strip().lower() for h in (os.getenv("PROXY_ALLOWLIST", "").split(",")) if h.strip()}
ENFORCE_TLS_MIN = is_truthy(os.getenv("HTTP_ENFORCE_TLS_MIN") or os.getenv("TLS_ENFORCE_MIN_VERSION") or "false")
TLS_MIN_VERSION = (os.getenv("HTTP_TLS_MIN_VERSION") or os.getenv("TLS_MIN_VERSION") or "1.2").strip()
_SENSITIVE_OBSERVABILITY_URL = "https://sensitive-endpoint.invalid"
_SENSITIVE_HTTP_LOG_CONTEXT = contextvars.ContextVar(
    "tldw_sensitive_http_log_context",
    default=False,
)


def _effective_sensitive_observability(explicit: bool = False) -> bool:
    """Honor an active sensitive scope even when a call site omits the flag."""
    return bool(explicit or _SENSITIVE_HTTP_LOG_CONTEXT.get())


class _SensitiveHTTPLogFilter(logging.Filter):
    """Suppress third-party URL logs only in a sensitive request context."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not _SENSITIVE_HTTP_LOG_CONTEXT.get():
            return True
        return not record.name.startswith(("httpx", "httpcore", "aiohttp"))


_SENSITIVE_HTTP_LOG_FILTER = _SensitiveHTTPLogFilter()


def _install_sensitive_http_log_filter() -> None:
    """Install the context-aware filter on active stdlib logging handlers."""
    loggers = [
        logging.getLogger(),
        logging.getLogger("httpx"),
        logging.getLogger("httpcore"),
        logging.getLogger("aiohttp"),
    ]
    for name, candidate in list(logging.Logger.manager.loggerDict.items()):
        if isinstance(candidate, logging.Logger) and name.startswith(
            ("httpx", "httpcore", "aiohttp")
        ):
            loggers.append(candidate)
    for log in loggers:
        if _SENSITIVE_HTTP_LOG_FILTER not in log.filters:
            log.addFilter(_SENSITIVE_HTTP_LOG_FILTER)
        for handler in log.handlers:
            if _SENSITIVE_HTTP_LOG_FILTER not in handler.filters:
                handler.addFilter(_SENSITIVE_HTTP_LOG_FILTER)


@contextmanager
def _suppress_otel_http_auto_instrumentation() -> Iterator[None]:
    """Suppress standard OTel HTTP client spans in the current request context."""
    if _otel_context is None or _OTEL_HTTP_SUPPRESSION_KEY is None:
        yield
        return
    token = _otel_context.attach(
        _otel_context.set_value(_OTEL_HTTP_SUPPRESSION_KEY, True)
    )
    try:
        yield
    finally:
        _otel_context.detach(token)


@contextmanager
def sensitive_http_observability_context() -> Iterator[None]:
    """Suppress transport URL logs and HTTP auto-instrumentation in this context."""
    _install_sensitive_http_log_filter()
    token = _SENSITIVE_HTTP_LOG_CONTEXT.set(True)
    try:
        with _suppress_otel_http_auto_instrumentation():
            yield
    finally:
        _SENSITIVE_HTTP_LOG_CONTEXT.reset(token)


def _with_sensitive_http_log_context(
    function: Callable[_Params, _Result],
) -> Callable[_Params, _Result]:
    """Activate sensitive logging before any request validation runs."""
    @wraps(function)
    def wrapped(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        if kwargs.get("sensitive_observability") is not True:
            return function(*args, **kwargs)
        with sensitive_http_observability_context():
            return function(*args, **kwargs)

    return wrapped


def _with_sensitive_http_log_context_async(function: Callable[..., Any]) -> Callable[..., Any]:
    """Keep sensitive third-party log filtering active across an awaited request."""
    @wraps(function)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("sensitive_observability") is not True:
            return await function(*args, **kwargs)
        with sensitive_http_observability_context():
            return await function(*args, **kwargs)

    return wrapped


@asynccontextmanager
async def _sensitive_http_stream_context(enabled: bool) -> AsyncIterator[None]:
    """Toggle request-local stream protection without rescanning log handlers."""
    if _SENSITIVE_HTTP_LOG_CONTEXT.get():
        yield
        return
    enabled = _effective_sensitive_observability(enabled)
    if not enabled:
        yield
        return
    token = _SENSITIVE_HTTP_LOG_CONTEXT.set(True)
    try:
        with _suppress_otel_http_auto_instrumentation():
            yield
    finally:
        _SENSITIVE_HTTP_LOG_CONTEXT.reset(token)


@contextmanager
def _http_client_observability_span(
    tracing_manager: Any,
    name: str,
    *,
    attributes: dict[str, Any],
    sensitive_observability: bool,
) -> Iterator[Any]:
    """Keep raw sensitive exceptions outside the application-owned span."""
    protected = (
        _effective_sensitive_observability(sensitive_observability)
        or _opaque_stt_endpoint_id() is not None
    )
    if not protected:
        with tracing_manager.span(name, attributes=attributes) as span:
            yield span
        return

    error: BaseException | None = None
    with tracing_manager.span(name, attributes=attributes) as span:
        try:
            yield span
        except BaseException as exc:  # noqa: BLE001
            error = exc
    if error is not None:
        raise error.with_traceback(error.__traceback__)


@asynccontextmanager
async def _async_http_client_observability_span(
    tracing_manager: Any,
    name: str,
    *,
    attributes: dict[str, Any],
    sensitive_observability: bool,
) -> AsyncIterator[Any]:
    """Async counterpart that re-raises sensitive failures after span exit."""
    protected = (
        _effective_sensitive_observability(sensitive_observability)
        or _opaque_stt_endpoint_id() is not None
    )
    if not protected:
        async with tracing_manager.async_span(name, attributes=attributes) as span:
            yield span
        return

    error: BaseException | None = None
    async with tracing_manager.async_span(name, attributes=attributes) as span:
        try:
            yield span
        except BaseException as exc:  # noqa: BLE001
            error = exc
    if error is not None:
        raise error.with_traceback(error.__traceback__)


async def _iterate_sensitive_http_items(
    stream: AsyncIterator[_StreamItem],
    *,
    enabled: bool,
) -> AsyncGenerator[_StreamItem, None]:
    """Advance a sensitive stream inside request-local scopes, never across yield."""
    iterator = stream.__aiter__()
    enabled = _effective_sensitive_observability(enabled)
    if enabled:
        _install_sensitive_http_log_filter()
    try:
        while True:
            try:
                async with _sensitive_http_stream_context(enabled):
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            yield chunk
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            async with _sensitive_http_stream_context(enabled):
                await close()


_OPAQUE_STT_ENDPOINT_ID_RE = re.compile(
    r"^sha256:[0-9a-f]{64}$"
)
_OPAQUE_STT_LOG_FACTORY_LOCK = threading.Lock()


def _install_opaque_stt_log_record_factory() -> None:
    """Chain a factory that redacts HTTP client logs in STT context."""
    current = logging.getLogRecordFactory()
    if (
        getattr(current, "_tldw_opaque_stt_context", None)
        is _OPAQUE_STT_ENDPOINT_ID
    ):
        return
    with _OPAQUE_STT_LOG_FACTORY_LOCK:
        current = logging.getLogRecordFactory()
        if (
            getattr(current, "_tldw_opaque_stt_context", None)
            is _OPAQUE_STT_ENDPOINT_ID
        ):
            return
        previous_factory = current

        def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = previous_factory(*args, **kwargs)
            endpoint_id = _OPAQUE_STT_ENDPOINT_ID.get()
            if endpoint_id is None or not (
                record.name in {"httpx", "httpcore", "aiohttp"}
                or record.name.startswith(
                    ("httpx.", "httpcore.", "aiohttp.")
                )
            ):
                return record
            status_code = next(
                (
                    value
                    for value in (
                        record.args
                        if isinstance(record.args, tuple)
                        else ()
                    )
                    if isinstance(value, int)
                    and 100 <= value <= 599
                ),
                None,
            )
            if status_code is None:
                record.msg = (
                    "planned STT HTTP endpoint_id=%s"
                )
                record.args = (endpoint_id,)
            else:
                record.msg = (
                    "planned STT HTTP endpoint_id=%s status_code=%s"
                )
                record.args = (endpoint_id, status_code)
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
            return record

        record_factory._tldw_opaque_stt_context = (  # type: ignore[attr-defined]
            _OPAQUE_STT_ENDPOINT_ID
        )
        logging.setLogRecordFactory(record_factory)


@contextmanager
def opaque_stt_http_observability(
    endpoint_id: str,
) -> Iterator[None]:
    """Expose only an opaque endpoint identifier for a planned STT call."""
    if (
        not isinstance(endpoint_id, str)
        or _OPAQUE_STT_ENDPOINT_ID_RE.fullmatch(endpoint_id) is None
    ):
        raise ValueError("Invalid opaque STT endpoint identifier")
    _install_opaque_stt_log_record_factory()
    token = _OPAQUE_STT_ENDPOINT_ID.set(endpoint_id)
    try:
        with _suppress_http_instrumentation():
            yield
    finally:
        _OPAQUE_STT_ENDPOINT_ID.reset(token)


def _opaque_stt_endpoint_id() -> str | None:
    """Return the opaque endpoint identifier for the active planned STT call."""
    return get_opaque_stt_endpoint_id()


def _http_trace_attributes(
    method: str,
    url: str,
) -> dict[str, Any]:
    """Build privacy-aware trace attributes for an HTTP request."""
    endpoint_id = _opaque_stt_endpoint_id()
    if endpoint_id is not None:
        return {"stt.endpoint_id": endpoint_id}
    if _effective_sensitive_observability():
        url = _SENSITIVE_OBSERVABILITY_URL
    return {
        "http.method": method.upper(),
        "net.host.name": _parse_host_from_url(url),
        "url.full": _sanitize_url_for_logs(url),
    }


def _http_metric_labels(
    method: str,
    url: str,
    *,
    status_code: int | None = None,
) -> dict[str, str]:
    """Build privacy-aware metric labels for an HTTP request."""
    endpoint_id = _opaque_stt_endpoint_id()
    if endpoint_id is not None:
        labels = {"endpoint_id": endpoint_id}
    else:
        if _effective_sensitive_observability():
            url = _SENSITIVE_OBSERVABILITY_URL
        labels = {
            "method": method.upper(),
            "host": _parse_host_from_url(url),
        }
    if status_code is not None:
        labels["status"] = str(status_code)
    return labels


def _httpx_timeout_from_defaults() -> httpx.Timeout:
    return httpx.Timeout(
        connect=DEFAULT_CONNECT_TIMEOUT,
        read=DEFAULT_READ_TIMEOUT,
        write=DEFAULT_WRITE_TIMEOUT,
        pool=DEFAULT_POOL_TIMEOUT,
    )


def build_limits(
    *,
    max_connections: int | None = None,
    max_keepalive_connections: int | None = None,
    keepalive_expiry: float | None = None,
) -> httpx.Limits | None:
    """Create an httpx.Limits instance when httpx is available."""
    _hx = _resolve_httpx()
    if _hx is None or not hasattr(_hx, "Limits"):
        return None
    kwargs: dict[str, Any] = {}
    if max_connections is not None:
        kwargs["max_connections"] = max_connections
    if max_keepalive_connections is not None:
        kwargs["max_keepalive_connections"] = max_keepalive_connections
    if keepalive_expiry is not None:
        kwargs["keepalive_expiry"] = keepalive_expiry
    if not kwargs:
        return None
    try:
        if TYPE_CHECKING:
            limits_factory = httpx.Limits
        else:
            limits_factory = _hx.Limits
        return limits_factory(**kwargs)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None


_PROJECT_VERSION_EXCEPTIONS: tuple[type[BaseException], ...] = (ImportError,) + _HTTPCLIENT_NONCRITICAL_EXCEPTIONS
_CACHED_VERSION: str | None = None


def _get_project_version() -> str:
    global _CACHED_VERSION
    if _CACHED_VERSION:
        return _CACHED_VERSION
    # 1) Env override
    v = os.getenv("TLDW_VERSION")
    if v:
        _CACHED_VERSION = v.strip()
        return _CACHED_VERSION
    # 2) Try package metadata if installed
    try:
        if _importlib_metadata is not None:
            _CACHED_VERSION = _importlib_metadata.version("tldw-server")
            if _CACHED_VERSION:
                return _CACHED_VERSION
    # PackageNotFoundError (not pip-installed, e.g. a source checkout) is an ImportError.
    except _PROJECT_VERSION_EXCEPTIONS:
        pass
    # 3) Fallback: parse pyproject.toml in repo root
    try:
        root = Path(__file__).resolve().parents[3]
        pp = root / "pyproject.toml"
        if pp.exists():
            text = pp.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^version\s*=\s*\"([^\"]+)\"", text, re.MULTILINE)
            if m:
                _CACHED_VERSION = m.group(1).strip()
                return _CACHED_VERSION
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    _CACHED_VERSION = "0.0.0"
    return _CACHED_VERSION


_BOUNDED_RESPONSE_EXTENSION = "tldw_bounded_response"


def _is_bounded_httpx_response(response: httpx.Response) -> bool:
    request = getattr(response, "request", None)
    extensions = getattr(request, "extensions", {})
    return bool(
        extensions.get(_BOUNDED_RESPONSE_EXTENSION)
        or extensions.get("tldw_stream_response")
    )


# Cap both the wire prefix and decoded diagnostics. Zero disables error samples.
DEFAULT_ERROR_BODY_MAX_BYTES = 2048


def _bind_error_sample_limit(hooks: dict[str, list[Callable[..., Any]]], max_bytes: int) -> None:
    """Validate and bind a client-local cap before any response can arrive."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 0 <= max_bytes <= sys.maxsize:
        raise ValueError("error_body_max_bytes must be a non-negative integer no larger than sys.maxsize")
    if max_bytes != DEFAULT_ERROR_BODY_MAX_BYTES:
        hooks["response"] = [partial(hook, max_bytes=max_bytes) for hook in hooks["response"]]


def _error_sample_limit(response: httpx.Response, max_bytes: int) -> int | None:
    """Leave successful streams and callers that own body limits untouched."""
    if response.status_code < 400 or _is_bounded_httpx_response(response):
        return None
    if hasattr(response, "_content"):
        # Some transports supply an already decoded, closed response.
        if len(response.content) > max_bytes:
            response._content = response.content[:max_bytes]
            if hasattr(response, "_text"):
                del response._text
        return None
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if encoding not in {"", "identity", "gzip", "deflate"}:
        return 0
    return max_bytes


def _cache_error_sample(response: httpx.Response, body: bytearray, max_bytes: int) -> None:
    """Populate HTTPX's read cache so automatic reads cannot drain the rest."""
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if body and encoding in {"gzip", "deflate"}:
        # HTTPX's iter_bytes can expand an entire compressed chunk before yielding.
        try:
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS if encoding == "gzip" else zlib.MAX_WBITS)
            response._content = decoder.decompress(body, max_bytes)
        except zlib.error:
            response._content = b""
    else:
        response._content = bytes(body)


def _capture_error_body_hook(response: httpx.Response, *, max_bytes: int = DEFAULT_ERROR_BODY_MAX_BYTES) -> None:
    """Keep a diagnostic prefix without replacing an HTTP status on read failure."""
    limit = _error_sample_limit(response, max_bytes)
    if limit is None:
        return
    body = bytearray()
    try:
        if limit:
            with suppress(*_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS):
                for chunk in response.iter_raw():
                    body.extend(chunk[: limit - len(body)])
                    if len(body) == limit:
                        break
        _cache_error_sample(response, body, limit)
    finally:
        with suppress(*_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS):
            response.close()


async def _capture_error_body_hook_async(response: httpx.Response, *, max_bytes: int = DEFAULT_ERROR_BODY_MAX_BYTES) -> None:
    """Keep the same prefix asynchronously and release the stream on cancellation."""
    limit = _error_sample_limit(response, max_bytes)
    if limit is None:
        return
    body = bytearray()
    try:
        if limit:
            with suppress(*_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS):
                async for chunk in response.aiter_raw():
                    body.extend(chunk[: limit - len(body)])
                    if len(body) == limit:
                        break
        _cache_error_sample(response, body, limit)
    finally:
        with suppress(*_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS):
            await response.aclose()


class _NoObservability:
    """Metrics registry and tracing manager stand-in until core.Metrics installs the real ones.

    core.http_client is foundation and cannot import core.Metrics (TASK-13950.12), so
    metrics and tracing are best-effort: every method this module calls on either is a
    no-op here, and ``span``/``async_span`` open the context every request runs in.
    """

    def increment(self, *args: Any, **kwargs: Any) -> None:
        return None

    def observe(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_attributes(self, *args: Any, **kwargs: Any) -> None:
        return None

    def add_event(self, *args: Any, **kwargs: Any) -> None:
        return None

    def get_baggage(self, key: str) -> None:
        return None

    def span(self, *args: Any, **kwargs: Any) -> nullcontext[None]:
        return nullcontext()

    def async_span(self, *args: Any, **kwargs: Any) -> nullcontext[None]:
        return nullcontext()


_NO_OBSERVABILITY = _NoObservability()
_metrics_registry_getter: Callable[[], Any] | None = None
_tracing_manager_getter: Callable[[], Any] | None = None


def install_observability(*, metrics_registry: Callable[[], Any], tracing_manager: Callable[[], Any]) -> None:
    """Route this module's metrics and tracing through the given getters (core.Metrics calls this)."""
    global _metrics_registry_getter, _tracing_manager_getter
    _metrics_registry_getter = metrics_registry
    _tracing_manager_getter = tracing_manager


def get_metrics_registry() -> Any:
    """The installed metrics registry, or a no-op until core.Metrics is imported."""
    getter = _metrics_registry_getter
    return _NO_OBSERVABILITY if getter is None else getter()


def get_tracing_manager() -> Any:
    """The installed tracing manager, or a no-op until core.Metrics is imported."""
    getter = _tracing_manager_getter
    return _NO_OBSERVABILITY if getter is None else getter()


# --------------------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------------------

class HttpResponse(TypedDict):
    status: int
    headers: dict[str, str]
    text: str
    url: str
    backend: str  # 'curl' or 'httpx'


@dataclass
class RetryPolicy:
    attempts: int = DEFAULT_ATTEMPTS
    backoff_base_ms: int = DEFAULT_BACKOFF_BASE_MS
    backoff_cap_s: int = DEFAULT_BACKOFF_CAP_S
    retry_on_status: tuple[int, ...] = (408, 429, 500, 502, 503, 504)
    retry_on_methods: tuple[str, ...] = ("GET", "HEAD", "OPTIONS")
    respect_retry_after: bool = True
    retry_on_unsafe: bool = False

    @property
    def enabled(self) -> bool:
        return self.attempts > 1


@dataclass
class SSEEvent:
    event: str = "message"
    data: str = ""
    id: str | None = None
    retry: int | None = None


@dataclass(frozen=True, slots=True)
class _SyncReadBudget:
    max_response_bytes: int | None = None
    on_response_chunk: Callable[[int], None] | None = None
    deadline: float | None = None


@dataclass(frozen=True, slots=True)
class _SyncRequestBody:
    json: Any | None = None
    data: Any | None = None
    content: str | bytes | None = None
    files: Any | None = None

    def __post_init__(self) -> None:
        if self.content is not None and (
            self.data is not None or self.json is not None or self.files is not None
        ):
            raise ValueError("fetch: content cannot be combined with data, json or files")


class _AiohttpResponse:
    def __init__(self, response: Any, body: bytes, *, streaming: bool = False) -> None:
        self._response = response
        self._streaming = streaming
        self._closed = False
        self.status_code = int(getattr(response, "status", 0))
        self.headers = getattr(response, "headers", {}) or {}
        self.url = str(getattr(response, "url", ""))
        self.request = SimpleNamespace(url=self.url)
        self._body = body or b""
        try:
            encoding = getattr(response, "charset", None) or "utf-8"
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            encoding = "utf-8"
        try:
            self._text = self._body.decode(encoding, errors="replace")
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            self._text = self._body.decode("utf-8", errors="replace")

    @property
    def text(self) -> str:
        return self._text

    @property
    def content(self) -> bytes:
        return self._body

    def json(self) -> Any:
        return json.loads(self._text)

    def raise_for_status(self) -> None:
        if self.status_code < 400:
            return
        if httpx is not None:
            try:
                req = httpx.Request("GET", self.url)
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=self)  # type: ignore[arg-type]  # noqa: TRY003
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                raise NetworkError(f"HTTP {self.status_code}")  # noqa: B904, TRY003
        raise NetworkError(f"HTTP {self.status_code}")  # noqa: TRY003

    async def aclose(self) -> None:
        self._closed = True
        try:
            if self._response is not None:
                self._response.release()
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            pass

    async def aiter_raw(self, chunk_size: int = 65536) -> AsyncGenerator[bytes, None]:
        async for chunk in self.aiter_bytes(chunk_size=chunk_size):
            yield chunk

    async def aiter_bytes(self, chunk_size: int = 65536) -> AsyncGenerator[bytes, None]:
        if self._streaming:
            if self._closed:
                raise NetworkError("Response stream is closed")
            async for chunk in self._response.content.iter_chunked(chunk_size):
                yield chunk
            return
        if not self._body:
            return
        for idx in range(0, len(self._body), chunk_size):
            yield self._body[idx : idx + chunk_size]


# --------------------------------------------------------------------------------------
# Adapter scaffolding (Stage 2)
# --------------------------------------------------------------------------------------

class SyncResponseLike(Protocol):

    @property
    def status_code(self) -> int: ...
    @property
    def headers(self) -> Mapping[str, str]: ...
    @property
    def url(self) -> str | httpx.URL: ...
    @property
    def text(self) -> str: ...

    def json(self) -> Any: ...
    def raise_for_status(self) -> httpx.Response | None: ...

    def close(self) -> None: ...


class AsyncResponseLike(Protocol):

    @property
    def status_code(self) -> int: ...
    @property
    def headers(self) -> Mapping[str, str]: ...
    @property
    def url(self) -> str | httpx.URL: ...
    @property
    def text(self) -> str: ...

    def json(self) -> Any: ...
    def raise_for_status(self) -> httpx.Response | None: ...

    async def aclose(self) -> None: ...
    def aiter_bytes(self, chunk_size: int = 65536) -> AsyncIterator[bytes]: ...


_RESPONSE_CONSUMER_RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    *_AIOHTTP_REQUEST_EXCEPTIONS,
    TimeoutError,
    ConnectionError,
)


async def _consume_successful_response(response: AsyncResponseLike, consumer: ResponseConsumer) -> None:
    """Run the consumer inside the response context, before the transport releases it."""
    if not 200 <= response.status_code < 300:
        return
    try:
        await consumer(response)
    except _RESPONSE_CONSUMER_RETRYABLE_EXCEPTIONS:
        # Transport errors (including aiohttp total-timeout TimeoutError) must remain retryable.
        raise
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as exc:
        raise _ResponseConsumerFailure(exc) from exc


class TransportAdapter(Protocol):
    name: str

    def request(
        self,
        *,
        method: str,
        url: str,
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        content: str | bytes | None = None,
        files: Any | None = None,
        timeout: Any | None = None,
        allow_redirects: bool = True,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        sensitive_observability: bool = False,
        max_response_bytes: int | None = None,
        on_response_chunk: Callable[[int], None] | None = None,
        deadline: float | None = None,
        request_slot: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> SyncResponseLike: ...

    async def arequest(
        self,
        *,
        method: str,
        url: str,
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        content: str | bytes | None = None,
        files: Any | None = None,
        timeout: Any | None = None,
        allow_redirects: bool = True,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        sensitive_observability: bool = False,
        max_response_bytes: int | None = None,
        on_response_chunk: Callable[[int], None] | None = None,
        consume_response: ResponseConsumer | None = None,
    ) -> AsyncResponseLike: ...

    def stream_bytes(
        self,
        *,
        method: str,
        url: str,
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        files: Any | None = None,
        timeout: Any | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        chunk_size: int | None = 65536,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        on_response: ResponseHeadersCallback | None = None,
        on_native_ready: NativeReadyCallback | None = None,
        raise_for_status: bool = True,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
    ) -> AsyncIterator[bytes]: ...

    def stream_sse(
        self,
        *,
        url: str,
        method: str = "GET",
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        timeout: Any | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        allow_cross_origin_redirects: bool = True,
    ) -> AsyncIterator[SSEEvent]: ...


class HttpxAdapter:
    name = "httpx"

    @_with_sensitive_http_log_context
    def request(
        self,
        *,
        method: str,
        url: str,
        client: httpx.Client | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        content: str | bytes | None = None,
        files: Any | None = None,
        timeout: float | httpx.Timeout | None = None,
        allow_redirects: bool = True,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        sensitive_observability: bool = False,
        max_response_bytes: int | None = None,
        on_response_chunk: Callable[[int], None] | None = None,
        deadline: float | None = None,
        request_slot: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> httpx.Response:
        return _fetch_httpx_response(
            method=method,
            url=url,
            client=client,
            headers=headers,
            cookies=cookies,
            params=params,
            body=_SyncRequestBody(json=json, data=data, content=content, files=files),
            timeout=timeout,
            allow_redirects=allow_redirects,
            proxies=proxies,
            retry=retry,
            cert_pinning=cert_pinning,
            configured_endpoint=configured_endpoint,
            sensitive_observability=sensitive_observability,
            read_budget=_SyncReadBudget(max_response_bytes, on_response_chunk, deadline),
            request_slot=request_slot,
        )

    @_with_sensitive_http_log_context_async
    async def arequest(
        self,
        *,
        method: str,
        url: str,
        client: httpx.AsyncClient | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        content: str | bytes | None = None,
        files: Any | None = None,
        timeout: float | httpx.Timeout | None = None,
        allow_redirects: bool = True,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        sensitive_observability: bool = False,
        max_response_bytes: int | None = None,
        on_response_chunk: Callable[[int], None] | None = None,
        consume_response: ResponseConsumer | None = None,
    ) -> httpx.Response:
        return await _afetch_httpx(
            method=method,
            url=url,
            client=client,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            content=content,
            files=files,
            timeout=timeout,
            allow_redirects=allow_redirects,
            proxies=proxies,
            retry=retry,
            cert_pinning=cert_pinning,
            verify=verify,
            configured_endpoint=configured_endpoint,
            sensitive_observability=sensitive_observability,
            **_response_options(max_response_bytes, on_response_chunk, consume_response),
        )

    async def stream_bytes(
        self,
        *,
        method: str,
        url: str,
        client: httpx.AsyncClient | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        files: Any | None = None,
        timeout: float | httpx.Timeout | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        chunk_size: int | None = 65536,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        on_response: ResponseHeadersCallback | None = None,
        on_native_ready: NativeReadyCallback | None = None,
        raise_for_status: bool = True,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
    ) -> AsyncGenerator[bytes, None]:
        native_ready_kwargs: dict[str, Any] = (
            {"on_native_ready": on_native_ready} if on_native_ready is not None else {}
        )
        stream = _astream_bytes_httpx(
            method=method,
            url=url,
            client=client,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            files=files,
            timeout=timeout,
            proxies=proxies,
            retry=retry,
            chunk_size=chunk_size,
            cert_pinning=cert_pinning,
            sensitive_observability=sensitive_observability,
            on_response=on_response,
            raise_for_status=raise_for_status,
            verify=verify,
            configured_endpoint=configured_endpoint,
            **native_ready_kwargs,
        )
        scoped_stream = _iterate_sensitive_http_items(
            stream,
            enabled=sensitive_observability,
        )
        try:
            async for chunk in scoped_stream:
                yield chunk
        finally:
            await scoped_stream.aclose()

    async def stream_sse(
        self,
        *,
        url: str,
        method: str = "GET",
        client: httpx.AsyncClient | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        timeout: float | httpx.Timeout | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        allow_cross_origin_redirects: bool = True,
    ) -> AsyncGenerator[SSEEvent, None]:
        stream = _astream_sse_httpx(
            url=url,
            method=method,
            client=client,
            headers=headers,
            params=params,
            json=json,
            data=data,
            timeout=timeout,
            proxies=proxies,
            retry=retry,
            cert_pinning=cert_pinning,
            sensitive_observability=sensitive_observability,
            configured_endpoint=configured_endpoint,
            allow_cross_origin_redirects=allow_cross_origin_redirects,
        )
        scoped_stream = _iterate_sensitive_http_items(
            stream,
            enabled=sensitive_observability,
        )
        try:
            async for event in scoped_stream:
                yield event
        finally:
            await scoped_stream.aclose()


class AiohttpAdapter:
    name = "aiohttp"

    def request(self, **_: Any) -> SyncResponseLike:
        raise NotImplementedError("AiohttpAdapter does not support sync requests")

    @_with_sensitive_http_log_context_async
    async def arequest(
        self,
        *,
        method: str,
        url: str,
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        content: str | bytes | None = None,
        files: Any | None = None,
        timeout: Any | None = None,
        allow_redirects: bool = True,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        sensitive_observability: bool = False,
        max_response_bytes: int | None = None,
        on_response_chunk: Callable[[int], None] | None = None,
        consume_response: ResponseConsumer | None = None,
    ) -> AsyncResponseLike:
        return await _afetch_aiohttp(
            method=method,
            url=url,
            client=client,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            content=content,
            files=files,
            timeout=timeout,
            allow_redirects=allow_redirects,
            proxies=proxies,
            retry=retry,
            cert_pinning=cert_pinning,
            verify=verify,
            configured_endpoint=configured_endpoint,
            sensitive_observability=sensitive_observability,
            **_response_options(max_response_bytes, on_response_chunk, consume_response),
        )

    async def stream_bytes(
        self,
        *,
        method: str,
        url: str,
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        files: Any | None = None,
        timeout: Any | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        chunk_size: int | None = 65536,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        on_response: ResponseHeadersCallback | None = None,
        on_native_ready: NativeReadyCallback | None = None,
        raise_for_status: bool = True,
        verify: bool | str | ssl.SSLContext | None = None,
        configured_endpoint: ConfiguredEndpointScope | None = None,
    ) -> AsyncGenerator[bytes, None]:
        if on_native_ready is not None:
            raise ValueError("Native-ready callbacks require HTTPX")
        stream = _astream_bytes_aiohttp(
            method=method,
            url=url,
            client=client,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            files=files,
            timeout=timeout,
            proxies=proxies,
            retry=retry,
            chunk_size=chunk_size,
            cert_pinning=cert_pinning,
            sensitive_observability=sensitive_observability,
            on_response=on_response,
            raise_for_status=raise_for_status,
            verify=verify,
            configured_endpoint=configured_endpoint,
        )
        scoped_stream = _iterate_sensitive_http_items(
            stream,
            enabled=sensitive_observability,
        )
        try:
            async for chunk in scoped_stream:
                yield chunk
        finally:
            await scoped_stream.aclose()

    async def stream_sse(
        self,
        *,
        url: str,
        method: str = "GET",
        client: Any | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        data: Any | None = None,
        timeout: Any | None = None,
        proxies: str | dict[str, str] | None = None,
        retry: RetryPolicy | None = None,
        cert_pinning: dict[str, set[str]] | None = None,
        sensitive_observability: bool = False,
        configured_endpoint: ConfiguredEndpointScope | None = None,
        allow_cross_origin_redirects: bool = True,
    ) -> AsyncGenerator[SSEEvent, None]:
        stream = _astream_sse_aiohttp(
            url=url,
            method=method,
            client=client,
            headers=headers,
            params=params,
            json=json,
            data=data,
            timeout=timeout,
            proxies=proxies,
            retry=retry,
            cert_pinning=cert_pinning,
            sensitive_observability=sensitive_observability,
            configured_endpoint=configured_endpoint,
            allow_cross_origin_redirects=allow_cross_origin_redirects,
        )
        scoped_stream = _iterate_sensitive_http_items(
            stream,
            enabled=sensitive_observability,
        )
        try:
            async for event in scoped_stream:
                yield event
        finally:
            await scoped_stream.aclose()


_HTTPX_ADAPTER = HttpxAdapter()
_AIOHTTP_ADAPTER = AiohttpAdapter()


def _get_transport_adapter(name: str) -> TransportAdapter:
    adapter_key = str(name).lower().strip()
    if adapter_key == "aiohttp":
        return _AIOHTTP_ADAPTER
    return _HTTPX_ADAPTER


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

_SENSITIVE_HEADER_KEYS = {
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-auth-token",
    "zotero-api-key",
}
_TELEGRAM_BOT_PATH_PATTERN = re.compile(r"^/bot[^/]+(?P<suffix>/.*)?$")


def _redact_headers(h: dict[str, str] | None) -> dict[str, str]:
    safe: dict[str, str] = {}
    if not h:
        return safe
    for k, v in h.items():
        if k.lower() in _SENSITIVE_HEADER_KEYS:
            safe[k] = "<redacted>"
        else:
            safe[k] = v
    return safe


def _sanitize_accept_encoding_for_backend(headers: dict[str, str] | None, backend: str) -> dict[str, str]:
    """Return a copy of headers with backend-specific Accept-Encoding tweaks.

    - Case-insensitively reads/removes existing Accept-Encoding headers.
    - For 'httpx' and 'aiohttp' backends, removes any 'zstd' codings (with or without parameters, e.g. 'zstd;q=0.9').
    - For 'requests' and 'urllib3' backends, removes 'zstd' and 'br' codings to avoid unsupported decoders.
    - Writes back a single canonical 'Accept-Encoding' header if tokens remain; otherwise removes it.
    - Best-effort: on any parsing error, leaves headers unchanged.
    """
    hdrs: dict[str, str] = dict(headers or {})
    backend_norm = str(backend).lower()
    if backend_norm not in {"httpx", "aiohttp", "requests", "urllib3"}:
        return hdrs
    try:
        # Find all Accept-Encoding header keys regardless of case
        ae_keys = [k for k in hdrs if k.lower() == "accept-encoding"]
        if not ae_keys:
            return hdrs

        # Combine values from all variants
        raw_vals: list[str] = []
        for k in ae_keys:
            v = hdrs.get(k)
            if v is None:
                continue
            raw_vals.append(str(v))
        combined = ",".join(raw_vals)

        drop_cod = {"zstd"}
        if backend_norm in {"requests", "urllib3"}:
            drop_cod = {"zstd", "br"}

        # Parse tokens, dropping any disallowed codings regardless of parameters
        filtered: list[str] = []
        for part in combined.split(','):
            token = part.strip()
            if not token:
                continue
            coding = token.split(';', 1)[0].strip().lower()
            if coding in drop_cod:
                continue
            filtered.append(token)

        # Commit: remove all original variants
        for k in ae_keys:
            hdrs.pop(k, None)
        # Write canonical header back if any tokens remain
        if filtered:
            hdrs["Accept-Encoding"] = ", ".join(filtered)
        # else: if nothing remains, header stays removed
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        # Best-effort: return original headers unchanged
        return dict(headers or {})
    return hdrs


def _force_identity_accept_encoding(
    headers: dict[str, str] | None,
) -> dict[str, str]:
    """Return copied headers that request only an identity-encoded response."""
    identity_headers = dict(headers or {})
    for key in tuple(identity_headers):
        if key.lower() == "accept-encoding":
            identity_headers.pop(key)
    identity_headers["Accept-Encoding"] = "identity"
    return identity_headers


def _uses_compressed_content_encoding(headers: Any) -> bool:
    """Return whether headers declare any non-identity content encoding."""
    try:
        values = [
            str(value)
            for key, value in headers.items()
            if str(key).lower() == "content-encoding"
        ]
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return False
    return any(
        token.strip().lower() not in {"", "identity"}
        for value in values
        for token in value.split(",")
    )


class ResponseObserverAborted(Exception):
    """Opaque observer failure; the cause is private to the composing adapter."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__("Response observer aborted")
        self._cause = cause


def _observe_response_chunk(observer: Callable[[int], None] | None, amount: int) -> None:
    if observer is not None and amount:
        try:
            observer(amount)
        except BaseException as exc:  # noqa: BLE001 - isolate private callback errors, including cancellation
            raise ResponseObserverAborted(exc) from None


def _read_bounded_chunks(
    chunks: Iterable[bytes], max_response_bytes: int, *, on_response_chunk: Callable[[int], None] | None = None
) -> bytes:
    """Read an iterator without retaining more than the configured byte limit."""
    body = bytearray()
    for chunk in chunks:
        _observe_response_chunk(on_response_chunk, len(chunk))
        if len(body) + len(chunk) > max_response_bytes:
            raise ValueError("Response exceeds max_response_bytes limit")
        body.extend(chunk)
    return bytes(body)


class _BoundedBodyCollector:
    """Collect callback-delivered bytes without retaining data past the limit."""

    def __init__(self, max_response_bytes: int, *, on_response_chunk: Callable[[int], None] | None = None) -> None:
        self._max_response_bytes = max_response_bytes
        self._observer = on_response_chunk
        self._aborted: ResponseObserverAborted | None = None
        self._body = bytearray()
        self.overflow = False

    @property
    def body(self) -> bytes:
        return bytes(self._body)

    def __call__(self, chunk: bytes) -> int:
        if self._aborted is not None:
            return 0
        try:
            _observe_response_chunk(self._observer, len(chunk))
        except ResponseObserverAborted as exc:
            self._aborted = exc
            return 0
        remaining = self._max_response_bytes - len(self._body)
        if len(chunk) > remaining:
            if remaining > 0:
                self._body.extend(chunk[:remaining])
            self.overflow = True
        else:
            self._body.extend(chunk)
        return len(chunk)

    def raise_if_aborted(self) -> None:
        """Rethrow after a native callback has returned its abort signal."""
        if self._aborted is not None:
            raise self._aborted from None


def _decode_bounded_response_body(response: Any, body: bytes) -> str:
    """Decode raw bounded response bytes using the response encoding when known."""
    encoding = str(getattr(response, "encoding", "") or "utf-8")
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _close_simple_response(response: Any) -> None:
    """Best-effort close for simple fetch streaming responses."""
    close = getattr(response, "close", None)
    if callable(close):
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            close()


def _redact_path_for_logging(host: str, path: str) -> str:
    if host == "api.telegram.org":
        match = _TELEGRAM_BOT_PATH_PATTERN.match(path or "/")
        if match:
            suffix = match.group("suffix") or ""
            return f"/bot<redacted>{suffix}"
    return path or "/"


def _sanitize_url_for_logs(u: str | Any) -> str:
    endpoint_id = _opaque_stt_endpoint_id()
    if endpoint_id is not None:
        return endpoint_id
    try:
        s = str(u)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return ""
    try:
        parsed = urlparse(s)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        if not scheme or not host:
            return ""
        if _effective_sensitive_observability():
            try:
                host = host.encode("idna").decode("ascii")
                port = parsed.port
            except (UnicodeError, ValueError):
                return ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            default_port = 443 if scheme == "https" else 80 if scheme == "http" else None
            authority = host if port is None or port == default_port else f"{host}:{port}"
            return f"{scheme}://{authority}"
        port = parsed.port
        path = _redact_path_for_logging(host, parsed.path or "/")
        authority = f"[{host}]" if ":" in host else host
        if port is not None:
            authority = f"{authority}:{port}"
        return f"{scheme}://{authority}{path}"
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return ""


class _HTTPXRequestSummaryFilter(logging.Filter):
    """Sanitize the native HTTPX destination before any handler formats or queues the record."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if record.msg == 'HTTP Request: %s %s "%s %d %s"' and isinstance(args, tuple) and len(args) == 5:
            method, url, version, status, reason = args
            record.args = (method, _sanitize_url_for_logs(url), version, status, reason)
        return True


def _install_httpx_request_summary_filter() -> None:
    source = logging.getLogger("httpx")
    name = "tldw.httpx.request-summary"
    if not any(getattr(item, "name", None) == name for item in source.filters):
        source.addFilter(_HTTPXRequestSummaryFilter(name))


_install_httpx_request_summary_filter()


def _raise_if_json_response_exceeds_limit(
    *,
    headers: Any,
    content: bytes,
    max_bytes: int | None,
) -> None:
    """Raise when JSON response metadata or actual body exceeds the configured limit."""
    if max_bytes is None:
        return

    content_length = headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except (TypeError, ValueError) as exc:
            raise JSONDecodeError("Invalid content-length header") from exc
        if declared_length > max_bytes:
            raise JSONDecodeError("Response exceeds max_bytes limit")  # noqa: TRY003

    if len(content) > max_bytes:
        raise JSONDecodeError("Response exceeds max_bytes limit")  # noqa: TRY003


def _url_parts(u: str | Any) -> tuple[str, str, str]:
    """Return (scheme, host, path) for logging; redacts query by omission."""
    endpoint_id = _opaque_stt_endpoint_id()
    if endpoint_id is not None:
        return "", endpoint_id, ""
    try:
        s = str(u)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        s = ""
    try:
        p = urlparse(s)
        scheme = (p.scheme or "").lower()
        host = (p.hostname or "").lower()
        if not scheme or not host:
            return "", "", ""
        if _effective_sensitive_observability():
            try:
                host = host.encode("idna").decode("ascii")
            except UnicodeError:
                return "", "", ""
            return scheme, host, ""
        path = _redact_path_for_logging(host, p.path or "/")
        return scheme, host, path  # noqa: TRY300
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return "", "", ""


def _log_http_retry(operation: str, url: str, attempt: int, reason: str, delay_s: float) -> None:
    """Log the retry decision using only the destination allowed by this context."""
    endpoint_id = _opaque_stt_endpoint_id()
    if endpoint_id is not None:
        logger.bind(endpoint_id=endpoint_id).debug("planned STT HTTP retry")
        return
    scheme, host, path = _url_parts(url)
    logger.bind(scheme=scheme, host=host, path=path).debug(
        "{operation} retry attempt={attempt} reason={reason} delay={delay_s:.3f}s",
        operation=operation,
        attempt=attempt,
        reason=reason,
        delay_s=delay_s,
    )


def _log_outbound_request(
    *,
    method: str,
    url: str | Any,
    status_code: int,
    start_time: float,
    attempt: int,
    last_retry_delay_s: float = 0.0,
    exception_class: str = "",
) -> None:
    """Emit a single structured log line for an outbound HTTP call.

    Fields: request_id (from global log context), method, scheme, host, path,
    status_code, duration_ms, attempt, retry_delay_ms, exception_class.
    """
    if _effective_sensitive_observability():
        url = _SENSITIVE_OBSERVABILITY_URL
    try:
        duration_ms = int(max(0.0, time.time() - start_time) * 1000)
        endpoint_id = _opaque_stt_endpoint_id()
        if endpoint_id is not None:
            lvl = (
                "WARNING"
                if status_code >= 400 or exception_class
                else "INFO"
            )
            logger.bind(
                endpoint_id=endpoint_id,
                status_code=int(status_code),
                duration_ms=duration_ms,
            ).log(lvl, "planned STT HTTP outbound")
            return
        retry_delay_ms = int(max(0.0, last_retry_delay_s) * 1000)
        scheme, host, path = _url_parts(url)
        lvl = "WARNING" if (status_code >= 400 or exception_class) else "INFO"
        logger.bind(
            method=method.upper(),
            scheme=scheme,
            host=host,
            path=path,
            status_code=int(status_code),
            duration_ms=duration_ms,
            attempt=int(attempt),
            retry_delay_ms=retry_delay_ms,
            exception_class=exception_class,
        ).log(lvl, "http.client outbound")
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        # Never raise on logging failures
        pass

def _parse_host_from_url(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return ""


def _normalize_dns_pin_host(host: str) -> str:
    from tldw_Server_API.app.core.Utils.egress import (
        _canonical_ip_literal,
        _normalize_hostname,
    )

    out = _normalize_hostname(host or "")
    return _canonical_ip_literal(out) or out


def _accepted_ips_for_url(
    dns_pin_cache: dict[str, tuple[str, ...]],
    url: str,
) -> tuple[str, ...]:
    return dns_pin_cache.get(_normalize_dns_pin_host(_parse_host_from_url(url)), ())


def _curl_resolve_entries(url: str, resolved_ips: tuple[str, ...]) -> list[str]:
    """Format admitted addresses without letting libcurl resolve the logical host again."""
    import ipaddress

    parsed = urlsplit(url)
    host = _normalize_dns_pin_host(parsed.hostname or "")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if not host or parsed.scheme not in {"http", "https"} or not 1 <= port <= 65535:
        raise EgressPolicyError("Invalid curl transport destination")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return []
    addresses = []
    for raw_ip in resolved_ips:
        if not isinstance(raw_ip, str) or raw_ip != raw_ip.strip() or "%" in raw_ip:
            raise EgressPolicyError("Invalid curl transport address")
        try:
            address = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise EgressPolicyError("Invalid curl transport address") from exc
        addresses.append(f"[{address.compressed}]" if address.version == 6 else address.compressed)
    if not addresses:
        raise EgressPolicyError("Curl transport requires approved addresses")
    return [f"{host}:{port}:{','.join(addresses)}"]


def _public_curl_session_options() -> dict[str, Any]:
    """Disable ambient curl credentials and proxy/CA selection without disabling TLS."""
    import certifi
    from curl_cffi import CurlOpt

    return {
        "trust_env": False,
        "verify": certifi.where(),
        "default_headers": False,
        "curl_options": {CurlOpt.PROXY: "", CurlOpt.NETRC: 0},
    }


def _prepare_pinned_transport_target(
    url: str,
    headers: dict[str, str] | None,
    accepted_resolved_ips: tuple[str, ...],
) -> tuple[str, dict[str, str] | None, str | None]:
    """Bind transport I/O to a vetted IP while preserving HTTP and TLS identity."""
    if not accepted_resolved_ips:
        return url, headers, None

    parsed = urlsplit(url)
    original_host = parsed.hostname or ""
    if not original_host:
        raise EgressPolicyError(
            "Validated URL has no host",
            reason_code="invalid_url",
        )

    accepted_ip = accepted_resolved_ips[0]
    try:
        import ipaddress

        ip_value = ipaddress.ip_address(accepted_ip)
    except ValueError as exc:
        raise EgressPolicyError(
            "Validated URL resolved to an invalid address",
            reason_code="address_invalid",
        ) from exc

    try:
        original_ip = ipaddress.ip_address(original_host)
    except ValueError:
        try:
            identity_host = original_host.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise EgressPolicyError(
                "Validated URL has an invalid host",
                reason_code="invalid_url",
            ) from exc
    else:
        identity_host = original_ip.compressed

    transport_host = f"[{ip_value.compressed}]" if ip_value.version == 6 else ip_value.compressed
    if parsed.port is not None:
        transport_host = f"{transport_host}:{parsed.port}"
    if "@" in parsed.netloc:
        transport_host = f"{parsed.netloc.rsplit('@', 1)[0]}@{transport_host}"
    transport_url = urlunsplit(
        (parsed.scheme, transport_host, parsed.path, parsed.query, parsed.fragment)
    )

    original_authority = f"[{identity_host}]" if ":" in identity_host else identity_host
    if parsed.port is not None:
        original_authority = f"{original_authority}:{parsed.port}"
    prepared_headers = {
        key: value
        for key, value in (headers or {}).items()
        if key.lower() != "host"
    }
    prepared_headers["Host"] = original_authority
    return transport_url, prepared_headers, identity_host


def _restore_httpx_response_url(response: Any, original_url: str) -> None:
    """Keep the caller-visible request URL and redirect base on the logical origin."""
    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
        response.request.url = httpx.URL(original_url)


# A pinned connection tries the vetted addresses in resolution order, at most this many.
# Every try but the last has its connect phase capped at DEFAULT_CONNECT_TIMEOUT
# (HTTP_CONNECT_TIMEOUT); the last gets the request's own connect timeout. A host whose
# addresses all fail therefore costs at most 3 * DEFAULT_CONNECT_TIMEOUT plus the
# request's connect timeout.
_PINNED_ADDRESS_ATTEMPTS = 4

# Failures that happen before any request byte is sent, so the next address is safe to try.
_PINNED_CONNECT_FAILURES: tuple[type[BaseException], ...] = tuple(
    cls
    for cls in (
        getattr(httpx, "ConnectError", None),
        getattr(httpx, "ConnectTimeout", None),
        getattr(aiohttp, "ClientConnectorError", None),
        getattr(aiohttp, "ConnectionTimeoutError", None),
    )
    if isinstance(cls, type)
)


def _pinned_transport_targets(
    url: str,
    headers: dict[str, str] | None,
    accepted_resolved_ips: tuple[str, ...],
) -> list[tuple[str, dict[str, str] | None, str | None]]:
    """``(transport_url, headers, sni_hostname)`` per address to try, or the unpinned URL.

    Every address passed this hop's egress check together, so falling back from one to the
    next never reaches an address the policy did not approve, and nothing is re-resolved.
    Host and SNI are the same for every target. A dual-stack ``localhost`` answering ``::1``
    first still reaches a server listening only on 127.0.0.1. The certificate-pin preflight
    (``_check_cert_pinning``) connects on its own, so with several vetted addresses it may
    verify a different one than the request then lands on; that gap predates the fallback.
    """
    if not accepted_resolved_ips:
        return [(url, headers, None)]
    return [
        _prepare_pinned_transport_target(url, headers, (address,))
        for address in accepted_resolved_ips[:_PINNED_ADDRESS_ATTEMPTS]
    ]


def _first_connected(
    targets: Sequence[tuple[Any, ...]],
    attempt: Callable[..., _Result],
    *,
    failures: tuple[type[BaseException], ...] = _PINNED_CONNECT_FAILURES,
) -> _Result:
    """``attempt(*target, final=...)`` until one connects; the last failure propagates.

    ``final`` is False on every target but the last, so the attempt caps its connect
    timeout (``_httpx_fallback_timeout``/``_aiohttp_fallback_timeout``) while another
    address is still left to try.
    """
    for target in targets[:-1]:
        try:
            return attempt(*target, final=False)
        except failures:
            logger.debug("pinned connect failed; trying the next vetted address")
    return attempt(*targets[-1], final=True)


async def _afirst_connected(
    targets: Sequence[tuple[Any, ...]],
    attempt: Callable[..., Awaitable[_Result]],
) -> _Result:
    """``await attempt(*target, final=...)`` until one connects; see ``_first_connected``."""
    for target in targets[:-1]:
        try:
            return await attempt(*target, final=False)
        except _PINNED_CONNECT_FAILURES:
            logger.debug("pinned connect failed; trying the next vetted address")
    return await attempt(*targets[-1], final=True)


def _capped_connect(seconds: float | None) -> float:
    return DEFAULT_CONNECT_TIMEOUT if seconds is None else min(float(seconds), DEFAULT_CONNECT_TIMEOUT)


def _httpx_fallback_timeout(timeout: Any, client: Any) -> Any:
    """``timeout`` (or the client's, for USE_CLIENT_DEFAULT) with its connect phase capped."""
    base = getattr(client, "timeout", None) if timeout is httpx.USE_CLIENT_DEFAULT else timeout
    try:
        resolved = httpx.Timeout(base)
    except (TypeError, ValueError):
        return timeout
    return httpx.Timeout(
        connect=_capped_connect(resolved.connect),
        read=resolved.read,
        write=resolved.write,
        pool=resolved.pool,
    )


def _aiohttp_fallback_timeout(timeout: Any) -> Any:
    """An aiohttp ``ClientTimeout`` with its connect phases capped."""
    if aiohttp is None or not isinstance(timeout, aiohttp.ClientTimeout):
        return timeout
    return aiohttp.ClientTimeout(
        total=timeout.total,
        connect=_capped_connect(timeout.connect),
        sock_read=timeout.sock_read,
        sock_connect=_capped_connect(timeout.sock_connect),
    )


def _enter_pinned_httpx_stream(
    stack: ExitStack,
    client: httpx.Client,
    method: str,
    url: str,
    headers: dict[str, str] | None,
    accepted_resolved_ips: tuple[str, ...],
    **options: Any,
) -> httpx.Response:
    """Enter ``client.stream`` on the first vetted address that connects."""

    def open_stream(
        transport_url: str,
        transport_headers: dict[str, str] | None,
        sni_hostname: str | None,
        *,
        final: bool,
    ) -> httpx.Response:
        stream_options = dict(options, headers=transport_headers)
        if sni_hostname:
            stream_options["extensions"] = {**(options.get("extensions") or {}), "sni_hostname": sni_hostname}
        if not final:
            stream_options["timeout"] = _httpx_fallback_timeout(
                options.get("timeout", httpx.USE_CLIENT_DEFAULT), client
            )
        return stack.enter_context(client.stream(method, transport_url, **stream_options))

    response = _first_connected(
        _pinned_transport_targets(url, headers, accepted_resolved_ips),
        open_stream,
    )
    if accepted_resolved_ips:
        _restore_httpx_response_url(response, url)
    return response


def _timeout_or_client_default(timeout: Any | None) -> Any:
    """None means the client's configured timeout; httpx itself reads None as no timeout."""
    return httpx.USE_CLIENT_DEFAULT if timeout is None else timeout


def _pins_for_host(
    pins_map: dict[str, set[str]] | None,
    host: str,
) -> set[str] | None:
    if not pins_map:
        return None
    normalized_host = _normalize_dns_pin_host(host)
    for pin_host, pins in pins_map.items():
        if _normalize_dns_pin_host(pin_host) == normalized_host:
            return pins
    return None


def _inject_trace_headers(headers: dict[str, str] | None) -> dict[str, str]:
    out = dict(headers or {})
    if _OTEL_AVAILABLE:
        try:  # best-effort injection
            span = _otel_trace.get_current_span()
            if span is not None:
                ctx = span.get_span_context()
                if ctx and ctx.trace_id:
                    trace_id = format(ctx.trace_id, "032x")
                    span_id = format(ctx.span_id, "016x")
                    out.setdefault("traceparent", f"00-{trace_id}-{span_id}-01")
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            pass
    # Also propagate X-Request-Id from tracing baggage when available
    try:
        tm = get_tracing_manager()
        req_id = tm.get_baggage("request_id")
        if req_id:
            out.setdefault("X-Request-Id", str(req_id))
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return out


def _validate_egress_or_raise(
    url: str,
    *,
    dns_pin_cache: dict[str, tuple[str, ...]] | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
    deadline: float | None = None,
) -> None:
    from urllib.parse import urlparse as _urlparse

    from tldw_Server_API.app.core.Utils.egress import evaluate_url_policy

    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )

    host = ""
    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
        host = ((_urlparse(url).hostname or "").strip())

    cache_host = _normalize_dns_pin_host(host)
    pinned_ips: tuple[str, ...] | None = None
    if dns_pin_cache is not None and cache_host:
        pinned_ips = dns_pin_cache.get(cache_host)

    policy_kwargs: dict[str, Any] = {}
    if deadline is not None:
        if time.monotonic() >= deadline:
            raise NetworkError("TimeoutError")
        policy_kwargs["deadline"] = deadline
    if configured_endpoint is not None:
        policy_kwargs["configured_endpoint"] = configured_endpoint
    if sensitive_observability:
        policy_kwargs["sensitive_observability"] = True
    if pinned_ips:
        policy_kwargs["pinned_resolved_ips"] = pinned_ips
    res = evaluate_url_policy(url, **policy_kwargs)
    if deadline is not None and time.monotonic() >= deadline:
        raise NetworkError("TimeoutError")
    if not pinned_ips:
        if dns_pin_cache is not None and cache_host:
            resolved_ips = tuple(
                str(ip).strip()
                for ip in (getattr(res, "resolved_ips", ()) or ())
                if str(ip).strip()
            )
            if resolved_ips:
                dns_pin_cache[cache_host] = resolved_ips

    if not getattr(res, "allowed", False):
        reason = res.reason or "URL not allowed by egress policy"
        # metrics
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            get_metrics_registry().increment(
                "http_client_egress_denials_total",
                1,
                labels={
                    "reason": "sensitive_endpoint_denied"
                    if sensitive_observability
                    else (reason or "denied")
                },
            )
        if sensitive_observability:
            raise EgressPolicyError(
                "Sensitive endpoint denied by egress policy",
                reason_code=getattr(res, "reason_code", None),
            ) from None
        raise EgressPolicyError(reason, reason_code=getattr(res, "reason_code", None))


async def _avalidate_egress_or_raise(
    url: str,
    *,
    dns_pin_cache: dict[str, tuple[str, ...]] | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
) -> None:
    await asyncio.to_thread(
        _validate_egress_or_raise,
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )


def _is_url_allowed(url: str) -> bool:
    """Lightweight policy check used by simple fetch path (tests monkeypatch this).

    Delegates to the central egress policy evaluator and returns a boolean.
    """
    try:
        from tldw_Server_API.app.core.Utils.egress import evaluate_url_policy
        if _effective_sensitive_observability():
            res = evaluate_url_policy(url, sensitive_observability=True)
        else:
            res = evaluate_url_policy(url)
        return bool(getattr(res, "allowed", False))
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        # Fail closed in strict paths; the simple path's callers expect explicit
        # ValueError on denial and do not rely on exceptions from here.
        return False


def _validate_proxies_or_raise(proxies: str | dict[str, str] | None) -> None:
    if not proxies:
        return
    hosts: set[str] = set()
    if isinstance(proxies, str):
        hosts.add(_parse_host_from_url(proxies))
    elif isinstance(proxies, dict):
        for v in proxies.values():
            hosts.add(_parse_host_from_url(v))
    # Deny by default: if allowlist is empty, proxies are disabled
    if not PROXY_ALLOWLIST:
        raise EgressPolicyError("Proxies not allowed (no allowlist configured)")  # noqa: TRY003
    for h in hosts:
        if not h:
            continue
        if h not in PROXY_ALLOWLIST:
            raise EgressPolicyError(f"Proxy host not in allowlist: {h}")  # noqa: TRY003


def validate_proxies_or_raise(proxies: str | dict[str, str] | None) -> None:
    """Validate outbound proxies through the central egress policy."""
    _validate_proxies_or_raise(proxies)


def _resolve_proxy_for_url(url: str, proxies: str | dict[str, str] | None) -> str | None:
    if not proxies:
        return None
    if isinstance(proxies, str):
        return proxies
    try:
        scheme = (urlparse(url).scheme or "").lower()
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        scheme = ""
    if scheme and scheme in proxies:
        return proxies.get(scheme)
    return proxies.get("http") or proxies.get("https")


def _resolve_redirect_url(base_url: str, location: str) -> str | None:
    try:
        if httpx is not None:
            try:
                return str(httpx.URL(base_url).join(httpx.URL(location)))
            except httpx.InvalidURL:
                return None
        return str(urljoin(base_url, location))
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None


# Headers that carry credentials and must not accompany a redirect hop to a
# different origin (scheme/host/port) — the redirect target would otherwise
# receive the caller's secrets.
SENSITIVE_REDIRECT_HEADERS: frozenset[str] = frozenset({
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "api-key",
    "x-auth-token",
    "zotero-api-key",
    "x-goog-api-key",
    "x-amz-security-token",
    "x-access-token",
    "x-csrf-token",
    "x-xsrf-token",
    "private-token",
    "cookie2",
    "set-cookie",
    "host",
    "origin",
    "referer",
})


def _url_origin(url: str) -> tuple[str, str, int] | None:
    """Return ``(scheme, host, port)`` for *url*, normalizing default ports.

    Returns ``None`` when the URL has no parseable scheme/host.
    """
    try:
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower()
        if not scheme or not host:
            return None
        port = parsed.port
        if port is None:
            port = 443 if scheme == "https" else 80
        return scheme, host, port
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None


def _is_cross_origin(original_url: str, target_url: str) -> bool:
    """Return True when *target_url* has a different origin than *original_url*.

    Unparseable URLs are treated as cross-origin (fail closed).
    """
    original = _url_origin(original_url)
    target = _url_origin(target_url)
    if original is None or target is None:
        return True
    return original != target


def _refuse_cross_origin_hop(original_url: str, hop_url: str, allowed: bool) -> None:
    """Refuse a redirect hop off the original origin when cross-origin hops are not allowed."""
    if not allowed and _is_cross_origin(original_url, hop_url):
        raise EgressPolicyError("Cross-origin redirect refused", reason_code="origin_mismatch")


@overload


def _strip_sensitive_headers_for_cross_origin(
    headers: dict[str, str], *, original_url: str, target_url: str
) -> dict[str, str]: ...


@overload


def _strip_sensitive_headers_for_cross_origin(headers: None, *, original_url: str, target_url: str) -> None: ...


def _strip_sensitive_headers_for_cross_origin(
    headers: dict[str, str] | None,
    *,
    original_url: str,
    target_url: str,
) -> dict[str, str] | None:
    """Drop credential-bearing headers when a request hop leaves the original origin.

    Args:
        headers: Prepared per-hop request headers (may be ``None``).
        original_url: URL of the caller's original request.
        target_url: URL of the hop about to be issued (redirect target).

    Returns:
        *headers* unchanged for same-origin hops; otherwise a copy with the
        :data:`SENSITIVE_REDIRECT_HEADERS` removed (case-insensitive).
    """
    if not headers or not _is_cross_origin(original_url, target_url):
        return headers
    kept: dict[str, str] = {}
    dropped: list[str] = []
    for key, value in headers.items():
        normalized = key.lower().replace("_", "-")
        if normalized in SENSITIVE_REDIRECT_HEADERS or normalized.endswith(
            ("-key", "-token", "-secret", "-password", "-authorization", "-signature", "-credential")
        ):
            dropped.append(key)
        else:
            kept[key] = value
    dropped.sort()
    if dropped:
        observed_target = (
            _SENSITIVE_OBSERVABILITY_URL
            if _effective_sensitive_observability()
            else target_url
        )
        logger.bind(target_host=_parse_host_from_url(observed_target)).debug(
            "Stripped sensitive headers on cross-origin redirect: {}", ", ".join(dropped)
        )
    return kept


def _cookies_for_hop(
    cookies: dict[str, str] | None, *, original_url: str, target_url: str
) -> dict[str, str] | None:
    """Return *cookies* for same-origin hops, ``None`` for cross-origin hops."""
    if cookies and _is_cross_origin(original_url, target_url):
        return None
    return cookies


def _allow_scheme_downgrade() -> bool:
    """Use the same downgrade opt-in as simple fetch."""
    return is_truthy(os.getenv("HTTP_ALLOW_SCHEME_DOWNGRADE", ""))


@dataclass(frozen=True)
class _RedirectHop:
    """Inputs still in scope for this hop. Crossing an origin is irreversible."""

    url: str
    method: str
    headers: dict[str, str] | None
    cookies: dict[str, str] | None = None
    params: dict[str, Any] | None = None
    json: Any = None
    data: Any = None
    files: Any = None
    content: str | bytes | None = None
    isolated: bool = False
    downgrade: bool = False

    def check_downgrade(self) -> None:
        """Check the transition after destination policy so denials retain their specific reason."""
        if self.downgrade and not _allow_scheme_downgrade():
            raise EgressPolicyError("HTTPS downgrade refused", reason_code="origin_mismatch")

    def follow(self, status: int, location: str, *, transport_headers_only: bool = False) -> _RedirectHop:
        """Resolve a Location without rebuilding from the initial request."""
        target = _resolve_redirect_url(self.url, location)
        if not target or _url_origin(target) is None:
            raise NetworkError("Invalid redirect Location header")
        destination = urlsplit(target)
        if destination.username is not None:
            raise EgressPolicyError("Redirect with credentials refused", reason_code="origin_mismatch")

        change_to_get = (status == 303 and self.method != "HEAD") or (
            status in (301, 302) and self.method == "POST"
        )
        method = "GET" if change_to_get else self.method
        crossed = _is_cross_origin(self.url, target)
        if crossed and not change_to_get and (
            method not in {"GET", "HEAD", "OPTIONS"}
            or any(value is not None for value in (self.json, self.data, self.files, self.content))
        ):
            # Never turn a method-preserving redirect into a different operation.
            raise EgressPolicyError("Cross-origin request replay refused", reason_code="origin_mismatch")

        headers = _strip_sensitive_headers_for_cross_origin(
            self.headers, original_url=self.url, target_url=target
        )
        if crossed and transport_headers_only:
            headers = _redirect_boundary_headers(headers)
        if change_to_get or crossed:
            headers = {
                key: value for key, value in (headers or {}).items()
                if not key.lower().startswith("content-")
                and key.lower() not in {"transfer-encoding", "expect", "digest", "trailer"}
            }
        return _RedirectHop(
            url=target,
            method=method,
            headers=headers,
            cookies=_cookies_for_hop(self.cookies, original_url=self.url, target_url=target),
            params=None if crossed or destination.query else self.params,
            json=None if change_to_get else self.json,
            data=None if change_to_get else self.data,
            files=None if change_to_get else self.files,
            content=None if change_to_get else self.content,
            isolated=self.isolated or crossed,
            downgrade=urlsplit(self.url).scheme == "https" and destination.scheme == "http",
        )


def _httpx_hop_client(client: _Client, hop: _RedirectHop) -> _Client:
    """Borrow HTTPX's transport pool without mutating or merging ambient credentials."""
    if not hop.isolated or httpx is None or not isinstance(client, (httpx.Client, httpx.AsyncClient)):
        return client
    # Only the owner closes the shared transport. The public property setters
    # replace the view's defaults, leaving the original jar and hooks untouched.
    view = copy(client)
    view.headers = {}
    view.cookies = {}
    view.auth = httpx.Auth()
    view.params = {}
    view.event_hooks = {"response": client.event_hooks["response"]}
    return view


@asynccontextmanager
async def _async_hop_client(client: Any, hop: _RedirectHop) -> AsyncIterator[Any]:
    """Keep a caller's aiohttp connector, but never expose its jar or default auth."""
    if hop.isolated and aiohttp is not None and isinstance(client, aiohttp.ClientSession):
        async with aiohttp.ClientSession(
            connector=client.connector, connector_owner=False, cookie_jar=aiohttp.DummyCookieJar(),
            timeout=client.timeout,
        ) as session:
            pins = _get_client_cert_pins(client)
            if pins:
                setattr(session, "_tldw_cert_pinning", pins)  # noqa: B010 - dynamic transport metadata
            yield session
    else:
        yield _httpx_hop_client(client, hop)


def _get_response_url(resp: Any, fallback: str) -> str:
    try:
        req = getattr(resp, "request", None)
        url = getattr(req, "url", None)
        if url:
            return str(url)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        url = getattr(resp, "url", None)
        if url:
            return str(url)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return str(fallback)


def _is_aiohttp_client(client: Any) -> bool:
    if aiohttp is None:
        return False
    try:
        return isinstance(client, aiohttp.ClientSession)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return False


def _network_error_classification(exc: BaseException) -> Literal["timeout"] | None:
    """Return stable transport-error metadata without parsing exception text."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    try:
        if httpx is not None and isinstance(exc, httpx.TimeoutException):
            return "timeout"
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        if aiohttp is not None and isinstance(exc, aiohttp.ServerTimeoutError):
            return "timeout"
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _aiohttp_timeout_from_defaults() -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(
        total=None,
        connect=DEFAULT_CONNECT_TIMEOUT,
        sock_connect=DEFAULT_CONNECT_TIMEOUT,
        sock_read=DEFAULT_READ_TIMEOUT,
    )


def _aiohttp_timeout_from_value(timeout: Any | None) -> aiohttp.ClientTimeout | None:
    if aiohttp is None:  # pragma: no cover
        return None
    if timeout is None:
        return _aiohttp_timeout_from_defaults()
    if isinstance(timeout, aiohttp.ClientTimeout):
        return timeout
    if isinstance(timeout, (int, float)):
        return aiohttp.ClientTimeout(total=float(timeout))
    # httpx.Timeout or similar object with connect/read attrs
    connect = getattr(timeout, "connect", None)
    read = getattr(timeout, "read", None)
    return aiohttp.ClientTimeout(
        total=None,
        connect=connect if connect is not None else DEFAULT_CONNECT_TIMEOUT,
        sock_connect=connect if connect is not None else DEFAULT_CONNECT_TIMEOUT,
        sock_read=read if read is not None else DEFAULT_READ_TIMEOUT,
    )


def _aiohttp_ssl_from_verify(verify: Any | None) -> Any | None:
    if aiohttp is None:  # pragma: no cover
        return None
    if verify is None or verify is True:
        return _build_ssl_context(ENFORCE_TLS_MIN, TLS_MIN_VERSION)
    if verify is False:
        return False
    if isinstance(verify, ssl.SSLContext):
        return verify
    if isinstance(verify, str):
        try:
            ctx = ssl.create_default_context(cafile=verify)
            if ENFORCE_TLS_MIN:
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    ctx.minimum_version = _tls_min_version_from_str(TLS_MIN_VERSION)
            return ctx  # noqa: TRY300
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return _build_ssl_context(ENFORCE_TLS_MIN, TLS_MIN_VERSION)
    return _build_ssl_context(ENFORCE_TLS_MIN, TLS_MIN_VERSION)


_AIOHTTP_SESSION_CACHE: dict[int, aiohttp.ClientSession] = {}
_AIOHTTP_SESSION_LOCK = threading.Lock()
_HTTPX_ASYNC_CLIENT_CACHE: dict[tuple[int, Any], httpx.AsyncClient] = {}
_HTTPX_CLIENT_CACHE: dict[Any, httpx.Client] = {}
_HTTPX_CLIENT_LOCK = threading.Lock()


def _normalize_httpx_cache_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        try:
            return tuple(sorted((str(k), str(v)) for k, v in value.items()))
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return repr(value)
    if isinstance(value, ssl.SSLContext):
        return ("sslcontext", id(value))
    return value


def _httpx_cache_key(
    proxies: Any | None,
    verify: Any | None,
    *,
    factory: Any | None = None,
) -> tuple[Any, Any, Any]:
    factory_key: Any = factory
    if factory is not None:
        try:
            hash(factory)
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            factory_key = id(factory)
    return (
        _normalize_httpx_cache_value(proxies),
        _normalize_httpx_cache_value(verify),
        factory_key,
    )


def _get_httpx_async_client(
    *,
    proxies: str | dict[str, str] | None = None,
    verify: bool | str | ssl.SSLContext | None = None,
) -> httpx.AsyncClient:
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    loop = asyncio.get_running_loop()
    key = (id(loop), _httpx_cache_key(proxies, verify, factory=create_async_client))
    with _HTTPX_CLIENT_LOCK:
        client = _HTTPX_ASYNC_CLIENT_CACHE.get(key)
        if client is not None and not getattr(client, "is_closed", False):
            return client
        client = create_async_client(proxies=proxies, verify=verify)
        _HTTPX_ASYNC_CLIENT_CACHE[key] = client
        return client


def _get_httpx_client(
    *,
    proxies: str | dict[str, str] | None = None,
    verify: bool | str | ssl.SSLContext | None = None,
) -> httpx.Client:
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    key = _httpx_cache_key(proxies, verify, factory=create_client)
    with _HTTPX_CLIENT_LOCK:
        client = _HTTPX_CLIENT_CACHE.get(key)
        if client is not None and not getattr(client, "is_closed", False):
            return client
        client = create_client(proxies=proxies, verify=verify)
        _HTTPX_CLIENT_CACHE[key] = client
        return client


def create_aiohttp_session(
    *,
    timeout: float | aiohttp.ClientTimeout | None = None,
    trust_env: bool = DEFAULT_TRUST_ENV,
) -> aiohttp.ClientSession:
    """Create a caller-owned aiohttp session with this module's defaults.

    It carries the default User-Agent, the TLS floor and the ``HTTP_CERT_PINS``
    certificate pins, like the shared session ``afetch`` uses. A number ``timeout``
    is the total timeout; None uses the module defaults. Like ``create_async_client``
    it installs no egress check: send every request through ``afetch``,
    ``astream_bytes`` or ``astream_sse``. The caller closes it.
    """
    if aiohttp is None:  # pragma: no cover
        raise RuntimeError("aiohttp is not available")  # noqa: TRY003
    connector = None
    try:
        ssl_ctx = _build_ssl_context(ENFORCE_TLS_MIN, TLS_MIN_VERSION)
        connector = aiohttp.TCPConnector(
            limit=int(os.getenv("HTTP_MAX_CONNECTIONS", "100")),
            limit_per_host=int(os.getenv("HTTP_MAX_KEEPALIVE_CONNECTIONS", "20")),
            ssl=ssl_ctx if ssl_ctx is not None else True,
        )
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        connector = None
    session = aiohttp.ClientSession(
        connector=connector,
        timeout=_aiohttp_timeout_from_value(timeout),
        trust_env=trust_env,
        headers=_build_default_headers(),
    )
    try:
        env_pins = _parse_pins_from_env()
        if env_pins:
            setattr(session, "_tldw_cert_pinning", env_pins)  # noqa: B010 - dynamic transport metadata
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return session


def _get_aiohttp_session() -> aiohttp.ClientSession:
    loop = asyncio.get_running_loop()
    key = id(loop)
    with _AIOHTTP_SESSION_LOCK:
        session = _AIOHTTP_SESSION_CACHE.get(key)
        if session is not None and not getattr(session, "closed", False):
            return session
        session = create_aiohttp_session()
        _AIOHTTP_SESSION_CACHE[key] = session
        return session


async def shutdown_http_client() -> None:
    if aiohttp is None:
        sessions: list[Any] = []
    else:
        sessions = []
        with _AIOHTTP_SESSION_LOCK:
            sessions = list(_AIOHTTP_SESSION_CACHE.values())
            _AIOHTTP_SESSION_CACHE.clear()
    for session in sessions:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            await session.close()
    async_clients: list[Any] = []
    sync_clients: list[Any] = []
    with _HTTPX_CLIENT_LOCK:
        async_clients = list(_HTTPX_ASYNC_CLIENT_CACHE.values())
        _HTTPX_ASYNC_CLIENT_CACHE.clear()
        sync_clients = list(_HTTPX_CLIENT_CACHE.values())
        _HTTPX_CLIENT_CACHE.clear()
    for client in async_clients:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            await client.aclose()
    for client in sync_clients:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            client.close()


def _iter_file_items(files: Any) -> Iterable[tuple[str, Any]]:
    if files is None:
        return []
    if isinstance(files, dict):
        return list(files.items())
    return list(files)


def _rewind_files(files: Any) -> None:
    for _, spec in _iter_file_items(files):
        try:
            file_obj = spec[1] if isinstance(spec, (tuple, list)) and len(spec) >= 2 else spec
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            continue


def _validate_retry_files_seekable(files: Any, retry: RetryPolicy | None) -> None:
    if files is None or retry is None:
        return
    if not retry.enabled:
        return
    for _, spec in _iter_file_items(files):
        file_obj = spec[1] if isinstance(spec, (tuple, list)) and len(spec) >= 2 else spec
        if hasattr(file_obj, "seekable"):
            try:
                is_seekable = file_obj.seekable()
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as exc:
                raise ValueError(  # noqa: TRY003
                    "File-like object must be seekable when retries are enabled. "
                    "Either disable retries or use a seekable stream."
                ) from exc
            if is_seekable is False:
                raise ValueError(  # noqa: TRY003
                    "File-like object must be seekable when retries are enabled. "
                    "Either disable retries or use a seekable stream."
                )


def _build_aiohttp_form(data: Any | None, files: Any | None) -> aiohttp.FormData | None:
    if aiohttp is None:  # pragma: no cover
        return None
    if files is None:
        return None
    form = aiohttp.FormData()
    if isinstance(data, dict):
        for key, val in data.items():
            form.add_field(str(key), str(val))
    elif isinstance(data, (list, tuple)):
        for key, val in data:
            form.add_field(str(key), str(val))
    elif data is not None:
        form.add_field("data", str(data))
    for name, spec in _iter_file_items(files):
        filename = None
        file_obj = None
        content_type = None
        if isinstance(spec, (tuple, list)):
            if len(spec) >= 1:
                filename = spec[0]
            if len(spec) >= 2:
                file_obj = spec[1]
            if len(spec) >= 3:
                content_type = spec[2]
        else:
            file_obj = spec
        if filename is None:
            filename = getattr(file_obj, "name", None) or "file"
        form.add_field(
            str(name),
            file_obj,
            filename=str(filename),
            content_type=content_type,
        )
    return form


def _build_default_headers(component: str | None = None) -> dict[str, str]:
    # Standardize UA: tldw_server/<version> (<component>)
    version = _get_project_version()
    ua = f"tldw_server/{version} ({component})" if component else f"tldw_server/{version}"
    # Allow env to override completely if provided
    if os.getenv("HTTP_DEFAULT_USER_AGENT"):
        ua = os.getenv("HTTP_DEFAULT_USER_AGENT") or ua
    return {"User-Agent": ua}


def _httpx_limits_default():  # Optional["httpx.Limits"]
    """Return a default httpx.Limits if available; otherwise None.

    Some tests stub `httpx` with minimal objects lacking `Limits`. In that case,
    skip providing limits entirely so the client factory can succeed.
    """
    try:
        _hx = _resolve_httpx()
        if _hx is not None and hasattr(_hx, "Limits"):
            return _hx.Limits(
                max_connections=int(os.getenv("HTTP_MAX_CONNECTIONS", "100")),
                max_keepalive_connections=int(os.getenv("HTTP_MAX_KEEPALIVE_CONNECTIONS", "20")),
            )
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _tls_min_version_from_str(ver: str | None) -> ssl.TLSVersion:
    try:
        v = (ver or "1.2").strip().lower()
        if v in {"1.3", "tls1.3", "tlsv1.3"}:
            return ssl.TLSVersion.TLSv1_3
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return ssl.TLSVersion.TLSv1_2


def _build_ssl_context(enforce_min: bool, min_ver: str | None) -> ssl.SSLContext | None:
    if not enforce_min:
        return None
    ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
    try:
        ctx.minimum_version = _tls_min_version_from_str(min_ver)
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _get_client_cert_pins(client: Any) -> dict[str, set[str]] | None:
    try:
        pins = getattr(client, "_tldw_cert_pinning", None)
        if pins is None:
            return None
        out: dict[str, set[str]] = {}
        for host, vals in pins.items():
            out[_normalize_dns_pin_host(str(host))] = {
                str(v).lower() for v in (vals or set())
            }
        return out  # noqa: TRY300
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None


def _parse_pins_from_env() -> dict[str, set[str]] | None:
    """Parse env-driven certificate pins: HTTP_CERT_PINS="hostA=pinA|pinB,hostB=pinC".

    Returns a mapping host -> set of lowercase sha256 hex pins.
    """
    raw = os.getenv("HTTP_CERT_PINS", "").strip()
    if not raw:
        return None
    out: dict[str, set[str]] = {}
    try:
        parts = [p for p in re.split(r"[,;]", raw) if p]
        for part in parts:
            if "=" not in part:
                continue
            host, pins_str = part.split("=", 1)
            host = _normalize_dns_pin_host(host)
            pins = {p.strip().lower() for p in pins_str.split("|") if p.strip()}
            if host and pins:
                out[host] = pins
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        return None
    return out or None


def _check_cert_pinning(
    host: str,
    port: int,
    pins: set[str],
    min_ver: str | None,
    *,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    accepted_resolved_ips: tuple[str, ...] = (),
    sensitive_observability: bool = False,
    deadline: float | None = None,
) -> None:
    if not host or not pins:
        return
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )

    def pin_timeout() -> float:
        """Share the caller's absolute deadline across pinning I/O."""
        remaining = DEFAULT_CONNECT_TIMEOUT if deadline is None else min(
            DEFAULT_CONNECT_TIMEOUT, deadline - time.monotonic(),
        )
        if remaining <= 0:
            raise NetworkError("TimeoutError")
        return remaining

    try:
        # Enforce egress policy for the pinning connection itself. This guards
        # against any future callers that might invoke pinning without having
        # already passed through the main egress checks.
        try:
            normalized_host = _normalize_dns_pin_host(host)
            url_host = normalized_host
            with suppress(ValueError):
                import ipaddress

                if ipaddress.ip_address(normalized_host).version == 6:
                    url_host = f"[{normalized_host}]"
            url = f"https://{url_host}"
            if port != 443:
                url = f"https://{url_host}:{port}"
            validation_kwargs: dict[str, Any] = {}
            if configured_endpoint is not None:
                validation_kwargs["configured_endpoint"] = configured_endpoint
            if accepted_resolved_ips:
                validation_kwargs["dns_pin_cache"] = {
                    normalized_host: tuple(accepted_resolved_ips)
                }
            if sensitive_observability:
                validation_kwargs["sensitive_observability"] = True
            if deadline is not None:
                validation_kwargs["deadline"] = deadline
            _validate_egress_or_raise(url, **validation_kwargs)
        except (EgressPolicyError, NetworkError):
            raise
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
            raise EgressPolicyError(
                f"TLS pinning egress check failed: {e}",
                reason_code="tls_pin_error",
            ) from e

        ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
        try:
            ctx.minimum_version = _tls_min_version_from_str(min_ver)
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        # Synchronous, and it runs on the event loop in the async paths: every address
        # shares one connect budget (pin_timeout(): DEFAULT_CONNECT_TIMEOUT, capped by the
        # caller's absolute deadline), so the fallback never blocks longer than the single
        # connect did. A separate name: ``deadline`` is the caller's.
        connect_deadline = time.monotonic() + pin_timeout()
        sock = _first_connected(
            [(address,) for address in accepted_resolved_ips[:_PINNED_ADDRESS_ATTEMPTS] or (host,)],
            lambda address, *, final: socket.create_connection(
                (address, port), timeout=max(connect_deadline - time.monotonic(), 0.001)
            ),
            failures=(OSError,),
        )
        with sock:
            if deadline is not None:
                sock.settimeout(pin_timeout())
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                der = ssock.getpeercert(binary_form=True)
        if deadline is not None and time.monotonic() >= deadline:
            raise NetworkError("TimeoutError")
        if not der:
            raise EgressPolicyError(
                "TLS pinning: no certificate presented",
                reason_code="tls_pin_missing",
            )
        fp = hashlib.sha256(der).hexdigest().lower()
        if fp not in pins:
            raise EgressPolicyError(
                "TLS pinning mismatch for host",
                reason_code="tls_pin_mismatch",
            )
    except (EgressPolicyError, NetworkError):
        raise
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
        if deadline is not None and time.monotonic() >= deadline:
            raise NetworkError("TimeoutError") from None
        raise EgressPolicyError(
            f"TLS pinning verification failed: {e}",
            reason_code="tls_pin_error",
        ) from e


def _check_cert_pins_for_url(
    url: str,
    pins_map: dict[str, set[str]] | None,
    *,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    dns_pin_cache: dict[str, tuple[str, ...]],
    sensitive_observability: bool = False,
    deadline: float | None = None,
) -> None:
    """Apply configured certificate pins to one already-validated request hop."""
    if not pins_map:
        return
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or not host:
        return
    pins = _pins_for_host(pins_map, host)
    if not pins:
        return
    _check_cert_pinning(
        host,
        parsed.port or 443,
        pins,
        TLS_MIN_VERSION,
        configured_endpoint=configured_endpoint,
        accepted_resolved_ips=_accepted_ips_for_url(dns_pin_cache, url),
        sensitive_observability=sensitive_observability,
        **({"deadline": deadline} if deadline is not None else {}),
    )


# --------------------------------------------------------------------------------------
# Client factories
# --------------------------------------------------------------------------------------


def _httpx_proxy_options(
    parameters: Mapping[str, inspect.Parameter],
    proxies: str | dict[str, str],
    options: dict[str, Any],
    transport_factory: Callable[..., Any] | None,
) -> dict[str, Any]:
    """Translate validated proxy settings into one supported HTTPX routing policy."""
    if options.get("transport") is not None:
        raise ValueError("HTTPX proxy routes would bypass the supplied transport")
    if isinstance(proxies, str):
        if "proxy" in parameters:
            return {"proxy": proxies}
        if "proxies" in parameters:
            return {"proxies": proxies}
        routes = {"all://": proxies}
    else:
        routes = {}
        for key, value in proxies.items():
            scheme = key.lower().removesuffix("://")
            pattern = f"{scheme}://"
            if scheme not in {"http", "https", "all"} or pattern in routes or not value:
                raise ValueError("Invalid or duplicate HTTPX proxy scheme")
            routes[pattern] = value
        if "proxies" in parameters and "proxy" not in parameters:
            return {"proxies": routes}

    if "mounts" not in parameters or transport_factory is None:
        raise TypeError("HTTPX constructor cannot represent the requested proxy routes")
    settings = {k: options[k] for k in ("verify", "trust_env", "limits", "http2") if k in options}
    result: dict[str, Any] = {}
    if settings.get("trust_env", True):
        # HTTPX otherwise adds environment mounts, including more specific NO_PROXY
        # routes. Preserve environment CA selection without overriding explicit routes.
        result["transport"] = transport_factory(**settings)
    result["mounts"] = {pattern: transport_factory(proxy=url, **settings) for pattern, url in routes.items()}
    return result


def _instantiate_client(factory: Callable[..., _Client], kwargs: dict[str, Any]) -> _Client:
    """Construct once. Never interpret an internal TypeError as an unsupported option."""
    from tldw_Server_API.app.core.Utils.egress import public_url_policy_active

    parameters = inspect.signature(factory).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    # Simple fetch supplies only a subset of these keys. The convenience
    # factories also request defaults by passing None. Never filter an explicit
    # option just because a partial constructor does not declare it.
    supported = set(kwargs if accepts_kwargs else parameters)
    if public_url_policy_active():
        supported.update({"headers", "trust_env"})
    defaults = {key for key, value in kwargs.items() if value is None and key in supported}
    options = {key: value for key, value in kwargs.items() if value is not None}
    proxies = options.pop("proxies", None)
    if "trust_env" in defaults:
        options["trust_env"] = DEFAULT_TRUST_ENV
    if "timeout" in defaults:
        options["timeout"] = (
            _httpx_timeout_from_defaults() if hasattr(_resolve_httpx(), "Timeout") else DEFAULT_READ_TIMEOUT
        )
    if "limits" in defaults and (limits := _httpx_limits_default()) is not None:
        options["limits"] = limits
    if "http2" in defaults:
        options["http2"] = True
    if "follow_redirects" in defaults:
        options["follow_redirects"] = False
    if "headers" in defaults or "headers" in options:
        options["headers"] = {**_build_default_headers(), **(options.get("headers") or {})}
    if "event_hooks" not in supported:
        options.pop("event_hooks", None)

    if options.get("http2"):
        try:
            import h2  # noqa: F401 -- importing h2 verifies HTTP/2 support before client construction
        except ImportError:
            options["http2"] = False

    if proxies:
        hx = _resolve_httpx()
        transport_name = "AsyncHTTPTransport" if factory is getattr(hx, "AsyncClient", None) else "HTTPTransport"
        options.update(_httpx_proxy_options(parameters, proxies, options, getattr(hx, transport_name, None)))
    return factory(**options)


def create_async_client(
    *,
    timeout: float | httpx.Timeout | None = None,
    limits: httpx.Limits | None = None,
    base_url: str | None = None,
    proxies: str | dict[str, str] | None = None,
    trust_env: bool | None = None,
    http2: bool | None = None,
    http3: bool = False,  # placeholder for future
    headers: dict[str, str] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    enforce_tls_min_version: bool = ENFORCE_TLS_MIN,
    tls_min_version: str = TLS_MIN_VERSION,
    cert_pinning: dict[str, set[str]] | None = None,
    error_body_max_bytes: int = DEFAULT_ERROR_BODY_MAX_BYTES,
    verify: bool | str | ssl.SSLContext | None = None,
) -> httpx.AsyncClient:
    """Create a client with optional allowlisted proxy URLs by scheme.

    A proxy and a custom transport are mutually exclusive. Omitted options
    use the configured environment policy and enable HTTP/2 when available.
    """
    _hx = _resolve_httpx()
    if _hx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    _validate_proxies_or_raise(proxies)
    verify_ctx = _build_ssl_context(enforce_tls_min_version, tls_min_version)
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "limits": limits,
        "trust_env": trust_env,
        "http2": http2,
        "proxies": proxies,
        "headers": headers,
        "transport": transport,
    }
    kwargs["event_hooks"] = {"response": [_capture_error_body_hook_async]}
    if verify is not None:
        kwargs["verify"] = verify
    elif verify_ctx is not None:
        kwargs["verify"] = verify_ctx
    if base_url is not None:
        kwargs["base_url"] = base_url
    if TYPE_CHECKING:
        client_factory = httpx.AsyncClient
    else:
        client_factory = getattr(_hx, "AsyncClient", object)
    _bind_error_sample_limit(kwargs["event_hooks"], error_body_max_bytes)
    client = _instantiate_client(client_factory, kwargs)
    try:
        if cert_pinning:
            setattr(client, "_tldw_cert_pinning", cert_pinning)  # noqa: B010 - dynamic transport metadata
        else:
            env_pins = _parse_pins_from_env()
            if env_pins:
                setattr(client, "_tldw_cert_pinning", env_pins)  # noqa: B010 - dynamic transport metadata
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return client


def create_client(
    *,
    timeout: float | httpx.Timeout | None = None,
    limits: httpx.Limits | None = None,
    base_url: str | None = None,
    proxies: str | dict[str, str] | None = None,
    trust_env: bool | None = None,
    http2: bool | None = None,
    http3: bool = False,  # placeholder for future
    headers: dict[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    follow_redirects: bool | None = None,
    enforce_tls_min_version: bool = ENFORCE_TLS_MIN,
    tls_min_version: str = TLS_MIN_VERSION,
    cert_pinning: dict[str, set[str]] | None = None,
    error_body_max_bytes: int = DEFAULT_ERROR_BODY_MAX_BYTES,
    verify: bool | str | ssl.SSLContext | None = None,
) -> httpx.Client:
    """Create a client with optional allowlisted proxy URLs by scheme.

    A proxy and a custom transport are mutually exclusive. Omitted options
    use the configured environment policy and enable HTTP/2 when available.
    """
    _hx = _resolve_httpx()
    if _hx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    _validate_proxies_or_raise(proxies)
    verify_ctx = _build_ssl_context(enforce_tls_min_version, tls_min_version)
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "limits": limits,
        "trust_env": trust_env,
        "http2": http2,
        "proxies": proxies,
        "headers": headers,
        "transport": transport,
        "follow_redirects": follow_redirects,
    }
    kwargs["event_hooks"] = {"response": [_capture_error_body_hook]}
    if verify is not None:
        kwargs["verify"] = verify
    elif verify_ctx is not None:
        kwargs["verify"] = verify_ctx
    if base_url is not None:
        kwargs["base_url"] = base_url
    # Debug which factory is being used, to verify test monkeypatches
    try:
        from loguru import logger as _logger  # local import to avoid global cost
        _logger.debug("http_client.create_client: httpx.Client factory={} kwargs_keys={}", getattr(_hx, "Client", None), list(kwargs.keys()))
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    if TYPE_CHECKING:
        client_factory = httpx.Client
    else:
        client_factory = getattr(_hx, "Client", object)
    _bind_error_sample_limit(kwargs["event_hooks"], error_body_max_bytes)
    client = _instantiate_client(client_factory, kwargs)
    try:
        if cert_pinning:
            setattr(client, "_tldw_cert_pinning", cert_pinning)  # noqa: B010 - dynamic transport metadata
        else:
            env_pins = _parse_pins_from_env()
            if env_pins:
                setattr(client, "_tldw_cert_pinning", env_pins)  # noqa: B010 - dynamic transport metadata
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
        pass
    return client


# --------------------------------------------------------------------------------------
# Transport-only IO helpers (no policy enforcement)
# --------------------------------------------------------------------------------------

def _httpx_request_with_deadline(
    *,
    client: httpx.Client,
    deadline: float,
    proxies: str | dict[str, str] | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Run cancellable bounded I/O without retaining a client on a closed loop.

    Sync callers only, on a thread with no running event loop (a worker thread, or an
    ``asyncio.to_thread``/bounded-pool offload). On a loop thread this would block that loop
    for the whole deadline, so it raises RuntimeError instead (review M8).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "A deadline-bounded sync fetch cannot run on a thread with a running event loop; "
            "offload it to a worker thread."
        )

    async def read() -> httpx.Response:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Request deadline exceeded")
        async with _stream_timeout(remaining):
            async with create_async_client(
                timeout=kwargs.get("timeout"),
                proxies=proxies,
                cert_pinning=_get_client_cert_pins(client),
            ) as async_client:
                return await _httpx_arequest_io(client=async_client, **kwargs)

    return asyncio.run(read())


def _httpx_request_io(
    *,
    client: httpx.Client,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    follow_redirects: bool = False,
    accepted_resolved_ips: tuple[str, ...] = (),
    max_response_bytes: int | None = None,
    on_response_chunk: Callable[[int], None] | None = None,
) -> httpx.Response:
    method_upper = str(method).upper()
    body_kwargs: dict[str, Any] = {"content": content} if content is not None else {}
    request_timeout = _timeout_or_client_default(timeout)
    targets = _pinned_transport_targets(url, headers, accepted_resolved_ips)
    if max_response_bytes is not None:
        if type(max_response_bytes) is not int or max_response_bytes < 0:
            raise ValueError("max_response_bytes must be a non-negative integer")
        bound = max_response_bytes

        def read_bounded(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            sni_hostname: str | None,
            *,
            final: bool,
        ) -> httpx.Response:
            stream_kwargs: dict[str, Any] = {
                "headers": _force_identity_accept_encoding(pinned_headers),
                "cookies": cookies,
                "params": params,
                "json": json,
                "data": data,
                **body_kwargs,
                "files": files,
                "timeout": request_timeout if final else _httpx_fallback_timeout(request_timeout, client),
                "follow_redirects": follow_redirects,
                "extensions": {_BOUNDED_RESPONSE_EXTENSION: True},
            }
            if sni_hostname:
                stream_kwargs["extensions"]["sni_hostname"] = sni_hostname
            with client.stream(method_upper, transport_url, **stream_kwargs) as streamed:
                body = b""
                if 200 <= int(streamed.status_code) < 300:
                    if _uses_compressed_content_encoding(streamed.headers):
                        raise NetworkError(
                            "Compressed responses are not allowed with max_response_bytes"
                        )
                    try:
                        chunks = streamed.iter_raw(chunk_size=65_536) if on_response_chunk else streamed.iter_raw()
                        body = _read_bounded_chunks(chunks, bound, on_response_chunk=on_response_chunk)
                    except ValueError as exc:
                        raise NetworkError("Response exceeds max_response_bytes limit") from exc
                copied_headers = httpx.Headers(streamed.headers)
                bounded = httpx.Response(
                    status_code=streamed.status_code,
                    content=body,
                    request=streamed.request,
                    extensions=streamed.extensions,
                    history=streamed.history,
                )
                bounded.headers = copied_headers
            return bounded

        response = _first_connected(targets, read_bounded)
        if accepted_resolved_ips:
            _restore_httpx_response_url(response, url)
        return response
    if accepted_resolved_ips:

        def send(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            sni_hostname: str | None,
            *,
            final: bool,
        ) -> httpx.Response:
            return client.request(
                method_upper,
                transport_url,
                headers=pinned_headers,
                cookies=cookies,
                params=params,
                json=json,
                data=data,
                **body_kwargs,
                files=files,
                timeout=request_timeout if final else _httpx_fallback_timeout(request_timeout, client),
                follow_redirects=follow_redirects,
                extensions={"sni_hostname": sni_hostname},
            )

        response = _first_connected(targets, send)
        _restore_httpx_response_url(response, url)
        return response
    if method_upper == "POST" and hasattr(client, "post"):
        return client.post(
            url,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            **body_kwargs,
            files=files,
            timeout=request_timeout,
            follow_redirects=follow_redirects,
        )
    if method_upper == "GET" and content is None and hasattr(client, "get"):
        return client.get(
            url,
            headers=headers,
            cookies=cookies,
            params=params,
            timeout=request_timeout,
            follow_redirects=follow_redirects,
        )
    req_kwargs: dict[str, Any] = {
        "headers": headers,
        "cookies": cookies,
        "params": params,
        "json": json,
        "data": data,
        **body_kwargs,
        "files": files,
        "timeout": request_timeout,
        "follow_redirects": follow_redirects,
    }
    return client.request(method_upper, url, **req_kwargs)


async def _httpx_arequest_io(
    *,
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    follow_redirects: bool = False,
    verify: bool | str | ssl.SSLContext | None = None,
    accepted_resolved_ips: tuple[str, ...] = (),
    max_response_bytes: int | None = None,
    on_response_chunk: Callable[[int], None] | None = None,
    consume_response: ResponseConsumer | None = None,
) -> httpx.Response:
    method_upper = str(method).upper()
    # Only sent when set, so client stubs that predate ``content`` keep working.
    body_kwargs: dict[str, Any] = {"content": content} if content is not None else {}
    request_timeout = _timeout_or_client_default(timeout)
    if consume_response is not None:
        async with _httpx_stream_io(
            client=client,
            method=method_upper,
            url=url,
            headers=headers,
            cookies=cookies,
            params=params,
            timeout=request_timeout,
            accepted_resolved_ips=accepted_resolved_ips,
        ) as (response, _):
            await _consume_successful_response(response, consume_response)
            return response
    targets = _pinned_transport_targets(url, headers, accepted_resolved_ips)
    if max_response_bytes is not None:
        if type(max_response_bytes) is not int or max_response_bytes < 0:
            raise ValueError("max_response_bytes must be a non-negative integer")
        bound = max_response_bytes

        async def read_bounded(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            sni_hostname: str | None,
            *,
            final: bool,
        ) -> httpx.Response:
            stream_kwargs: dict[str, Any] = {
                "headers": _force_identity_accept_encoding(pinned_headers),
                "cookies": cookies,
                "params": params,
                "json": json,
                "data": data,
                **body_kwargs,
                "files": files,
                "timeout": request_timeout if final else _httpx_fallback_timeout(request_timeout, client),
                "follow_redirects": follow_redirects,
            }
            stream_kwargs["extensions"] = {
                _BOUNDED_RESPONSE_EXTENSION: True,
            }
            if sni_hostname:
                stream_kwargs["extensions"]["sni_hostname"] = sni_hostname
            async with client.stream(
                method_upper,
                transport_url,
                **stream_kwargs,
            ) as streamed:
                body = bytearray()
                if 200 <= int(streamed.status_code) < 300:
                    if _uses_compressed_content_encoding(streamed.headers):
                        raise NetworkError(
                            "Compressed responses are not allowed with "
                            "max_response_bytes"
                        )
                    chunks = streamed.aiter_raw(chunk_size=65_536) if on_response_chunk else streamed.aiter_raw()
                    async for chunk in chunks:
                        _observe_response_chunk(on_response_chunk, len(chunk))
                        if len(body) + len(chunk) > bound:
                            raise ResponseTooLargeError(
                                "Response exceeds max_response_bytes limit"
                            )
                        body.extend(chunk)
                copied_headers = httpx.Headers(streamed.headers)
                bounded = httpx.Response(
                    status_code=streamed.status_code,
                    content=bytes(body),
                    request=streamed.request,
                    extensions=streamed.extensions,
                    history=streamed.history,
                )
                bounded.headers = copied_headers
            return bounded

        response = await _afirst_connected(targets, read_bounded)
        if accepted_resolved_ips:
            _restore_httpx_response_url(response, url)
        return response
    if accepted_resolved_ips:

        async def send(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            sni_hostname: str | None,
            *,
            final: bool,
        ) -> httpx.Response:
            return await client.request(
                method_upper,
                transport_url,
                headers=pinned_headers,
                cookies=cookies,
                params=params,
                json=json,
                data=data,
                **body_kwargs,
                files=files,
                timeout=request_timeout if final else _httpx_fallback_timeout(request_timeout, client),
                follow_redirects=follow_redirects,
                extensions={"sni_hostname": sni_hostname},
            )

        response = await _afirst_connected(targets, send)
        _restore_httpx_response_url(response, url)
        return response
    if method_upper == "POST" and hasattr(client, "post") and verify is None:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            logger.debug("afetch io: using AsyncClient.post")
        return await client.post(
            url,
            headers=headers,
            cookies=cookies,
            params=params,
            json=json,
            data=data,
            **body_kwargs,
            files=files,
            timeout=request_timeout,
            follow_redirects=follow_redirects,
        )
    if method_upper == "GET" and hasattr(client, "get") and verify is None:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            logger.debug("afetch io: using AsyncClient.get")
        return await client.get(
            url,
            headers=headers,
            cookies=cookies,
            params=params,
            timeout=request_timeout,
            follow_redirects=follow_redirects,
        )
    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
        logger.debug("afetch io: using AsyncClient.request")
    req_kwargs: dict[str, Any] = {
        "headers": headers,
        "cookies": cookies,
        "params": params,
        "json": json,
        "data": data,
        **body_kwargs,
        "files": files,
        "timeout": request_timeout,
        "follow_redirects": follow_redirects,
    }
    return await client.request(method_upper, url, **req_kwargs)


async def _aiohttp_request_io(
    *,
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    ssl_override: Any | None = None,
    accepted_resolved_ips: tuple[str, ...] = (),
    max_response_bytes: int | None = None,
    on_response_chunk: Callable[[int], None] | None = None,
    consume_response: ResponseConsumer | None = None,
) -> _AiohttpResponse:
    original_url = url
    targets = _pinned_transport_targets(url, headers, accepted_resolved_ips)
    if max_response_bytes is not None:
        if type(max_response_bytes) is not int or max_response_bytes < 0:
            raise ValueError("max_response_bytes must be a non-negative integer")
    req_timeout = _aiohttp_timeout_from_value(timeout)

    async def send(
        transport_url: str,
        pinned_headers: dict[str, str] | None,
        server_hostname: str | None,
        *,
        final: bool,
    ) -> _AiohttpResponse:
        if max_response_bytes is not None:
            pinned_headers = _force_identity_accept_encoding(pinned_headers)
        proxy = _resolve_proxy_for_url(transport_url, proxies)
        req_kwargs: dict[str, Any] = {
            "headers": pinned_headers,
            "cookies": cookies,
            "params": params,
            "timeout": req_timeout if final else _aiohttp_fallback_timeout(req_timeout),
            "allow_redirects": False,
        }
        if max_response_bytes is not None or consume_response is not None:
            req_kwargs["auto_decompress"] = False
        if proxy:
            req_kwargs["proxy"] = proxy
        if ssl_override is not None:
            req_kwargs["ssl"] = ssl_override
        if server_hostname and urlsplit(original_url).scheme.lower() == "https":
            req_kwargs["server_hostname"] = server_hostname
        if files is not None:
            _rewind_files(files)
            req_kwargs["data"] = _build_aiohttp_form(data, files)
        else:
            if json is not None:
                req_kwargs["json"] = json
            if data is not None:
                req_kwargs["data"] = data
            if content is not None:
                req_kwargs["data"] = content
        async with session.request(str(method).upper(), transport_url, **req_kwargs) as resp:
            if consume_response is not None:
                body = b""
            elif max_response_bytes is None:
                body = await resp.read()
            else:
                bounded_body = bytearray()
                if 200 <= int(getattr(resp, "status", 0)) < 300:
                    if _uses_compressed_content_encoding(resp.headers):
                        raise NetworkError(
                            "Compressed responses are not allowed with "
                            "max_response_bytes"
                        )
                    while True:
                        remaining = max_response_bytes - len(bounded_body)
                        chunk = await resp.content.read(min(65_536, remaining + 1))
                        if not chunk:
                            break
                        _observe_response_chunk(on_response_chunk, len(chunk))
                        if len(bounded_body) + len(chunk) > max_response_bytes:
                            raise ResponseTooLargeError(
                                "Response exceeds max_response_bytes limit"
                            )
                        bounded_body.extend(chunk)
                body = bytes(bounded_body)
            wrapped = _AiohttpResponse(resp, body, streaming=consume_response is not None)
            if accepted_resolved_ips:
                wrapped.url = original_url
                wrapped.request.url = original_url
            if consume_response is not None:
                try:
                    await _consume_successful_response(wrapped, consume_response)
                finally:
                    wrapped._closed = True
            return wrapped

    return await _afirst_connected(targets, send)


@asynccontextmanager
async def _httpx_stream_io(
    *,
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    chunk_size: int | None = None,
    accepted_resolved_ips: tuple[str, ...] = (),
) -> AsyncIterator[tuple[httpx.Response, AsyncIterator[bytes]]]:
    original_url = url
    async with AsyncExitStack() as stack:

        async def open_stream(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            sni_hostname: str | None,
            *,
            final: bool,
        ) -> httpx.Response:
            extensions: dict[str, Any] = {"tldw_stream_response": True}
            if sni_hostname:
                extensions["sni_hostname"] = sni_hostname
            return await stack.enter_async_context(
                client.stream(
                    str(method).upper(),
                    transport_url,
                    headers=pinned_headers,
                    cookies=cookies,
                    params=params,
                    json=json,
                    data=data,
                    files=files,
                    timeout=timeout if final else _httpx_fallback_timeout(timeout, client),
                    follow_redirects=False,
                    extensions=extensions,
                )
            )

        resp = await _afirst_connected(
            _pinned_transport_targets(url, headers, accepted_resolved_ips),
            open_stream,
        )
        if accepted_resolved_ips:
            _restore_httpx_response_url(resp, original_url)
        if chunk_size is None:
            yield resp, resp.aiter_bytes()
        else:
            yield resp, resp.aiter_bytes(chunk_size)


@asynccontextmanager
async def _aiohttp_stream_io(
    *,
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    ssl_override: Any | None = None,
    chunk_size: int | None = None,
    accepted_resolved_ips: tuple[str, ...] = (),
) -> AsyncIterator[tuple[Any, AsyncIterator[bytes]]]:
    original_url = url
    req_timeout = _aiohttp_timeout_from_value(timeout)
    async with AsyncExitStack() as stack:

        async def open_stream(
            transport_url: str,
            pinned_headers: dict[str, str] | None,
            server_hostname: str | None,
            *,
            final: bool,
        ) -> Any:
            proxy = _resolve_proxy_for_url(transport_url, proxies)
            req_kwargs: dict[str, Any] = {
                "headers": pinned_headers,
                "cookies": cookies,
                "params": params,
                "timeout": req_timeout if final else _aiohttp_fallback_timeout(req_timeout),
                "allow_redirects": False,
            }
            if proxy:
                req_kwargs["proxy"] = proxy
            if ssl_override is not None:
                req_kwargs["ssl"] = ssl_override
            if server_hostname and urlsplit(original_url).scheme.lower() == "https":
                req_kwargs["server_hostname"] = server_hostname
            if files is not None:
                _rewind_files(files)
                req_kwargs["data"] = _build_aiohttp_form(data, files)
            else:
                if json is not None:
                    req_kwargs["json"] = json
                if data is not None:
                    req_kwargs["data"] = data
            return await stack.enter_async_context(
                session.request(str(method).upper(), transport_url, **req_kwargs)
            )

        resp = await _afirst_connected(
            _pinned_transport_targets(url, headers, accepted_resolved_ips),
            open_stream,
        )
        if chunk_size is None:
            yield resp, resp.content.iter_any()
        else:
            yield resp, resp.content.iter_chunked(chunk_size)


@asynccontextmanager
async def _preserve_terminal_status_during_stream_cleanup(
    stream_context: Any,
) -> AsyncIterator[Any]:
    """Keep an observed terminal HTTP status authoritative over cleanup errors."""
    terminal_error: _TerminalHTTPStatusError | None = None
    try:
        async with stream_context as stream:
            try:
                yield stream
            except _TerminalHTTPStatusError as exc:
                terminal_error = exc
    except asyncio.CancelledError:
        raise
    except _STREAM_CLEANUP_TRANSPORT_EXCEPTIONS:
        if terminal_error is None:
            raise
    if terminal_error is not None:
        raise terminal_error from None


async def _iter_sse_events_from_bytes(
    byte_iter: AsyncIterator[bytes],
    *,
    on_body_started: Callable[[], None] | None = None,
) -> AsyncGenerator[SSEEvent, None]:
    """Parse SSE events and report the first non-empty response body chunk."""
    buffer = ""
    iterator = byte_iter.__aiter__()
    try:
        async for chunk in iterator:
            if not chunk:
                continue
            if on_body_started is not None:
                on_body_started()
                on_body_started = None
            try:
                text = chunk.decode("utf-8", errors="replace")
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                raise StreamingProtocolError(f"Failed to decode SSE chunk: {e}")  # noqa: B904, TRY003
            buffer += text
            while "\n\n" in buffer or "\r\n\r\n" in buffer:
                if "\r\n\r\n" in buffer and (
                    "\n\n" not in buffer
                    or buffer.index("\r\n\r\n") < buffer.index("\n\n")
                ):
                    raw, buffer = buffer.split("\r\n\r\n", 1)
                else:
                    raw, buffer = buffer.split("\n\n", 1)
                event = _parse_sse_event(raw)
                if event is not None:
                    yield event
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


def _stream_timeout_values(timeout: Any | None) -> tuple[float, float]:
    first_byte_timeout = DEFAULT_CONNECT_TIMEOUT
    idle_timeout = DEFAULT_READ_TIMEOUT
    if timeout is None:
        return first_byte_timeout, idle_timeout
    if isinstance(timeout, (int, float)):
        idle_timeout = float(timeout)
        return first_byte_timeout, idle_timeout
    connect = getattr(timeout, "connect", None)
    if connect is None:
        connect = getattr(timeout, "sock_connect", None)
    read = getattr(timeout, "read", None)
    if read is None:
        read = getattr(timeout, "sock_read", None)
    if connect is not None:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            first_byte_timeout = float(connect)
    if read is not None:
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            idle_timeout = float(read)
    return first_byte_timeout, idle_timeout


async def _iter_bytes_with_timeouts(
    byte_iter: AsyncIterator[bytes],
    timeout: Any | None,
) -> AsyncGenerator[bytes, None]:
    first_timeout, idle_timeout = _stream_timeout_values(timeout)
    first_timeout = max(0.001, float(first_timeout))
    idle_timeout = max(0.001, float(idle_timeout))
    first = True
    iterator = byte_iter.__aiter__()
    try:
        while True:
            timeout_s = first_timeout if first else idle_timeout
            try:
                async with _stream_timeout(timeout_s):
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError as exc:
                phase = "first_byte" if first else "idle"
                raise NetworkError(f"StreamTimeout:{phase}") from exc
            first = False
            yield chunk
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


_SAFE_SENSITIVE_SSE_ERRORS = frozenset(
    {
        "Invalid redirect Location header",
        "Redirect without Location header",
        "StreamTimeout:first_byte",
        "StreamTimeout:idle",
        "Too many redirects",
    }
)


def _sse_network_error(exc: BaseException, *, sensitive_observability: bool) -> NetworkError:
    """Normalize SSE failures without exposing endpoint-bearing transport details."""
    message = str(exc)
    if not sensitive_observability or message in _SAFE_SENSITIVE_SSE_ERRORS:
        return NetworkError(message)
    return NetworkError(exc.__class__.__name__)


# --------------------------------------------------------------------------------------
# Core request helpers (sync/async) with retries + redirects + egress checks
# --------------------------------------------------------------------------------------


async def _afetch_httpx(
    *,
    method: str,
    url: str,
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    allow_redirects: bool = True,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    verify: bool | str | ssl.SSLContext | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
    **response_options: Unpack[_AsyncResponseOptions],
) -> httpx.Response:
    """Async httpx request with retries and egress enforcement.

    ``max_response_bytes`` requests identity encoding and bounds application
    response-body accumulation while streaming successful responses. Encoded
    successful responses are rejected; bounded non-2xx responses are returned
    with an empty body.

    Raises ValueError when retries are enabled and a file-like object in `files`
    is not seekable: "File-like object must be seekable when retries are enabled.
    Either disable retries or use a seekable stream."
    """
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    retry = retry or RetryPolicy()
    _validate_retry_files_seekable(files, retry)
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)

    attempts = max(1, retry.attempts)
    sleep_s = 0.0
    t0 = time.time()
    last_exc: Exception | None = None
    tm = get_tracing_manager()
    observability_url = _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else url
    method_upper = str(method).upper()
    _head_disable_h2_tried = False
    _head_get_range_tried = False

    async def _do_once(
        ac: httpx.AsyncClient, target_url: str
    ) -> tuple[httpx.Response | None, str, Literal["timeout"] | None]:
        req_headers = _inject_trace_headers(hop.headers)
        req_cookies = hop.cookies
        # Parity with other paths: drop 'zstd' from Accept-Encoding for httpx
        try:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                logger.debug(
                    f"afetch _do_once: method={method_upper} "
                    f"url={_sanitize_url_for_logs(observability_url)}"
                )
            req_headers = _sanitize_accept_encoding_for_backend(req_headers, "httpx")
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            pass
        try:
            # Optional cert pinning per host
            try:
                pins_map = cert_pinning or _get_client_cert_pins(ac)
                if pins_map:
                    u = httpx.URL(target_url)
                    if u.scheme.lower() == "https":
                        host = (u.host or "").lower()
                        pins = _pins_for_host(pins_map, host)
                        if pins:
                            _check_cert_pinning(
                                host,
                                int(u.port or 443),
                                pins,
                                TLS_MIN_VERSION,
                                configured_endpoint=configured_endpoint,
                                accepted_resolved_ips=_accepted_ips_for_url(
                                    dns_pin_cache, target_url
                                ),
                                sensitive_observability=sensitive_observability,
                            )
            except EgressPolicyError:
                raise
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                return None, e.__class__.__name__, _network_error_classification(e)
            r = await _httpx_arequest_io(
                client=_httpx_hop_client(ac, hop),
                method=hop.method,
                url=target_url,
                headers=req_headers,
                cookies=req_cookies,
                params=hop.params,
                json=hop.json,
                data=hop.data,
                content=hop.content,
                files=hop.files,
                timeout=timeout,
                follow_redirects=False,
                verify=verify,
                accepted_resolved_ips=_accepted_ips_for_url(
                    dns_pin_cache,
                    target_url,
                ),
                **response_options,
            )
            return r, "ok", None  # noqa: TRY300
        except _ResponseConsumerFailure as exc:
            raise exc.error from exc.error.__cause__
        except (EgressPolicyError, ResponseTooLargeError):
            raise
        except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
            # Let callers see HTTPStatusError directly so that adapters/tests
            # can distinguish 4xx/5xx responses from transport failures. All
            # other exceptions are normalized into a NetworkError reason.
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                if _opaque_stt_endpoint_id() is not None:
                    logger.debug(
                        "planned STT HTTP transport exception"
                    )
                else:
                    logger.debug(
                        "afetch _do_once: caught exception {}",
                        type(e).__name__,
                    )
            try:
                _hx = _resolve_httpx()
                if _hx is not None and isinstance(e, getattr(_hx, "HTTPStatusError", Exception)):
                    raise
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                # If httpx cannot be resolved for some reason, fall back to
                # treating the error as a generic network failure.
                pass
            # Classify DNS resolution errors explicitly so that retry logic
            # can treat them as permanent failures.
            try:
                if _is_dns_resolution_error(e):
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        setattr(e, "_tldw_dns_resolution", True)  # noqa: B010 - dynamic transport metadata
                    return None, "DNSResolutionError", _network_error_classification(e)
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                pass
            return None, e.__class__.__name__, _network_error_classification(e)

    # Create ephemeral client if none provided
    need_close = False
    ac = client
    if ac is None:
        ac = _get_httpx_async_client(proxies=proxies, verify=verify)
        need_close = False

    try:
        async with _async_http_client_observability_span(
            tm,
            "http.client",
            sensitive_observability=sensitive_observability,
            attributes=_http_trace_attributes(method, url),
        ):
            for attempt in range(1, attempts + 1):
                last_exc = None
                hop = _RedirectHop(url, method_upper, headers, cookies, params, json, data, files, content)
                cur_url = url
                redirects = 0

                # Manual redirect handling inside each attempt
                while True:
                    await _avalidate_egress_or_raise(
                        cur_url,
                        dns_pin_cache=dns_pin_cache,
                        configured_endpoint=configured_endpoint,
                        sensitive_observability=sensitive_observability,
                    )
                    hop.check_downgrade()
                    resp, reason, classification = await _do_once(ac, cur_url)
                    if resp is None:
                        # Special HEAD fallbacks: disable HTTP/2, then GET with Range 0-0
                        if hop.method == "HEAD":
                            if not _head_disable_h2_tried:
                                _head_disable_h2_tried = True
                                try:
                                    if need_close:
                                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                            await ac.aclose()
                                    ac = create_async_client(proxies=proxies, http2=False)
                                    need_close = True
                                    # Retry immediately inside same attempt
                                    continue
                                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                    pass
                            if not _head_get_range_tried:
                                _head_get_range_tried = True
                                try:
                                    await _avalidate_egress_or_raise(
                                        cur_url,
                                        dns_pin_cache=dns_pin_cache,
                                        configured_endpoint=configured_endpoint,
                                        sensitive_observability=sensitive_observability,
                                    )
                                    _check_cert_pins_for_url(
                                        cur_url,
                                        cert_pinning or _get_client_cert_pins(ac),
                                        configured_endpoint=configured_endpoint,
                                        dns_pin_cache=dns_pin_cache,
                                        sensitive_observability=sensitive_observability,
                                    )
                                    req_headers = _inject_trace_headers(hop.headers)
                                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                        req_headers = _sanitize_accept_encoding_for_backend(req_headers, "httpx")
                                    req_headers.setdefault("Range", "bytes=0-0")
                                    # Use a small per-request timeout specifically for this fallback
                                    try:
                                        _head_fb_to = float(os.getenv("HTTP_HEAD_RANGE_FALLBACK_TIMEOUT", "5"))
                                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                        _head_fb_to = 5.0
                                    r2 = await _httpx_arequest_io(
                                        client=_httpx_hop_client(ac, hop),
                                        method="GET",
                                        url=cur_url,
                                        headers=req_headers,
                                        cookies=hop.cookies,
                                        params=hop.params,
                                        json=hop.json,
                                        data=hop.data,
                                        content=hop.content,
                                        files=hop.files,
                                        timeout=_head_fb_to,
                                        follow_redirects=False,
                                        verify=verify,
                                        accepted_resolved_ips=_accepted_ips_for_url(
                                            dns_pin_cache,
                                            cur_url,
                                        ),
                                        **response_options,
                                    )
                                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                        tm.set_attributes({"http.status_code": int(r2.status_code)})
                                    _log_outbound_request(
                                        method="GET",
                                        url=observability_url,
                                        status_code=int(r2.status_code),
                                        start_time=t0,
                                        attempt=attempt,
                                        last_retry_delay_s=sleep_s,
                                    )
                                    return r2  # noqa: TRY300
                                except EgressPolicyError:
                                    raise
                                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                    pass
                        # network exception occurred (no HEAD fallback succeeded)
                        last_exc = NetworkError(reason, classification=classification)
                        try:
                            if reason == "DNSResolutionError":
                                setattr(  # noqa: B010 - dynamic transport metadata
                                    last_exc, "_tldw_dns_resolution", True
                                )
                        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                            pass
                        # Exit redirect loop; retry/backoff handled after loop
                        break
                    else:
                        # Handle redirects explicitly to enforce per-hop egress
                        if allow_redirects and resp.status_code in (301, 302, 303, 307, 308):
                            location = resp.headers.get("location")
                            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                await resp.aclose()
                            if not location:
                                last_exc = NetworkError("Redirect without Location header")
                                break
                            else:
                                redirects += 1
                                if redirects > DEFAULT_MAX_REDIRECTS:
                                    last_exc = NetworkError("Too many redirects")
                                    break
                                else:
                                    hop = hop.follow(resp.status_code, location)
                                    cur_url = hop.url
                                    continue
                        else:
                            # final response
                            if resp.status_code < 400:
                                # metrics for success
                                try:
                                    response_url = _get_response_url(resp, cur_url)
                                    response_observability_url = (
                                        observability_url
                                        if sensitive_observability
                                        else response_url
                                    )
                                    get_metrics_registry().increment(
                                        "http_client_requests_total",
                                        1,
                                        labels=_http_metric_labels(
                                            method,
                                            response_url,
                                            status_code=int(
                                                resp.status_code
                                            ),
                                        ),
                                    )
                                    get_metrics_registry().observe(
                                        "http_client_request_duration_seconds",
                                        time.time() - t0,
                                        labels=_http_metric_labels(
                                            method,
                                            response_url,
                                        ),
                                    )
                                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                    pass
                                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                    tm.set_attributes({"http.status_code": int(resp.status_code)})
                                _log_outbound_request(
                                    method=method,
                                    url=response_observability_url,
                                    status_code=int(resp.status_code),
                                    start_time=t0,
                                    attempt=attempt,
                                    last_retry_delay_s=sleep_s,
                                )
                                return resp
                            # candidate for retry
                            should, rsn = _should_retry(method, resp.status_code, None, retry)
                            if not should or attempt == attempts:
                                _log_outbound_request(
                                    method=method,
                                    url=observability_url,
                                    status_code=int(resp.status_code),
                                    start_time=t0,
                                    attempt=attempt,
                                    last_retry_delay_s=sleep_s,
                                )
                                return resp
                            reason = rsn
                            try:
                                get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": reason})
                            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                pass
                            # Honor Retry-After
                            delay = 0.0
                            if retry.respect_retry_after:
                                delay = _parse_retry_after_delay_seconds(resp.headers.get("retry-after")) or 0.0
                            if delay <= 0:
                                delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                            _log_http_retry("afetch", observability_url, attempt, reason, delay)
                            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                tm.add_event("http.retry", {"attempt": attempt, "reason": reason})
                            await asyncio.sleep(delay)
                            sleep_s = delay
                            # Restart outer attempt
                            break

                # network error path
                if last_exc is not None:
                    should, rsn = _should_retry(method, None, last_exc, retry)
                    if not should or attempt == attempts:
                        _log_outbound_request(
                            method=method,
                            url=observability_url,
                            status_code=0,
                            start_time=t0,
                            attempt=attempt,
                            last_retry_delay_s=sleep_s,
                            exception_class=last_exc.__class__.__name__,
                        )
                        raise last_exc
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                    delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                    _log_http_retry("afetch", observability_url, attempt, rsn, delay)
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        tm.add_event("http.retry", {"attempt": attempt, "reason": rsn})
                    await asyncio.sleep(delay)
                    sleep_s = delay
                    continue

        # If we exit loop without return, attempts exhausted
        _log_outbound_request(
            method=method,
            url=observability_url,
            status_code=0,
            start_time=t0,
            attempt=attempts,
            last_retry_delay_s=sleep_s,
            exception_class="RetryExhaustedError",
        )
        raise RetryExhaustedError("All retry attempts exhausted")  # noqa: TRY003
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                await ac.aclose()


async def _afetch_aiohttp(
    *,
    method: str,
    url: str,
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    allow_redirects: bool = True,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    verify: Any | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
    **response_options: Unpack[_AsyncResponseOptions],
) -> _AiohttpResponse:
    """Async aiohttp request with retries and egress enforcement.

    ``max_response_bytes`` requests identity encoding and bounds application
    response-body accumulation while streaming successful responses. Encoded
    successful responses are rejected; bounded non-2xx responses are returned
    with an empty body.

    Raises ValueError when retries are enabled and a file-like object in `files`
    is not seekable: "File-like object must be seekable when retries are enabled.
    Either disable retries or use a seekable stream."
    """
    if aiohttp is None:  # pragma: no cover
        raise RuntimeError("aiohttp is not available")  # noqa: TRY003
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    retry = retry or RetryPolicy()
    _validate_retry_files_seekable(files, retry)
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)

    attempts = max(1, retry.attempts)
    sleep_s = 0.0
    t0 = time.time()
    last_exc: Exception | None = None
    tm = get_tracing_manager()
    observability_url = _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else url
    method_upper = str(method).upper()
    _head_get_range_tried = False

    ssl_override = _aiohttp_ssl_from_verify(verify)

    async def _do_once(
        session: aiohttp.ClientSession, target_url: str
    ) -> tuple[_AiohttpResponse | None, str, Literal["timeout"] | None]:
        req_headers = _inject_trace_headers(hop.headers)
        req_cookies = hop.cookies
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            req_headers = _sanitize_accept_encoding_for_backend(req_headers, "aiohttp")
        try:
            # Optional cert pinning per host
            try:
                pins_map = cert_pinning or _get_client_cert_pins(session)
                if pins_map:
                    if httpx is not None:
                        u = httpx.URL(target_url)
                        host = (u.host or "").lower()
                        scheme = (u.scheme or "").lower()
                        port = int(u.port or (443 if scheme == "https" else 80))
                    else:
                        parsed = urlparse(target_url)
                        host = (parsed.hostname or "").lower()
                        scheme = (parsed.scheme or "").lower()
                        port = parsed.port or (443 if scheme == "https" else 80)
                    pins = _pins_for_host(pins_map, host) if scheme == "https" else None
                    if pins:
                        _check_cert_pinning(
                            host,
                            port,
                            pins,
                            TLS_MIN_VERSION,
                            configured_endpoint=configured_endpoint,
                            accepted_resolved_ips=_accepted_ips_for_url(
                                dns_pin_cache, target_url
                            ),
                            sensitive_observability=sensitive_observability,
                        )
            except EgressPolicyError:
                raise
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                return None, e.__class__.__name__, _network_error_classification(e)
            resp = await _aiohttp_request_io(
                session=session,
                method=hop.method,
                url=target_url,
                headers=req_headers,
                cookies=req_cookies,
                params=hop.params,
                json=hop.json,
                data=hop.data,
                content=hop.content,
                files=hop.files,
                timeout=timeout,
                proxies=proxies,
                ssl_override=ssl_override,
                accepted_resolved_ips=_accepted_ips_for_url(
                    dns_pin_cache,
                    target_url,
                ),
                **response_options,
            )
            return resp, "ok", None  # noqa: TRY300
        except _ResponseConsumerFailure as exc:
            raise exc.error from exc.error.__cause__
        except (EgressPolicyError, ResponseTooLargeError):
            raise
        except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                logger.debug(
                    "afetch _do_once: caught exception {}",
                    type(e).__name__,
                )
            try:
                if _is_dns_resolution_error(e):
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        setattr(e, "_tldw_dns_resolution", True)  # noqa: B010 - dynamic transport metadata
                    return None, "DNSResolutionError", _network_error_classification(e)
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                pass
            return None, e.__class__.__name__, _network_error_classification(e)

    session = client or _get_aiohttp_session()

    async with _async_http_client_observability_span(
        tm,
        "http.client",
        sensitive_observability=sensitive_observability,
        attributes=_http_trace_attributes(method, url),
    ):
        for attempt in range(1, attempts + 1):
            last_exc = None
            hop = _RedirectHop(url, method_upper, headers, cookies, params, json, data, files, content)
            cur_url = url
            redirects = 0

            while True:
                await _avalidate_egress_or_raise(
                    cur_url,
                    dns_pin_cache=dns_pin_cache,
                    configured_endpoint=configured_endpoint,
                    sensitive_observability=sensitive_observability,
                )
                hop.check_downgrade()
                async with _async_hop_client(session, hop) as hop_session:
                    resp, reason, classification = await _do_once(hop_session, cur_url)
                if resp is None:
                    if hop.method == "HEAD" and not _head_get_range_tried:
                        _head_get_range_tried = True
                        try:
                            await _avalidate_egress_or_raise(
                                cur_url,
                                dns_pin_cache=dns_pin_cache,
                                configured_endpoint=configured_endpoint,
                                sensitive_observability=sensitive_observability,
                            )
                            _check_cert_pins_for_url(
                                cur_url,
                                cert_pinning or _get_client_cert_pins(session),
                                configured_endpoint=configured_endpoint,
                                dns_pin_cache=dns_pin_cache,
                                sensitive_observability=sensitive_observability,
                            )
                            req_headers = _inject_trace_headers(hop.headers)
                            req_headers.setdefault("Range", "bytes=0-0")
                            try:
                                _head_fb_to = float(os.getenv("HTTP_HEAD_RANGE_FALLBACK_TIMEOUT", "5"))
                            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                _head_fb_to = 5.0
                            async with _async_hop_client(session, hop) as hop_session:
                                r2_wrap = await _aiohttp_request_io(
                                    session=hop_session,
                                    method="GET",
                                    url=cur_url,
                                    headers=req_headers,
                                    cookies=hop.cookies,
                                    params=hop.params,
                                    timeout=_head_fb_to,
                                    proxies=proxies,
                                    ssl_override=ssl_override,
                                    accepted_resolved_ips=_accepted_ips_for_url(
                                        dns_pin_cache,
                                        cur_url,
                                    ),
                                    **response_options,
                                )
                            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                tm.set_attributes({"http.status_code": int(r2_wrap.status_code)})
                            _log_outbound_request(
                                method="GET",
                                url=observability_url,
                                status_code=int(r2_wrap.status_code),
                                start_time=t0,
                                attempt=attempt,
                                last_retry_delay_s=sleep_s,
                            )
                            return r2_wrap  # noqa: TRY300
                        except EgressPolicyError:
                            raise
                        except _HTTPCLIENT_REQUEST_EXCEPTIONS:
                            pass
                    last_exc = NetworkError(reason, classification=classification)
                    try:
                        if reason == "DNSResolutionError":
                            setattr(last_exc, "_tldw_dns_resolution", True)  # noqa: B010 - dynamic transport metadata
                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                        pass
                    break

                if allow_redirects and resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        last_exc = NetworkError("Redirect without Location header")
                        break
                    redirects += 1
                    if redirects > DEFAULT_MAX_REDIRECTS:
                        last_exc = NetworkError("Too many redirects")
                        break
                    hop = hop.follow(resp.status_code, location)
                    cur_url = hop.url
                    continue

                # final response
                if resp.status_code < 400:
                    try:
                        response_url = _get_response_url(resp, cur_url)
                        response_observability_url = (
                            observability_url
                            if sensitive_observability
                            else response_url
                        )
                        get_metrics_registry().increment(
                            "http_client_requests_total",
                            1,
                            labels=_http_metric_labels(
                                method,
                                response_url,
                                status_code=int(
                                    resp.status_code
                                ),
                            ),
                        )
                        get_metrics_registry().observe(
                            "http_client_request_duration_seconds",
                            time.time() - t0,
                            labels=_http_metric_labels(
                                method,
                                response_url,
                            ),
                        )
                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                        pass
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        tm.set_attributes({"http.status_code": int(resp.status_code)})
                    _log_outbound_request(
                        method=method,
                        url=response_observability_url,
                        status_code=int(resp.status_code),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                    )
                    return resp

                should, rsn = _should_retry(method, resp.status_code, None, retry)
                if not should or attempt == attempts:
                    _log_outbound_request(
                        method=method,
                        url=observability_url,
                        status_code=int(resp.status_code),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                    )
                    return resp
                reason = rsn
                try:
                    get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": reason})
                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                    pass
                delay = 0.0
                if retry.respect_retry_after:
                    delay = _parse_retry_after_delay_seconds(resp.headers.get("retry-after")) or 0.0
                if delay <= 0:
                    delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                _log_http_retry("afetch", observability_url, attempt, reason, delay)
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    tm.add_event("http.retry", {"attempt": attempt, "reason": reason})
                await asyncio.sleep(delay)
                sleep_s = delay
                break

            if last_exc is not None:
                should, rsn = _should_retry(method, None, last_exc, retry)
                if not should or attempt == attempts:
                    _log_outbound_request(
                        method=method,
                        url=observability_url,
                        status_code=0,
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=last_exc.__class__.__name__,
                    )
                    raise last_exc
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                _log_http_retry("afetch", observability_url, attempt, rsn, delay)
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    tm.add_event("http.retry", {"attempt": attempt, "reason": rsn})
                await asyncio.sleep(delay)
                sleep_s = delay
                continue

    _log_outbound_request(
        method=method,
        url=observability_url,
        status_code=0,
        start_time=t0,
        attempt=attempts,
        last_retry_delay_s=sleep_s,
        exception_class="RetryExhaustedError",
    )
    raise RetryExhaustedError("All retry attempts exhausted")  # noqa: TRY003


def resolve_afetch_transport(
    transport: str | None = None,
) -> str:
    """Resolve and validate the async transport selected by ``afetch``."""
    selected = (
        transport
        if transport is not None
        else ("aiohttp" if aiohttp is not None else "httpx")
    )
    normalized = str(selected).strip().lower()
    if normalized == "aiohttp":
        if aiohttp is None:
            raise RuntimeError("aiohttp is not available")  # noqa: TRY003
        return normalized
    if normalized == "httpx":
        if _resolve_httpx() is None:
            raise RuntimeError("httpx is not available")  # noqa: TRY003
        return normalized
    raise ValueError("Unsupported async HTTP transport")


@_with_sensitive_http_log_context_async
async def afetch(
    *,
    method: str,
    url: str,
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    content: str | bytes | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    allow_redirects: bool = True,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    verify: bool | str | ssl.SSLContext | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
    transport: str | None = None,
    max_response_bytes: int | None = None,
    on_response_chunk: Callable[[int], None] | None = None,
    consume_response: ResponseConsumer | None = None,
) -> Any:
    """Issue one async request, optionally bounding the decoded success body.

    ``content`` sends a raw str/bytes body as is (httpx's ``content=``); it cannot be
    combined with ``data``, ``json`` or ``files``.

    For GETs, consume_response receives each successful response before
    reading. The caller enforces its body limit and must discard partial work
    on transport failure because the request can be retried. The returned
    response is closed and suitable for status and header checks only.
    """
    if consume_response is not None and (
        method.upper() != "GET"
        or max_response_bytes is not None
        or on_response_chunk is not None
        or any(body is not None for body in (json, data, content, files))
    ):
        raise ValueError("consume_response requires a bodyless GET without buffered response controls")
    if content is not None and (data is not None or json is not None or files is not None):
        raise ValueError("afetch: content cannot be combined with data, json or files")
    if client is not None:
        adapter_name = "aiohttp" if _is_aiohttp_client(client) else "httpx"
        if (
            transport is not None
            and resolve_afetch_transport(transport) != adapter_name
        ):
            raise ValueError(
                "Explicit async HTTP transport does not match client"
            )
    else:
        adapter_name = resolve_afetch_transport(transport)
    adapter = _get_transport_adapter(adapter_name)
    return await adapter.arequest(
        method=method,
        url=url,
        client=client,
        headers=headers,
        cookies=cookies,
        params=params,
        json=json,
        data=data,
        content=content,
        files=files,
        timeout=timeout,
        allow_redirects=allow_redirects,
        proxies=proxies,
        retry=retry,
        cert_pinning=cert_pinning,
        verify=verify,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
        **_response_options(max_response_bytes, on_response_chunk, consume_response),
    )


@_with_sensitive_http_log_context_async
async def apost(
    *,
    url: str,
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    proxies: str | dict[str, str] | None = None,
    sensitive_observability: bool = False,
) -> httpx.Response:
    """
    Minimal async POST helper that enforces egress policy.

    This is intentionally lightweight (no retries/redirect handling) so that
    adapters and unit tests can patch `apost` (or the async client factory)
    to intercept calls while centralizing the egress check.
    """
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)

    need_close = False
    ac = client
    if ac is None:
        ac = create_async_client(proxies=proxies, timeout=timeout)
        need_close = True

    try:
        resp = await _httpx_arequest_io(
            client=ac,
            method="POST",
            url=url,
            headers=headers,
            params=params,
            json=json,
            data=data,
            files=files,
            timeout=timeout,
            follow_redirects=False,
            accepted_resolved_ips=_accepted_ips_for_url(dns_pin_cache, url),
        )
        return resp
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                await ac.aclose()


def _sleep_for_sync_retry(delay: float, deadline: float | None) -> None:
    if deadline is None:
        time.sleep(delay)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise NetworkError("TimeoutError")
    time.sleep(min(delay, remaining))
    if delay >= remaining or time.monotonic() >= deadline:
        raise NetworkError("TimeoutError")


def _validate_sync_deadline(deadline: float | None, client: httpx.Client | None, max_response_bytes: int | None) -> None:
    """Reject deadlines that are not finite or that lack a bounded read on an owned client."""
    if deadline is not None:
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic timestamp")
        if client is not None or max_response_bytes is None:
            raise ValueError("deadline requires max_response_bytes and an owned client")


@_with_sensitive_http_log_context
def _fetch_httpx_response(
    *,
    method: str,
    url: str,
    client: httpx.Client | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    body: _SyncRequestBody = _SyncRequestBody(),
    timeout: float | httpx.Timeout | None = None,
    allow_redirects: bool = True,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    sensitive_observability: bool = False,
    read_budget: _SyncReadBudget = _SyncReadBudget(),
    request_slot: Callable[[], AbstractContextManager[None]] | None = None,
) -> httpx.Response:
    """Sync httpx request with retries and egress enforcement.

    A provider may supply a request slot to pace each transport attempt, including retries.

    ``max_response_bytes`` bounds successful raw bodies, requests identity
    encoding, and skips non-success bodies, matching the async response API.
    ``deadline`` is an absolute monotonic deadline for bounded reads and retry
    waits using an owned client; it does not change inactivity timeouts.

    Raises ValueError when retries are enabled and a file-like object in `files`
    is not seekable: "File-like object must be seekable when retries are enabled.
    Either disable retries or use a seekable stream."
    """
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    json, data, content, files = body.json, body.data, body.content, body.files
    max_response_bytes = read_budget.max_response_bytes
    on_response_chunk = read_budget.on_response_chunk
    deadline = read_budget.deadline
    _validate_sync_deadline(deadline, client, max_response_bytes)
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    retry = retry or RetryPolicy()
    _validate_retry_files_seekable(files, retry)
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    _validate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
        **({"deadline": deadline} if deadline is not None else {}),
    )
    _validate_proxies_or_raise(proxies)

    attempts = max(1, retry.attempts)
    sleep_s = 0.0
    t0 = time.time()
    tm = get_tracing_manager()
    observability_url = _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else url
    method_upper = str(method).upper()
    _head_disable_h2_tried = False
    _head_get_range_tried = False
    request_io_kwargs: dict[str, Any] = (
        {"max_response_bytes": max_response_bytes}
        if max_response_bytes is not None
        else {}
    )
    request_io: Callable[..., httpx.Response] = _httpx_request_io
    if on_response_chunk is not None:
        request_io_kwargs["on_response_chunk"] = on_response_chunk
    if deadline is not None:
        request_io = _httpx_request_with_deadline
        request_io_kwargs.update(deadline=deadline, proxies=proxies)

    def _do_once(sc: httpx.Client, target_url: str) -> tuple[httpx.Response | None, str]:
        req_headers = _inject_trace_headers(hop.headers)
        req_cookies = hop.cookies
        # Parity with simple fetch: drop 'zstd' from Accept-Encoding for httpx
        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
            req_headers = _sanitize_accept_encoding_for_backend(req_headers, "httpx")
        try:
            # Optional cert pinning per host
            try:
                pins_map = cert_pinning or _get_client_cert_pins(sc)
                if pins_map:
                    u = httpx.URL(target_url)
                    if u.scheme.lower() == "https":
                        host = (u.host or "").lower()
                        pins = _pins_for_host(pins_map, host)
                        if pins:
                            _check_cert_pinning(
                                host,
                                int(u.port or 443),
                                pins,
                                TLS_MIN_VERSION,
                                configured_endpoint=configured_endpoint,
                                accepted_resolved_ips=_accepted_ips_for_url(
                                    dns_pin_cache, target_url
                                ),
                                sensitive_observability=sensitive_observability,
                                **({"deadline": deadline} if deadline is not None else {}),
                            )
            except (EgressPolicyError, NetworkError):
                raise
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                return None, e.__class__.__name__
            with request_slot() if request_slot is not None else nullcontext():
                r = request_io(
                    client=_httpx_hop_client(sc, hop),
                    method=hop.method,
                    url=target_url,
                    headers=req_headers,
                    cookies=req_cookies,
                    params=hop.params,
                    json=hop.json,
                    data=hop.data,
                    content=hop.content,
                    files=hop.files,
                    timeout=timeout,
                    follow_redirects=False,
                    accepted_resolved_ips=_accepted_ips_for_url(
                        dns_pin_cache,
                        target_url,
                    ),
                    **request_io_kwargs,
                )
            return r, "ok"  # noqa: TRY300
        except (EgressPolicyError, NetworkError):
            raise
        except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
            # Classify DNS resolution errors explicitly so that retry logic
            # can treat them as permanent failures.
            try:
                if _is_dns_resolution_error(e):
                    return None, "DNSResolutionError"
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                pass
            return None, e.__class__.__name__

    need_close = False
    sc = client
    if sc is None:
        sc = _get_httpx_client(proxies=proxies)
        need_close = False

    try:
        with _http_client_observability_span(
            tm,
            "http.client",
            sensitive_observability=sensitive_observability,
            attributes=_http_trace_attributes(method, url),
        ):
            for attempt in range(1, attempts + 1):
                hop = _RedirectHop(url, method_upper, headers, cookies, params, json, data, files, content)
                cur_url = url
                redirects = 0
                while True:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise NetworkError("TimeoutError")
                    _validate_egress_or_raise(
                        cur_url,
                        dns_pin_cache=dns_pin_cache,
                        configured_endpoint=configured_endpoint,
                        sensitive_observability=sensitive_observability,
                        **({"deadline": deadline} if deadline is not None else {}),
                    )
                    hop.check_downgrade()
                    resp, reason = _do_once(sc, cur_url)
                    if resp is None:
                        if hop.method == "HEAD":
                            if not _head_disable_h2_tried:
                                _head_disable_h2_tried = True
                                try:
                                    if need_close:
                                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                            sc.close()
                                    sc = create_client(proxies=proxies, http2=False)
                                    need_close = True
                                    # Retry immediately within same attempt
                                    continue
                                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                    pass
                            if not _head_get_range_tried:
                                _head_get_range_tried = True
                                try:
                                    _validate_egress_or_raise(
                                        cur_url,
                                        dns_pin_cache=dns_pin_cache,
                                        configured_endpoint=configured_endpoint,
                                        sensitive_observability=sensitive_observability,
                                        **({"deadline": deadline} if deadline is not None else {}),
                                    )
                                    _check_cert_pins_for_url(
                                        cur_url,
                                        cert_pinning or _get_client_cert_pins(sc),
                                        configured_endpoint=configured_endpoint,
                                        dns_pin_cache=dns_pin_cache,
                                        sensitive_observability=sensitive_observability,
                                        **({"deadline": deadline} if deadline is not None else {}),
                                    )
                                    req_headers = _inject_trace_headers(hop.headers)
                                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                        req_headers = _sanitize_accept_encoding_for_backend(req_headers, "httpx")
                                    req_headers.setdefault("Range", "bytes=0-0")
                                    # Use a small per-request timeout specifically for this fallback
                                    try:
                                        _head_fb_to = float(os.getenv("HTTP_HEAD_RANGE_FALLBACK_TIMEOUT", "5"))
                                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                        _head_fb_to = 5.0
                                    r2 = request_io(
                                        client=_httpx_hop_client(sc, hop),
                                        method="GET",
                                        url=cur_url,
                                        headers=req_headers,
                                        cookies=hop.cookies,
                                        params=hop.params,
                                        json=hop.json,
                                        data=hop.data,
                                        files=hop.files,
                                        timeout=_head_fb_to,
                                        follow_redirects=False,
                                        accepted_resolved_ips=_accepted_ips_for_url(
                                            dns_pin_cache,
                                            cur_url,
                                        ),
                                        **request_io_kwargs,
                                    )
                                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                        tm.set_attributes({"http.status_code": int(r2.status_code)})
                                    _log_outbound_request(
                                        method="GET",
                                        url=observability_url,
                                        status_code=int(r2.status_code),
                                        start_time=t0,
                                        attempt=attempt,
                                        last_retry_delay_s=sleep_s,
                                    )
                                    return r2  # noqa: TRY300
                                except EgressPolicyError:
                                    raise
                                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                    pass
                        should, rsn = _should_retry(method, None, NetworkError(reason), retry)
                        if not should or attempt == attempts:
                            raise NetworkError(reason)
                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                            get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                        delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                        _log_http_retry("fetch", observability_url, attempt, rsn, delay)
                        _sleep_for_sync_retry(delay, deadline)
                        sleep_s = delay
                        break
                    # redirect handling
                    if allow_redirects and resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                            resp.close()
                        if not location:
                            if attempt == attempts:
                                raise NetworkError("Redirect without Location header")  # noqa: TRY003
                            delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                            _sleep_for_sync_retry(delay, deadline)
                            sleep_s = delay
                            break
                        redirects += 1
                        if redirects > DEFAULT_MAX_REDIRECTS:
                            raise NetworkError("Too many redirects")  # noqa: TRY003
                        hop = hop.follow(resp.status_code, location)
                        cur_url = hop.url
                        continue
                    if resp.status_code < 400:
                        response_observability_url = observability_url
                        try:
                            response_url = _get_response_url(resp, cur_url)
                            response_observability_url = (
                                observability_url
                                if sensitive_observability
                                else response_url
                            )
                            get_metrics_registry().increment(
                                "http_client_requests_total",
                                1,
                                labels=_http_metric_labels(
                                    method,
                                    response_url,
                                    status_code=int(
                                        resp.status_code
                                    ),
                                ),
                            )
                            get_metrics_registry().observe(
                                "http_client_request_duration_seconds",
                                time.time() - t0,
                                labels=_http_metric_labels(
                                    method,
                                    response_url,
                                ),
                            )
                        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                            pass
                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                            tm.set_attributes({"http.status_code": int(resp.status_code)})
                        _log_outbound_request(
                            method=method,
                            url=response_observability_url,
                            status_code=int(resp.status_code),
                            start_time=t0,
                            attempt=attempt,
                            last_retry_delay_s=sleep_s,
                        )
                        return resp
                    should, rsn = _should_retry(method, resp.status_code, None, retry)
                    if not should or attempt == attempts:
                        _log_outbound_request(
                            method=method,
                            url=observability_url,
                            status_code=int(resp.status_code),
                            start_time=t0,
                            attempt=attempt,
                            last_retry_delay_s=sleep_s,
                        )
                        return resp
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                    delay = 0.0
                    if retry.respect_retry_after:
                        delay = _parse_retry_after_delay_seconds(resp.headers.get("retry-after")) or 0.0
                    if delay <= 0:
                        delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                    _log_http_retry("fetch", observability_url, attempt, rsn, delay)
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        tm.add_event("http.retry", {"attempt": attempt, "reason": rsn})
                    _sleep_for_sync_retry(delay, deadline)
                    sleep_s = delay
                    break
        _log_outbound_request(
            method=method,
            url=observability_url,
            status_code=0,
            start_time=t0,
            attempt=attempts,
            last_retry_delay_s=sleep_s,
            exception_class="RetryExhaustedError",
        )
        raise RetryExhaustedError("All retry attempts exhausted")  # noqa: TRY003
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                sc.close()


@contextmanager
def stream_response(
    *,
    method: str,
    url: str,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    client: httpx.Client | None = None,
    dns_pin_cache: dict[str, tuple[str, ...]] | None = None,
    **kwargs: Any,
) -> Iterator[httpx.Response]:
    """Open one checked synchronous response stream without following redirects."""
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003

    options = dict(kwargs)
    proxies = options.pop("proxies", None)
    verify = options.pop("verify", None)
    cert_pinning = options.pop("cert_pinning", None)
    trust_env = options.pop("trust_env", DEFAULT_TRUST_ENV)
    options.pop("allow_redirects", None)
    options["follow_redirects"] = False
    options["headers"] = _sanitize_accept_encoding_for_backend(
        _inject_trace_headers(options.get("headers")),
        "httpx",
    )

    if dns_pin_cache is None:
        dns_pin_cache = {}
    _validate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
    )
    _validate_proxies_or_raise(proxies)

    owns_client = client is None
    sc = client
    if sc is None:
        sc = create_client(
            timeout=options.get("timeout"),
            proxies=proxies,
            trust_env=is_truthy(trust_env),
            cert_pinning=cert_pinning,
            verify=verify,
        )
    try:
        pins_map = cert_pinning or _get_client_cert_pins(sc)
        parsed = httpx.URL(url)
        host = parsed.host or ""
        pins = _pins_for_host(pins_map, host)
        if parsed.scheme.lower() == "https" and pins:
            _check_cert_pinning(
                host,
                int(parsed.port or 443),
                pins,
                TLS_MIN_VERSION,
                configured_endpoint=configured_endpoint,
                accepted_resolved_ips=_accepted_ips_for_url(dns_pin_cache, url),
            )
        headers = options.pop("headers", None)
        with ExitStack() as stack:
            yield _enter_pinned_httpx_stream(
                stack,
                sc,
                str(method).upper(),
                url,
                headers,
                _accepted_ips_for_url(dns_pin_cache, url),
                **options,
            )
    finally:
        if owns_client:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                sc.close()


def _fetch_curl_simple(
    *,
    url: str,
    headers: dict[str, str],
    cookies: dict[str, str] | None,
    timeout: float | None,
    impersonate: str | None,
    proxies: dict[str, str] | None,
    session: Any | None = None,
) -> HttpResponse:
    if session is None:
        CurlSession = _resolve_curl_session()
        if CurlSession is None:
            raise RuntimeError("curl_cffi is not installed")  # noqa: TRY003
    if proxies:
        _validate_proxies_or_raise(proxies)

    req_kwargs: dict[str, Any] = {
        "headers": headers,
        "cookies": cookies,
        "allow_redirects": False,
    }
    if timeout is not None:
        req_kwargs["timeout"] = timeout
    if proxies:
        req_kwargs["proxies"] = proxies

    if session is not None:
        resp = session.get(url, **req_kwargs)
        return HttpResponse(
            status=int(getattr(resp, "status_code", 0)),
            headers=dict(getattr(resp, "headers", {}) or {}),
            text=str(getattr(resp, "text", "")),
            url=str(getattr(resp, "url", url)),
            backend="curl",
        )

    with CurlSession(impersonate=impersonate) as session:
        resp = session.get(url, **req_kwargs)
        return HttpResponse(
            status=int(getattr(resp, "status_code", 0)),
            headers=dict(getattr(resp, "headers", {}) or {}),
            text=str(getattr(resp, "text", "")),
            url=str(getattr(resp, "url", url)),
            backend="curl",
        )


def fetch(*args, **kwargs):
    """Dual-mode fetch helper.

    - If called with keyword 'method', delegates to the HTTPX response API and
      returns an httpx.Response (accepting ``content`` instead of ``data``/``json``/``files``).
      Set `sensitive_observability=True` when the URL is request-derived and
      must be redacted from logs, metrics, and tracing attributes.
      When retries are enabled and `files` are provided, file-like objects must
      be seekable; otherwise a ValueError is raised with the message:
      "File-like object must be seekable when retries are enabled. Either disable
      retries or use a seekable stream."
    - Otherwise, provides a simplified fetch suitable for Web_Scraping tests:
      accepts `url` (positional), optional `headers`, `backend` (default 'httpx'),
      and returns a mapping with keys: status, headers, text, url, backend.
    """
    # Response-based API path (existing callers/tests)
    if "method" in kwargs:
        client = kwargs.get("client")
        adapter_name = "aiohttp" if (client is not None and _is_aiohttp_client(client)) else "httpx"
        adapter = _get_transport_adapter(adapter_name)
        return adapter.request(**kwargs)
    # Simple path (tests: Web_Scraping/test_http_client_fetch.py)
    if not args and "url" not in kwargs:
        raise TypeError("fetch() missing required argument: 'url'")  # noqa: TRY003
    url = str(args[0] if args else kwargs.get("url"))
    backend = str(kwargs.get("backend", "httpx"))
    headers = kwargs.get("headers") or {}
    cookies = kwargs.get("cookies")
    impersonate = kwargs.get("impersonate")
    follow_redirects_cfg = kwargs.get("follow_redirects")
    trust_env = kwargs.get("trust_env")
    proxies = kwargs.get("proxies")
    timeout = kwargs.get("timeout")
    max_response_bytes = kwargs.get("max_response_bytes")
    on_response_chunk = kwargs.get("on_response_chunk")

    if max_response_bytes is not None:
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be a positive integer")

    from tldw_Server_API.app.core.Utils.egress import public_url_policy_active

    public_capture = public_url_policy_active()
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    if public_capture:
        if backend.lower().strip() not in {"auto", "httpx", "curl"} or max_response_bytes is None or proxies:
            raise EgressPolicyError("Public capture requires bounded direct transport")
        trust_env = False
        cookies = None
        _validate_egress_or_raise(url, dns_pin_cache=dns_pin_cache)
    elif not _is_url_allowed(url):
        # Preserve the ordinary simple-fetch policy seam for existing callers.
        raise ValueError("Egress denied for URL")  # noqa: TRY003

    # Validate proxies against allowlist even in simple mode
    _validate_proxies_or_raise(proxies)

    backend_norm = str(backend).lower().strip()
    if backend_norm == "auto":
        backend_norm = "curl" if _resolve_curl_session() is not None else "httpx"
    _hx = _resolve_httpx()
    if _hx is None and backend_norm != "curl":  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003

    # Sanitize Accept-Encoding as per backend expectations
    req_headers = _sanitize_accept_encoding_for_backend(headers, backend_norm)
    if max_response_bytes is not None:
        req_headers = _force_identity_accept_encoding(req_headers)

    # Determine redirect behavior, honoring env/Config_Files when caller did not
    # explicitly supply follow_redirects.
    if follow_redirects_cfg is None:
        env_allow_redirects = os.getenv("HTTP_ALLOW_REDIRECTS")
        if env_allow_redirects is not None:
            follow_redirects = is_truthy(str(env_allow_redirects).strip())
        else:
            follow_redirects = True
    else:
        follow_redirects = bool(follow_redirects_cfg)

    allow_cross_host = is_truthy(os.getenv("HTTP_ALLOW_CROSS_HOST_REDIRECTS", ""))
    allow_downgrade = _allow_scheme_downgrade()

    def _extract_redirect_host(redirect_url: str) -> str:
        try:
            parsed = urlparse(redirect_url)
            return (parsed.hostname or "").lower()
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return ""

    def _extract_redirect_port(redirect_url: str) -> int | None:
        try:
            parsed = urlparse(redirect_url)
            if parsed.port is not None:
                return int(parsed.port)
            scheme = (parsed.scheme or "").lower()
            if scheme == "https":
                return 443
            if scheme == "http":
                return 80
            return None
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return None

    def _extract_redirect_scheme(redirect_url: str) -> str:
        try:
            parsed = urlparse(redirect_url)
            return (parsed.scheme or "").lower()
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return ""

    def _clear_session_cookie_state(session: Any) -> None:
        for attr_name in ("cookies", "cookie_jar", "jar"):
            store = getattr(session, attr_name, None)
            if store is None:
                continue
            clear = getattr(store, "clear", None)
            if callable(clear):
                if public_capture:
                    clear()
                else:
                    with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                        clear()
                continue
            if public_capture:
                raise EgressPolicyError("Public transport cannot clear credential state")
            if isinstance(store, dict):
                store.clear()

    def _redirect_allowed(prev: str, nxt: str) -> bool:
        try:
            prev_scheme = _extract_redirect_scheme(prev)
            next_scheme = _extract_redirect_scheme(nxt)
            prev_host = _extract_redirect_host(prev)
            next_host = _extract_redirect_host(nxt)
            prev_port = _extract_redirect_port(prev)
            next_port = _extract_redirect_port(nxt)
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
            return False
        # Disallow scheme downgrade unless explicitly allowed
        if not allow_downgrade and prev_scheme == "https" and next_scheme == "http":
            return False
        same_host = bool(prev_host and next_host and prev_host == next_host)
        # Same-host scheme changes are governed separately by allow_downgrade.
        if same_host and prev_scheme != next_scheme:
            return True
        # Same-host/same-port redirects are always allowed (subject to egress checks)
        if (prev_host, prev_port) == (next_host, next_port):
            return True
        # Cross-host redirects configurable (default disabled)
        return bool(allow_cross_host)

    client_kwargs: dict[str, Any] = {}
    if timeout is not None:
        client_kwargs["timeout"] = timeout
    if trust_env is not None:
        client_kwargs["trust_env"] = trust_env
    if proxies is not None:
        client_kwargs["proxies"] = proxies

    if backend_norm == "curl":
        CurlSession = _resolve_curl_session()
        if CurlSession is None:
            raise RuntimeError("curl_cffi is not installed")  # noqa: TRY003

        cur_url = url
        hop_headers = req_headers
        hop_cookies = cookies
        redirects = 0
        session_options = _public_curl_session_options() if public_capture else {}
        with CurlSession(impersonate=impersonate, **session_options) as curl_session:
            while True:
                if public_capture:
                    from curl_cffi import CurlOpt

                    _validate_egress_or_raise(cur_url, dns_pin_cache=dns_pin_cache)
                    curl_session.curl_options[CurlOpt.RESOLVE] = _curl_resolve_entries(
                        cur_url, _accepted_ips_for_url(dns_pin_cache, cur_url)
                    )
                    _clear_session_cookie_state(curl_session)
                elif not _is_url_allowed(cur_url):
                    raise ValueError("Egress denied for URL")  # noqa: TRY003

                if max_response_bytes is None:
                    resp = _fetch_curl_simple(
                        url=cur_url,
                        headers=hop_headers,
                        cookies=hop_cookies,
                        timeout=timeout,
                        impersonate=impersonate,
                        proxies=proxies,
                        session=curl_session,
                    )
                else:
                    request_stream = getattr(curl_session, "get", None)
                    if not callable(request_stream):
                        raise RuntimeError("Selected backend does not support bounded response streaming")
                    body_collector = _BoundedBodyCollector(max_response_bytes, on_response_chunk=on_response_chunk)

                    req_kwargs: dict[str, Any] = {
                        "headers": hop_headers,
                        "cookies": hop_cookies,
                        "allow_redirects": False,
                        "accept_encoding": None,
                        "content_callback": body_collector,
                    }
                    if timeout is not None:
                        req_kwargs["timeout"] = timeout
                    if proxies:
                        req_kwargs["proxies"] = proxies
                    try:
                        streamed = request_stream(cur_url, **req_kwargs)
                    except BaseException:
                        body_collector.raise_if_aborted()
                        raise
                    try:
                        body_collector.raise_if_aborted()
                        response_headers = dict(getattr(streamed, "headers", {}) or {})
                        status_code = int(getattr(streamed, "status_code", 0))
                        response_url = str(getattr(streamed, "url", cur_url))
                        is_followed_redirect = follow_redirects and status_code in (301, 302, 303, 307, 308)
                        if is_followed_redirect:
                            body = b""
                        else:
                            if _uses_compressed_content_encoding(response_headers):
                                raise ValueError("Compressed responses are not allowed with " "max_response_bytes")
                            if body_collector.overflow:
                                raise ValueError("Response exceeds max_response_bytes limit")
                            body = body_collector.body
                        resp = HttpResponse(
                            status=status_code,
                            headers=response_headers,
                            text=_decode_bounded_response_body(streamed, body),
                            url=response_url,
                            backend="curl",
                        )
                    finally:
                        _close_simple_response(streamed)
                status = int(resp["status"])

                if not follow_redirects or status not in (301, 302, 303, 307, 308):
                    return resp

                location = (resp["headers"] or {}).get("location") or (resp["headers"] or {}).get("Location")
                if not location:
                    return resp

                base_url = str(resp["url"] or cur_url)
                next_url = _resolve_redirect_url(base_url, str(location))
                if not next_url:
                    return resp

                if not _redirect_allowed(cur_url, next_url):
                    return resp

                if _is_cross_origin(cur_url, next_url):
                    hop_headers = _redirect_boundary_headers(hop_headers)
                    hop_cookies = None
                    _clear_session_cookie_state(curl_session)

                redirects += 1
                if redirects > DEFAULT_MAX_REDIRECTS:
                    return resp

                cur_url = next_url

    if max_response_bytes is not None:
        client_cls = _hx.Client
        # Do not let compatibility fallback silently remove trust_env=False.
        sc = client_cls(**client_kwargs) if public_capture else _instantiate_client(client_cls, client_kwargs)
        with sc as sc:
            cur_url = url
            hop_headers = req_headers
            hop_cookies = cookies
            redirects = 0

            while True:
                stream_options: dict[str, Any] = {
                    "headers": hop_headers,
                    "cookies": hop_cookies,
                    "follow_redirects": False,
                }
                if public_capture:
                    _clear_session_cookie_state(sc)
                    response_stream = stream_response(
                        method="GET",
                        url=cur_url,
                        client=sc,
                        dns_pin_cache=dns_pin_cache,
                        **stream_options,
                    )
                else:
                    if not _is_url_allowed(cur_url):
                        raise ValueError("Egress denied for URL")
                    request_stream = getattr(sc, "stream", None)
                    if not callable(request_stream):
                        raise RuntimeError("Selected backend does not support bounded response streaming")
                    response_stream = request_stream("GET", cur_url, **stream_options)
                with response_stream as streamed:
                    status = int(getattr(streamed, "status_code", 0))
                    response_headers = dict(getattr(streamed, "headers", {}) or {})
                    response_url = cur_url if public_capture else str(getattr(streamed, "url", cur_url))

                    if not follow_redirects or status not in (301, 302, 303, 307, 308):
                        if _uses_compressed_content_encoding(response_headers):
                            raise ValueError("Compressed responses are not allowed with " "max_response_bytes")
                        iter_raw = getattr(streamed, "iter_raw", None)
                        if not callable(iter_raw):
                            raise RuntimeError("Selected backend does not support bounded response streaming")
                        chunks = iter_raw(chunk_size=65_536) if on_response_chunk else iter_raw()
                        body = _read_bounded_chunks(chunks, max_response_bytes, on_response_chunk=on_response_chunk)
                        return HttpResponse(
                            status=status,
                            headers=response_headers,
                            text=_decode_bounded_response_body(streamed, body),
                            url=response_url,
                            backend="httpx",
                        )

                location = response_headers.get("location") or response_headers.get("Location")
                if not location:
                    return HttpResponse(
                        status=status,
                        headers=response_headers,
                        text="",
                        url=response_url,
                        backend="httpx",
                    )

                next_url = _resolve_redirect_url(response_url, str(location))
                if not next_url or not _redirect_allowed(cur_url, next_url):
                    return HttpResponse(
                        status=status,
                        headers=response_headers,
                        text="",
                        url=response_url,
                        backend="httpx",
                    )

                if _is_cross_origin(cur_url, next_url):
                    hop_headers = _redirect_boundary_headers(hop_headers)
                    hop_cookies = None
                    _clear_session_cookie_state(sc)

                redirects += 1
                if redirects > DEFAULT_MAX_REDIRECTS:
                    return HttpResponse(
                        status=status,
                        headers=response_headers,
                        text="",
                        url=response_url,
                        backend="httpx",
                    )

                cur_url = next_url

    # Minimal client lifecycle for unbounded simple fetch with explicit redirect handling
    client_cls = getattr(_hx, "Client", object) if _hx is not None else object
    sc = _instantiate_client(client_cls, client_kwargs)
    with sc as sc:
        cur_url = url
        hop_headers = req_headers
        hop_cookies = cookies
        redirects = 0

        while True:
            # Re-enforce lightweight egress guard on each hop
            if not _is_url_allowed(cur_url):
                raise ValueError("Egress denied for URL")  # noqa: TRY003

            r = sc.request("GET", cur_url, headers=hop_headers, cookies=hop_cookies, follow_redirects=False)
            status = int(getattr(r, "status_code", 0))

            if not follow_redirects or status not in (301, 302, 303, 307, 308):
                break

            response_headers = getattr(r, "headers", {}) or {}
            location = response_headers.get("location") or response_headers.get("Location")
            if not location:
                break

            base_url = str(getattr(r, "url", cur_url))
            next_url = _resolve_redirect_url(base_url, str(location))
            if not next_url:
                break

            if not _redirect_allowed(cur_url, next_url):
                break

            if _is_cross_origin(cur_url, next_url):
                hop_headers = _redirect_boundary_headers(hop_headers)
                hop_cookies = None
                _clear_session_cookie_state(sc)

            redirects += 1
            if redirects > DEFAULT_MAX_REDIRECTS:
                break

            cur_url = next_url

        return HttpResponse(
            status=status,
            headers=dict(getattr(r, "headers", {}) or {}),
            text=str(getattr(r, "text", "")),
            url=str(getattr(r, "url", cur_url)),
            backend=str(backend_norm),
        )


# --------------------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------------------

class _BoundedJSONRedirect(Exception):
    def __init__(self, status: int, location: str) -> None:
        self.status = status
        self.location = location


def _redirect_boundary_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """Retain only non-authority transport headers across redirect origins."""
    safe_headers: dict[str, str] = {}
    for key, value in (headers or {}).items():
        normalized = str(key).casefold()
        if normalized == "user-agent":
            safe_headers["User-Agent"] = str(value)
        elif normalized == "accept-encoding":
            safe_headers["Accept-Encoding"] = str(value)
    return safe_headers


async def _afetch_json_bounded(
    *,
    method: str,
    url: str,
    client: Any | None,
    require_json_ct: bool,
    max_bytes: int,
    on_response: ResponseHeadersCallback | None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    **kwargs: Any,
) -> Any:
    allow_redirects = bool(kwargs.pop("allow_redirects", True))
    kwargs["max_response_bytes"] = max_bytes
    hop = _RedirectHop(
        url=url,
        method=method.upper(),
        headers=kwargs.pop("headers", None),
        cookies=kwargs.pop("cookies", None),
        params=kwargs.pop("params", None),
        json=kwargs.pop("json", None),
        data=kwargs.pop("data", None),
        files=kwargs.pop("files", None),
    )
    redirects = 0

    while True:
        async def _validate_response_headers(
            response_status: int,
            response_headers: Mapping[str, str],
        ) -> None:
            location = response_headers.get("location")
            if allow_redirects and response_status in {301, 302, 303, 307, 308}:
                if not location:
                    raise NetworkError("Redirect without Location header")  # noqa: TRY003
                raise _BoundedJSONRedirect(response_status, str(location))
            await _invoke_response_callback(
                on_response,
                response_status,
                response_headers,
            )
            content_type = response_headers.get("content-type", "").lower()
            if require_json_ct and "application/json" not in content_type:
                raise JSONDecodeError("Response is not application/json")  # noqa: TRY003
            _raise_if_json_response_exceeds_limit(
                headers=response_headers,
                content=b"",
                max_bytes=max_bytes,
            )

        body = bytearray()
        if hop.downgrade:
            await _avalidate_egress_or_raise(
                hop.url, configured_endpoint=configured_endpoint,
                sensitive_observability=kwargs.get("sensitive_observability", False),
            )
            hop.check_downgrade()
        if hop.isolated and client is None:
            client = _get_aiohttp_session() if aiohttp is not None else _get_httpx_async_client(
                proxies=kwargs.get("proxies"), verify=kwargs.get("verify"),
            )
        async with _async_hop_client(client, hop) as hop_client:
            stream = astream_bytes(
                method=hop.method,
                url=hop.url,
                client=hop_client,
                headers=hop.headers,
                cookies=hop.cookies,
                params=hop.params,
                json=hop.json,
                data=hop.data,
                files=hop.files,
                chunk_size=max(1, min(65536, max_bytes + 1)),
                configured_endpoint=configured_endpoint,
                on_response=_validate_response_headers,
                raise_for_status=False,
                **kwargs,
            )
            try:
                async for chunk in stream:
                    if len(body) + len(chunk) > max_bytes:
                        raise JSONDecodeError("Response exceeds max_bytes limit")
                    body.extend(chunk)
            except _BoundedJSONRedirect as redirect:
                redirects += 1
                if redirects > DEFAULT_MAX_REDIRECTS:
                    raise NetworkError("Too many redirects") from None
                hop = hop.follow(redirect.status, redirect.location, transport_headers_only=True)
                continue
            finally:
                await stream.aclose()

        try:
            return json.loads(body)
        except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as exc:
            raise JSONDecodeError(str(exc)) from exc


async def afetch_json(
    *,
    method: str,
    url: str,
    client: httpx.AsyncClient | None = None,
    require_json_ct: bool = True,
    max_bytes: int | None = None,
    on_response: ResponseHeadersCallback | None = None,
    on_native_ready: NativeReadyCallback | None = None,
    **kwargs: Any,
) -> Any:
    if on_native_ready is not None:
        if max_bytes is None or kwargs.get("allow_redirects") is not False:
            raise ValueError("Native-ready callbacks require bounded JSON without redirects")
        kwargs["on_native_ready"] = on_native_ready
    if max_bytes is not None:
        return await _afetch_json_bounded(
            method=method,
            url=url,
            client=client,
            require_json_ct=require_json_ct,
            max_bytes=max_bytes,
            on_response=on_response,
            **kwargs,
        )

    r = await afetch(method=method, url=url, client=client, **kwargs)
    if on_response is not None:
        try:
            await _invoke_response_callback(
                on_response,
                int(getattr(r, "status_code", getattr(r, "status", 0)) or 0),
                getattr(r, "headers", {}) or {},
            )
        except asyncio.CancelledError:
            await r.aclose()
            raise
        except Exception:
            await r.aclose()
            raise
    ctype = r.headers.get("content-type", "").lower()
    if require_json_ct and "application/json" not in ctype:
        await r.aclose()
        raise JSONDecodeError("Response is not application/json")  # noqa: TRY003
    try:
        data = r.json()
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
        await r.aclose()
        raise JSONDecodeError(str(e))  # noqa: B904
    return data


def fetch_json(
    *,
    method: str,
    url: str,
    client: httpx.Client | None = None,
    require_json_ct: bool = True,
    max_bytes: int | None = None,
    **kwargs: Any,
) -> Any:
    r = fetch(method=method, url=url, client=client, **kwargs)
    ctype = r.headers.get("content-type", "").lower()
    if require_json_ct and "application/json" not in ctype:
        r.close()
        raise JSONDecodeError("Response is not application/json")  # noqa: TRY003
    if max_bytes is not None:
        try:
            _raise_if_json_response_exceeds_limit(
                headers=r.headers,
                content=r.content,
                max_bytes=max_bytes,
            )
        except JSONDecodeError:
            r.close()
            raise
    try:
        data = r.json()
    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
        r.close()
        raise JSONDecodeError(str(e))  # noqa: B904
    return data


# --------------------------------------------------------------------------------------
# Streaming helpers
# --------------------------------------------------------------------------------------

class _CaseInsensitiveHeaders(Mapping[str, str]):
    """Read-only response headers with case-insensitive lookup.

    Repeated fields are comma-joined in wire order for transport parity and to
    keep ambiguous singleton headers, such as Content-Type, visible to callers.
    """

    def __init__(self, headers: Mapping[str, Any]) -> None:
        grouped: dict[str, list[str]] = {}
        for key, value in _iter_response_header_items(headers):
            grouped.setdefault(str(key).lower(), []).append(str(value))
        self._headers = {key: ", ".join(values) for key, values in grouped.items()}

    def __getitem__(self, key: str) -> str:
        return self._headers[key.lower()]

    def __iter__(self) -> Iterator[str]:
        return iter(self._headers)

    def __len__(self) -> int:
        return len(self._headers)


def _iter_response_header_items(headers: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield repeated header fields without transport-specific value loss."""
    multi_items = getattr(headers, "multi_items", None)
    if callable(multi_items):
        yield from multi_items()
        return

    getall = getattr(headers, "getall", None)
    get_list = getattr(headers, "get_list", None)
    repeated_getter = getall if callable(getall) else get_list if callable(get_list) else None
    if repeated_getter is not None:
        seen: set[str] = set()
        for key in headers:
            normalized = str(key).lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            for value in repeated_getter(key):
                yield str(key), value
        return

    yield from headers.items()


async def _invoke_response_callback(
    callback: ResponseHeadersCallback | None,
    status: int,
    headers: Mapping[str, Any],
) -> None:
    if callback is None:
        return
    result = callback(int(status), _CaseInsensitiveHeaders(headers))
    if inspect.isawaitable(result):
        await result


async def _astream_bytes_httpx(
    *,
    method: str,
    url: str,
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    chunk_size: int | None = 65536,
    cert_pinning: dict[str, set[str]] | None = None,
    sensitive_observability: bool = False,
    on_response: ResponseHeadersCallback | None = None,
    on_native_ready: NativeReadyCallback | None = None,
    raise_for_status: bool = True,
    verify: bool | str | ssl.SSLContext | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> AsyncGenerator[bytes, None]:
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    if on_native_ready is not None:
        if not isinstance(client, httpx.AsyncClient) or retry is None or retry.attempts != 1:
            raise ValueError("Native-ready callbacks require explicit single-attempt HTTPX")
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    retry = retry or RetryPolicy()
    _validate_retry_files_seekable(files, retry)
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)
    observability_url = _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else url

    def _observed_url(candidate: Any) -> Any:
        return _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else candidate

    need_close = False
    ac = client
    if ac is None:
        ac = _get_httpx_async_client(proxies=proxies, verify=verify)
        need_close = False

    attempts = 1 if on_native_ready is not None else max(1, retry.attempts)
    t0 = time.time()
    try:
        sleep_s = 0.0
        for attempt in range(1, attempts + 1):
            await _avalidate_egress_or_raise(
                url,
                dns_pin_cache=dns_pin_cache,
                configured_endpoint=configured_endpoint,
                sensitive_observability=sensitive_observability,
            )
            yielded_any = False
            callback_error: BaseException | None = None
            response_committed = False
            req_headers = _inject_trace_headers(headers)
            resp = None
            try:
                try:
                    pins_map = cert_pinning or _get_client_cert_pins(ac)
                    if pins_map:
                        u = httpx.URL(url)
                        if u.scheme.lower() == "https":
                            host = (u.host or "").lower()
                            if host in pins_map:
                                _check_cert_pinning(
                                    host,
                                    int(u.port or 443),
                                    pins_map[host],
                                    TLS_MIN_VERSION,
                                    configured_endpoint=configured_endpoint,
                                    accepted_resolved_ips=_accepted_ips_for_url(
                                        dns_pin_cache,
                                        url,
                                    ),
                                    sensitive_observability=sensitive_observability,
                                )
                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                    raise NetworkError(e.__class__.__name__) from e

                if on_native_ready is not None:
                    try:
                        await on_native_ready()
                    except Exception as exc:
                        callback_error = exc
                        raise

                async with _preserve_terminal_status_during_stream_cleanup(
                    _httpx_stream_io(
                        client=ac,
                        method=method.upper(),
                        url=url,
                        headers=req_headers,
                        cookies=cookies,
                        params=params,
                        json=json,
                        data=data,
                        files=files,
                        timeout=timeout,
                        chunk_size=chunk_size,
                        accepted_resolved_ips=_accepted_ips_for_url(
                            dns_pin_cache,
                            url,
                        ),
                    )
                ) as (resp, byte_iter):
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError:
                        should, rsn = _should_retry(method, resp.status_code, None, retry)
                        if should and attempt < attempts:
                            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                                get_metrics_registry().increment(
                                    "http_client_retries_total",
                                    1,
                                    labels={"reason": rsn},
                                )
                            delay = 0.0
                            if retry.respect_retry_after:
                                delay = _parse_retry_after_delay_seconds(resp.headers.get("retry-after")) or 0.0
                            if delay <= 0:
                                delay = _decorrelated_jitter_sleep(
                                    sleep_s,
                                    retry.backoff_base_ms,
                                    retry.backoff_cap_s,
                                )
                            _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
                            await asyncio.sleep(delay)
                            sleep_s = delay
                            continue
                        if on_response is not None:
                            try:
                                await _invoke_response_callback(on_response, resp.status_code, resp.headers)
                                response_committed = True
                            except Exception as exc:
                                callback_error = exc
                                raise
                        if raise_for_status:
                            _log_outbound_request(
                                method=method,
                                url=_observed_url(resp.request.url),
                                status_code=int(resp.status_code),
                                start_time=t0,
                                attempt=attempt,
                                last_retry_delay_s=sleep_s,
                            )
                            raise _TerminalHTTPStatusError(resp.status_code) from None

                    if on_response is not None and not response_committed:
                        try:
                            await _invoke_response_callback(on_response, resp.status_code, resp.headers)
                            response_committed = True
                        except Exception as exc:
                            callback_error = exc
                            raise
                    timed_iter = _iter_bytes_with_timeouts(byte_iter, timeout)
                    try:
                        async for chunk in timed_iter:
                            if chunk:
                                yielded_any = True
                            yield chunk
                    finally:
                        await timed_iter.aclose()
                    _log_outbound_request(
                        method=method,
                        url=_observed_url(resp.request.url),
                        status_code=int(resp.status_code),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                    )
                    return
            except _TerminalHTTPStatusError as e:
                raise_detached_error(
                    _terminal_status_network_error(e)
                )
            except asyncio.CancelledError:
                raise
            except httpx.HTTPStatusError as e:
                if e is callback_error:
                    raise
                raise
            except httpx.HTTPError as e:
                if e is callback_error:
                    raise
                network_exc = NetworkError(e.__class__.__name__)
                if response_committed:
                    raise network_exc from e
                if yielded_any:
                    _log_outbound_request(
                        method=method,
                        url=_observed_url(url),
                        status_code=int(getattr(resp, "status_code", 0) or 0),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=network_exc.__class__.__name__,
                    )
                    if sensitive_observability:
                        raise network_exc from None
                    raise network_exc from e
                should, rsn = _should_retry(method, None, e, retry)
                if not should or attempt == attempts:
                    _log_outbound_request(
                        method=method,
                        url=_observed_url(url),
                        status_code=0,
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=network_exc.__class__.__name__,
                    )
                    if sensitive_observability:
                        raise network_exc from None
                    raise network_exc from e
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment(
                        "http_client_retries_total",
                        1,
                        labels={"reason": rsn},
                    )
                delay = _decorrelated_jitter_sleep(
                    sleep_s,
                    retry.backoff_base_ms,
                    retry.backoff_cap_s,
                )
                _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
                await asyncio.sleep(delay)
                sleep_s = delay
            except NetworkError as e:
                if e is callback_error:
                    raise
                if response_committed:
                    raise
                if yielded_any:
                    _log_outbound_request(
                        method=method,
                        url=_observed_url(url),
                        status_code=int(getattr(resp, "status_code", 0) or 0),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=e.__class__.__name__,
                    )
                    raise
                should, rsn = _should_retry(method, None, e, retry)
                if not should or attempt == attempts:
                    _log_outbound_request(
                        method=method,
                        url=_observed_url(url),
                        status_code=0,
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=e.__class__.__name__,
                    )
                    raise
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment(
                        "http_client_retries_total",
                        1,
                        labels={"reason": rsn},
                    )
                delay = _decorrelated_jitter_sleep(
                    sleep_s,
                    retry.backoff_base_ms,
                    retry.backoff_cap_s,
                )
                _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
                await asyncio.sleep(delay)
                sleep_s = delay
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                await ac.aclose()


async def _astream_bytes_aiohttp(
    *,
    method: str,
    url: str,
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    chunk_size: int | None = 65536,
    cert_pinning: dict[str, set[str]] | None = None,
    sensitive_observability: bool = False,
    on_response: ResponseHeadersCallback | None = None,
    raise_for_status: bool = True,
    verify: bool | str | ssl.SSLContext | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> AsyncGenerator[bytes, None]:
    if aiohttp is None:  # pragma: no cover
        raise RuntimeError("aiohttp is not available")  # noqa: TRY003
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    retry = retry or RetryPolicy()
    _validate_retry_files_seekable(files, retry)
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)
    observability_url = _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else url

    def _observed_url(candidate: Any) -> Any:
        return _SENSITIVE_OBSERVABILITY_URL if sensitive_observability else candidate

    session = client or _get_aiohttp_session()
    attempts = max(1, retry.attempts)
    t0 = time.time()
    sleep_s = 0.0
    for attempt in range(1, attempts + 1):
        await _avalidate_egress_or_raise(
            url,
            dns_pin_cache=dns_pin_cache,
            configured_endpoint=configured_endpoint,
            sensitive_observability=sensitive_observability,
        )
        yielded_any = False
        callback_error: BaseException | None = None
        response_committed = False
        terminal_status_error = False
        resp = None
        req_headers = _inject_trace_headers(headers)
        try:
            try:
                pins_map = cert_pinning or _get_client_cert_pins(session)
                if pins_map:
                    if httpx is not None:
                        u = httpx.URL(url)
                        host = (u.host or "").lower()
                        port = int(u.port or (443 if (u.scheme or "").lower() == "https" else 80))
                    else:
                        parsed = urlparse(url)
                        host = (parsed.hostname or "").lower()
                        port = parsed.port or (443 if (parsed.scheme or "").lower() == "https" else 80)
                    if host in pins_map:
                        _check_cert_pinning(
                            host,
                            port,
                            pins_map[host],
                            TLS_MIN_VERSION,
                            configured_endpoint=configured_endpoint,
                            accepted_resolved_ips=_accepted_ips_for_url(
                                dns_pin_cache,
                                url,
                            ),
                            sensitive_observability=sensitive_observability,
                        )
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                raise NetworkError(e.__class__.__name__) from e

            ssl_ctx = _aiohttp_ssl_from_verify(verify)
            async with _preserve_terminal_status_during_stream_cleanup(
                _aiohttp_stream_io(
                    session=session,
                    method=method.upper(),
                    url=url,
                    headers=req_headers,
                    cookies=cookies,
                    params=params,
                    json=json,
                    data=data,
                    files=files,
                    timeout=timeout,
                    proxies=proxies,
                    ssl_override=ssl_ctx,
                    chunk_size=chunk_size,
                    accepted_resolved_ips=_accepted_ips_for_url(
                        dns_pin_cache,
                        url,
                    ),
                )
            ) as (resp, byte_iter):
                if resp.status >= 400:
                    should, rsn = _should_retry(method, resp.status, None, retry)
                    if should and attempt < attempts:
                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                            get_metrics_registry().increment(
                                "http_client_retries_total",
                                1,
                                labels={"reason": rsn},
                            )
                        delay = 0.0
                        if retry.respect_retry_after:
                            delay = _parse_retry_after_delay_seconds(resp.headers.get("retry-after")) or 0.0
                        if delay <= 0:
                            delay = _decorrelated_jitter_sleep(
                                sleep_s,
                                retry.backoff_base_ms,
                                retry.backoff_cap_s,
                            )
                        _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
                        await asyncio.sleep(delay)
                        sleep_s = delay
                        continue
                    if on_response is not None:
                        try:
                            await _invoke_response_callback(on_response, resp.status, resp.headers)
                            response_committed = True
                        except Exception as exc:
                            callback_error = exc
                            raise
                    if raise_for_status:
                        terminal_status_error = True
                        _log_outbound_request(
                            method=method,
                            url=_observed_url(str(getattr(resp, "url", url))),
                            status_code=int(resp.status),
                            start_time=t0,
                            attempt=attempt,
                            last_retry_delay_s=sleep_s,
                        )
                        raise _TerminalHTTPStatusError(resp.status)

                if on_response is not None and not response_committed:
                    try:
                        await _invoke_response_callback(on_response, resp.status, resp.headers)
                        response_committed = True
                    except Exception as exc:
                        callback_error = exc
                        raise
                timed_iter = _iter_bytes_with_timeouts(byte_iter, timeout)
                try:
                    async for chunk in timed_iter:
                        if not chunk:
                            continue
                        yielded_any = True
                        yield chunk
                finally:
                    await timed_iter.aclose()
                _log_outbound_request(
                    method=method,
                    url=_observed_url(str(getattr(resp, "url", url))),
                    status_code=int(resp.status),
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                )
                return
        except _TerminalHTTPStatusError as e:
            raise_detached_error(_terminal_status_network_error(e))
        except asyncio.CancelledError:
            raise
        except NetworkError as e:
            if e is callback_error or terminal_status_error or response_committed:
                raise
            if yielded_any:
                _log_outbound_request(
                    method=method,
                    url=_observed_url(str(getattr(resp, "url", url))),
                    status_code=int(getattr(resp, "status", 0) or 0),
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                    exception_class=e.__class__.__name__,
                )
                raise
            should, rsn = _should_retry(method, None, e, retry)
            if not should or attempt == attempts:
                _log_outbound_request(
                    method=method,
                    url=_observed_url(str(getattr(resp, "url", url))),
                    status_code=0,
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                    exception_class=e.__class__.__name__,
                )
                raise
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                get_metrics_registry().increment(
                    "http_client_retries_total",
                    1,
                    labels={"reason": rsn},
                )
            delay = _decorrelated_jitter_sleep(
                sleep_s,
                retry.backoff_base_ms,
                retry.backoff_cap_s,
            )
            _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
            await asyncio.sleep(delay)
            sleep_s = delay
        except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
            if e is callback_error:
                raise
            network_exc = NetworkError(e.__class__.__name__)
            if response_committed:
                raise network_exc from e
            if yielded_any:
                _log_outbound_request(
                    method=method,
                    url=_observed_url(str(getattr(resp, "url", url))),
                    status_code=int(getattr(resp, "status", 0) or 0),
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                    exception_class=network_exc.__class__.__name__,
                )
                if sensitive_observability:
                    raise network_exc from None
                raise network_exc from e
            should, rsn = _should_retry(method, None, e, retry)
            if not should or attempt == attempts:
                _log_outbound_request(
                    method=method,
                    url=_observed_url(str(getattr(resp, "url", url))),
                    status_code=0,
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                    exception_class=network_exc.__class__.__name__,
                )
                if sensitive_observability:
                    raise network_exc from None
                raise network_exc from e
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                get_metrics_registry().increment(
                    "http_client_retries_total",
                    1,
                    labels={"reason": rsn},
                )
            delay = _decorrelated_jitter_sleep(
                sleep_s,
                retry.backoff_base_ms,
                retry.backoff_cap_s,
            )
            _log_http_retry("astream_bytes", observability_url, attempt, rsn, delay)
            await asyncio.sleep(delay)
            sleep_s = delay


async def astream_bytes(
    *,
    method: str,
    url: str,
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    chunk_size: int | None = 65536,
    cert_pinning: dict[str, set[str]] | None = None,
    max_response_bytes: int | None = None,
    sensitive_observability: bool = False,
    on_response: ResponseHeadersCallback | None = None,
    on_native_ready: NativeReadyCallback | None = None,
    raise_for_status: bool = True,
    verify: bool | str | ssl.SSLContext | None = None,
    configured_endpoint: ConfiguredEndpointScope | None = None,
) -> AsyncGenerator[bytes, None]:
    """Stream decoded bytes, optionally stopping after the first overflow byte.

    Set chunk_size to None to forward native frames without re-buffering.
    """
    if max_response_bytes is not None and (type(max_response_bytes) is not int or max_response_bytes < 0):
        raise ValueError("max_response_bytes must be a non-negative integer")
    native_ready_kwargs: dict[str, Any] = (
        {"on_native_ready": on_native_ready} if on_native_ready is not None else {}
    )
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    if client is not None:
        adapter_name = "aiohttp" if _is_aiohttp_client(client) else "httpx"
    else:
        adapter_name = "aiohttp" if aiohttp is not None else "httpx"
    adapter = _get_transport_adapter(adapter_name)
    stream = adapter.stream_bytes(
        method=method,
        url=url,
        client=client,
        headers=headers,
        cookies=cookies,
        params=params,
        json=json,
        data=data,
        files=files,
        timeout=timeout,
        proxies=proxies,
        retry=retry,
        chunk_size=chunk_size,
        cert_pinning=cert_pinning,
        sensitive_observability=sensitive_observability,
        on_response=on_response,
        raise_for_status=raise_for_status,
        verify=verify,
        configured_endpoint=configured_endpoint,
        **native_ready_kwargs,
    )
    consumed = 0
    try:
        async for chunk in stream:
            if max_response_bytes is None:
                yield chunk
                continue
            remaining = max_response_bytes + 1 - consumed
            bounded_chunk = chunk[:remaining]
            consumed += len(bounded_chunk)
            yield bounded_chunk
            if consumed > max_response_bytes:
                raise NetworkError("Response exceeds max_response_bytes limit")
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


async def _astream_sse_httpx(
    *,
    url: str,
    method: str = "GET",
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    timeout: float | httpx.Timeout | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    sensitive_observability: bool = False,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    allow_cross_origin_redirects: bool = True,
) -> AsyncGenerator[SSEEvent, None]:
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    hdrs = {"Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    retry = retry or RetryPolicy()
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)

    need_close = False
    ac = client
    if ac is None:
        ac = _get_httpx_async_client(proxies=proxies)
        need_close = False

    attempts = max(1, retry.attempts)
    sleep_s = 0.0
    hop = _RedirectHop(url, method.upper(), hdrs, params=params, json=json, data=data)
    cur_url = url
    redirects = 0
    t0 = time.time()

    try:
        for attempt in range(1, attempts + 1):
            body_started = False

            def mark_body_started() -> None:
                nonlocal body_started
                body_started = True

            # manual redirect handling before starting to read body
            while True:
                await _avalidate_egress_or_raise(
                    cur_url,
                    dns_pin_cache=dns_pin_cache,
                    configured_endpoint=configured_endpoint,
                    sensitive_observability=sensitive_observability,
                )
                _refuse_cross_origin_hop(url, cur_url, allow_cross_origin_redirects)
                hop.check_downgrade()
                try:
                    # Optional cert pinning
                    try:
                        pins_map = cert_pinning or _get_client_cert_pins(ac)
                        if pins_map:
                            u = httpx.URL(cur_url)
                            if u.scheme.lower() == "https":
                                host = (u.host or "").lower()
                                if host in pins_map:
                                    _check_cert_pinning(
                                        host,
                                        int(u.port or 443),
                                        pins_map[host],
                                        TLS_MIN_VERSION,
                                        configured_endpoint=configured_endpoint,
                                        accepted_resolved_ips=_accepted_ips_for_url(
                                            dns_pin_cache,
                                            cur_url,
                                        ),
                                        sensitive_observability=sensitive_observability,
                                    )
                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                        raise NetworkError(e.__class__.__name__) from e

                    async with _preserve_terminal_status_during_stream_cleanup(
                        _httpx_stream_io(
                            client=_httpx_hop_client(ac, hop),
                            method=hop.method,
                            url=cur_url,
                            headers=_inject_trace_headers(hop.headers),
                            params=hop.params,
                            json=hop.json,
                            data=hop.data,
                            timeout=timeout,
                            chunk_size=None,
                            accepted_resolved_ips=_accepted_ips_for_url(
                                dns_pin_cache,
                                cur_url,
                            ),
                        )
                    ) as (resp, byte_iter):
                        # Handle redirect response codes before reading any bytes
                        if resp.status_code in (301, 302, 303, 307, 308):
                            if redirects >= DEFAULT_MAX_REDIRECTS:
                                raise NetworkError("Too many redirects")  # noqa: TRY003
                            location = resp.headers.get("location")
                            if not location:
                                raise NetworkError("Redirect without Location header")  # noqa: TRY003
                            redirects += 1
                            hop = hop.follow(resp.status_code, location)
                            cur_url = hop.url
                            continue  # loop to re-validate egress and attempt again
                        # Raise for non-OK statuses pre-body if not retriable
                        if resp.status_code >= 400:
                            should, rsn = _should_retry(method, resp.status_code, None, retry)
                            if not should or attempt == attempts:
                                # escalate as NetworkError; caller handles as appropriate
                                raise _TerminalHTTPStatusError(resp.status_code)
                            delay = 0.0
                            if retry.respect_retry_after:
                                delay = _parse_retry_after_delay_seconds(
                                    resp.headers.get("retry-after")
                                ) or 0.0
                            if delay <= 0:
                                delay = _decorrelated_jitter_sleep(
                                    sleep_s,
                                    retry.backoff_base_ms,
                                    retry.backoff_cap_s,
                                )
                            await asyncio.sleep(delay)
                            sleep_s = delay
                            break  # exit redirect loop to outer attempt

                        # Successful response; iterate SSE bytes and yield events
                        timed_iter = _iter_bytes_with_timeouts(byte_iter, timeout)
                        event_stream = _iter_sse_events_from_bytes(
                            timed_iter,
                            on_body_started=mark_body_started,
                        )
                        try:
                            async for event in event_stream:
                                yield event
                        finally:
                            await event_stream.aclose()
                        # per-request structured log on successful end of stream
                        _log_outbound_request(
                            method=method,
                            url=(
                                _SENSITIVE_OBSERVABILITY_URL
                                if sensitive_observability
                                else resp.request.url
                            ),
                            status_code=int(resp.status_code),
                            start_time=t0,
                            attempt=attempt,
                            last_retry_delay_s=sleep_s,
                        )
                        return  # finished streaming without error
                except _TerminalHTTPStatusError as e:
                    raise_detached_error(
                        _terminal_status_network_error(e)
                    )
                except (asyncio.CancelledError, EgressPolicyError):
                    raise
                except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
                    # network or early error before bytes consumed
                    network_error = _sse_network_error(
                        e,
                        sensitive_observability=sensitive_observability,
                    )
                    if body_started:
                        if sensitive_observability:
                            raise network_error from None
                        raise
                    should, rsn = _should_retry(method, None, e, retry)
                    if not should or attempt == attempts:
                        if sensitive_observability:
                            raise network_error from None
                        raise
                    delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                    await asyncio.sleep(delay)
                    sleep_s = delay
                    break  # next outer attempt
        # exhausted attempts
        _log_outbound_request(
            method=method,
            url=(
                _SENSITIVE_OBSERVABILITY_URL
                if sensitive_observability
                else cur_url
            ),
            status_code=0,
            start_time=t0,
            attempt=attempts,
            last_retry_delay_s=sleep_s,
            exception_class="RetryExhaustedError",
        )
        raise RetryExhaustedError("All retry attempts exhausted (astream_sse)")  # noqa: TRY003
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                await ac.aclose()


async def _astream_sse_aiohttp(
    *,
    url: str,
    method: str = "GET",
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    files: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    sensitive_observability: bool = False,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    allow_cross_origin_redirects: bool = True,
) -> AsyncGenerator[SSEEvent, None]:
    if aiohttp is None:  # pragma: no cover
        raise RuntimeError("aiohttp is not available")  # noqa: TRY003
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    hdrs = {"Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    retry = retry or RetryPolicy()
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    await _avalidate_egress_or_raise(
        url,
        dns_pin_cache=dns_pin_cache,
        configured_endpoint=configured_endpoint,
        sensitive_observability=sensitive_observability,
    )
    _validate_proxies_or_raise(proxies)

    session = client or _get_aiohttp_session()
    attempts = max(1, retry.attempts)
    sleep_s = 0.0
    hop = _RedirectHop(url, method.upper(), hdrs, params=params, json=json, data=data, files=files)
    cur_url = url
    redirects = 0
    t0 = time.time()

    for attempt in range(1, attempts + 1):
        body_started = False

        def mark_body_started() -> None:
            nonlocal body_started
            body_started = True

        while True:
            await _avalidate_egress_or_raise(
                cur_url,
                dns_pin_cache=dns_pin_cache,
                configured_endpoint=configured_endpoint,
                sensitive_observability=sensitive_observability,
            )
            _refuse_cross_origin_hop(url, cur_url, allow_cross_origin_redirects)
            hop.check_downgrade()
            try:
                # Optional cert pinning
                try:
                    pins_map = cert_pinning or _get_client_cert_pins(session)
                    if pins_map:
                        if httpx is not None:
                            u = httpx.URL(cur_url)
                            host = (u.host or "").lower()
                            port = int(u.port or (443 if (u.scheme or "").lower() == "https" else 80))
                        else:
                            parsed = urlparse(cur_url)
                            host = (parsed.hostname or "").lower()
                            port = parsed.port or (443 if (parsed.scheme or "").lower() == "https" else 80)
                        if host in pins_map:
                            _check_cert_pinning(
                                host,
                                port,
                                pins_map[host],
                                TLS_MIN_VERSION,
                                configured_endpoint=configured_endpoint,
                                accepted_resolved_ips=_accepted_ips_for_url(
                                    dns_pin_cache,
                                    cur_url,
                                ),
                                sensitive_observability=sensitive_observability,
                            )
                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                    raise NetworkError(e.__class__.__name__) from e

                ssl_ctx = _build_ssl_context(ENFORCE_TLS_MIN, TLS_MIN_VERSION)
                async with _async_hop_client(session, hop) as hop_session, _preserve_terminal_status_during_stream_cleanup(
                    _aiohttp_stream_io(
                        session=hop_session,
                        method=hop.method,
                        url=cur_url,
                        headers=_inject_trace_headers(hop.headers),
                        params=hop.params,
                        json=hop.json,
                        data=hop.data,
                        files=hop.files,
                        timeout=timeout,
                        proxies=proxies,
                        ssl_override=ssl_ctx,
                        chunk_size=None,
                        accepted_resolved_ips=_accepted_ips_for_url(
                            dns_pin_cache,
                            cur_url,
                        ),
                    )
                ) as (resp, byte_iter):
                    if resp.status in (301, 302, 303, 307, 308):
                        if redirects >= DEFAULT_MAX_REDIRECTS:
                            raise NetworkError("Too many redirects")  # noqa: TRY003
                        location = resp.headers.get("location")
                        if not location:
                            raise NetworkError("Redirect without Location header")  # noqa: TRY003
                        redirects += 1
                        hop = hop.follow(resp.status, location)
                        cur_url = hop.url
                        continue

                    if resp.status >= 400:
                        should, rsn = _should_retry(method, resp.status, None, retry)
                        if not should or attempt == attempts:
                            raise _TerminalHTTPStatusError(resp.status)
                        delay = 0.0
                        if retry.respect_retry_after:
                            delay = _parse_retry_after_delay_seconds(
                                resp.headers.get("retry-after")
                            ) or 0.0
                        if delay <= 0:
                            delay = _decorrelated_jitter_sleep(
                                sleep_s,
                                retry.backoff_base_ms,
                                retry.backoff_cap_s,
                            )
                        await asyncio.sleep(delay)
                        sleep_s = delay
                        break

                    timed_iter = _iter_bytes_with_timeouts(byte_iter, timeout)
                    event_stream = _iter_sse_events_from_bytes(
                        timed_iter,
                        on_body_started=mark_body_started,
                    )
                    try:
                        async for event in event_stream:
                            yield event
                    finally:
                        await event_stream.aclose()
                    _log_outbound_request(
                        method=method,
                        url=(
                            _SENSITIVE_OBSERVABILITY_URL
                            if sensitive_observability
                            else str(getattr(resp, "url", cur_url))
                        ),
                        status_code=int(resp.status),
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                    )
                    return
            except _TerminalHTTPStatusError as e:
                raise_detached_error(
                    _terminal_status_network_error(e)
                )
            except (asyncio.CancelledError, EgressPolicyError):
                raise
            except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
                network_error = _sse_network_error(
                    e,
                    sensitive_observability=sensitive_observability,
                )
                if body_started:
                    if sensitive_observability:
                        raise network_error from None
                    raise
                should, rsn = _should_retry(method, None, e, retry)
                if not should or attempt == attempts:
                    if sensitive_observability:
                        raise network_error from None
                    raise
                delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                await asyncio.sleep(delay)
                sleep_s = delay
                break

    _log_outbound_request(
        method=method,
        url=(
            _SENSITIVE_OBSERVABILITY_URL
            if sensitive_observability
            else cur_url
        ),
        status_code=0,
        start_time=t0,
        attempt=attempts,
        last_retry_delay_s=sleep_s,
        exception_class="RetryExhaustedError",
    )
    raise RetryExhaustedError("All retry attempts exhausted (astream_sse)")  # noqa: TRY003


async def astream_sse(
    *,
    url: str,
    method: str = "GET",
    client: Any | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json: Any | None = None,
    data: Any | None = None,
    timeout: Any | None = None,
    proxies: str | dict[str, str] | None = None,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    sensitive_observability: bool = False,
    configured_endpoint: ConfiguredEndpointScope | None = None,
    allow_cross_origin_redirects: bool = True,
) -> AsyncGenerator[SSEEvent, None]:
    """Stream SSE events, checking egress on the URL and every redirect hop.

    ``configured_endpoint`` scopes every hop to one trusted origin, as it does for
    ``afetch``: that origin may be loopback or private (never metadata or
    link-local), and a redirect to any other origin is refused.
    ``allow_cross_origin_redirects=False`` refuses a hop off the URL's origin
    (``origin_mismatch``) without granting any private access, so caller headers
    never reach another origin.
    """
    sensitive_observability = _effective_sensitive_observability(
        sensitive_observability
    )
    if client is not None:
        adapter_name = "aiohttp" if _is_aiohttp_client(client) else "httpx"
    else:
        adapter_name = "aiohttp" if aiohttp is not None else "httpx"
    adapter = _get_transport_adapter(adapter_name)
    stream = adapter.stream_sse(
        url=url,
        method=method,
        client=client,
        headers=headers,
        params=params,
        json=json,
        data=data,
        timeout=timeout,
        proxies=proxies,
        retry=retry,
        cert_pinning=cert_pinning,
        sensitive_observability=sensitive_observability,
        configured_endpoint=configured_endpoint,
        allow_cross_origin_redirects=allow_cross_origin_redirects,
    )
    try:
        async for event in stream:
            yield event
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


def _parse_sse_event(raw: str) -> SSEEvent | None:
    event = SSEEvent()
    data_lines: list[str] = []
    saw_event = False
    saw_id = False
    saw_retry = False
    for line in raw.splitlines():
        if not line or line.startswith(":"):
            continue
        if ":" in line:
            field, val = line.split(":", 1)
            val = val[1:] if val.startswith(" ") else val
        else:
            field, val = line, ""
        if field == "event":
            event.event = val
            saw_event = True
        elif field == "data":
            data_lines.append(val)
        elif field == "id":
            event.id = val
            saw_id = True
        elif field == "retry":
            try:
                event.retry = int(val)
                saw_retry = True
            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                pass
    event.data = "\n".join(data_lines)
    if not data_lines and not saw_event and not saw_id and not saw_retry:
        return None
    return event


# --------------------------------------------------------------------------------------
# Download helpers
# --------------------------------------------------------------------------------------

def download(
    *,
    url: str,
    dest: str | Path,
    client: httpx.Client | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float | httpx.Timeout | None = None,
    proxies: str | dict[str, str] | None = None,
    checksum: str | None = None,
    checksum_alg: str = "sha256",
    resume: bool = False,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    # Optional safety checks
    max_bytes_total: int | None = None,
    require_content_type: str | None = None,
) -> Path:
    """Publish only a complete, validated response by replacing the destination.

    A partial file can resume with a full checksum or a strong If-Range ETag.
    Retries reuse strong response ETags. Unverified partials restart in full.
    """
    if httpx is None:  # pragma: no cover
        raise RuntimeError("httpx is not available")  # noqa: TRY003
    dns_pin_cache: dict[str, tuple[str, ...]] = {}
    _validate_egress_or_raise(url, dns_pin_cache=dns_pin_cache)
    _validate_proxies_or_raise(proxies)
    t0 = time.time()
    observability_url = (
        _SENSITIVE_OBSERVABILITY_URL
        if _effective_sensitive_observability()
        else url
    )
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if_range = next((v for k, v in (headers or {}).items() if k.lower() == "if-range"), None)
    transfer = DownloadTransfer(tmp_path, resume, checksum, checksum_alg, max_bytes_total, strong_etag(if_range))
    retry = retry or RetryPolicy()

    need_close = False
    sc = client
    if sc is None:
        sc = _get_httpx_client(proxies=proxies)
        need_close = False

    attempts = max(1, retry.attempts)
    sleep_s = 0.0

    try:
        for attempt in range(1, attempts + 1):
            _validate_egress_or_raise(url, dns_pin_cache=dns_pin_cache)
            req_headers = _inject_trace_headers(headers)
            if resume:
                req_headers = _force_identity_accept_encoding(req_headers)
            last_exc: BaseException | None = None
            try:
                transfer.prepare(req_headers)
                # Optional cert pinning
                try:
                    pins_map = cert_pinning or _get_client_cert_pins(sc)
                    if pins_map:
                        u = httpx.URL(url)
                        if u.scheme.lower() == "https":
                            host = (u.host or "").lower()
                            if host in pins_map:
                                _check_cert_pinning(
                                    host,
                                    int(u.port or 443),
                                    pins_map[host],
                                    TLS_MIN_VERSION,
                                    accepted_resolved_ips=_accepted_ips_for_url(
                                        dns_pin_cache,
                                        url,
                                    ),
                                )
                except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS as e:
                    raise DownloadError(str(e))  # noqa: B904
                with ExitStack() as stack:
                    resp = _enter_pinned_httpx_stream(
                        stack,
                        sc,
                        "GET",
                        url,
                        req_headers,
                        _accepted_ips_for_url(dns_pin_cache, url),
                        params=params,
                        timeout=timeout,
                        extensions={"tldw_stream_response": True},
                    )
                    if resp.status_code in (200, 206):
                        # Optional content-type enforcement
                        if require_content_type:
                            ctype = (resp.headers.get("content-type") or "").lower()
                            if require_content_type.lower() not in ctype:
                                raise DownloadError("Unexpected Content-Type")  # noqa: TRY003
                        if resume and _uses_compressed_content_encoding(resp.headers):
                            raise DownloadError("Unexpected Content-Encoding for resumable download")
                        transfer.write(resp)
                    else:
                        # Downloads only need the status. Release the stream before backoff.
                        with suppress(*_STREAM_CLEANUP_TRANSPORT_EXCEPTIONS):
                            stack.close()
                        should, rsn = _should_retry("GET", resp.status_code, None, retry)
                        if not should or attempt == attempts:
                            # terminal error response
                            _log_outbound_request(
                                method="GET",
                                url=resp.request.url if hasattr(resp.request, "url") else url,
                                status_code=int(resp.status_code),
                                start_time=t0,
                                attempt=attempt,
                                last_retry_delay_s=sleep_s,
                            )
                            raise DownloadError(f"Download failed with status {resp.status_code}")  # noqa: TRY003
                        with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                            get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                        delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                        _log_http_retry("download", observability_url, attempt, rsn, delay)
                        time.sleep(delay)
                        sleep_s = delay
                        if not resume:
                            try:
                                if tmp_path.exists():
                                    tmp_path.unlink()
                            except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                                pass
                        continue
                tmp_path.replace(dest_path)
                # per-request structured log
                _log_outbound_request(
                    method="GET",
                    url=resp.request.url if hasattr(resp.request, "url") else url,
                    status_code=int(resp.status_code),
                    start_time=t0,
                    attempt=attempt,
                    last_retry_delay_s=sleep_s,
                )
                return dest_path
            except _HTTPCLIENT_REQUEST_EXCEPTIONS as e:
                last_exc = e

            if last_exc is not None:
                should, rsn = _should_retry("GET", None, last_exc, retry)
                if not should or attempt == attempts or isinstance(last_exc, DownloadQuotaError):
                    try:
                        if tmp_path.exists():
                            tmp_path.unlink()
                    except _HTTPCLIENT_NONCRITICAL_EXCEPTIONS:
                        pass
                    # terminal network error
                    _log_outbound_request(
                        method="GET",
                        url=url,
                        status_code=0,
                        start_time=t0,
                        attempt=attempt,
                        last_retry_delay_s=sleep_s,
                        exception_class=(last_exc.__class__.__name__ if last_exc else "DownloadError"),
                    )
                    if isinstance(last_exc, DownloadError):
                        raise last_exc
                    raise DownloadError(str(last_exc))
                if isinstance(last_exc, DownloadError):
                    # Invalid bytes or metadata cannot be the prefix of another attempt.
                    tmp_path.unlink(missing_ok=True)
                    transfer.etag = None
                with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment("http_client_retries_total", 1, labels={"reason": rsn})
                delay = _decorrelated_jitter_sleep(sleep_s, retry.backoff_base_ms, retry.backoff_cap_s)
                _log_http_retry("download", observability_url, attempt, rsn, delay)
                time.sleep(delay)
                sleep_s = delay
                continue
        _log_outbound_request(
            method="GET",
            url=url,
            status_code=0,
            start_time=t0,
            attempt=attempts,
            last_retry_delay_s=sleep_s,
            exception_class="RetryExhaustedError",
        )
        raise RetryExhaustedError("All retry attempts exhausted (download)")  # noqa: TRY003
    finally:
        if need_close:
            with suppress(*_HTTPCLIENT_NONCRITICAL_EXCEPTIONS):
                sc.close()


async def adownload(
    *,
    url: str,
    dest: str | Path,
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float | httpx.Timeout | None = None,
    proxies: str | dict[str, str] | None = None,
    checksum: str | None = None,
    checksum_alg: str = "sha256",
    resume: bool = False,
    retry: RetryPolicy | None = None,
    cert_pinning: dict[str, set[str]] | None = None,
    max_bytes_total: int | None = None,
    require_content_type: str | None = None,
) -> Path:
    # Reuse sync downloader in a thread to avoid blocking event loop on file I/O
    return await asyncio.to_thread(
        download,
        url=url,
        dest=dest,
        client=None,  # create own sync client
        headers=headers,
        params=params,
        timeout=timeout,
        proxies=proxies,
        checksum=checksum,
        checksum_alg=checksum_alg,
        resume=resume,
        retry=retry,
        cert_pinning=cert_pinning,
        max_bytes_total=max_bytes_total,
        require_content_type=require_content_type,
    )


__all__ = [
    "HttpResponse",
    "ResponseHeadersCallback",
    "RetryPolicy",
    "SSEEvent",
    "build_limits",
    "validate_proxies_or_raise",
    "create_aiohttp_session",
    "create_async_client",
    "create_client",
    "afetch",
    "fetch",
    "afetch_json",
    "fetch_json",
    "stream_response",
    "astream_bytes",
    "astream_sse",
    "download",
    "adownload",
    "shutdown_http_client",
]
