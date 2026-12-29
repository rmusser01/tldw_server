"""Guarded async Playwright browser probes."""

from __future__ import annotations

import asyncio
import base64
import inspect
import math
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from loguru import logger

from tldw_Server_API.app.core.Web_Scraping.browser_transport import (
    BrowserTransportDecision,
    default_browser_transport_decision,
    resolve_browser_transport_decision,
)
from tldw_Server_API.app.core.Web_Scraping.preflight.asyncio_compat import timeout as _asyncio_timeout
from tldw_Server_API.app.core.Web_Scraping.preflight.context import (
    PreflightDeadlineExceeded,
    PreflightRuntimeControls,
)
from tldw_Server_API.app.core.Web_Scraping.preflight.probes import (
    BrowserProbeOptions,
    BrowserProbePage,
    ProbeBudgetExhausted,
    ProbeError,
    ProbeTimeout,
    ProbeUnavailable,
)
from tldw_Server_API.app.core.Web_Scraping.runtime.browser import (
    RuntimeBrowserPage,
    RuntimeBrowserRoute,
    RuntimeWebSocketRoute,
)
from tldw_Server_API.app.core.Web_Scraping.runtime.controls import ParentStop
from tldw_Server_API.app.core.Web_Scraping.runtime.policy import ProbeEgressGuard
from tldw_Server_API.app.core.Web_Scraping.runtime.requests import (
    RuntimeRequestContext,
)

from ...runtime.browser_accounting import RequestTransfers, non_negative_integer
from ...runtime.browser_dispatch import TransferSessions
from ...runtime.browser_document import DEFAULT_MAX_ARTICLE_BYTES, serialize_document
from ...runtime.controls import observe_physical

_HTTP_ROUTE_PATTERN = "**/*"
_HTTP_SCHEMES = frozenset({"http", "https"})
_WEBSOCKET_POLICY_SCHEMES = {"ws": "http", "wss": "https"}
_INTERNAL_BLANK_PAGE = "about:blank"
_BROWSER_CLEANUP_GRACE_S = 2.0
_FETCH_CALLBACK_CAPACITY = 64


@dataclass(frozen=True)
class _FetchRequest:
    """Only the existing route policy's bounded request attributes."""

    url: str
    resource_type: str


class _FetchRoute:
    """Adapt public browser-scope Fetch to the existing preflight route port."""

    def __init__(self, guard: _FetchGuard, event: dict[str, Any]) -> None:
        identifier = event["requestId"]
        if not isinstance(identifier, str) or len(identifier) > 1024:
            raise ProbeError("probe_error", "Probe failed.")
        self._guard, self._identifier = guard, identifier
        self.request = _FetchRequest(event["request"]["url"], str(event.get("resourceType", "Other")).lower())

    async def abort(self) -> None:
        await self._guard.send("Fetch.failRequest", {"requestId": self._identifier, "errorReason": "BlockedByClient"})

    async def continue_(self) -> None:
        await self._guard.send("Fetch.continueRequest", {"requestId": self._identifier})


class _FetchGuard:
    """One cleanup resource owns the same-connection guard through native exit."""

    def __init__(self, browser: Any, probe: GuardedPlaywrightBrowserProbe, options: BrowserProbeOptions) -> None:
        self.browser, self.probe = browser, probe
        self.session: Any = None
        self._route = probe._http_handler(options)
        self._callbacks: set[asyncio.Task] = set()
        self._commands: set[asyncio.Task] = set()
        self._exited = asyncio.Event()
        self._retired = False
        self._transfers: TransferSessions | None = None
        self._callback_capacity = _FETCH_CALLBACK_CAPACITY
        browser.on("disconnected", self._disconnected)

    def _disconnected(self, *_args: Any) -> None:
        if self.browser.is_connected() is False:
            self._exited.set()

    async def install(self) -> None:
        if not callable(getattr(self.browser, "new_browser_cdp_session", None)):
            raise ProbeUnavailable()
        self.session = await self.browser.new_browser_cdp_session()
        self.session.on("Fetch.requestPaused", self._paused)
        if self.probe._controls.parent is not None:
            self._transfers = TransferSessions(self.session, self, self.probe, self._fail, self._failure)
            self.session.on("Target.targetCreated", self._created)
            await self.send("Target.setDiscoverTargets", {"discover": True})
        await self.send("Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})

    @staticmethod
    def _failure(_code: str, _stage: str) -> ProbeError:
        return ProbeError("probe_error", "Probe failed.")

    def _fail(self) -> None:
        self.probe._stop_from_callback(self._failure("", ""))

    def _created(self, event: dict) -> None:
        if self._retired or len(self._callbacks) >= _FETCH_CALLBACK_CAPACITY:
            if not self._retired:
                self._fail()
            return

        async def observe() -> None:
            try:
                if self._transfers is None:
                    self._fail()
                    return
                await self._transfers.created(event)
            except (ParentStop, asyncio.CancelledError) as error:
                self.probe._stop_from_callback(error)
            except Exception:  # noqa: BLE001 - native target setup fails closed
                self._fail()

        self._own(observe(), self._callbacks, "preflight-browser-target")

    def start_cleanup(self, operation, *, name):
        if self._retired or len(self._commands) >= _FETCH_CALLBACK_CAPACITY:
            operation.close()
            return None, "unobserved"
        return self._own(operation, self._commands, name), "owned"

    def _own(self, operation: Coroutine[Any, Any, Any], tasks: set[asyncio.Task], name: str) -> asyncio.Task:
        try:
            task = asyncio.create_task(operation, name=name)
        except BaseException:
            if inspect.iscoroutine(operation):
                operation.close()
            raise
        tasks.add(task)
        observe_physical(task)

        def completed(done: asyncio.Task) -> None:
            tasks.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)
        return task

    def _paused(self, event: dict[str, Any]) -> None:
        if self._retired:
            return
        if len(self._callbacks) >= _FETCH_CALLBACK_CAPACITY:
            self.probe._stop_from_callback(ProbeError("probe_error", "Probe failed."))
            return

        async def dispatch() -> None:
            try:
                if self._transfers is not None and self.probe._admission_open:
                    await self._transfers.track()
                await self._route(_FetchRoute(self, event))
            except (asyncio.CancelledError, ParentStop, PreflightDeadlineExceeded, ProbeError) as error:
                self.probe._stop_from_callback(error)
            except Exception:  # noqa: BLE001 - malformed native events fail closed without payloads
                self.probe._stop_from_callback(ProbeError("probe_error", "Probe failed."))

        try:
            self._own(dispatch(), self._callbacks, "preflight-browser-fetch-callback")
        except Exception:  # noqa: BLE001 - scheduling failure cannot leave admission open
            self.probe._stop_from_callback(ProbeError("probe_error", "Probe failed."))

    async def send(self, method: str, params: dict[str, Any]) -> Any:
        if len(self._commands) >= _FETCH_CALLBACK_CAPACITY:
            raise ProbeError("probe_error", "Probe failed.")
        task = self._own(self.session.send(method, params), self._commands, "preflight-browser-fetch-command")
        return await asyncio.shield(task)

    async def close(self) -> None:
        # Reverse cleanup/force cleanup may arrive before close is acknowledged.
        # Neither a rejected close nor logical cancellation retires this guard.
        await self._exited.wait()
        self._retired = True
        if self._transfers is not None:
            self._transfers.retire(native_browser_disconnected=True)
        if self._callbacks:
            await asyncio.gather(*tuple(self._callbacks), return_exceptions=True)
        if self._commands:
            await asyncio.gather(*tuple(self._commands), return_exceptions=True)
        if self.session is not None:
            from playwright._impl._errors import TargetClosedError

            try:
                await self.session.detach()
            except TargetClosedError:
                pass
            self.session.remove_listener("Fetch.requestPaused", self._paused)
        self.browser.remove_listener("disconnected", self._disconnected)


class _DefaultPlaywrightLauncher:
    async def start(self) -> Any:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            raise ProbeUnavailable(error_code="missing_dependency") from None
        return await async_playwright().start()


def _playwright_has_required_routing(
    *,
    context_type: type[Any] | None = None,
    websocket_route_type: type[Any] | None = None,
) -> bool:
    """Return whether the installed async API has every required route hook."""
    if context_type is None or websocket_route_type is None:
        try:
            from playwright.async_api import BrowserContext, WebSocketRoute
        except ImportError:
            return False
        context_type = BrowserContext
        websocket_route_type = WebSocketRoute
    return (
        callable(getattr(context_type, "route", None))
        and callable(getattr(context_type, "route_web_socket", None))
        and callable(getattr(websocket_route_type, "connect_to_server", None))
    )


async def _connect_web_socket_to_server(route: RuntimeWebSocketRoute) -> None:
    connect = getattr(route, "connect_to_server", None)
    if not callable(connect):
        raise ProbeUnavailable()
    result = connect()
    if inspect.isawaitable(result):
        await result


async def _invoke_first(resource: Any, method_names: tuple[str, ...]) -> None:
    for method_name in method_names:
        method = getattr(resource, method_name, None)
        if not callable(method):
            continue
        result = method()
        if inspect.isawaitable(result):
            await result
        return


def _first_callable(resource: Any, method_names: tuple[str, ...]) -> Any | None:
    for method_name in method_names:
        method = getattr(resource, method_name, None)
        if callable(method):
            return method
    return None


async def _await_shared_deadline(
    controls: PreflightRuntimeControls,
    operation: Callable[[], Awaitable[Any]],
    *,
    check_after: bool,
) -> Any:
    """Run one await against the request's absolute monotonic deadline."""
    remaining_s = controls.cap_timeout(None)
    if remaining_s is None:
        result = await operation()
    else:
        timeout = _asyncio_timeout(remaining_s)
        try:
            async with timeout:
                result = await operation()
        except (TimeoutError, asyncio.TimeoutError):
            if timeout.expired():
                raise PreflightDeadlineExceeded() from None
            raise
    if check_after:
        controls.cap_timeout(None)
    return result


class _BrowserCleanupHandle:
    """Share one native close operation across graceful and forced cleanup."""

    def __init__(
        self,
        resource: Any,
        *,
        close_methods: tuple[str, ...],
        force_methods: tuple[str, ...],
        kind: str,
    ) -> None:
        self._resource = resource
        self._close_methods = close_methods
        self._force_methods = force_methods
        self._kind = kind
        self._operation_lock = asyncio.Lock()
        self._force_lock = asyncio.Lock()
        self._operation_task: asyncio.Task[None] | None = None
        self._terminal = False
        self._force_started = False
        self.before_close: Callable[[], Awaitable[None]] | None = None

    @staticmethod
    def _consume_operation(task: asyncio.Task[None]) -> None:
        try:
            task.exception()
        except (asyncio.CancelledError, ParentStop):
            pass

    async def _operation(self) -> tuple[asyncio.Task[None] | None, bool]:
        async with self._operation_lock:
            if self._terminal:
                return None, False
            if self._operation_task is None:

                async def close_owned() -> None:
                    if self.before_close is not None:
                        await self.before_close()
                    await _invoke_first(self._resource, self._close_methods)

                self._operation_task = asyncio.create_task(
                    close_owned(),
                    name=f"preflight-browser-close-{self._kind}",
                )
                self._operation_task.add_done_callback(self._consume_operation)
                observe_physical(self._operation_task)
                return self._operation_task, True
            return self._operation_task, False

    async def close(self) -> None:
        operation, _ = await self._operation()
        if operation is None:
            return
        try:
            await asyncio.shield(operation)
        except (asyncio.CancelledError, ParentStop):
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise

    async def wait_closed(self) -> None:
        """Await native completion even after force cleanup closed admission."""
        await self.close()
        if self._operation_task is not None:
            await asyncio.shield(self._operation_task)

    async def force_close(self) -> None:
        async with self._force_lock:
            if self._force_started:
                return
            self._force_started = True
            force_method = _first_callable(self._resource, self._force_methods)
            if force_method is not None:
                async with self._operation_lock:
                    self._terminal = True
                    operation = self._operation_task
                    if (
                        operation is not None
                        and operation.done()
                        and not operation.cancelled()
                        and operation.exception() is None
                    ):
                        return
                if self.before_close is not None:
                    await self.before_close()
                result = force_method()
                if inspect.isawaitable(result):
                    await result
                return

            operation, _ = await self._operation()
            if operation is None:
                return
            async with self._operation_lock:
                self._terminal = True
            await asyncio.shield(operation)


def _cleanup_handle(resource: Any, *, kind: str) -> _BrowserCleanupHandle:
    if kind == "cdp":
        return _BrowserCleanupHandle(resource, close_methods=("detach",), force_methods=("detach",), kind=kind)
    if kind == "playwright":
        return _BrowserCleanupHandle(
            resource,
            close_methods=("stop",),
            force_methods=("force_close",),
            kind=kind,
        )
    return _BrowserCleanupHandle(
        resource,
        close_methods=("close",),
        force_methods=("force_close",),
        kind=kind,
    )


def _is_playwright_timeout(exc: BaseException) -> bool:
    try:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    except ImportError:
        return False
    return isinstance(exc, PlaywrightTimeoutError)


def _websocket_policy_url(url: str) -> str | None:
    """Map a valid WebSocket URL to the guard's transport-equivalent URL."""
    try:
        parsed = urlsplit(url)
        policy_scheme = _WEBSOCKET_POLICY_SCHEMES.get(parsed.scheme.lower())
        if policy_scheme is None or not parsed.netloc or parsed.hostname is None or parsed.fragment:
            return None
        _ = parsed.port
    except (TypeError, ValueError):
        return None
    return urlunsplit((policy_scheme, parsed.netloc, parsed.path, parsed.query, ""))


class _GuardedPlaywrightPage:
    def __init__(
        self,
        *,
        page: RuntimeBrowserPage,
        page_handle: _BrowserCleanupHandle,
        controls: PreflightRuntimeControls,
        captured_urls: list[str],
        session: Any = None,
    ) -> None:
        self._page = page
        self._page_handle = page_handle
        self._controls = controls
        self._captured_urls = captured_urls
        self._session = session

    @staticmethod
    def _normalize_timeout_ms(requested_ms: float) -> float:
        if isinstance(requested_ms, bool):
            raise ValueError("timeout_ms must be a non-negative finite number")
        normalized = float(requested_ms)
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError("timeout_ms must be a non-negative finite number")
        return normalized

    def _cap_timeout_ms(self, requested_ms: float) -> float:
        normalized = self._normalize_timeout_ms(requested_ms)
        if normalized == 0:
            remaining_s = self._controls.remaining_seconds()
            if remaining_s is None:
                return 0.0
            if remaining_s <= 0:
                raise PreflightDeadlineExceeded()
            return remaining_s * 1000.0
        capped_s = self._controls.cap_timeout(normalized / 1000.0)
        return normalized if capped_s is None else capped_s * 1000.0

    def _cap_delay_ms(self, requested_ms: float) -> float:
        normalized = self._normalize_timeout_ms(requested_ms)
        if normalized == 0:
            return 0.0
        capped_s = self._controls.cap_timeout(normalized / 1000.0)
        return normalized if capped_s is None else capped_s * 1000.0

    async def _invoke(self, operation: Callable[[], Awaitable[Any]]) -> Any:
        try:
            return await _await_shared_deadline(
                self._controls,
                operation,
                check_after=True,
            )
        except (asyncio.CancelledError, ParentStop):
            raise
        except (ProbeError, PreflightDeadlineExceeded):
            raise
        except Exception as exc:  # noqa: BLE001 - sanitize the Playwright boundary
            self._controls.cap_timeout(None)
            if _is_playwright_timeout(exc):
                if self._controls.deadline_exhausted():
                    raise PreflightDeadlineExceeded() from None
                raise ProbeTimeout() from None
            raise ProbeError("probe_error", "Probe failed.") from None

    async def goto(
        self,
        url: str,
        *,
        wait_until: str,
        timeout_ms: float,
    ) -> None:
        normalized_url = str(url)
        if normalized_url != _INTERNAL_BLANK_PAGE:
            try:
                scheme = urlsplit(normalized_url).scheme.lower()
            except (TypeError, ValueError):
                scheme = ""
            if scheme not in _HTTP_SCHEMES:
                raise ProbeError("policy_denied", "Probe destination was denied.")
        effective_ms = self._cap_timeout_ms(timeout_ms)
        await self._invoke(
            lambda: self._page.goto(
                normalized_url,
                wait_until=wait_until,
                timeout=effective_ms,
            )
        )

    async def reload(self, *, wait_until: str, timeout_ms: float) -> None:
        effective_ms = self._cap_timeout_ms(timeout_ms)
        await self._invoke(lambda: self._page.reload(wait_until=wait_until, timeout=effective_ms))

    async def wait_for_load_state(self, state: str, *, timeout_ms: float) -> None:
        effective_ms = self._cap_timeout_ms(timeout_ms)
        await self._invoke(lambda: self._page.wait_for_load_state(state, timeout=effective_ms))

    async def wait_for_timeout(self, timeout_ms: float) -> None:
        effective_ms = self._cap_delay_ms(timeout_ms)
        await self._invoke(lambda: self._page.wait_for_timeout(effective_ms))
        if effective_ms < float(timeout_ms):
            raise PreflightDeadlineExceeded()

    async def content(self) -> str:
        if self._controls.parent is not None:

            def failure(code, _stage):
                if code == "response_too_large":
                    error = ParentStop("budget_exhausted")
                    self._controls.latch_callback_error(error)
                    return error
                return ProbeError("probe_error", "Probe failed.")

            html, _ = await self._invoke(
                lambda: serialize_document(self._session, DEFAULT_MAX_ARTICLE_BYTES, failure=failure)
            )
            if not isinstance(html, str):
                raise ProbeError("probe_error", "Probe failed.")
            return html
        return str(await self._invoke(self._page.content))

    async def evaluate(self, expression: str, argument: Any = None) -> Any:
        return await self._invoke(lambda: self._page.evaluate(expression, argument))

    async def link_count(self) -> int:
        return int(await self._invoke(lambda: self._page.locator("a").count()))

    async def link_is_visible(self, index: int) -> bool:
        return bool(await self._invoke(lambda: self._page.locator("a").nth(index).is_visible()))

    def captured_request_urls(self) -> tuple[str, ...]:
        return tuple(self._captured_urls)

    def clear_captured_request_urls(self) -> None:
        self._captured_urls.clear()

    async def close(self) -> None:
        await self._page_handle.close()


class GuardedPlaywrightBrowserProbe:
    """Create one routed async Playwright page under request controls."""

    def __init__(
        self,
        *,
        controls: PreflightRuntimeControls,
        egress_guard: ProbeEgressGuard,
        launcher: Any | None = None,
        transport_decision: Callable[[], BrowserTransportDecision] = default_browser_transport_decision,
        capability_check: Callable[[], bool] = _playwright_has_required_routing,
        no_sandbox: bool = False,
    ) -> None:
        self._controls = controls
        self._guard = egress_guard
        self._launcher = launcher or _DefaultPlaywrightLauncher()
        self._transport_decision = transport_decision
        self._capability_check = capability_check
        self._no_sandbox = bool(no_sandbox)
        self._context: Any | None = None
        self._admission_open = True
        self._stop_task: asyncio.Task[Any] | None = None
        self._generation = 0
        self._transfers = RequestTransfers(_FETCH_CALLBACK_CAPACITY, self._controls.charge_bytes)

    def _stop_from_callback(self, error: BaseException) -> None:
        self._admission_open = False
        self._controls.latch_callback_error(error)
        if self._context is not None and self._stop_task is None:
            self._stop_task = asyncio.create_task(self._context.close(), name="preflight-parent-browser-stop")
            observe_physical(self._stop_task)
            self._stop_task.add_done_callback(lambda done: None if done.cancelled() else done.exception())

    def _resolve_transport_decision(self) -> BrowserTransportDecision:
        """Resolve browser admission without exposing provider failures."""
        return resolve_browser_transport_decision(
            self._transport_decision,
            component="preflight_browser_probe",
        )

    def transport_capability(self) -> dict[str, str | bool]:
        """Return the current bounded browser-transport capability snapshot."""
        return self._resolve_transport_decision().to_capability_metadata()

    def _subrequest_context(self) -> RuntimeRequestContext:
        return replace(
            self._controls.request_context,
            stage="preflight_subrequest",
        )

    async def _decision_allowed(self, url: str) -> bool:
        try:
            if self._controls.parent is not None:
                self._controls.parent.check_url(url)
            decision = await _await_shared_deadline(
                self._controls,
                lambda: self._guard.decide(
                    url,
                    context=self._subrequest_context(),
                ),
                check_after=True,
            )
            return bool(decision.allowed)
        except (asyncio.CancelledError, ParentStop):
            raise
        except PreflightDeadlineExceeded:
            raise
        except Exception:  # noqa: BLE001 - egress policy failures fail closed
            logger.warning("Browser egress decision failed.")
            return False

    async def _admit_request(self, url: str, generation: int) -> bool:
        """Charge the shared network budget once, after a fresh decision."""
        if not await self._decision_allowed(url):
            return False
        # Policy evaluation may outlive the page that requested it.
        if not self._admission_open or generation != self._generation:
            return False
        try:
            await self._controls.reserve("request")
        except ProbeBudgetExhausted:
            return False
        return True

    async def _abort_http(self, route: RuntimeBrowserRoute) -> None:
        try:
            await _await_shared_deadline(
                self._controls,
                route.abort,
                check_after=True,
            )
        except (asyncio.CancelledError, ParentStop, PreflightDeadlineExceeded):
            raise
        except Exception:  # noqa: BLE001 - route failures stay at the boundary
            logger.warning("Browser HTTP route action failed.")

    async def _continue_http(self, route: RuntimeBrowserRoute) -> None:
        try:
            await _await_shared_deadline(
                self._controls,
                route.continue_,
                check_after=True,
            )
        except (asyncio.CancelledError, ParentStop, PreflightDeadlineExceeded):
            raise
        except Exception:  # noqa: BLE001 - fail closed after a routing failure
            logger.warning("Browser HTTP route action failed.")
            await self._abort_http(route)

    async def _close_websocket(
        self,
        route: RuntimeWebSocketRoute,
        *,
        code: int,
        reason: str,
    ) -> None:
        try:
            await _await_shared_deadline(
                self._controls,
                lambda: route.close(code=code, reason=reason),
                check_after=True,
            )
        except (asyncio.CancelledError, ParentStop, PreflightDeadlineExceeded):
            raise
        except Exception:  # noqa: BLE001 - route failures stay at the boundary
            logger.warning("Browser WebSocket route action failed.")

    def _http_handler(
        self,
        options: BrowserProbeOptions,
        *,
        native_dispatch: bool = True,
    ) -> Callable[[RuntimeBrowserRoute], Any]:
        generation = self._generation

        async def _route_http(route: RuntimeBrowserRoute) -> None:
            task = asyncio.current_task()
            if task is not None:
                observe_physical(task)
            try:
                if not self._admission_open or generation != self._generation:
                    await route.abort()
                    return
                request = route.request
                if request.resource_type in options.block_resource_types:
                    await self._abort_http(route)
                    return
                if not native_dispatch:
                    # Chromium redirects bypass context routing. The same browser's
                    # Fetch callback is the single authoritative admission point.
                    await self._continue_http(route)
                    return
                if await self._admit_request(request.url, generation):
                    await self._continue_http(route)
                else:
                    await self._abort_http(route)
            except ParentStop as exc:
                self._stop_from_callback(exc)
                try:
                    await route.abort()
                except Exception:  # noqa: BLE001 - the parent stop remains authoritative
                    logger.debug("Stopped browser HTTP route cleanup failed.")
                raise
            except (asyncio.CancelledError, PreflightDeadlineExceeded):
                raise
            except Exception:  # noqa: BLE001 - route accessors fail closed
                logger.warning("Browser HTTP route evaluation failed.")
                await self._abort_http(route)

        return _route_http

    def _websocket_handler(self) -> Callable[[RuntimeWebSocketRoute], Any]:
        generation = self._generation

        async def _route_web_socket(route: RuntimeWebSocketRoute) -> None:
            task = asyncio.current_task()
            if task is not None:
                observe_physical(task)
            try:
                if not self._admission_open or generation != self._generation:
                    await route.close(code=1008, reason="Acquisition stopped")
                    return
                policy_url = _websocket_policy_url(route.url)
                if policy_url is None or not await self._admit_request(policy_url, generation):
                    await self._close_websocket(
                        route,
                        code=1008,
                        reason="Policy denied",
                    )
                    return
            except ParentStop as exc:
                self._stop_from_callback(exc)
                try:
                    await route.close(code=1008, reason="Acquisition stopped")
                except Exception:  # noqa: BLE001 - the parent stop remains authoritative
                    logger.debug("Stopped browser WebSocket route cleanup failed.")
                raise
            except (asyncio.CancelledError, PreflightDeadlineExceeded):
                raise
            except Exception:  # noqa: BLE001 - route accessors fail closed
                logger.warning("Browser WebSocket route evaluation failed.")
                await self._close_websocket(
                    route,
                    code=1008,
                    reason="Policy denied",
                )
                return
            try:
                await _await_shared_deadline(
                    self._controls,
                    lambda: _connect_web_socket_to_server(route),
                    check_after=True,
                )
            except ParentStop as exc:
                self._stop_from_callback(exc)
                try:
                    await route.close(code=1008, reason="Acquisition stopped")
                except Exception:  # noqa: BLE001 - the parent stop remains authoritative
                    logger.debug("Stopped browser WebSocket route cleanup failed.")
                raise
            except (asyncio.CancelledError, PreflightDeadlineExceeded):
                raise
            except Exception:  # noqa: BLE001 - fail closed after connect failure
                logger.warning("Browser WebSocket route action failed.")
                await self._close_websocket(
                    route,
                    code=1011,
                    reason="Connection failed",
                )

        return _route_web_socket

    def _register(
        self,
        handles: list[_BrowserCleanupHandle],
        resource: Any,
        *,
        kind: str,
    ) -> _BrowserCleanupHandle:
        handle = _cleanup_handle(resource, kind=kind)
        handles.append(handle)
        self._controls.register_cleanup(handle)
        return handle

    def _on_transfer(self, payload: dict[str, Any]) -> None:
        """Observe raw CDP transfer lengths, not later response-body snapshots."""
        if "requestId" in payload:
            self._transfers.data("main", payload)
        else:
            amount = non_negative_integer(payload["encodedDataLength"])
            if not amount:
                amount = non_negative_integer(payload.get("dataLength"))
            self._controls.charge_bytes(amount)

    def _observe_transfer(self, callback, payload) -> None:
        if not self._admission_open:
            return
        try:
            self._controls.cap_timeout(None)
            callback(payload)
        except (ParentStop, asyncio.CancelledError) as error:
            self._stop_from_callback(error)
        except Exception:  # noqa: BLE001 - malformed native events fail closed
            self._stop_from_callback(ProbeError("probe_error", "Probe failed."))

    def on_request_data(self, session, payload) -> None:
        self._observe_transfer(lambda event: self._transfers.data(session, event), payload)

    def on_request_finished(self, session, payload) -> None:
        self._observe_transfer(lambda event: self._transfers.finished(session, event), payload)

    def on_request_failed(self, session, payload) -> None:
        self._observe_transfer(lambda event: self._transfers.failed(session, event), payload)

    def on_websocket_frame(self, payload) -> None:
        self._observe_transfer(self._on_frame, payload)

    def _on_frame(self, payload: dict[str, Any]) -> None:
        frame = payload["response"]
        data = frame["payloadData"]
        if frame["opcode"] == 1:
            amount = len(data.encode("utf-8"))
        elif frame["opcode"] == 2:
            amount = len(base64.b64decode(data, validate=True))
        else:
            raise ProbeError("probe_error", "Invalid browser frame event.")
        self._controls.charge_bytes(amount)

    async def _install_parent_transfer(self, context: Any, page: Any, handles: list[Any]) -> Any:
        if self._controls.parent is None:
            return
        session = await context.new_cdp_session(page)
        self._register(handles, session, kind="cdp")
        session.on("Network.dataReceived", lambda payload: self._observe_transfer(self._on_transfer, payload))
        session.on("Network.loadingFinished", lambda payload: self.on_request_finished("main", payload))
        session.on("Network.loadingFailed", lambda payload: self.on_request_failed("main", payload))
        session.on("Network.webSocketFrameReceived", self.on_websocket_frame)
        session.on("Network.webSocketFrameSent", self.on_websocket_frame)
        await session.send("Network.enable")
        return session

    async def _cleanup_owned_resources(
        self,
        handles: list[_BrowserCleanupHandle],
    ) -> None:
        self._admission_open = False
        try:
            await self._controls.cleanup_handles(
                handles,
                grace_s=_BROWSER_CLEANUP_GRACE_S,
            )
        except (asyncio.CancelledError, ParentStop):
            raise
        except Exception:  # noqa: BLE001 - cleanup cannot replace an outcome
            logger.warning("Browser probe cleanup failed.")

    @asynccontextmanager
    async def open_page(
        self,
        options: BrowserProbeOptions,
    ) -> Any:
        decision = self._resolve_transport_decision()
        if not decision.allowed:
            if decision.reason == "browser_transport_disabled":
                raise ProbeUnavailable(error_code="browser_transport_disabled")
            if decision.reason == "browser_transport_unattested":
                raise ProbeUnavailable(error_code="browser_transport_unattested")
            raise ProbeUnavailable(error_code="browser_transport_config_invalid")
        try:
            available = bool(self._capability_check())
        except Exception:  # noqa: BLE001 - capability introspection is optional
            available = False
        if not available:
            raise ProbeUnavailable()

        await self._controls.reserve("browser")
        self._generation += 1
        self._admission_open = True
        self._stop_task = None
        self._transfers = RequestTransfers(_FETCH_CALLBACK_CAPACITY, self._controls.charge_bytes)
        handles: list[_BrowserCleanupHandle] = []
        startup_stage = "launch"
        try:
            playwright = await _await_shared_deadline(
                self._controls,
                self._launcher.start,
                check_after=False,
            )
            playwright_handle = self._register(handles, playwright, kind="playwright")

            launch_options: dict[str, Any] = {"headless": True}
            if self._no_sandbox:
                launch_options["args"] = ["--no-sandbox"]
            browser = await _await_shared_deadline(
                self._controls,
                lambda: playwright.chromium.launch(**launch_options),
                check_after=False,
            )
            guard = _FetchGuard(browser, self, options)
            guard_handle = self._register(handles, guard, kind="fetch")
            # Forced cleanup is concurrent, but connection stop must not destroy
            # the guard's native retirement evidence or command acknowledgements.
            playwright_handle.before_close = guard_handle.wait_closed
            self._context = self._register(handles, browser, kind="browser")
            await _await_shared_deadline(self._controls, guard.install, check_after=False)
            startup_stage = "context"

            context_options: dict[str, Any] = {
                "service_workers": "block",
                "user_agent": options.user_agent,
                "extra_http_headers": dict(options.extra_headers),
                "viewport": {
                    "width": options.viewport_width,
                    "height": options.viewport_height,
                },
            }
            context = await _await_shared_deadline(
                self._controls,
                lambda: browser.new_context(**context_options),
                check_after=False,
            )
            self._context = self._register(handles, context, kind="context")
            await _await_shared_deadline(
                self._controls,
                lambda: context.route(
                    _HTTP_ROUTE_PATTERN,
                    self._http_handler(options, native_dispatch=False),
                ),
                check_after=False,
            )
            await _await_shared_deadline(
                self._controls,
                lambda: context.route_web_socket(
                    _HTTP_ROUTE_PATTERN,
                    self._websocket_handler(),
                ),
                check_after=False,
            )
            for script in options.init_scripts:
                await _await_shared_deadline(
                    self._controls,
                    partial(context.add_init_script, script=script),
                    check_after=False,
                )

            captured_urls: list[str] = []
            if options.capture_requests:
                self._controls.cap_timeout(None)
                context.on(
                    "request",
                    lambda request: captured_urls.append(str(request.url)),
                )

            page = await _await_shared_deadline(
                self._controls,
                context.new_page,
                check_after=False,
            )
            page_handle = self._register(handles, page, kind="page")
            session = await self._install_parent_transfer(context, page, handles)
            if session is not None:
                info = (await session.send("Target.getTargetInfo"))["targetInfo"]
                if guard._transfers is None:
                    raise ProbeUnavailable()
                guard._transfers.context_id = info["browserContextId"]
                guard._transfers.main_target = info["targetId"]
                await guard._transfers.track()
            self._controls.cap_timeout(None)
            wrapped: BrowserProbePage = _GuardedPlaywrightPage(
                page=page,
                page_handle=page_handle,
                controls=self._controls,
                captured_urls=captured_urls,
                session=session,
            )
        except (asyncio.CancelledError, ParentStop):
            await self._cleanup_owned_resources(handles)
            raise
        except (ProbeError, PreflightDeadlineExceeded):
            await self._cleanup_owned_resources(handles)
            raise
        except Exception as exc:  # noqa: BLE001 - sanitize startup failures
            await self._cleanup_owned_resources(handles)
            self._controls.cap_timeout(None)
            if _is_playwright_timeout(exc):
                if self._controls.deadline_exhausted():
                    raise PreflightDeadlineExceeded() from None
                raise ProbeTimeout() from None
            if startup_stage == "launch":
                raise ProbeUnavailable() from None
            raise ProbeError("probe_error", "Probe failed.") from None

        try:
            yield wrapped
        finally:
            self._admission_open = False
            await self._cleanup_owned_resources(handles)
