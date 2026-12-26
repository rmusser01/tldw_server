from __future__ import annotations

import asyncio
import importlib
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.core.Web_Scraping.browser_transport import (
    BrowserTransportAttestation,
    decide_browser_transport,
)
from tldw_Server_API.app.core.Web_Scraping.preflight import (
    BrowserProbeOptions,
    PreflightDeadlineExceeded,
    PreflightLimits,
    PreflightRuntimeControls,
    ProbeBudgetExhausted,
    ProbeError,
    ProbeTimeout,
    ProbeUnavailable,
)
from tldw_Server_API.app.core.Web_Scraping.preflight.asyncio_compat import timeout as asyncio_timeout
from tldw_Server_API.app.core.Web_Scraping.preflight.context import _CleanupEntry
from tldw_Server_API.app.core.Web_Scraping.runtime import RuntimeRequestContext
from tldw_Server_API.app.core.Web_Scraping.runtime.controls import PhysicalWork, physical_work
from tldw_Server_API.tests.Web_Scraping.preflight_fakes import (
    FakeBrowserContext,
    FakeBrowserLocator,
    FakeBrowserPage,
    FakeBrowserRequest,
    FakeBrowserRoute,
    FakeCleanupHandle,
    FakeClock,
    FakePlaywrightLauncher,
    FakeProbeEgressGuard,
    FakeWebSocketRoute,
    RealLikeBrowser,
    RealLikeBrowserContext,
    RealLikeBrowserPage,
    RealLikePlaywright,
    RealLikePlaywrightLauncher,
)

pytestmark = pytest.mark.unit

_ADAPTER_MODULE = "tldw_Server_API.app.core.Web_Scraping.preflight.adapters.browser"
_ASYNCIO_COMPAT_MODULE = "tldw_Server_API.app.core.Web_Scraping.preflight.asyncio_compat"


class _LegacyAsyncioTimeoutError(Exception):
    """Simulate Python 3.10's distinct asyncio timeout exception."""


def _adapter_module() -> Any | None:
    try:
        return importlib.import_module(_ADAPTER_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name in {_ADAPTER_MODULE, _ADAPTER_MODULE.rpartition(".")[0]}:
            return None
        raise


def _required(name: str) -> Any:
    module = _adapter_module()
    assert module is not None, "Task 5 governed browser adapter module is missing"
    assert hasattr(module, name), f"Task 5 governed browser adapter {name} is missing"
    return getattr(module, name)


def _asyncio_compat_module() -> Any:
    return importlib.import_module(_ASYNCIO_COMPAT_MODULE)


@pytest.mark.asyncio
async def test_asyncio_timeout_compatibility_uses_stdlib_context_with_expired_method() -> None:
    compat = _asyncio_compat_module()

    context = compat.timeout(1.0)
    async with context:
        pass

    assert context.expired() is False


@pytest.mark.asyncio
async def test_asyncio_timeout_compatibility_uses_async_timeout_when_stdlib_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compat = _asyncio_compat_module()
    created: list[float | None] = []

    class LegacyTimeout:
        @property
        def expired(self) -> bool:
            return False

        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_args: Any) -> None:
            return None

    def legacy_timeout(delay: float | None) -> LegacyTimeout:
        created.append(delay)
        return LegacyTimeout()

    legacy_module = types.ModuleType("async_timeout")
    monkeypatch.setattr(legacy_module, "timeout", legacy_timeout, raising=False)
    monkeypatch.delattr(compat.asyncio, "timeout", raising=False)
    monkeypatch.setitem(sys.modules, "async_timeout", legacy_module)

    context = compat.timeout(0.25)
    async with context:
        pass

    assert created == [0.25]
    assert context.expired() is False


def _legacy_reschedule_context(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    compat = _asyncio_compat_module()

    class LegacyTimeout:
        deadlines: list[float]
        update_error: Exception | None = None

        def __init__(self) -> None:
            self.deadlines = []

        @property
        def expired(self) -> bool:
            return False

        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def update(self, deadline: float) -> None:
            if self.update_error is not None:
                raise self.update_error
            self.deadlines.append(deadline)

    legacy = LegacyTimeout()
    legacy_module = types.ModuleType("async_timeout")
    monkeypatch.setattr(legacy_module, "timeout", lambda _delay: legacy, raising=False)
    monkeypatch.delattr(compat.asyncio, "timeout", raising=False)
    monkeypatch.setitem(sys.modules, "async_timeout", legacy_module)
    return compat.timeout(None), legacy


@pytest.mark.asyncio
async def test_asyncio_timeout_reschedule_native_cancels_wait_and_marks_expired() -> None:
    context = asyncio_timeout(None)
    cancelled = asyncio.Event()

    async with asyncio_timeout(1.0):
        with pytest.raises(TimeoutError):
            async with context as entered:
                assert entered is context
                context.reschedule(asyncio.get_running_loop().time())
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

    assert cancelled.is_set()
    assert context.expired() is True


@pytest.mark.asyncio
async def test_asyncio_timeout_reschedule_native_future_deadline_does_not_expire() -> None:
    context = asyncio_timeout(None)
    async with context:
        context.reschedule(asyncio.get_running_loop().time() + 1.0)
        await asyncio.sleep(0)

    assert context.expired() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["not_entered", "exited", "expired"])
async def test_asyncio_timeout_reschedule_preserves_native_state_errors(state: str) -> None:
    context = asyncio_timeout(None)
    if state == "exited":
        async with context:
            pass
    elif state == "expired":
        async with asyncio_timeout(1.0):
            with pytest.raises(TimeoutError):
                async with context:
                    context.reschedule(asyncio.get_running_loop().time())
                    await asyncio.Event().wait()

    with pytest.raises(RuntimeError):
        context.reschedule(asyncio.get_running_loop().time())


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", [0.0, -1.0, 123456.25])
async def test_asyncio_timeout_reschedule_legacy_forwards_absolute_deadline_to_update(
    monkeypatch: pytest.MonkeyPatch,
    deadline: float,
) -> None:
    context, legacy = _legacy_reschedule_context(monkeypatch)

    async with context as entered:
        assert entered is context
        context.reschedule(deadline)

    assert legacy.deadlines == [deadline]
    assert context.expired() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("legacy state error"), ValueError("legacy update error")])
async def test_asyncio_timeout_reschedule_preserves_legacy_update_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    context, legacy = _legacy_reschedule_context(monkeypatch)
    legacy.update_error = error

    async with context:
        with pytest.raises(type(error)) as caught:
            context.reschedule(asyncio.get_running_loop().time())

    assert caught.value is error
    assert legacy.deadlines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("deadline", "error"),
    [(None, TypeError), (float("nan"), ValueError), (float("inf"), ValueError), (float("-inf"), ValueError)],
)
async def test_asyncio_timeout_reschedule_requires_finite_deadline(
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
    deadline: Any,
    error: type[Exception],
) -> None:
    if legacy:
        context, native = _legacy_reschedule_context(monkeypatch)
    else:
        context = asyncio_timeout(None)

    async with context:
        with pytest.raises(error):
            context.reschedule(deadline)

    assert context.expired() is False
    if legacy:
        assert native.deadlines == []


@pytest.mark.asyncio
async def test_shared_deadline_normalizes_python310_asyncio_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _adapter_module()
    assert module is not None
    controls = _live_controls(deadline_s=1.0)

    class ExpiredTimeout:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def expired(self) -> bool:
            return True

    async def legacy_timeout() -> None:
        raise _LegacyAsyncioTimeoutError()

    monkeypatch.setattr(module.asyncio, "TimeoutError", _LegacyAsyncioTimeoutError)
    monkeypatch.setattr(module, "_asyncio_timeout", lambda _delay: ExpiredTimeout())

    with pytest.raises(PreflightDeadlineExceeded):
        await module._await_shared_deadline(
            controls,
            legacy_timeout,
            check_after=False,
        )


@pytest.mark.asyncio
async def test_shared_deadline_preserves_nested_timeout_error() -> None:
    controls = _live_controls(deadline_s=1.0)

    async def nested_timeout() -> None:
        raise TimeoutError("nested operation timeout")

    with pytest.raises(TimeoutError, match="nested operation timeout"):
        await _required("_await_shared_deadline")(
            controls,
            nested_timeout,
            check_after=False,
        )


def _controls(
    *,
    browsers: int | None = None,
    deadline: float | None = None,
    clock: FakeClock | None = None,
) -> PreflightRuntimeControls:
    return PreflightRuntimeControls(
        RuntimeRequestContext(
            source="preflight",
            stage="preflight",
            user_id="7",
            request_id="request-browser-1",
            metadata={"scope": "task-5"},
        ),
        limits=PreflightLimits(browsers=browsers),
        deadline=deadline,
        clock=clock or FakeClock(),
    )


def _live_controls(*, deadline_s: float | None = None) -> PreflightRuntimeControls:
    loop = asyncio.get_running_loop()
    return PreflightRuntimeControls(
        RuntimeRequestContext(source="preflight", stage="preflight"),
        deadline=None if deadline_s is None else loop.time() + deadline_s,
        clock=loop.time,
    )


def _probe(
    *,
    controls: PreflightRuntimeControls,
    guard: FakeProbeEgressGuard,
    launcher: FakePlaywrightLauncher,
    transport_decision: Callable[[], object] | None = None,
    capability: bool = True,
    no_sandbox: bool = False,
) -> Any:
    return _required("GuardedPlaywrightBrowserProbe")(
        controls=controls,
        egress_guard=guard,
        launcher=launcher,
        transport_decision=transport_decision
        or (
            lambda: decide_browser_transport(
                configured_mode="auto",
                auth_mode="single_user",
                outbound_policy_mode="compat",
            )
        ),
        capability_check=lambda: capability,
        no_sandbox=no_sandbox,
    )


def _policy_context(launcher, probe, options=None):
    """Exercise the route policy port now driven by native Fetch, not pass-through.

    Real Chromium redirect/count/lifecycle tests separately exercise installation
    and the Fetch adapter; these unit cases inject accessor/action failures.
    """
    context = launcher.browser.contexts[0]
    context.http_handler = probe._http_handler(options or BrowserProbeOptions())
    return context


@pytest.mark.asyncio
async def test_browser_routes_before_page_and_blocks_service_workers() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    attested = decide_browser_transport(
        configured_mode="attested_proxy",
        auth_mode="multi_user",
        outbound_policy_mode="strict",
        attestation=BrowserTransportAttestation(
            mechanism="governed_proxy",
            routes_all_requests=True,
            dns_pinned=True,
            peer_verified=True,
        ),
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        transport_decision=lambda: attested,
    )

    async with probe.open_page(BrowserProbeOptions(user_agent="UA")):
        pass
    await controls.close()

    assert launcher.events[:6] == [
        "launch",
        "launch_browser",
        "new_context:service_workers=block",
        "route_http",
        "route_web_socket",
        "new_page",
    ]
    assert launcher.browser.context_options == [
        {
            "service_workers": "block",
            "user_agent": "UA",
            "extra_http_headers": {},
            "viewport": {"width": 1280, "height": 720},
        }
    ]


@pytest.mark.asyncio
async def test_missing_websocket_capability_is_unavailable_before_budget_or_launch() -> None:
    controls = _controls(browsers=1)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        capability=False,
    )

    with pytest.raises(ProbeUnavailable) as raised:
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert raised.value.error_code == "unavailable"
    assert controls.consumed.browsers == 0
    assert launcher.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected_reason"),
    [
        (
            decide_browser_transport(
                configured_mode="disabled",
                auth_mode="single_user",
                outbound_policy_mode="compat",
            ),
            "browser_transport_disabled",
        ),
        (
            decide_browser_transport(
                configured_mode="auto",
                auth_mode="multi_user",
                outbound_policy_mode="strict",
            ),
            "browser_transport_unattested",
        ),
        (
            decide_browser_transport(
                configured_mode="bogus",
                auth_mode="single_user",
                outbound_policy_mode="compat",
            ),
            "browser_transport_config_invalid",
        ),
    ],
)
async def test_browser_transport_denial_precedes_budget_and_launch(
    decision: object,
    expected_reason: str,
) -> None:
    controls = _controls(browsers=1)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        transport_decision=lambda: decision,
    )

    with pytest.raises(ProbeUnavailable) as raised:
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert raised.value.error_code == expected_reason
    assert raised.value.public_message == "Safe browser transport is unavailable."
    assert controls.consumed.browsers == 0
    assert launcher.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_decision",
    [
        lambda: (_ for _ in ()).throw(RuntimeError("secret config error")),
        lambda: object(),
    ],
    ids=["provider-error", "wrong-type"],
)
async def test_invalid_browser_transport_provider_fails_closed_before_budget(
    transport_decision: Callable[[], object],
) -> None:
    controls = _controls(browsers=1)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        transport_decision=transport_decision,
    )

    with pytest.raises(ProbeUnavailable) as raised:
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert raised.value.error_code == "browser_transport_config_invalid"
    assert controls.consumed.browsers == 0
    assert launcher.events == []


def test_transport_provider_failure_logs_only_safe_diagnostics() -> None:
    """Provider failures should be observable without leaking exception details."""
    secret = "transport-secret"
    records: list[Any] = []
    sink_id = logger.add(lambda message: records.append(message.record), level="WARNING")
    try:
        probe = _probe(
            controls=_controls(),
            guard=FakeProbeEgressGuard([]),
            launcher=FakePlaywrightLauncher(),
            transport_decision=lambda: (_ for _ in ()).throw(RuntimeError(secret)),
        )

        capability = probe.transport_capability()
    finally:
        logger.remove(sink_id)

    assert capability["reason"] == "browser_transport_config_invalid"
    matching = [record for record in records if record["extra"].get("operation") == "resolve_transport"]
    assert len(matching) == 1
    assert matching[0]["extra"]["component"] == "preflight_browser_probe"
    assert matching[0]["extra"]["operation"] == "resolve_transport"
    assert matching[0]["extra"]["exception_type"] == "RuntimeError"
    assert secret not in matching[0]["message"]


def test_browser_transport_capability_is_exactly_bounded() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    denied = decide_browser_transport(
        configured_mode="auto",
        auth_mode="multi_user",
        outbound_policy_mode="strict",
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        transport_decision=lambda: denied,
    )

    assert probe.transport_capability() == denied.to_capability_metadata()


def test_capability_check_requires_http_websocket_and_server_connect_callables() -> None:
    capability_check = _required("_playwright_has_required_routing")

    class CompleteContext:
        def route(self) -> None:
            return None

        def route_web_socket(self) -> None:
            return None

    class CompleteWebSocketRoute:
        def connect_to_server(self) -> None:
            return None

    class MissingHttp:
        route = None

        def route_web_socket(self) -> None:
            return None

    class MissingWebSocket:
        def route(self) -> None:
            return None

    class MissingConnect:
        pass

    assert capability_check(
        context_type=CompleteContext,
        websocket_route_type=CompleteWebSocketRoute,
    )
    assert not capability_check(
        context_type=MissingHttp,
        websocket_route_type=CompleteWebSocketRoute,
    )
    assert not capability_check(
        context_type=MissingWebSocket,
        websocket_route_type=CompleteWebSocketRoute,
    )
    assert not capability_check(
        context_type=CompleteContext,
        websocket_route_type=MissingConnect,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("awaitable_connect", [False, True])
async def test_websocket_server_connect_is_invoked_once(
    awaitable_connect: bool,
) -> None:
    route = FakeWebSocketRoute(
        "wss://allowed.example/socket",
        [],
        awaitable_connect=awaitable_connect,
    )

    await _required("_connect_web_socket_to_server")(route)

    assert route.connect_calls == 1


@pytest.mark.asyncio
async def test_http_route_allows_navigation_redirect_and_subresource() -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([True, True, True])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()):
        context = _policy_context(launcher, probe)
        routes = [
            await context.dispatch_http("https://start.example"),
            await context.dispatch_http("https://redirect.example"),
            await context.dispatch_http("https://cdn.example/script.js", "script"),
        ]
    await controls.close()

    assert [route.continue_calls for route in routes] == [1, 1, 1]
    assert [route.abort_calls for route in routes] == [0, 0, 0]
    assert guard.urls == [
        "https://start.example",
        "https://redirect.example",
        "https://cdn.example/script.js",
    ]
    assert all(context.stage == "preflight_subrequest" for context in guard.contexts)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision",
    [False, RuntimeError("https://secret.example/?token=raw")],
)
async def test_http_route_denial_and_guard_error_fail_closed(decision: object) -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([decision])  # type: ignore[list-item]
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()):
        route = await _policy_context(launcher, probe).dispatch_http("https://secret.example/?token=raw")
    await controls.close()

    assert route.abort_calls == 1
    assert route.continue_calls == 0


@pytest.mark.asyncio
async def test_http_route_guard_cancellation_propagates() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([asyncio.CancelledError()]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        with pytest.raises(asyncio.CancelledError):
            await _policy_context(launcher, probe).dispatch_http("https://allowed.example")
    await controls.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "resource_type", "continue_error", "abort_error"),
    [
        (
            True,
            "document",
            RuntimeError("https://secret.example/continue"),
            RuntimeError("https://secret.example/fallback-abort"),
        ),
        (False, "document", None, RuntimeError("https://secret.example/abort")),
        (True, "image", None, RuntimeError("https://secret.example/blocked")),
    ],
)
async def test_http_route_action_failures_are_contained_sanitized_and_fail_closed(
    allowed: bool,
    resource_type: str,
    continue_error: BaseException | None,
    abort_error: BaseException | None,
) -> None:
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    guard = FakeProbeEgressGuard([] if resource_type == "image" else [allowed])
    probe = _probe(controls=controls, guard=guard, launcher=launcher)
    try:
        async with probe.open_page(BrowserProbeOptions(block_resource_types=("image",))):
            context = _policy_context(launcher, probe, BrowserProbeOptions(block_resource_types=("image",)))
            assert context.http_handler is not None
            route = FakeBrowserRoute(
                FakeBrowserRequest("https://secret.example/?token=raw", resource_type),
                launcher.events,
                continue_error=continue_error,
                abort_error=abort_error,
            )
            await context.http_handler(route)
        await controls.close()
    finally:
        logger.remove(sink)

    assert route.abort_calls == 1
    assert route.continue_calls == (1 if allowed and resource_type != "image" else 0)
    rendered = "".join(messages)
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["continue", "abort"])
async def test_http_route_action_cancellation_propagates(action: str) -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([action == "continue"]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        context = _policy_context(launcher, probe)
        assert context.http_handler is not None
        route = FakeBrowserRoute(
            FakeBrowserRequest("https://allowed.example"),
            launcher.events,
            continue_error=asyncio.CancelledError() if action == "continue" else None,
            abort_error=asyncio.CancelledError() if action == "abort" else None,
        )
        with pytest.raises(asyncio.CancelledError):
            await context.http_handler(route)
    await controls.close()


@pytest.mark.asyncio
async def test_decision_allowed_accessor_failure_is_contained_and_sanitized() -> None:
    class RaisingDecision:
        @property
        def allowed(self) -> bool:
            raise RuntimeError("https://secret.example/?token=raw")

    class RaisingDecisionGuard:
        async def decide(self, *_args: Any, **_kwargs: Any) -> RaisingDecision:
            return RaisingDecision()

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=RaisingDecisionGuard(),  # type: ignore[arg-type]
        launcher=launcher,
    )
    try:
        async with probe.open_page(BrowserProbeOptions()):
            context = _policy_context(launcher, probe)
            assert context.http_handler is not None
            route = FakeBrowserRoute(
                FakeBrowserRequest("https://allowed.example"),
                launcher.events,
            )
            await context.http_handler(route)
        await controls.close()
    finally:
        logger.remove(sink)

    assert route.abort_calls == 1
    assert route.continue_calls == 0
    rendered = "".join(messages)
    assert rendered
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_accessor", ["request", "resource_type", "url"])
async def test_http_accessor_failure_is_contained_sanitized_and_aborted(
    failing_accessor: str,
) -> None:
    class RaisingRequest:
        @property
        def resource_type(self) -> str:
            if failing_accessor == "resource_type":
                raise RuntimeError("https://secret.example/resource")
            return "document"

        @property
        def url(self) -> str:
            if failing_accessor == "url":
                raise RuntimeError("https://secret.example/?token=raw")
            return "https://allowed.example"

    class RaisingRoute:
        def __init__(self) -> None:
            self.abort_calls = 0
            self.continue_calls = 0

        @property
        def request(self) -> RaisingRequest:
            if failing_accessor == "request":
                raise RuntimeError("https://secret.example/request")
            return RaisingRequest()

        async def abort(self) -> None:
            self.abort_calls += 1

        async def continue_(self) -> None:
            self.continue_calls += 1

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([True]),
        launcher=launcher,
    )
    route = RaisingRoute()
    try:
        async with probe.open_page(BrowserProbeOptions()):
            context = _policy_context(launcher, probe)
            assert context.http_handler is not None
            await context.http_handler(route)  # type: ignore[arg-type]
        await controls.close()
    finally:
        logger.remove(sink)

    assert route.abort_calls == 1
    assert route.continue_calls == 0
    rendered = "".join(messages)
    assert rendered
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


@pytest.mark.asyncio
async def test_http_accessor_cancellation_propagates() -> None:
    class CancellingRoute:
        @property
        def request(self) -> Any:
            raise asyncio.CancelledError()

        async def abort(self) -> None:
            pytest.fail("abort must not replace cancellation")

    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        context = _policy_context(launcher, probe)
        assert context.http_handler is not None
        with pytest.raises(asyncio.CancelledError):
            await context.http_handler(CancellingRoute())  # type: ignore[arg-type]
    await controls.close()


@pytest.mark.asyncio
async def test_blocked_resource_type_aborts_without_guard_decision() -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions(block_resource_types=("image",))):
        route = await _policy_context(
            launcher, probe, BrowserProbeOptions(block_resource_types=("image",))
        ).dispatch_http(
            "https://cdn.example/image.png",
            "image",
        )
    await controls.close()

    assert route.abort_calls == 1
    assert guard.urls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("awaitable_connect", [False, True])
async def test_websocket_route_allows_and_connects(
    awaitable_connect: bool,
) -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([True])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()):
        route = await launcher.browser.contexts[0].dispatch_websocket(
            "wss://socket.example/path",
            awaitable_connect=awaitable_connect,
        )
    await controls.close()

    assert route.connect_calls == 1
    assert route.close_calls == []
    assert guard.contexts[0].stage == "preflight_subrequest"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision",
    [False, RuntimeError("wss://secret.example/?token=raw")],
)
async def test_websocket_denial_and_guard_error_close_with_policy_code(
    decision: object,
) -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([decision]),  # type: ignore[list-item]
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        route = await launcher.browser.contexts[0].dispatch_websocket("wss://secret.example/?token=raw")
    await controls.close()

    assert route.close_calls == [(1008, "Policy denied")]
    assert route.connect_calls == 0


@pytest.mark.asyncio
async def test_websocket_guard_cancellation_propagates() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([asyncio.CancelledError()]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        with pytest.raises(asyncio.CancelledError):
            await launcher.browser.contexts[0].dispatch_websocket("wss://allowed.example/socket")
    await controls.close()


@pytest.mark.asyncio
async def test_websocket_url_accessor_failure_is_contained_sanitized_and_closed() -> None:
    class RaisingWebSocketRoute:
        def __init__(self) -> None:
            self.close_calls: list[tuple[int | None, str | None]] = []
            self.connect_calls = 0

        @property
        def url(self) -> str:
            raise RuntimeError("wss://secret.example/?token=raw")

        def connect_to_server(self) -> None:
            self.connect_calls += 1

        async def close(
            self,
            *,
            code: int | None = None,
            reason: str | None = None,
        ) -> None:
            self.close_calls.append((code, reason))

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )
    route = RaisingWebSocketRoute()
    try:
        async with probe.open_page(BrowserProbeOptions()):
            context = launcher.browser.contexts[0]
            assert context.websocket_handler is not None
            await context.websocket_handler(route)  # type: ignore[arg-type]
        await controls.close()
    finally:
        logger.remove(sink)

    assert route.close_calls == [(1008, "Policy denied")]
    assert route.connect_calls == 0
    rendered = "".join(messages)
    assert rendered
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


@pytest.mark.asyncio
async def test_websocket_url_accessor_deadline_propagates() -> None:
    class DeadlineWebSocketRoute:
        @property
        def url(self) -> str:
            raise PreflightDeadlineExceeded()

        async def close(self, **_kwargs: Any) -> None:
            pytest.fail("close must not replace the deadline")

    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        context = launcher.browser.contexts[0]
        assert context.websocket_handler is not None
        with pytest.raises(PreflightDeadlineExceeded):
            await context.websocket_handler(DeadlineWebSocketRoute())  # type: ignore[arg-type]
    await controls.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_url", "guard_url"),
    [
        ("ws://socket.example/path?q=1", "http://socket.example/path?q=1"),
        ("wss://socket.example/path?q=1", "https://socket.example/path?q=1"),
        ("ws://socket.example:80/path", "http://socket.example:80/path"),
        ("wss://socket.example:443/path", "https://socket.example:443/path"),
    ],
)
async def test_websocket_policy_uses_transport_equivalent_http_url(
    route_url: str,
    guard_url: str,
) -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([True])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()):
        route = await launcher.browser.contexts[0].dispatch_websocket(route_url)
    await controls.close()

    assert guard.urls == [guard_url]
    assert route.connect_calls == 1
    assert route.close_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_url",
    [
        "https://socket.example/path",
        "ws:///missing-host",
        "wss://socket.example:invalid/path",
        "wss://socket.example/path#fragment",
    ],
)
async def test_malformed_or_non_websocket_url_fails_closed_without_guard(
    route_url: str,
) -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()):
        route = await launcher.browser.contexts[0].dispatch_websocket(route_url)
    await controls.close()

    assert guard.urls == []
    assert route.connect_calls == 0
    assert route.close_calls == [(1008, "Policy denied")]


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_websocket_action_failures_are_contained_sanitized_and_fail_closed(
    allowed: bool,
) -> None:
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([allowed]),
        launcher=launcher,
    )
    try:
        async with probe.open_page(BrowserProbeOptions()):
            context = launcher.browser.contexts[0]
            assert context.websocket_handler is not None
            route = FakeWebSocketRoute(
                "wss://secret.example/?token=raw",
                launcher.events,
                connect_error=(RuntimeError("wss://secret.example/connect") if allowed else None),
                close_error=RuntimeError("wss://secret.example/close"),
            )
            await context.websocket_handler(route)
        await controls.close()
    finally:
        logger.remove(sink)

    assert route.connect_calls == (1 if allowed else 0)
    assert route.close_calls == [(1011, "Connection failed") if allowed else (1008, "Policy denied")]
    rendered = "".join(messages)
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["connect", "close"])
async def test_websocket_action_cancellation_propagates(action: str) -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([action == "connect"]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        context = launcher.browser.contexts[0]
        assert context.websocket_handler is not None
        route = FakeWebSocketRoute(
            "wss://allowed.example/socket",
            launcher.events,
            connect_error=asyncio.CancelledError() if action == "connect" else None,
            close_error=asyncio.CancelledError() if action == "close" else None,
        )
        with pytest.raises(asyncio.CancelledError):
            await context.websocket_handler(route)
    await controls.close()


@pytest.mark.asyncio
async def test_browser_budget_is_reserved_exactly_once_before_launch() -> None:
    controls = _controls(browsers=1)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        assert controls.consumed.browsers == 1
    await controls.close()

    assert launcher.start_calls == 1
    assert len(launcher.playwright.chromium.launch_calls) == 1


@pytest.mark.asyncio
async def test_browser_budget_exhaustion_prevents_launch() -> None:
    controls = _controls(browsers=0)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    with pytest.raises(ProbeBudgetExhausted):
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert launcher.events == []


@pytest.mark.asyncio
async def test_exhausted_deadline_reserves_once_but_prevents_launch() -> None:
    controls = _controls(deadline=0.0, clock=FakeClock())
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    with pytest.raises(PreflightDeadlineExceeded):
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert controls.consumed.browsers == 1
    assert launcher.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    [
        "launcher_start",
        "launch_browser",
        "new_context",
        "route_http",
        "route_web_socket",
        "init_script",
        "new_page",
    ],
)
async def test_each_startup_await_is_bounded_by_the_shared_deadline(
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _assert_selected_startup_deadline(stage, monkeypatch)


async def _assert_selected_startup_deadline(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock(1.0)
    controls = _controls(deadline=2.0, clock=clock)
    launcher = FakePlaywrightLauncher(block_at=stage)
    native_timeouts = []

    def observed_timeout(delay):
        assert delay == 1.0
        # Arm the real native timeout only once the selected operation is waiting.
        timeout = asyncio_timeout(None)
        native_timeouts.append(timeout)
        return timeout

    monkeypatch.setattr(_adapter_module(), "_asyncio_timeout", observed_timeout)

    async def expire_selected_stage():
        await launcher.startup_gate.started.wait()
        assert native_timeouts, "selected startup await must have a deadline context"
        clock.advance(1.0)
        native_timeouts[-1].reschedule(asyncio.get_running_loop().time())

    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )
    options = BrowserProbeOptions(init_scripts=("window.test = true",))

    expiry = asyncio.create_task(expire_selected_stage())
    try:
        async with asyncio_timeout(2.0):
            with pytest.raises(PreflightDeadlineExceeded):
                async with probe.open_page(options):
                    pytest.fail("page must not be created")
    finally:
        if not expiry.done():
            expiry.cancel()
        try:
            await expiry
        except asyncio.CancelledError:
            pass
        await controls.close(grace_s=0.02)

    assert launcher.startup_gate.started.is_set()
    assert native_timeouts[-1].expired()
    assert controls.remaining_seconds() == 0.0
    assert controls.consumed.browsers == 1
    assert launcher.playwright.stop_calls == (0 if stage == "launcher_start" else 1)
    assert launcher.browser.close_calls == (0 if stage in {"launcher_start", "launch_browser"} else 1)
    assert all(context.close_calls == 1 for context in launcher.browser.contexts)


@pytest.mark.asyncio
async def test_selected_startup_deadline_survives_slow_earlier_setup(monkeypatch) -> None:
    """Earlier setup exceeding the old 20ms budget must not hide the selected await."""
    original_start = FakePlaywrightLauncher.start
    setup_finished = asyncio.Event()

    async def slow_start(self):
        await asyncio.sleep(0.04)
        result = await original_start(self)
        setup_finished.set()
        return result

    monkeypatch.setattr(FakePlaywrightLauncher, "start", slow_start)
    await _assert_selected_startup_deadline("init_script", monkeypatch)
    assert setup_finished.is_set()


@pytest.mark.asyncio
async def test_startup_rechecks_deadline_before_the_next_side_effect() -> None:
    clock = FakeClock(1.0)

    class BoundaryLauncher(FakePlaywrightLauncher):
        async def start(self) -> Any:
            result = await super().start()
            clock.advance(1.0)
            return result

    controls = _controls(deadline=2.0, clock=clock)
    launcher = BoundaryLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    with pytest.raises(PreflightDeadlineExceeded):
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert launcher.playwright.chromium.launch_calls == []
    assert launcher.playwright.stop_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("no_sandbox", "expected"),
    [(False, {"headless": True}), (True, {"headless": True, "args": ["--no-sandbox"]})],
)
async def test_no_sandbox_launch_arg_requires_explicit_opt_in(
    no_sandbox: bool,
    expected: dict[str, Any],
) -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
        no_sandbox=no_sandbox,
    )

    async with probe.open_page(BrowserProbeOptions()):
        pass
    await controls.close()

    assert launcher.playwright.chromium.launch_calls == [expected]


@pytest.mark.asyncio
async def test_init_scripts_and_request_capture_are_installed_before_page() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([True]),
        launcher=launcher,
    )
    options = BrowserProbeOptions(
        extra_headers={"X-Test": "value"},
        viewport_width=900,
        viewport_height=600,
        init_scripts=("window.first = true", "window.second = true"),
        capture_requests=True,
    )

    async with probe.open_page(options) as page:
        context = launcher.browser.contexts[0]
        await context.dispatch_http("https://capture.example/path")
        assert page.captured_request_urls() == ("https://capture.example/path",)
        page.clear_captured_request_urls()
        assert page.captured_request_urls() == ()
    await controls.close()

    assert context.init_scripts == ["window.first = true", "window.second = true"]
    assert launcher.events.index("init_script") < launcher.events.index("new_page")
    assert launcher.events.index("capture_requests") < launcher.events.index("new_page")
    assert launcher.browser.context_options[0]["extra_http_headers"] == {"X-Test": "value"}
    assert launcher.browser.context_options[0]["viewport"] == {"width": 900, "height": 600}


@pytest.mark.asyncio
async def test_page_wrapper_delegates_operations_and_caps_timeout_ms() -> None:
    clock = FakeClock(8.0)
    controls = _controls(deadline=10.0, clock=clock)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        raw = launcher.browser.contexts[0].pages[0]
        raw.results["content"] = "<html>marker</html>"
        raw.results["evaluate"] = {"ok": True}
        await page.goto("https://allowed.example", wait_until="domcontentloaded", timeout_ms=9000)
        await page.reload(wait_until="load", timeout_ms=8000)
        await page.wait_for_load_state("networkidle", timeout_ms=7000)
        assert await page.content() == "<html>marker</html>"
        assert await page.evaluate("value => value", {"a": 1}) == {"ok": True}
        assert await page.link_count() == 2
        assert await page.link_is_visible(0) is True
        assert await page.link_is_visible(1) is False
    await controls.close()

    assert raw.calls[:3] == [
        (
            "goto",
            ("https://allowed.example",),
            {"wait_until": "domcontentloaded", "timeout": 2000.0},
        ),
        ("reload", (), {"wait_until": "load", "timeout": 2000.0}),
        (
            "wait_for_load_state",
            ("networkidle",),
            {"timeout": 2000.0},
        ),
    ]


@pytest.mark.asyncio
async def test_zero_timeout_uses_positive_shared_deadline_cap() -> None:
    clock = FakeClock(8.0)
    controls = _controls(deadline=10.0, clock=clock)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        await page.reload(wait_until="load", timeout_ms=0)
        raw = launcher.browser.contexts[0].pages[0]
    await controls.close()

    assert raw.calls[0] == ("reload", (), {"wait_until": "load", "timeout": 2000.0})


@pytest.mark.asyncio
async def test_zero_timeout_passes_through_without_shared_deadline() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        await page.reload(wait_until="load", timeout_ms=0)
        raw = launcher.browser.contexts[0].pages[0]
    await controls.close()

    assert raw.calls[0] == ("reload", (), {"wait_until": "load", "timeout": 0.0})


@pytest.mark.asyncio
async def test_wait_for_timeout_uses_remaining_deadline_and_then_expires() -> None:
    clock = FakeClock(8.0)
    controls = _controls(deadline=10.0, clock=clock)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        with pytest.raises(PreflightDeadlineExceeded):
            await page.wait_for_timeout(5000)
        raw = launcher.browser.contexts[0].pages[0]
    await controls.close()

    assert raw.calls[0] == ("wait_for_timeout", (2000.0,), {})


@pytest.mark.asyncio
async def test_wait_for_timeout_checks_exact_deadline_boundary_after_completion() -> None:
    clock = FakeClock(8.0)

    class BoundaryWaitPage(FakeBrowserPage):
        async def wait_for_timeout(self, timeout_ms: float) -> Any:
            result = await super().wait_for_timeout(timeout_ms)
            clock.advance(timeout_ms / 1000.0)
            return result

    controls = _controls(deadline=10.0, clock=clock)
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=BoundaryWaitPage,
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        with pytest.raises(PreflightDeadlineExceeded):
            await page.wait_for_timeout(2000)
    await controls.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["content", "evaluate", "count", "visibility"])
async def test_operations_without_playwright_timeout_are_deadline_bounded(
    operation: str,
) -> None:
    blocker = asyncio.Event()

    class BlockingLocator(FakeBrowserLocator):
        def __init__(self, index: int | None = None) -> None:
            self.index = index

        def nth(self, index: int) -> BlockingLocator:
            return BlockingLocator(index)

        async def count(self) -> int:
            await blocker.wait()
            return 0

        async def is_visible(self) -> bool:
            await blocker.wait()
            return False

    class BlockingPage(FakeBrowserPage):
        async def content(self) -> str:
            await blocker.wait()
            return ""

        async def evaluate(self, expression: str, argument: Any = None) -> Any:
            await blocker.wait()
            return None

        def locator(self, selector: str) -> BlockingLocator:
            assert selector == "a"
            return BlockingLocator()

    controls = _live_controls()
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=BlockingPage,
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        call = {
            "content": page.content,
            "evaluate": lambda: page.evaluate("1"),
            "count": page.link_count,
            "visibility": lambda: page.link_is_visible(0),
        }[operation]
        with pytest.raises(PreflightDeadlineExceeded):
            async with asyncio_timeout(5):
                # Bound the blocking operation after the fake page is ready.
                controls.deadline = asyncio.get_running_loop().time() + 0.02
                await call()
    await controls.close(grace_s=0.02)


@pytest.mark.asyncio
async def test_playwright_timeout_is_probe_timeout_while_deadline_remains() -> None:
    playwright = pytest.importorskip("playwright.async_api")
    controls = _controls(deadline=10.0, clock=FakeClock(1.0))
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        launcher.browser.contexts[0].pages[0].errors["goto"] = playwright.TimeoutError(
            "https://secret.example/?token=raw"
        )
        with pytest.raises(ProbeTimeout) as raised:
            await page.goto("https://allowed.example", wait_until="load", timeout_ms=1000)
    await controls.close()

    assert raised.value.public_message == "Probe timed out."


@pytest.mark.asyncio
async def test_playwright_timeout_is_deadline_error_when_deadline_expires() -> None:
    playwright = pytest.importorskip("playwright.async_api")
    clock = FakeClock(1.0)

    class DeadlinePage(FakeBrowserPage):
        async def goto(self, url: str, **kwargs: Any) -> Any:
            clock.advance(9.0)
            raise playwright.TimeoutError("https://secret.example/?token=raw")

    controls = _controls(deadline=10.0, clock=clock)
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=DeadlinePage,
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        with pytest.raises(PreflightDeadlineExceeded):
            await page.goto("https://allowed.example", wait_until="load", timeout_ms=1000)
    await controls.close()


@pytest.mark.asyncio
async def test_arbitrary_page_error_is_sanitized_without_timeout_conversion() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        launcher.browser.contexts[0].pages[0].errors["reload"] = RuntimeError("https://secret.example/?token=raw")
        with pytest.raises(ProbeError) as raised:
            await page.reload(wait_until="load", timeout_ms=1000)
    await controls.close()

    assert raised.value.error_code == "probe_error"
    assert raised.value.public_message == "Probe failed."


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["file:///etc/passwd", "data:text/html,secret", "ftp://host/file"])
async def test_non_http_navigation_fails_before_page_navigation(url: str) -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()) as page:
        with pytest.raises(ProbeError) as raised:
            await page.goto(url, wait_until="load", timeout_ms=1000)
        raw = launcher.browser.contexts[0].pages[0]
    await controls.close()

    assert raised.value.error_code == "policy_denied"
    assert not [call for call in raw.calls if call[0] == "goto"]


@pytest.mark.asyncio
async def test_about_blank_is_the_only_internal_navigation_allowed() -> None:
    controls = _controls()
    guard = FakeProbeEgressGuard([])
    launcher = FakePlaywrightLauncher()
    probe = _probe(controls=controls, guard=guard, launcher=launcher)

    async with probe.open_page(BrowserProbeOptions()) as page:
        await page.goto("about:blank", wait_until="load", timeout_ms=1000)
        raw = launcher.browser.contexts[0].pages[0]
    await controls.close()

    assert raw.calls[0][0:2] == ("goto", ("about:blank",))
    assert guard.urls == []


@pytest.mark.asyncio
async def test_page_scope_and_request_cleanup_are_idempotent_and_ordered() -> None:
    controls = _controls()
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        pass
    async with probe.open_page(BrowserProbeOptions()):
        pass
    await controls.close()

    assert launcher.events.count("close:page") == 2
    assert [event for event in launcher.events if event.startswith("close:")] == [
        "close:page",
        "close:context",
        "close:browser",
        "close:playwright",
        "close:page",
        "close:context",
        "close:browser",
        "close:playwright",
    ]
    assert launcher.playwright.stop_calls == 2
    assert all(page.close_calls == 1 for context in launcher.browser.contexts for page in context.pages)


@pytest.mark.asyncio
async def test_page_scope_cleanup_does_not_close_unrelated_registered_adapter() -> None:
    controls = _controls()
    unrelated = FakeCleanupHandle(name="unrelated")
    controls.register_cleanup(unrelated)
    launcher = FakePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async with probe.open_page(BrowserProbeOptions()):
        pass

    assert unrelated.close_calls == 0
    assert launcher.playwright.stop_calls == 1
    await controls.close()
    assert unrelated.close_calls == 1


@pytest.mark.asyncio
async def test_page_scopes_share_one_non_additive_cleanup_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_module()
    assert adapter is not None
    grace_s = 0.5  # Windows' clock only moves every 15.6 ms.
    monkeypatch.setattr(adapter, "_BROWSER_CLEANUP_GRACE_S", grace_s)
    controls = _controls()
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=lambda context, page_events: FakeBrowserPage(
                context,
                page_events,
                block_close=True,
                suppress_close_cancellation=True,
            ),
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    started_at = asyncio.get_running_loop().time()
    async with probe.open_page(BrowserProbeOptions()):
        pass
    async with probe.open_page(BrowserProbeOptions()):
        pass
    elapsed_s = asyncio.get_running_loop().time() - started_at
    await controls.close(grace_s=grace_s)

    assert elapsed_s < grace_s * 1.6
    assert all(page.close_calls == 1 for context in launcher.browser.contexts for page in context.pages)


def test_analyzer_time_does_not_consume_shared_cleanup_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_module()
    assert adapter is not None
    grace_s = 0.03
    analyzer_delay_s = 0.05
    monkeypatch.setattr(adapter, "_BROWSER_CLEANUP_GRACE_S", grace_s)
    clock = FakeClock(1000.0)

    class SlowClosePage(FakeBrowserPage):
        async def close(self) -> None:
            self.close_calls += 1
            self.events.append("close:page")
            self.close_started.set()
            try:
                clock.advance(0.005)
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                self.close_cancellations += 1
                raise
            self.results["close_complete"] = True

    controls = _controls()
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=SlowClosePage,
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async def exercise() -> None:
        started_at = loop.time()
        async with probe.open_page(BrowserProbeOptions()):
            pass
        analyzer_started_at = loop.time()
        clock.advance(analyzer_delay_s)
        await asyncio.sleep(0)
        analyzer_elapsed_s = loop.time() - analyzer_started_at
        async with probe.open_page(BrowserProbeOptions()):
            pass
        elapsed_s = loop.time() - started_at
        await controls.close(grace_s=grace_s)

        pages = [page for context in launcher.browser.contexts for page in context.pages]
        assert [page.close_calls for page in pages] == [1, 1]
        assert [page.close_cancellations for page in pages] == [0, 0]
        assert [page.results.get("close_complete") for page in pages] == [True, True]
        assert [page.force_close_calls for page in pages] == [0, 0]
        assert elapsed_s - analyzer_elapsed_s < grace_s
        assert controls._cleanup_grace_remaining_s == pytest.approx(0.02)

    # Model phase work, not host timer granularity, on an isolated loop.
    loop = asyncio.new_event_loop()
    monkeypatch.setattr(loop, "time", clock)
    monkeypatch.setattr(loop, "_clock_resolution", 0.0)
    try:
        loop.run_until_complete(exercise())
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_partial_startup_failure_closes_created_resources() -> None:
    class FailingContext(FakeBrowserContext):
        async def route_web_socket(self, pattern: str, handler: Any) -> None:
            raise RuntimeError("https://secret.example/?token=raw")

    controls = _controls()
    launcher = FakePlaywrightLauncher(context_factory=FailingContext)
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    with pytest.raises(ProbeError) as raised:
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert raised.value.public_message == "Probe failed."
    assert launcher.events[-3:] == [
        "close:context",
        "close:browser",
        "close:playwright",
    ]


@pytest.mark.asyncio
async def test_startup_cancellation_closes_created_resources_and_propagates() -> None:
    class CancellingContext(FakeBrowserContext):
        async def new_page(self) -> FakeBrowserPage:
            raise asyncio.CancelledError()

    controls = _controls()
    launcher = FakePlaywrightLauncher(context_factory=CancellingContext)
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    with pytest.raises(asyncio.CancelledError):
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    assert launcher.events[-3:] == [
        "close:context",
        "close:browser",
        "close:playwright",
    ]


@pytest.mark.asyncio
async def test_fresh_caller_cancellation_wins_earlier_startup_error_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_module()
    assert adapter is not None
    monkeypatch.setattr(adapter, "_BROWSER_CLEANUP_GRACE_S", 0.03)

    class FailingContext(FakeBrowserContext):
        def __init__(self, events: list[str]) -> None:
            super().__init__(events)
            self.close_started = asyncio.Event()
            self.release = asyncio.Event()

        async def route_web_socket(self, pattern: str, handler: Any) -> None:
            raise RuntimeError("https://secret.example/startup")

        async def close(self) -> None:
            self.close_calls += 1
            self.close_started.set()
            await self.release.wait()

    controls = _controls()
    launcher = FakePlaywrightLauncher(context_factory=FailingContext)
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )

    async def open_failing_page() -> None:
        async with probe.open_page(BrowserProbeOptions()):
            pytest.fail("page must not be created")

    caller = asyncio.create_task(open_failing_page())
    while not launcher.browser.contexts:
        await asyncio.sleep(0)
    context = launcher.browser.contexts[0]
    assert isinstance(context, FailingContext)
    await context.close_started.wait()
    caller.cancel()

    with pytest.raises(asyncio.CancelledError):
        async with asyncio_timeout(5):
            await caller


@pytest.mark.asyncio
async def test_page_and_request_cleanup_share_one_idempotent_close_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_module()
    assert adapter is not None
    grace_s = 0.5  # Windows' clock only moves every 15.6 ms.
    monkeypatch.setattr(adapter, "_BROWSER_CLEANUP_GRACE_S", grace_s, raising=False)

    class RealLikePage(FakeBrowserPage):
        pass

    monkeypatch.setattr(RealLikePage, "force_close", None)

    controls = _controls()
    launcher = FakePlaywrightLauncher(
        context_factory=lambda events: FakeBrowserContext(
            events,
            page_factory=lambda context, page_events: RealLikePage(
                context,
                page_events,
                block_close=True,
                suppress_close_cancellation=True,
            ),
        )
    )
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )
    manager = probe.open_page(BrowserProbeOptions())
    await manager.__aenter__()
    scope_cleanup = asyncio.create_task(manager.__aexit__(None, None, None))
    request_cleanup = asyncio.create_task(controls.close(grace_s=grace_s))
    done, pending = await asyncio.wait(
        {scope_cleanup, request_cleanup},
        timeout=5,
    )
    if pending:
        page = launcher.browser.contexts[0].pages[0]
        page.release_close()
        await asyncio.gather(*pending, return_exceptions=True)

    page = launcher.browser.contexts[0].pages[0]
    assert not pending
    assert all(task.exception() is None for task in done)
    assert page.close_calls == 1
    assert page.force_close_calls == 0
    assert page.close_cancellations == 0
    assert launcher.browser.contexts[0].close_calls == 0
    assert launcher.browser.close_calls == 0
    assert launcher.playwright.stop_calls == 0
    assert launcher.browser.contexts[0].force_close_calls == 1
    assert launcher.browser.force_close_calls == 1
    assert launcher.playwright.force_close_calls == 1
    assert not {
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task() and task.get_name().startswith("preflight-browser-close")
    }


@pytest.mark.asyncio
async def test_all_real_like_graph_uses_reserved_parent_teardown_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter_module()
    assert adapter is not None
    grace_s = 0.5  # Windows' clock only moves every 15.6 ms.
    monkeypatch.setattr(adapter, "_BROWSER_CLEANUP_GRACE_S", grace_s)
    controls = _controls()
    launcher = RealLikePlaywrightLauncher()
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([]),
        launcher=launcher,
    )
    manager = probe.open_page(BrowserProbeOptions())
    await manager.__aenter__()
    context = launcher.browser.contexts[0]
    assert isinstance(context, RealLikeBrowserContext)
    page = context.pages[0]
    assert isinstance(page, RealLikeBrowserPage)
    resources = (page, context, launcher.browser, launcher.playwright)
    assert all(not callable(getattr(resource, "force_close", None)) for resource in resources)

    loop = asyncio.get_running_loop()
    started_at = loop.time()
    scope_cleanup = asyncio.create_task(manager.__aexit__(None, None, None))
    await page.close_started.wait()
    request_cleanup = asyncio.create_task(controls.close(grace_s=grace_s))
    scope_cleanup.cancel()

    with pytest.raises(asyncio.CancelledError):
        async with asyncio_timeout(grace_s * 3):
            await scope_cleanup
    async with asyncio_timeout(grace_s * 3):
        await request_cleanup
    elapsed_s = loop.time() - started_at
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert [resource.close_calls for resource in resources[:3]] == [1, 1, 1]
    assert launcher.playwright.stop_calls == 1
    assert page.closed
    assert context.closed
    assert isinstance(launcher.browser, RealLikeBrowser)
    assert launcher.browser.closed
    assert isinstance(launcher.playwright, RealLikePlaywright)
    assert launcher.playwright.stopped
    assert context.close_started_at is not None
    assert context.close_started_at - started_at < grace_s * 0.75
    assert elapsed_s < grace_s * 1.25
    assert not {
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task()
        and task.get_name().startswith(("preflight-browser-close", "preflight-cleanup"))
    }


@pytest.mark.asyncio
async def test_guard_and_cleanup_logs_never_include_urls_or_raw_errors() -> None:
    class FailingCloseContext(FakeBrowserContext):
        async def close(self) -> None:
            raise RuntimeError("https://secret.example/?token=raw")

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")
    controls = _controls()
    launcher = FakePlaywrightLauncher(context_factory=FailingCloseContext)
    probe = _probe(
        controls=controls,
        guard=FakeProbeEgressGuard([RuntimeError("https://secret.example/?token=raw")]),
        launcher=launcher,
    )
    try:
        async with probe.open_page(BrowserProbeOptions()):
            route = await _policy_context(launcher, probe).dispatch_http("https://secret.example/?token=raw")
        await controls.close()
    finally:
        logger.remove(sink)

    rendered = "".join(messages)
    assert route.abort_calls == 1
    assert "secret.example" not in rendered
    assert "token=raw" not in rendered
    assert "RuntimeError" not in rendered


class _ControlledBrowserClose:
    """Expose native close completion independently of its shielded waiter."""

    def __init__(self, outcome: str) -> None:
        self.outcome = outcome
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.native_calls: list[str] = []
        self.force_calls = 0
        self.closed = False

    async def _native_close(self, method: str) -> None:
        self.native_calls.append(method)
        self.started.set()
        await self.release.wait()
        if self.outcome == "failed":
            raise RuntimeError("controlled native close failure")
        self.closed = True

    async def close(self) -> None:
        await self._native_close("close")

    async def stop(self) -> None:
        await self._native_close("stop")

    async def force_close(self) -> None:
        self.force_calls += 1
        self.release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["page", "context", "browser", "playwright"])
@pytest.mark.parametrize("outcome", ["succeeded", "failed", "cancelled", "pending", "absent"])
@pytest.mark.parametrize("force_available", [True, False], ids=["force-method", "native-only"])
async def test_browser_force_cleanup_checks_native_operation_before_forcing(
    kind: str,
    outcome: str,
    force_available: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource = _ControlledBrowserClose(outcome)
    if not force_available:
        monkeypatch.setattr(resource, "force_close", None)
    handle = _required("_cleanup_handle")(resource, kind=kind)
    controls = _controls()
    entry = _CleanupEntry(handle=handle)
    operation: asyncio.Task[None] | None = None
    graceful: asyncio.Task[None] | None = None
    loop = asyncio.get_running_loop()
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        if outcome != "absent":
            graceful = asyncio.create_task(controls._graceful_cleanup((entry,)))
            await resource.started.wait()
            operation = handle._operation_task
            assert operation is not None
            if outcome in {"succeeded", "failed"}:
                # Queue native completion before cancellation, so the shield's
                # continuation cannot mark the entry before the force sweep.
                resource.release.set()
            elif outcome == "cancelled":
                operation.cancel()
            loop.call_soon(graceful.cancel)
            await asyncio.gather(graceful, return_exceptions=True)
            assert graceful.cancelled()
            if outcome == "succeeded":
                assert operation.done() and not operation.cancelled()
                assert operation.exception() is None
                assert resource.closed
            elif outcome == "failed":
                assert isinstance(operation.exception(), RuntimeError)
            elif outcome == "cancelled":
                assert operation.cancelled()
            else:
                assert not operation.done()
        assert not entry.graceful_complete

        force_tasks = controls._start_force_cleanup((entry,))
        if not force_available and outcome in {"pending", "absent"}:
            loop.call_soon(resource.release.set)
        force_results = await asyncio.gather(*force_tasks, return_exceptions=True)
        if not force_available and outcome == "cancelled":
            assert len(force_results) == 1
            assert isinstance(force_results[0], asyncio.CancelledError)
        else:
            assert force_results == [None]
        await handle.force_close()
        await handle.close()
        expected_warnings = (
            ["Preflight cleanup failed for _BrowserCleanupHandle."]
            if (not force_available and outcome == "failed")
            else []
        )
        assert [message.strip() for message in warnings] == expected_warnings

        expected_force_calls = int(force_available and outcome != "succeeded")
        assert resource.force_calls == expected_force_calls
        expected_native_calls = (
            [] if force_available and outcome == "absent" else ["stop" if kind == "playwright" else "close"]
        )
        assert resource.native_calls == expected_native_calls
        assert controls._start_force_cleanup((entry,)) == set()
        if operation is not None:
            assert handle._operation_task is operation
    finally:
        logger.remove(sink)
        resource.release.set()
        if graceful is not None and not graceful.done():
            graceful.cancel()
            await asyncio.gather(graceful, return_exceptions=True)
        native = handle._operation_task
        if native is not None:
            await asyncio.gather(native, return_exceptions=True)


@pytest.mark.parametrize("close_entry_advance_s", [0.0, 0.02])
def test_cleanup_graceful_deadline_does_not_restart_on_task_entry(
    monkeypatch: pytest.MonkeyPatch,
    close_entry_advance_s: float,
) -> None:
    # A private loop isolates the controlled clock from pytest's async runner.
    loop = asyncio.new_event_loop()
    now = [1000.0]
    monkeypatch.setattr(loop, "time", lambda: now[0])
    native_call_at = loop.call_at

    async def exercise() -> None:
        timer_registered = loop.create_future()
        release_close = loop.create_future()

        def record_timer(when, callback, *args, context=None):
            if not timer_registered.done():
                timer_registered.set_result(when)
            return native_call_at(when, callback, *args, context=context)

        monkeypatch.setattr(loop, "call_at", record_timer)

        force_calls = []

        class Handle:
            async def close(self) -> None:
                now[0] += close_entry_advance_s
                await release_close

            async def force_close(self) -> None:
                force_calls.append("force")

        controls = _controls()
        started_at = now[0]
        cleanup = loop.create_task(controls._cleanup_with_grace((Handle(),), 0.05))
        try:
            scheduled_deadline = await timer_registered
            assert scheduled_deadline - started_at == pytest.approx(0.025, rel=0, abs=1e-9)
        finally:
            if not release_close.done():
                release_close.set_result(None)
            await cleanup
            assert force_calls == []

    try:
        loop.run_until_complete(exercise())
    finally:
        loop.close()


class _CleanupBoundaryHandle:
    """Keep a real cleanup coroutine pending across a controlled wait boundary."""

    def __init__(self, error: Exception | None = None) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.close_calls = 0
        self.force_calls = 0
        self.completed = False
        self.error = error

    async def close(self) -> None:
        self.close_calls += 1
        self.started.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        self.completed = True

    async def force_close(self) -> None:
        self.force_calls += 1
        self.release.set()


def _cleanup_wait_boundary(
    monkeypatch: pytest.MonkeyPatch,
    clock: FakeClock,
    wait: Callable[..., Any],
    create_task: Callable[..., Any] = asyncio.create_task,
) -> None:
    owner = sys.modules[PreflightRuntimeControls.__module__]
    monkeypatch.setattr(
        owner,
        "asyncio",
        types.SimpleNamespace(
            get_running_loop=lambda: types.SimpleNamespace(time=clock),
            create_task=create_task,
            wait=wait,
            FIRST_COMPLETED=asyncio.FIRST_COMPLETED,
            sleep=asyncio.sleep,
            shield=asyncio.shield,
            CancelledError=asyncio.CancelledError,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["graceful", "final"])
async def test_cleanup_early_wait_preserves_owned_work_until_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    controls = _controls()
    clock = FakeClock()
    handle = _CleanupBoundaryHandle()
    work = PhysicalWork()
    token = physical_work.set(work)
    created: list[asyncio.Task[Any]] = []
    waits: list[tuple[frozenset[asyncio.Task[Any]], float]] = []
    original_wait = asyncio.wait
    base_released = False

    def create_owned(operation: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(operation, name=name)
        created.append(task)
        return task

    async def early_wait(tasks: Any, *, timeout: float, **kwargs: Any) -> Any:
        nonlocal base_released
        waits.append((frozenset(tasks), timeout))
        if len(waits) == 1:
            await handle.started.wait()
            work.finish()
            base_released = True
            assert not work.drained.done()
            clock.advance(0.004)
            return set(), set(tasks)
        if len(waits) == 2:
            assert not work.drained.done()
            clock.advance(0.001)
            handle.release.set()
        return await original_wait(tasks, timeout=timeout, **kwargs)

    _cleanup_wait_boundary(monkeypatch, clock, early_wait, create_owned)
    try:
        if phase == "graceful":
            await controls._cleanup_with_grace((handle,), 0.03)
            expected_timeouts = [0.015, 0.011]
            assert handle.force_calls == 0
        else:
            task = create_owned(handle.close(), name="controlled-cleanup-operation")
            work.observe(task)
            await controls._consume_cleanup_tasks_by_deadline({task}, deadline=0.03)
            expected_timeouts = [0.03, 0.026]
            assert not task.cancelled()
        assert handle.completed
        assert handle.close_calls == 1
        assert handle.force_calls == 0
        assert len(waits) >= 2
        assert waits[0][0] == waits[1][0]
        assert [timeout for _, timeout in waits[:2]] == pytest.approx(expected_timeouts, rel=0, abs=1e-12)
    finally:
        handle.release.set()
        await asyncio.gather(*created, return_exceptions=True)
        if not base_released:
            work.finish()
        await work.drained
        physical_work.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["graceful", "final"])
async def test_cleanup_actual_deadline_still_forces_or_cancels_owned_work(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    controls = _controls()
    clock = FakeClock()
    handle = _CleanupBoundaryHandle()
    created: list[asyncio.Task[Any]] = []
    timeouts: list[float] = []
    original_wait = asyncio.wait

    def create_owned(operation: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(operation, name=name)
        created.append(task)
        return task

    async def expired_wait(tasks: Any, *, timeout: float, **kwargs: Any) -> Any:
        timeouts.append(timeout)
        if len(timeouts) == 1:
            await handle.started.wait()
            clock.advance(0.015 if phase == "graceful" else 0.03)
            return set(), set(tasks)
        assert phase == "graceful"
        result = await original_wait(tasks, timeout=timeout, **kwargs)
        assert handle.force_calls == 1
        return result

    _cleanup_wait_boundary(monkeypatch, clock, expired_wait, create_owned)
    try:
        if phase == "graceful":
            await controls._cleanup_with_grace((handle,), 0.03)
            assert handle.force_calls == 1
            assert timeouts == pytest.approx([0.015, 0.015], rel=0, abs=1e-12)
        else:
            task = create_owned(handle.close(), name="expired-cleanup-operation")
            await controls._consume_cleanup_tasks_by_deadline({task}, deadline=0.03)
            assert task.cancelled()
            assert timeouts == [0.03]
        assert not handle.completed
        assert handle.close_calls == 1
    finally:
        handle.release.set()
        await asyncio.gather(*created, return_exceptions=True)


@pytest.mark.asyncio
async def test_cleanup_early_wait_preserves_the_same_operation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controls = _controls()
    clock = FakeClock()
    error = RuntimeError("controlled cleanup operation error")
    handle = _CleanupBoundaryHandle(error)
    task = asyncio.create_task(handle.close())
    waits: list[tuple[frozenset[asyncio.Task[Any]], float]] = []
    original_wait = asyncio.wait

    async def early_wait(tasks: Any, *, timeout: float) -> Any:
        waits.append((frozenset(tasks), timeout))
        if len(waits) == 1:
            await handle.started.wait()
            clock.advance(0.004)
            return set(), set(tasks)
        clock.advance(0.001)
        handle.release.set()
        return await original_wait(tasks, timeout=timeout)

    _cleanup_wait_boundary(monkeypatch, clock, early_wait)
    try:
        await controls._consume_cleanup_tasks_by_deadline({task}, deadline=0.03)
        assert not task.cancelled()
        assert task.exception() is error
        assert handle.close_calls == 1 and handle.force_calls == 0
        assert [tasks for tasks, _ in waits] == [frozenset({task}), frozenset({task})]
        assert [timeout for _, timeout in waits] == pytest.approx([0.03, 0.026], rel=0, abs=1e-12)
    finally:
        handle.release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "cancelled"])
async def test_cleanup_early_wait_preserves_caller_outcome_after_physical_retirement(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    controls = _controls()
    clock = FakeClock()
    handle = _CleanupBoundaryHandle()
    error = RuntimeError("controlled caller error")
    work = PhysicalWork()
    token = physical_work.set(work)
    created: list[asyncio.Task[Any]] = []
    waits: list[float] = []
    original_wait = asyncio.wait
    base_released = False

    def create_owned(operation: Any, *, name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(operation, name=name)
        created.append(task)
        return task

    async def early_wait(tasks: Any, *, timeout: float, **kwargs: Any) -> Any:
        nonlocal base_released
        waits.append(timeout)
        if len(waits) == 1:
            await handle.started.wait()
            work.finish()
            base_released = True
            assert not work.drained.done()
            if outcome == "cancelled":
                caller.cancel("controlled caller cancellation")
            clock.advance(0.004)
            return set(), set(tasks)
        if len(waits) == 2:
            assert not work.drained.done()
            clock.advance(0.001)
            handle.release.set()
        return await original_wait(tasks, timeout=timeout, **kwargs)

    _cleanup_wait_boundary(monkeypatch, clock, early_wait, create_owned)

    async def run_caller() -> None:
        try:
            if outcome == "error":
                raise error
        finally:
            await controls.cleanup_handles((handle,), grace_s=0.03)

    caller = asyncio.create_task(run_caller())
    try:
        if outcome == "error":
            with pytest.raises(RuntimeError) as raised:
                await caller
            assert raised.value is error
        else:
            with pytest.raises(asyncio.CancelledError) as raised:
                await caller
            assert raised.value.args == ("controlled caller cancellation",)
            assert caller.cancelled()
        assert handle.completed
        assert handle.close_calls == 1 and handle.force_calls == 0
        assert controls._cleanup_grace_remaining_s == pytest.approx(0.025, rel=0, abs=1e-12)
    finally:
        handle.release.set()
        await asyncio.gather(caller, *created, return_exceptions=True)
        if not base_released:
            work.finish()
        await work.drained
        physical_work.reset(token)


@pytest.mark.asyncio
async def test_cleanup_early_wait_keeps_one_shared_budget_across_analyzer_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controls = _controls()
    clock = FakeClock()
    handles = [_CleanupBoundaryHandle(), _CleanupBoundaryHandle()]
    original_wait = asyncio.wait
    timeouts: list[list[float]] = [[], []]
    episode = 0

    async def early_wait(tasks: Any, *, timeout: float, **kwargs: Any) -> Any:
        recorded = timeouts[episode]
        recorded.append(timeout)
        if len(recorded) == 1:
            await handles[episode].started.wait()
            clock.advance(0.004)
            return set(), set(tasks)
        if len(recorded) == 2:
            clock.advance(0.001)
            handles[episode].release.set()
        return await original_wait(tasks, timeout=timeout, **kwargs)

    _cleanup_wait_boundary(monkeypatch, clock, early_wait)
    try:
        await controls.cleanup_handles((handles[0],), grace_s=0.03)
        assert controls._cleanup_grace_remaining_s == pytest.approx(0.025, rel=0, abs=1e-12)
        clock.advance(0.05)
        episode = 1
        await controls.cleanup_handles((handles[1],), grace_s=0.03)
        assert controls._cleanup_grace_remaining_s == pytest.approx(0.02, rel=0, abs=1e-12)
        assert timeouts[0][:2] == pytest.approx([0.015, 0.011], rel=0, abs=1e-12)
        assert timeouts[1][:2] == pytest.approx([0.0125, 0.0085], rel=0, abs=1e-12)
        assert [handle.close_calls for handle in handles] == [1, 1]
        assert [handle.force_calls for handle in handles] == [0, 0]
        assert all(handle.completed for handle in handles)
    finally:
        for handle in handles:
            handle.release.set()
