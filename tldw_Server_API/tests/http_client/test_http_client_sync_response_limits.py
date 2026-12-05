"""Synchronous response byte limits through the real central HTTP transport."""

import asyncio
import math
import socket
import threading
import time
import types
from contextlib import contextmanager
from typing import Any, cast

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit
URL = "http://93.184.216.34/models"
# A blocking step that ignores the deadline runs for UNCUT_SECONDS; one cut at the
# (<=0.25 s) deadline must finish below half of that. The wide gap keeps CPU load from
# pushing a correct run over the bound while a regression still fails clearly.
UNCUT_SECONDS = 4
CUT_BOUND_SECONDS = UNCUT_SECONDS / 2
TRICKLE_INTERVAL_SECONDS = 0.15  # 33-40 trickled bytes ~ 5-6 s if never cut


class DeadlineClock:
    """A transport-local clock; asyncio and other modules retain their clocks."""

    def __init__(self, origin=1000.0, early_wake=0.0):
        self.now = origin
        self.early_wake = early_wake
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.now += max(0.0, delay - self.early_wake)

    def install(self, monkeypatch):
        facade = types.SimpleNamespace(**vars(time))
        facade.monotonic = self.monotonic
        facade.sleep = self.sleep
        monkeypatch.setattr(hc, "time", facade)


@pytest.mark.parametrize("origin", [0.0, 1000.0])
@pytest.mark.parametrize("phase", ["connect", "handshake"])
def test_sync_deadline_bounds_certificate_pinning(
    monkeypatch: pytest.MonkeyPatch, phase: str, origin: float,
) -> None:
    """Pin preflight cannot consume an independent connect/handshake budget."""
    clock = DeadlineClock(origin)
    clock.install(monkeypatch)
    budgets: list[float] = []

    class Socket:
        """Synthetic pinning socket recording each timeout."""
        timeout = 5.0

        def settimeout(self, timeout: float) -> None:
            self.timeout = timeout
            budgets.append(timeout)

        def __enter__(self) -> "Socket":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

    def connect(_address: Any, *, timeout: float) -> Socket:
        """Never create a real network socket."""
        budgets.append(timeout)
        if phase == "connect":
            clock.sleep(min(timeout, UNCUT_SECONDS))
            raise TimeoutError("synthetic sensitive connect failure")
        return Socket()

    def handshake(sock: Socket, **_kwargs: Any) -> None:
        """Simulate a handshake that exhausts its socket timeout."""
        clock.sleep(min(sock.timeout, UNCUT_SECONDS))
        raise TimeoutError("synthetic sensitive handshake failure")

    monkeypatch.setattr(hc.socket, "create_connection", connect)
    monkeypatch.setattr(
        hc.ssl, "create_default_context",
        lambda **_kwargs: types.SimpleNamespace(minimum_version=None, wrap_socket=handshake),
    )
    started = clock.monotonic()
    wall_started = time.monotonic()
    with pytest.raises(hc.NetworkError, match="^TimeoutError$"):
        hc.fetch(
            method="GET", url="https://93.184.216.34/models",
            max_response_bytes=4, deadline=started + 0.1,
            cert_pinning={"93.184.216.34": {"0" * 64}}, sensitive_observability=True,
        )
    assert clock.monotonic() - started < CUT_BOUND_SECONDS
    assert time.monotonic() - wall_started < CUT_BOUND_SECONDS
    assert budgets and all(0 < budget <= 0.1 for budget in budgets)


@pytest.mark.parametrize("budget", [0.0, math.ulp(1000.0), 0.0005])
def test_sync_pinning_never_allocates_a_minimum_past_its_deadline(monkeypatch, budget):
    clock = DeadlineClock()
    clock.install(monkeypatch)
    budgets = []

    def connect(_address, *, timeout):
        budgets.append(timeout)
        clock.sleep(timeout)
        raise TimeoutError("synthetic sensitive tiny-budget failure")

    monkeypatch.setattr(hc, "_validate_egress_or_raise", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(hc.socket, "create_connection", connect)
    monkeypatch.setattr(hc.ssl, "create_default_context", lambda **_kwargs: types.SimpleNamespace(minimum_version=None))
    with pytest.raises(hc.NetworkError, match="^TimeoutError$"):
        hc._check_cert_pinning("93.184.216.34", 443, {"0" * 64}, None,
                               deadline=clock.monotonic() + budget, sensitive_observability=True)
    if budget <= math.ulp(1000.0):
        assert budgets == []
    else:
        assert budgets and all(0 < timeout <= budget for timeout in budgets)


def test_sync_pinning_coarse_predeadline_failure_remains_a_typed_tls_denial(monkeypatch):
    """An early clock observation is not proof that the deadline expired."""
    clock = DeadlineClock(early_wake=0.02)
    clock.install(monkeypatch)

    def connect(_address, *, timeout):
        clock.sleep(timeout)
        raise TimeoutError("synthetic predeadline failure")

    monkeypatch.setattr(hc, "_validate_egress_or_raise", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(hc.socket, "create_connection", connect)
    monkeypatch.setattr(hc.ssl, "create_default_context", lambda **_kwargs: types.SimpleNamespace(minimum_version=None))
    deadline = clock.monotonic() + 0.1
    with pytest.raises(hc.EgressPolicyError) as error:
        hc._check_cert_pinning("93.184.216.34", 443, {"0" * 64}, None, deadline=deadline)
    assert error.value.reason_code == "tls_pin_error"
    assert clock.monotonic() < deadline


def test_sync_pinning_fallback_shares_the_original_deadline_budget(monkeypatch):
    clock = DeadlineClock()
    clock.install(monkeypatch)
    budgets = []
    addresses = []

    def connect(address, *, timeout):
        addresses.append(address)
        budgets.append(timeout)
        clock.sleep(0.04 if len(addresses) == 1 else timeout)
        raise TimeoutError("synthetic sensitive fallback failure")

    monkeypatch.setattr(hc, "_validate_egress_or_raise", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(hc.socket, "create_connection", connect)
    monkeypatch.setattr(hc.ssl, "create_default_context", lambda **_kwargs: types.SimpleNamespace(minimum_version=None))
    with pytest.raises(hc.NetworkError, match="^TimeoutError$"):
        hc._check_cert_pinning("models.example", 443, {"0" * 64}, None,
                               accepted_resolved_ips=("93.184.216.34", "93.184.216.35"),
                               deadline=clock.monotonic() + 0.1, sensitive_observability=True)
    assert addresses == [("93.184.216.34", 443), ("93.184.216.35", 443)]
    assert 0 < budgets[0] <= 0.1
    assert 0 < budgets[1] <= 0.06
    assert budgets[1] < budgets[0]


@pytest.mark.parametrize("slow_lookup", [1, 2])
def test_sync_deadline_bounds_dns_before_transport(
    monkeypatch: pytest.MonkeyPatch, slow_lookup: int,
) -> None:
    """Initial and pinned revalidation DNS share the request deadline."""
    from tldw_Server_API.app.core.Security import egress

    release = threading.Event()
    calls: list[int] = []

    def resolve(*_args: Any, **_kwargs: Any) -> list[tuple[Any, ...]]:
        """Simulate slow DNS without contacting a resolver."""
        calls.append(1)
        if len(calls) == slow_lookup:
            release.wait(UNCUT_SECONDS)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(egress.socket, "getaddrinfo", resolve)
    scope = egress.ConfiguredEndpointScope.from_url("https://deadline.example.invalid/v1")
    started = time.monotonic()
    try:
        with pytest.raises(hc.NetworkError, match="^TimeoutError$"):
            hc.fetch(
                method="GET", url="https://deadline.example.invalid/v1/models",
                max_response_bytes=4, deadline=started + 0.1,
                configured_endpoint=scope, sensitive_observability=True,
            )
        assert time.monotonic() - started < CUT_BOUND_SECONDS
        assert len(calls) == slow_lookup
    finally:
        release.set()


@pytest.mark.parametrize("failure", ["network", "retry_after", "redirect_without_location"])
@pytest.mark.parametrize("clock_mode", ["real", "coarse"])
def test_sync_deadline_bounds_retry_sleep_without_late_dispatch(monkeypatch, failure, clock_mode):
    clock = DeadlineClock(early_wake=0.01) if clock_mode == "coarse" else time
    if clock_mode == "coarse":
        clock.install(monkeypatch)
    calls = []
    clients = []

    def handler(request):
        calls.append(request)
        if failure == "network":
            raise httpx.ReadError("synthetic-secret must not escape", request=request)
        status = 429 if failure == "retry_after" else 302
        return httpx.Response(status, headers={"Retry-After": str(UNCUT_SECONDS)}, content=b"synthetic-secret")

    create_async_client = hc.create_async_client

    def owned_client(**kwargs):
        client = create_async_client(transport=httpx.MockTransport(handler), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(hc, "create_async_client", owned_client)
    monkeypatch.setattr(hc, "_decorrelated_jitter_sleep", lambda *_args: UNCUT_SECONDS)
    started = clock.monotonic()
    wall_started = time.monotonic()
    with pytest.raises(hc.NetworkError, match="^TimeoutError$"):
        hc.fetch(
            method="GET", url=URL, max_response_bytes=4, deadline=started + 0.15,
            sensitive_observability=True,
        )
    assert clock.monotonic() - started < CUT_BOUND_SECONDS
    assert time.monotonic() - wall_started < CUT_BOUND_SECONDS
    assert len(calls) == 1
    assert clients and all(client.is_closed for client in clients)


@pytest.mark.parametrize("failure", ["network", "retry_after", "redirect_without_location"])
def test_sync_deadline_keeps_retries_that_fit_remaining_budget(monkeypatch, failure):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) > 1:
            return httpx.Response(200, stream=httpx.ByteStream(b"safe"))
        if failure == "network":
            raise httpx.ReadError("synthetic failure", request=request)
        status = 429 if failure == "retry_after" else 302
        return httpx.Response(status, headers={"Retry-After": "0.01"})

    create_async_client = hc.create_async_client
    monkeypatch.setattr(
        hc, "create_async_client", lambda **kwargs: create_async_client(transport=httpx.MockTransport(handler), **kwargs)
    )
    monkeypatch.setattr(hc, "_decorrelated_jitter_sleep", lambda *_args: 0.01)
    response = hc.fetch(method="GET", url=URL, max_response_bytes=4, deadline=time.monotonic() + 1)
    assert response.content == b"safe"
    assert len(calls) == 2


@contextmanager
def trickling_server(phase):
    stop = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(3)
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"

        def serve():
            try:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(3)
                    connection.recv(65536)
                    body = b'{"data":[{"id":"current-model"}]}'
                    headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                    if phase == "headers":
                        trickle, tail = headers, body
                    elif phase == "body":
                        connection.sendall(headers)
                        trickle, tail = body, b""
                    else:
                        connection.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        trickle = b"0" * 40
                        tail = f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
                    for byte in trickle:
                        if stop.wait(TRICKLE_INTERVAL_SECONDS):
                            return
                        connection.sendall(bytes([byte]))
                    connection.sendall(tail)
            except OSError:
                pass  # The timed-out client closes its socket.

        worker = threading.Thread(target=serve)
        worker.start()
        try:
            yield url
        finally:
            stop.set()
            worker.join(4)
            assert not worker.is_alive()


@pytest.mark.parametrize("phase", ["headers", "body", "chunk_frame"])
@pytest.mark.parametrize("running_loop", [False, True])
def test_discovery_deadline_interrupts_trickling_network_reads(monkeypatch, phase, running_loop):
    from tldw_Server_API.app.core.LLM_Calls import provider_model_inventory as inventory
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(inventory, "_TIMEOUT_SECONDS", 0.25)
    clients = []
    create_async_client = hc.create_async_client

    def owned_client(**kwargs):
        assert hc._SENSITIVE_HTTP_LOG_CONTEXT.get()
        client = create_async_client(**kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(hc, "create_async_client", owned_client)
    monkeypatch.setattr(
        egress,
        "evaluate_url_policy",
        lambda *_args, **_kwargs: egress.URLPolicyResult(True, resolved_ips=("127.0.0.1",)),
    )
    with trickling_server(phase) as base:
        def fetch_local(**kwargs):
            kwargs["url"] = base + "/models"
            return hc.fetch(**kwargs)

        monkeypatch.setattr(inventory, "_http_fetch", fetch_local)
        def discover():
            return inventory.discover_provider_models(
                "deepseek", "synthetic-key", base_url=base.replace("http:", "https:"), force_refresh=True
            )

        async def on_loop():
            return discover()

        threads_before = set(threading.enumerate())
        started = time.monotonic()
        result = asyncio.run(on_loop()) if running_loop else discover()
        elapsed = time.monotonic() - started
        assert not any(
            thread.name.startswith("ThreadPoolExecutor")
            for thread in set(threading.enumerate()) - threads_before
        )
    assert result.status == "unreachable"
    assert elapsed < CUT_BOUND_SECONDS
    if running_loop:
        assert clients == []  # refused on a loop thread instead of blocking it (review M8)
    else:
        assert clients and all(client.is_closed for client in clients)


class CountingStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.yielded = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk

    def close(self):
        self.closed = True


@pytest.mark.parametrize(("chunks", "limit"), [([b"sa", b"fe"], 5), ([b"safe"], 4), ([], 0)])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_sync_fetch_bounds_raw_body_and_forces_identity(chunks, limit, method):
    stream = CountingStream(chunks)
    seen = []
    headers = {"aCcEpT-EnCoDiNg": "gzip, br", "X-Test": "kept"}

    def handler(request):
        seen.append(request)
        return httpx.Response(200, stream=stream, headers={"X-Result": "kept"})

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        response = hc.fetch(
            method=method,
            url=URL,
            client=client,
            headers=headers,
            max_response_bytes=limit,
            retry=hc.RetryPolicy(attempts=1),
        )
    assert response.content == b"".join(chunks)
    assert response.headers["x-result"] == "kept"
    assert seen[0].headers["accept-encoding"] == "identity"
    assert seen[0].headers["x-test"] == "kept"
    assert seen[0].extensions[hc._BOUNDED_RESPONSE_EXTENSION] is True
    assert headers["aCcEpT-EnCoDiNg"] == "gzip, br"
    assert stream.closed


@pytest.mark.parametrize("chunks", [[b"x" * 6, b"sentinel"], [b"x"] * 6 + [b"sentinel"]])
def test_sync_fetch_aborts_at_first_oversized_raw_chunk(chunks):
    stream = CountingStream(chunks)

    class RawOnlyResponse(httpx.Response):
        def iter_bytes(self, chunk_size=None):
            raise AssertionError("Bounded reads must not decode the body")

    with hc.create_client(transport=httpx.MockTransport(lambda request: RawOnlyResponse(200, stream=stream))) as client:
        with pytest.raises(hc.NetworkError):
            hc.fetch(method="GET", url=URL, client=client, max_response_bytes=5, retry=hc.RetryPolicy(attempts=1))
    assert stream.yielded == (1 if len(chunks[0]) > 5 else 6)
    assert stream.closed


@pytest.mark.parametrize("status", [200, 206])
def test_sync_fetch_rejects_compressed_success_before_consuming_body(status):
    stream = CountingStream([b"must-not-read"])

    def handler(request):
        return httpx.Response(status, stream=stream, headers={"Content-Encoding": "gzip"})

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(hc.NetworkError):
            hc.fetch(method="GET", url=URL, client=client, max_response_bytes=5, retry=hc.RetryPolicy(attempts=1))
    assert stream.yielded == 0
    assert stream.closed


@pytest.mark.parametrize("status", [302, 401, 422, 500])
def test_sync_fetch_skips_non_success_body_even_with_error_capture_hook(status):
    stream = CountingStream([b"must-not-read"])

    def handler(request):
        return httpx.Response(status, stream=stream, headers={"Content-Encoding": "gzip", "X-Error": "kept"})

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        response = hc.fetch(
            method="GET",
            url=URL,
            client=client,
            max_response_bytes=5,
            allow_redirects=False,
            retry=hc.RetryPolicy(attempts=1),
        )
    assert response.status_code == status
    assert response.content == b""
    assert response.text == ""
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["x-error"] == "kept"
    assert stream.yielded == 0
    assert stream.closed


@pytest.mark.parametrize("limit", [-1, True, 1.5, "5"])
def test_sync_io_rejects_invalid_limit_without_dispatch(limit):
    def handler(request):
        raise AssertionError("Invalid limit must not dispatch")

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="^max_response_bytes must be a non-negative integer$"):
            hc._httpx_request_io(client=client, method="GET", url=URL, max_response_bytes=limit)


@pytest.mark.parametrize("deadline_enabled", [False, True])
def test_sync_bounded_fetch_preserves_accepted_dns_pin_host_sni_and_public_response_url(monkeypatch, deadline_enabled):
    from tldw_Server_API.app.core.Security import egress as egress_mod

    original = "https://models.example/v1/models"
    validations = []
    seen = []
    stream = httpx.ByteStream(b"safe") if deadline_enabled else CountingStream([b"safe"])

    def allow(url, **kwargs):
        validations.append(kwargs.get("pinned_resolved_ips"))
        return types.SimpleNamespace(allowed=True, reason=None, reason_code=None, resolved_ips=("93.184.216.34",))

    def handler(request):
        seen.append((str(request.url), request.headers["host"], request.extensions["sni_hostname"]))
        return httpx.Response(200, stream=stream)

    monkeypatch.setattr(egress_mod, "evaluate_url_policy", allow)
    create_async_client = hc.create_async_client
    monkeypatch.setattr(
        hc, "create_async_client", lambda **kwargs: create_async_client(transport=httpx.MockTransport(handler), **kwargs)
    )
    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        options = {"deadline": time.monotonic() + 1} if deadline_enabled else {"client": client}
        response = hc.fetch(method="GET", url=original, max_response_bytes=4, **options)
    assert seen == [("https://93.184.216.34/v1/models", "models.example", "models.example")]
    assert str(response.url) == original
    assert response.content == b"safe"
    assert ("93.184.216.34",) in validations


@pytest.mark.parametrize("deadline", [True, "5", float("nan"), float("inf")])
def test_sync_bounded_fetch_rejects_invalid_deadline_before_dispatch(deadline):
    with pytest.raises(ValueError, match="deadline must be a finite monotonic timestamp"):
        hc.fetch(method="GET", url=URL, max_response_bytes=4, deadline=deadline)


def test_sync_bounded_fetch_expired_deadline_does_not_dispatch(monkeypatch):
    def no_client(**kwargs):
        raise AssertionError("Expired request must not create a network client")

    monkeypatch.setattr(hc, "create_async_client", no_client)
    with pytest.raises(hc.NetworkError, match="TimeoutError"):
        hc.fetch(
            method="GET", url=URL, max_response_bytes=4, deadline=time.monotonic() - 1,
            retry=hc.RetryPolicy(attempts=1),
        )


def test_sync_bounded_redirect_enforces_limit_on_next_hop():
    streams = [CountingStream([b"redirect-body-must-not-read"]), CountingStream([b"123456", b"sentinel"])]
    seen = []

    def handler(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(302, stream=streams[0], headers={"Location": "http://93.184.216.35/final"})
        return httpx.Response(200, stream=streams[1])

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(hc.NetworkError):
            hc.fetch(
                method="GET",
                url=URL,
                client=client,
                max_response_bytes=5,
                headers={"Authorization": "synthetic-secret"},
                retry=hc.RetryPolicy(attempts=1),
            )
    assert len(seen) == 2
    assert "authorization" not in seen[1].headers
    assert all(request.headers["accept-encoding"] == "identity" for request in seen)
    assert [stream.yielded for stream in streams] == [0, 1]
    assert all(stream.closed for stream in streams)


def test_sync_bounded_fetch_keeps_egress_guard_before_transport(monkeypatch):
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")

    def handler(request):
        raise AssertionError("Denied URL must not dispatch")

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(EgressPolicyError):
            hc.fetch(method="GET", url="http://127.0.0.1/models", client=client, max_response_bytes=5)


def test_unbounded_sync_fetch_does_not_add_keyword_to_legacy_io(monkeypatch):
    def legacy_io(
        *,
        client,
        method,
        url,
        headers,
        cookies,
        params,
        json,
        data,
        files,
        timeout,
        follow_redirects,
        accepted_resolved_ips,
    ):
        return httpx.Response(200, content=b"legacy", request=httpx.Request(method, url))

    monkeypatch.setattr(hc, "_httpx_request_io", legacy_io)
    def unused(request: httpx.Request) -> httpx.Response:
        raise AssertionError("never called: _httpx_request_io is replaced above")

    with hc.create_client(transport=httpx.MockTransport(unused)) as client:
        response = hc.fetch(method="GET", url=URL, client=client, retry=hc.RetryPolicy(attempts=1))
    assert response.content == b"legacy"


@pytest.mark.asyncio
async def test_deadline_bridge_refuses_a_thread_with_a_running_loop():
    """Blocking a loop thread for the whole deadline would stall every other task on it (review M8)."""
    import time

    from tldw_Server_API.app.core import http_client

    with pytest.raises(RuntimeError, match="running event loop"):
        http_client._httpx_request_with_deadline(
            client=cast(Any, object()), deadline=time.monotonic() + 5, method="GET",
            url="https://example.invalid/v1/models",
        )
