"""Pure generated-fixture binding/HTTP controls; never open a socket or child process."""

import ast
import builtins
import http.client
import http.server
import io
import json
import socket
import socketserver
import sys
import urllib.error
import urllib.request
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def execute_literal(kind, namespace):
    """Execute only one fixed checked-in fixture/probe literal with caller-owned IO fakes."""
    if kind == "api":
        tree = ast.parse((ROOT / "tldw_Server_API/tests/Utils/test_quick_launch_scripts.py").read_text())
        source = next(
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "FAKE_PYTHON_SOURCE" for target in node.targets)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    elif kind == "probe":
        body = (ROOT / "quick-launch.sh").read_text().split("wait_for_api() {", 1)[1].split("\n}\n", 1)[0]
        source = body.split(' -c "', 1)[1].split('"', 1)[0]
    else:
        raise ValueError("Only fixed fixture/probe programs may execute")
    # Both sources are checked-in literals; imports, open, os/sys and transports are fixed fakes.
    exec(compile(source, f"trusted-quicklaunch-{kind}", "exec"), namespace)


def namespace(imports, **overrides):
    """Refuse every import outside the explicit standard-library/fake map."""

    def fixed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in imports:
            raise AssertionError("Unexpected fixture import")
        return imports[name]

    return {
        "__name__": "trusted_quicklaunch_fixture",
        "__builtins__": {**vars(builtins), "__import__": fixed_import, **overrides},
    }


class Listener:
    """Record real TCPServer method delegation without any kernel socket."""

    def __init__(self, fault=None):
        self.fault, self.calls, self.closed = fault, [], False
        self.address = None

    def setsockopt(self, *args):
        self.calls.append("setsockopt")

    def bind(self, address):
        self.calls.append("bind")
        if self.fault == "bind":
            raise self.failure
        self.address = address

    def getsockname(self):
        return self.address

    def listen(self, backlog):
        self.calls.append("listen")
        if self.fault == "listen":
            raise self.failure

    def close(self):
        self.closed = True


class Request:
    """Serve a real HTTP handler over an in-memory request/response pair."""

    def __init__(self):
        self.output, self.closed, self.shutdown_called = bytearray(), False, False
        self.makefile_modes = []

    def makefile(self, mode, *args):
        self.makefile_modes.append(mode)
        return io.BytesIO(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n")

    def sendall(self, payload):
        self.output.extend(payload)

    def shutdown(self, how):
        self.shutdown_called = True

    def close(self):
        self.closed = True


class Harness:
    """Keep real stdlib constructors/bind/listen/HTTP handling behind fake socket IO."""

    def __init__(self, *, mode="", hold_dns=False, fault=None):
        self.mode, self.hold_dns = mode, hold_dns
        self.listener, self.request = Listener(fault), Request()
        self.listener.failure = OSError("synthetic socket failure")
        self.dns_entered, self.release = Event(), Event()
        self.held = TimeoutError("synthetic getfqdn boundary held")
        self.server, self.closed_at_exit = None, False

    def run(self, monkeypatch):
        """Execute the actual child source; no actual bind, DNS, select or process call."""

        def fqdn(host):
            self.dns_entered.set()
            if self.hold_dns:
                self.release.wait(0.02)
                raise self.held
            return "synthetic-resolved-name"

        def serve(server, *args, **kwargs):
            self.server = server
            server.finish_request(self.request, ("127.0.0.1", 8001))
            server.shutdown_request(self.request)

        def no_exec(*args):
            raise AssertionError("Child process execution forbidden")

        class Log(io.StringIO):
            def close(self):
                """Keep only the synthetic cookie facts in memory."""

        log = Log()
        imports = {
            "json": json,
            "os": SimpleNamespace(environ={"FAKE_API_LOG": "synthetic-log", "FAKE_API_MODE": self.mode}, execv=no_exec),
            "sys": SimpleNamespace(argv=["fake.py", "-m", "uvicorn", "--port", "4242"], exit=sys.exit),
            "http.server": http.server,
            "socketserver": socketserver,
        }
        with monkeypatch.context() as patch:
            patch.setattr(socket, "socket", lambda *args, **kwargs: self.listener)
            patch.setattr(socket, "create_connection", no_exec)
            patch.setattr(socket, "getfqdn", fqdn)
            patch.setattr(socketserver.BaseServer, "serve_forever", serve)
            try:
                execute_literal("api", namespace(imports, open=lambda *args, **kwargs: log))
            finally:
                self.closed_at_exit = self.listener.closed
                if self.server is not None:
                    self.server.server_close()
                elif not self.listener.closed:
                    self.listener.close()

    def response(self):
        """Parse the actual handler's HTTP wire with the real stdlib parser."""
        wire = bytes(self.request.output)
        result = http.client.HTTPResponse(SimpleNamespace(makefile=lambda *args: io.BytesIO(wire)))
        result.begin()
        return result


def test_real_generated_fixture_does_not_wait_on_fqdn_before_listen(monkeypatch):
    harness = Harness(hold_dns=True)
    harness.run(monkeypatch)
    assert not harness.dns_entered.is_set()
    assert "bind" in harness.listener.calls and "listen" in harness.listener.calls
    assert harness.server.server_name == "127.0.0.1" and harness.server.server_port == 4242
    assert harness.server.allow_reuse_address == http.server.HTTPServer.allow_reuse_address
    assert harness.response().status == 200
    assert harness.listener.closed and harness.request.closed and harness.request.shutdown_called


@pytest.mark.parametrize("mode,status", (("", 200), ("unhealthy", 503)))
def test_real_handler_keeps_healthy_and_unhealthy_http_verdicts(monkeypatch, mode, status):
    harness = Harness(mode=mode)
    harness.run(monkeypatch)
    assert harness.request.makefile_modes == ["rb"]
    assert harness.response().status == status
    assert harness.listener.closed and harness.request.closed


def test_real_handler_exposes_wrong_makefile_mode_for_the_external_verdict(monkeypatch):
    makefile = Request.makefile

    def wrong_mode(request, mode, *args):
        return makefile(request, "wb", *args)

    monkeypatch.setattr(Request, "makefile", wrong_mode)
    harness = Harness()
    harness.run(monkeypatch)
    assert harness.request.makefile_modes == ["wb"]
    assert harness.response().status == 200
    assert harness.listener.closed and harness.request.closed


@pytest.mark.parametrize("fault", ("bind", "listen"))
def test_stdlib_constructor_closes_failed_bind_or_listen_before_harness_cleanup(monkeypatch, fault):
    harness = Harness(fault=fault)
    with pytest.raises(OSError) as caught:
        harness.run(monkeypatch)
    assert caught.value is harness.listener.failure
    assert harness.closed_at_exit and harness.server is None


def test_original_crash_mode_exits_before_binding_or_serving(monkeypatch):
    harness = Harness(mode="crash", hold_dns=True)
    with pytest.raises(SystemExit) as caught:
        harness.run(monkeypatch)
    assert caught.value.code == 3
    assert harness.listener.calls == [] and harness.server is None
    assert not harness.dns_entered.is_set()


@pytest.mark.parametrize("mode,status", (("", 200), ("unhealthy", 503)))
def test_original_probe_uses_real_http_error_processing_and_ignores_poisoned_proxies(monkeypatch, mode, status):
    harness = Harness(mode=mode, hold_dns=True)
    harness.run(monkeypatch)
    requests, responses = [], []

    class MemoryHTTP(urllib.request.HTTPHandler):
        def http_open(self, request):
            requests.append(request)
            assert request.host == "127.0.0.1:4242" and request.selector == "/health"
            response = harness.response()
            response.url, response.msg = request.full_url, response.reason
            responses.append(response)
            return response

    def build(proxy):
        assert proxy.proxies == {}
        return urllib.request.build_opener(proxy, MemoryHTTP())

    def no_socket(*args, **kwargs):
        raise AssertionError("Native socket forbidden")

    package = SimpleNamespace(request=SimpleNamespace(ProxyHandler=urllib.request.ProxyHandler, build_opener=build))
    imports = {"sys": SimpleNamespace(argv=["-c", "http://127.0.0.1:4242/health"]), "urllib.request": package}
    try:
        with monkeypatch.context() as patch:
            for key in ("http_proxy", "HTTP_PROXY"):
                patch.setenv(key, "http://127.0.0.1:1")
            patch.setattr(socket, "socket", no_socket)
            patch.setattr(socket, "create_connection", no_socket)
            if status == 503:
                with pytest.raises(urllib.error.HTTPError) as caught:
                    execute_literal("probe", namespace(imports))
                assert caught.value.code == 503
                caught.value.close()
            else:
                execute_literal("probe", namespace(imports))
    finally:
        for response in responses:
            response.close()
    assert len(requests) == 1 and requests[0].timeout == 2
    assert harness.listener.closed and harness.request.closed


@pytest.mark.parametrize("failure", ("refused", "timeout"))
def test_original_probe_keeps_two_second_timeout_and_exact_transport_failure(monkeypatch, failure):
    reason = ConnectionRefusedError("synthetic refusal") if failure == "refused" else TimeoutError("synthetic timeout")
    primary = urllib.error.URLError(reason)
    requests = []

    class MemoryHTTP(urllib.request.HTTPHandler):
        def http_open(self, request):
            requests.append(request)
            raise primary

    def build(proxy):
        assert proxy.proxies == {}
        return urllib.request.build_opener(proxy, MemoryHTTP())

    def no_socket(*args, **kwargs):
        raise AssertionError("Native socket forbidden")

    package = SimpleNamespace(request=SimpleNamespace(ProxyHandler=urllib.request.ProxyHandler, build_opener=build))
    imports = {"sys": SimpleNamespace(argv=["-c", "http://127.0.0.1:4242/health"]), "urllib.request": package}
    with monkeypatch.context() as patch:
        patch.setattr(socket, "socket", no_socket)
        patch.setattr(socket, "create_connection", no_socket)
        with pytest.raises(urllib.error.URLError) as caught:
            execute_literal("probe", namespace(imports))
    assert caught.value is primary and caught.value.reason is reason
    assert len(requests) == 1 and requests[0].timeout == 2


def test_original_launcher_health_and_case_budgets_are_not_replaced():
    script = (ROOT / "quick-launch.sh").read_text()
    tests = (ROOT / "tldw_Server_API/tests/Utils/test_quick_launch_scripts.py").read_text()
    assert 'if [ "$max_wait" -lt 5 ]; then\n        max_wait=5' in script
    assert 'TLDW_API_START_DELAY="5"' in tests and "timeout=90" in tests
    assert "ProxyHandler({})).open(sys.argv[1], timeout=2)" in script
