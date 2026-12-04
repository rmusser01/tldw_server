"""Temporary closed-metadata observer for one frozen macOS launcher test.

This plugin never substitutes a successful operation or diagnoses a historical cause.
Its child source delegates the original methods and preserves the original exec.
"""

import hashlib
import inspect
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

SOURCE_SHA = "3331d33256e26caf115e64661ddcbb6c5ac55af8"
NODEID = "tldw_Server_API/tests/Utils/test_quick_launch_scripts.py::test_shell_launcher_health_probe_ignores_http_proxy"
BRANCH = "refs/heads/codex/uat390-391-controlled-qualification-20261203"
SOURCE_HASHES = {
    "quick-launch.sh": "dbc74c0ce6d3440aad960317efffc11883a731f63a826342d2842bf4df1ba30f",
    "tldw_Server_API/tests/Utils/test_quick_launch_scripts.py": "c1b25be680c36d10b9c32fb4462e07e32b9db6cf8e5fd5cac97ca6433cdcda84",
}
FAKE_HASH = "988833084035e366e84c5592270b74ffeebc997dffd2403efbaff7acbdbf8b57"
HEALTH_PROBE = "import sys, urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open(sys.argv[1], timeout=2)"
ROLES = {"parent", "api", "probe"}
ERRORS = {"timeout", "connection_refused", "http", "url", "os", "other", "observer"}
PHASES = {
    "bootstrap",
    "exec_begin",
    "exec_error",
    "probe_exit",
    "test_begin",
    "test_pass",
    "test_fail",
    "test_teardown",
    "diagnostic_only",
    "observer_error",
}
PHASES |= {
    f"{name}_{stage}"
    for name in ("import", "bind", "socket_bind", "fqdn", "listen", "request", "open")
    for stage in ("begin", "end", "error")
}
FIELDS = {"role", "phase", "elapsed_s", "duration_s", "status", "errno", "error"}
MAX_BYTES = 32768
MAX_EVENTS = 128
STATE = {}


def validate_record(value):
    """Accept only closed categories and bounded numeric observations."""
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("Invalid diagnostic fields")
    if (
        type(value["role"]) is not str
        or type(value["phase"]) is not str
        or value["role"] not in ROLES
        or value["phase"] not in PHASES
    ):
        raise ValueError("Invalid diagnostic category")
    if value["error"] is not None and (type(value["error"]) is not str or value["error"] not in ERRORS):
        raise ValueError("Invalid diagnostic error")
    elapsed = value["elapsed_s"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or not 0 <= elapsed <= 600:
        raise ValueError("Invalid diagnostic clock")
    duration = value["duration_s"]
    if duration is not None and (
        type(duration) not in (int, float) or not math.isfinite(duration) or not 0 <= duration <= 600
    ):
        raise ValueError("Invalid diagnostic duration")
    for name, limit in (("status", 599), ("errno", 4096)):
        number = value[name]
        if number is not None and (type(number) is not int or not 0 <= number <= limit):
            raise ValueError("Invalid diagnostic number")


def error_facts(exc):
    """Project an exception without accessing its text, args, URL or body."""
    category = "other"
    if isinstance(exc, TimeoutError):
        category = "timeout"
    elif isinstance(exc, ConnectionRefusedError):
        category = "connection_refused"
    elif type(exc).__name__ == "HTTPError":
        category = "http"
    elif type(exc).__name__ == "URLError":
        category = "url"
    elif isinstance(exc, OSError):
        category = "os"
    status = getattr(exc, "code", None) if category == "http" else None
    number = getattr(exc, "errno", None) if isinstance(exc, OSError) else None
    status = status if type(status) is int and 0 <= status <= 599 else None
    number = number if type(number) is int and 0 <= number <= 4096 else None
    return category, status, number


def _event(role, phase, *, duration_s=None, status=None, errno=None, error=None):
    """Build a timestamp-free record; the sink samples its own clock."""
    return {
        "role": role,
        "phase": phase,
        "elapsed_s": 0.0,
        "duration_s": duration_s,
        "status": status,
        "errno": errno,
        "error": error,
    }


def observe_call(emit, role, begin, end, operation, *, response_status=False):
    """Delegate once, preserving the exact return value and exception object."""

    def observed(*args, **kwargs):
        emit(_event(role, begin))
        started = time.monotonic()
        try:
            result = operation(*args, **kwargs)
        except BaseException as exc:
            duration = time.monotonic() - started
            category, status, number = error_facts(exc)
            emit(
                _event(
                    role,
                    begin.rsplit("_", 1)[0] + "_error",
                    duration_s=duration,
                    status=status,
                    errno=number,
                    error=category,
                )
            )
            raise
        duration = time.monotonic() - started
        status = getattr(result, "status", None) if response_status else None
        status = status if type(status) is int and 0 <= status <= 599 else None
        emit(_event(role, end, duration_s=duration, status=status))
        return result

    return observed


def import_observer(original_import, modules, emit, role):
    """Observe only the original critical import, never importing it early."""
    installed = set()

    def observed(name, globals=None, locals=None, fromlist=(), level=0):
        target = "http.server" if role == "api" else "urllib.request"
        if name != target or name in installed:
            return original_import(name, globals, locals, fromlist, level)
        module = observe_call(emit, role, "import_begin", "import_end", original_import)(
            name, globals, locals, fromlist, level
        )
        installed.add(name)
        try:
            if role == "api":
                targets = (
                    (modules["socketserver"].TCPServer, "server_bind", "socket_bind"),
                    (modules["socket"], "getfqdn", "fqdn"),
                    (module.HTTPServer, "server_bind", "bind"),
                    (module.HTTPServer, "server_activate", "listen"),
                    (module.BaseHTTPRequestHandler, "handle_one_request", "request"),
                )
            else:
                request = modules.get("urllib.request", module)
                targets = ((request.OpenerDirector, "open", "open"),)
            for owner, attribute, phase in targets:
                operation = getattr(owner, attribute)
                setattr(
                    owner,
                    attribute,
                    observe_call(
                        emit, role, phase + "_begin", phase + "_end", operation, response_status=phase == "open"
                    ),
                )
        except (AttributeError, KeyError, TypeError, ValueError):
            emit(_event(role, "observer_error", error="observer"))
        return module

    return observed


def exec_observer(original_exec, prefix, health_probe, emit):
    """Keep exec itself and all original arguments, adding only probe observation."""

    def observed(path, argv):
        if len(argv) >= 3 and argv[1:3] == ["-c", health_probe]:
            emit(_event("probe", "exec_begin"))
            argv = [*argv[:2], prefix + argv[2], *argv[3:]]
        return original_exec(path, argv)

    return observed


def _private_fd(path, identity, flags):
    """Refuse aliases and special files before and after a nonblocking open."""
    before = os.lstat(path)

    def valid(info):
        return (
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and info.st_nlink == 1
            and stat.S_IMODE(info.st_mode) == 0o600
            and (info.st_dev, info.st_ino) == tuple(identity)
        )

    if not valid(before):
        raise ValueError("Invalid diagnostic leaf")
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not valid(os.fstat(fd)) or not valid(os.lstat(path)):
            raise ValueError("Changed diagnostic leaf")
        return fd
    except BaseException:
        os.close(fd)
        raise


class EventSink:
    """Append bounded records; preserve original operations on observer failure."""

    def __init__(self, events, fault, origin, identities):
        self.events, self.fault, self.origin, self.identities = events, fault, origin, identities
        self.failed = False

    def mark_fault(self):
        """Latch observation failure in a preallocated owned byte."""
        fd = _private_fd(self.fault, self.identities[1], os.O_WRONLY)
        try:
            if os.pwrite(fd, b"1", 0) != 1:
                raise OSError("Incomplete observer fault write")
        finally:
            os.close(fd)

    def emit(self, value):
        """Never replace an original operation's result with a logging error."""
        try:
            value = dict(value, elapsed_s=time.monotonic() - self.origin)
            validate_record(value)
            packet = json.dumps(value, separators=(",", ":")).encode() + b"\n"
            fd = _private_fd(self.events, self.identities[0], os.O_WRONLY | os.O_APPEND)
            try:
                if len(packet) > 512 or os.fstat(fd).st_size + len(packet) > MAX_BYTES:
                    raise ValueError("Diagnostic cap exceeded")
                if os.write(fd, packet) != len(packet):
                    raise OSError("Incomplete diagnostic write")
            finally:
                os.close(fd)
        except (OSError, ValueError, TypeError, OverflowError):
            self.failed = True
            try:
                self.mark_fault()
            except (OSError, ValueError, TypeError, OverflowError):
                self.failed = True


def create_sink(root):
    """Create exclusive metadata leaves in a new private canonical directory."""
    root = Path(root)
    if root.absolute() != root.resolve():
        raise ValueError("Aliased diagnostic root")
    root.mkdir(mode=0o700)
    identities = []
    paths = [root / "events.jsonl", root / "fault"]
    for index, path in enumerate(paths):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            if index:
                os.write(fd, b"0")
            info = os.fstat(fd)
            identities.append((info.st_dev, info.st_ino))
        finally:
            os.close(fd)
    return EventSink(str(paths[0]), str(paths[1]), time.monotonic(), identities)


def read_events(sink):
    """Read only complete bounded packets; a fault never grants causal credit."""
    if sink.failed:
        raise ValueError("Observer failed")
    values = []
    for path, identity, bound in ((sink.fault, sink.identities[1], 1), (sink.events, sink.identities[0], MAX_BYTES)):
        fd = _private_fd(path, identity, os.O_RDONLY)
        try:
            data = os.read(fd, bound + 1)
        finally:
            os.close(fd)
        if len(data) > bound or (path == sink.fault and data != b"0"):
            raise ValueError("Incomplete diagnostic evidence")
        if path == sink.events:
            if data and not data.endswith(b"\n"):
                raise ValueError("Incomplete diagnostic record")
            values = [json.loads(line) for line in data.splitlines()]
    if len(values) > MAX_EVENTS:
        raise ValueError("Diagnostic event cap exceeded")
    for value in values:
        validate_record(value)
    return values


def admit_context(*, event, ref, attempt, platform, version):
    """Admit only the reviewed first-push macOS cells."""
    if (event, ref, attempt, platform) != ("push", BRANCH, "1", "darwin") or tuple(version) not in ((3, 12), (3, 13)):
        raise ValueError("Unowned diagnostic context")


def child_prefix(sink, probe=False):
    """Serialize the same tested observer, without importing application code."""
    names = ("ROLES", "ERRORS", "PHASES", "FIELDS", "MAX_BYTES")
    source = "import atexit, builtins, json, math, os, stat, sys, time\n"
    source += "\n".join(f"{name} = {globals()[name]!r}" for name in names) + "\n"
    for item in (
        validate_record,
        error_facts,
        _event,
        observe_call,
        import_observer,
        exec_observer,
        _private_fd,
        EventSink,
    ):
        source += inspect.getsource(item) + "\n"
    source += f"_ql_sink = EventSink({sink.events!r}, {sink.fault!r}, {sink.origin!r}, {sink.identities!r})\n"
    if probe:
        source += """_ql_sink.emit(_event('probe', 'bootstrap'))
builtins.__import__ = import_observer(builtins.__import__, sys.modules, _ql_sink.emit, 'probe')
_ql_exit = [0]
_ql_excepthook = sys.excepthook
def _ql_error(kind, value, trace):
    _ql_exit[0] = 1
    _ql_excepthook(kind, value, trace)
sys.excepthook = _ql_error
atexit.register(lambda: _ql_sink.emit(_event('probe', 'probe_exit', status=_ql_exit[0])))
"""
    else:
        source += f"""if sys.argv[1:3] == ['-m', 'uvicorn']:
    _ql_sink.emit(_event('api', 'bootstrap'))
    builtins.__import__ = import_observer(builtins.__import__, sys.modules, _ql_sink.emit, 'api')
elif len(sys.argv) > 2 and sys.argv[1:3] == ['-c', {HEALTH_PROBE!r}]:
    _ql_sink.emit(_event('probe', 'bootstrap'))
    os.execv = exec_observer(os.execv, {child_prefix(sink, probe=True)!r}, {HEALTH_PROBE!r}, _ql_sink.emit)
"""
    return source


def inject_fixture_source(original, sink):
    """Prefix only the exact frozen generated program, preserving its entire body."""
    if hashlib.sha256(original.encode()).hexdigest() != FAKE_HASH:
        raise ValueError("Generated fixture source changed")
    return child_prefix(sink) + original


def _verify_git(root, expected_sha):
    """Require a clean checkout at a supplied immutable head, without fetching."""
    git = shutil.which("git")
    if not git:
        raise ValueError("Git unavailable")
    for args in (("rev-parse", "HEAD"), ("status", "--porcelain", "--untracked-files=no")):
        result = subprocess.check_output([git, *args], cwd=root, text=True, timeout=10).strip()
        if result != (expected_sha if args[0] == "rev-parse" else ""):
            raise ValueError("Frozen source changed")


def verify_observer():
    """Bind the sparse observer to this published workflow head."""
    expected = os.environ.get("GITHUB_SHA", "")
    if len(expected) != 40 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("Invalid observer head")
    _verify_git(Path(__file__).resolve().parents[2], expected)


def verify_source(root):
    """Use read-only Git and exact hashes; never fetch or repair source."""
    _verify_git(root, SOURCE_SHA)
    for path, wanted in SOURCE_HASHES.items():
        if hashlib.sha256((Path(root) / path).read_bytes()).hexdigest() != wanted:
            raise ValueError("Frozen source hash changed")


def pytest_configure(config):
    """Activate only inside the explicitly admitted hosted workflow."""
    if not os.environ.get("QL_DIAG_REPORT_DIR"):
        return
    admit_context(
        event=os.environ.get("GITHUB_EVENT_NAME"),
        ref=os.environ.get("GITHUB_REF"),
        attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
        platform=sys.platform,
        version=sys.version_info[:2],
    )
    timeout = config.getoption("timeout")
    if timeout is None:
        timeout = os.environ.get("PYTEST_TIMEOUT", config.getini("timeout"))
    method = config.getoption("timeout_method")
    if method is None:
        method = config.getini("timeout_method")
    if float(timeout) != 300 or method != "signal":
        raise ValueError("Original case timeout profile changed")
    verify_source(Path.cwd())
    verify_observer()
    sink = create_sink(os.environ["QL_DIAG_REPORT_DIR"])
    STATE.update(sink=sink, root=Path.cwd(), injected=False)
    sink.emit(_event("parent", "diagnostic_only"))


def pytest_collection_modifyitems(items):
    """Instrument only the generated child; original tracked tests remain exact."""
    if not STATE:
        return
    if len(items) != 1 or items[0].nodeid != NODEID:
        raise ValueError("Unexpected diagnostic collection")
    module = items[0].module
    original = module.FAKE_PYTHON_SOURCE
    module.FAKE_PYTHON_SOURCE = inject_fixture_source(original, STATE["sink"])
    STATE["injected"] = True


def pytest_runtest_call(item):
    """Record entry without replacing the original test callable."""
    if STATE:
        STATE["sink"].emit(_event("parent", "test_begin"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Retain original call and teardown outcomes independently."""
    result = yield
    report = result.get_result()
    if STATE and report.when in {"call", "teardown"}:
        phase = "test_teardown" if report.when == "teardown" else ("test_pass" if report.passed else "test_fail")
        STATE["sink"].emit(_event("parent", phase, status=0 if report.passed else 1))


def pytest_sessionfinish(session, exitstatus):
    """Publish only closed metadata after original teardown and source verification."""
    if not STATE:
        return
    invalid = False
    events = []
    for check in (lambda: verify_source(STATE["root"]), verify_observer):
        try:
            check()
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            invalid = True
    try:
        events = read_events(STATE["sink"])
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        invalid = True
    required = (("parent", "test_teardown"), ("api", "bootstrap"), ("probe", "exec_begin"))
    if not STATE["injected"] or any(not any((e["role"], e["phase"]) == key for e in events) for key in required):
        invalid = True
    if any(event["phase"] == "observer_error" for event in events):
        invalid = True
    if invalid:
        if not any(event["phase"] == "observer_error" for event in events):
            events.append(_event("parent", "observer_error", status=1, error="observer"))
        session.exitstatus = exitstatus or 1
    path = Path(STATE["sink"].events).with_name("capsule.json")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            packet = json.dumps(events, separators=(",", ":")).encode()
            if os.write(fd, packet) != len(packet):
                raise OSError("Incomplete capsule write")
        finally:
            os.close(fd)
    except OSError:
        STATE["publish_failed"] = True
        session.exitstatus = exitstatus or 1
