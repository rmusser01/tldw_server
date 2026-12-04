"""Observe three frozen Windows cases; never change their transport or verdicts."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import pytest

SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
SOURCE_HASHES = {
    "tldw_Server_API/tests/http_client/test_http_client_pinned_address_fallback.py": "3a7aba58513154f64272149529f04fd8e4653edc93cbc6242ff9825a7f5697c9",
    "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py": "9a5859118e6ccbeef5c5baee8bca6403b47d08b082eacd659bd89b30654b5e4a",
}
# Independently pinned full CRLF checkout bytes of the same CR-free Git blobs.
SOURCE_CRLF_HASHES = {
    "tldw_Server_API/tests/http_client/test_http_client_pinned_address_fallback.py": "67140d94aa8261bc602d220c8a6cdba1a32c4b669b67b30bf845b8aa14c54cde",
    "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py": "c025b86cf6b79a36b3d628212abebfdea53b02f2d0009c0ec0bd744bc3dcfb7c",
}
PREFIX = "WINDOWS_TCP_PHASE="
NODES = {
    "tldw_Server_API/tests/http_client/test_http_client_pinned_address_fallback.py::test_localhost_answering_ipv6_first_reaches_an_ipv4_only_server_once": "ipv6",
    "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py::test_strict_deadline_retires_socket_without_a_retry": "strict_deadline",
    "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py::test_raw_route_disconnect_retires_runtime_operation_monitor_and_real_socket[False]": "raw_disconnect",
}
PHASES = frozenset(
    {
        "test_begin",
        "test_end",
        "pytest_setup",
        "pytest_call",
        "pytest_teardown",
        "request_begin",
        "request_enter",
        "request_error",
        "request_exit",
        "request_exit_error",
        "received",
        "closed",
        "payload_count",
        "reader_eof",
        "writer_closing",
        "handler_count",
        "handler_done_count",
        "listener_serving",
        "server_request_count",
        "pending_before",
        "pending_in_context",
        "pending_after",
        "handler_done",
    }
)
ERRORS = frozenset({"timeout", "refused", "connector", "cancelled", "assertion", "os", "other"})
STATE = {}


def event(case, phase, **details):
    return {
        "case": case,
        "phase": phase,
        "elapsed_s": 0.0,
        "duration_s": None,
        "family": None,
        "status": None,
        "errno": None,
        "count": None,
        "flag": None,
        "error": None,
        **details,
    }


def validate_event(value):
    """Admit only the fixed public metadata vocabulary, never arbitrary text."""
    if not isinstance(value, dict) or set(value) != set(event("ipv6", "test_begin")):
        raise ValueError("Invalid diagnostic metadata fields")
    if value["case"] not in NODES.values() or value["phase"] not in PHASES:
        raise ValueError("Invalid diagnostic category")
    for name, maximum in (("elapsed_s", 1200), ("duration_s", 600)):
        number = value[name]
        if name == "duration_s" and number is None:
            continue
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= maximum:
            raise ValueError("Invalid diagnostic time")
    if value["family"] not in (None, "ipv4", "ipv6", "other"):
        raise ValueError("Invalid address family")
    if value["error"] not in ERRORS | {None}:
        raise ValueError("Invalid error category")
    for name, maximum in (("status", 599), ("errno", 131072), ("count", 1024)):
        number = value[name]
        if number is not None and (type(number) is not int or not 0 <= number <= maximum):
            raise ValueError("Invalid diagnostic integer")
    if value["flag"] is not None and type(value["flag"]) is not bool:
        raise ValueError("Invalid diagnostic flag")
    return value


def encode_line(value):
    return PREFIX + json.dumps(validate_event(value), separators=(",", ":"), allow_nan=False) + "\n"


def decode_line(line):
    if not isinstance(line, str) or len(line) > 2048 or not line.startswith(PREFIX) or not line.endswith("\n"):
        raise ValueError("Invalid diagnostic packet")
    return validate_event(json.loads(line[len(PREFIX) :]))


def append_phase(fd, line):
    """Write a complete validated receipt outside pytest's captured descriptors."""
    decode_line(line)
    view = memoryview(line.encode("ascii"))
    while view:
        count = os.write(fd, view)
        if count <= 0:
            raise OSError("Incomplete diagnostic phase write")
        view = view[count:]


class Recorder:
    """Keep bounded facts; observation faults never replace the original operation."""

    def __init__(self, writer, *, clock=time.monotonic):
        self.writer = writer
        self.clock = clock
        self.started = clock()
        self.events = []
        self.failed = False

    def emit(self, case, phase, **details):
        try:
            if len(self.events) >= 256:
                raise ValueError("Diagnostic event cap exceeded")
            value = event(case, phase, elapsed_s=self.clock() - self.started, **details)
            line = encode_line(value)
            self.events.append(value)
            self.writer(line)
        except Exception:  # noqa: BLE001 -- Metadata/output faults latch failure, never alter observed work.
            self.failed = True


def _error_fields(error):
    if isinstance(error, asyncio.CancelledError):
        category = "cancelled"
    elif isinstance(error, TimeoutError):
        category = "timeout"
    elif isinstance(error, ConnectionRefusedError):
        category = "refused"
    elif isinstance(error, AssertionError):
        category = "assertion"
    elif type(error).__name__ in {
        "ClientConnectorError",
        "ConnectError",
        "ConnectTimeout",
        "ConnectionTimeoutError",
    }:
        category = "connector"
    elif isinstance(error, OSError):
        category = "os"
    else:
        category = "other"
    number = getattr(error, "errno", None)
    return {"error": category, "errno": number if type(number) is int and 0 <= number <= 131072 else None}


def error_fields(error, recorder):
    try:
        return _error_fields(error)
    except Exception:  # noqa: BLE001 -- A metadata property must not replace the observed exception.
        recorder.failed = True
        return {"error": "other", "errno": None}


def response_status(response, recorder):
    try:
        return response.status
    except Exception:  # noqa: BLE001 -- A metadata property must not replace the transport result.
        recorder.failed = True
        return None


def family_of(value):
    if not isinstance(value, str):
        return "other"
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return "other"
    return {"::1": "ipv6", "127.0.0.1": "ipv4"}.get(host, "other")


def bind(stack, target, name, replacement):
    original = getattr(target, name)
    setattr(target, name, replacement)
    stack.callback(setattr, target, name, original)


def clock_sample(recorder):
    try:
        return time.monotonic()
    except Exception:  # noqa: BLE001 -- Optional timing must never interrupt the real operation.
        recorder.failed = True
        return None


def duration(recorder, started):
    ended = clock_sample(recorder)
    return ended - started if ended is not None and started is not None else None


def observed_request(original, recorder, case):
    """Observe only normal context boundaries; preserve await/context semantics."""

    @functools.wraps(original)
    def request(*args, **kwargs):
        family = family_of(args[1] if len(args) > 1 else kwargs.get("url"))
        recorder.emit(case, "request_begin", family=family)
        try:
            context = original(*args, **kwargs)
        except BaseException as error:
            recorder.emit(case, "request_error", family=family, **error_fields(error, recorder))
            raise

        class ObservedContext:
            async def __aenter__(self):
                started = clock_sample(recorder)
                try:
                    response = await context.__aenter__()
                except BaseException as error:
                    recorder.emit(
                        case,
                        "request_error",
                        family=family,
                        duration_s=duration(recorder, started),
                        **error_fields(error, recorder),
                    )
                    raise
                recorder.emit(
                    case,
                    "request_enter",
                    family=family,
                    status=response_status(response, recorder),
                    duration_s=duration(recorder, started),
                )
                return response

            async def __aexit__(self, *exc_info):
                started = clock_sample(recorder)
                try:
                    answer = await context.__aexit__(*exc_info)
                except BaseException as error:
                    recorder.emit(
                        case,
                        "request_exit_error",
                        family=family,
                        duration_s=duration(recorder, started),
                        **error_fields(error, recorder),
                    )
                    raise
                recorder.emit(
                    case,
                    "request_exit",
                    family=family,
                    duration_s=duration(recorder, started),
                    **(error_fields(exc_info[1], recorder) if exc_info[1] is not None else {}),
                )
                return answer

            def __await__(self):
                return context.__await__()

        return ObservedContext()

    return request


def pending_count(before):
    return len([task for task in asyncio.all_tasks() - before if not task.done()])


def observed_start_server(original, recorder, case, connections):
    @functools.wraps(original)
    async def start_server(callback, *args, **kwargs):
        @functools.wraps(callback)
        async def connected(reader, writer):
            if len(connections) >= 8:
                recorder.failed = True
            else:
                connections.append((reader, writer, asyncio.current_task()))
            try:
                return await callback(reader, writer)
            finally:
                recorder.emit(case, "handler_done")

        return await original(connected, *args, **kwargs)

    return start_server


def observed_upstream(original, recorder, case, connections):
    @functools.wraps(original)
    @asynccontextmanager
    async def upstream(*args, **kwargs):
        before = set(asyncio.all_tasks())
        recorder.emit(case, "pending_before", count=len(before))
        try:
            async with original(*args, **kwargs) as value:
                try:
                    yield value
                finally:
                    # Capture before original teardown can cancel its handlers.
                    try:
                        _, received, closed, payloads = value
                        recorder.emit(case, "received", flag=received.is_set())
                        recorder.emit(case, "closed", flag=closed.is_set())
                        recorder.emit(case, "payload_count", count=len(payloads))
                        recorder.emit(case, "handler_count", count=len(connections))
                        recorder.emit(
                            case,
                            "handler_done_count",
                            count=sum(task is not None and task.done() for _, _, task in connections),
                        )
                        for reader, writer, _ in connections:
                            recorder.emit(case, "reader_eof", flag=reader.at_eof())
                            recorder.emit(case, "writer_closing", flag=writer.is_closing())
                        recorder.emit(case, "pending_in_context", count=pending_count(before))
                    except Exception:  # noqa: BLE001 -- Snapshot failure is sticky; original teardown still runs.
                        recorder.failed = True
        finally:
            try:
                recorder.emit(case, "pending_after", count=pending_count(before))
            except Exception:  # noqa: BLE001 -- Post-teardown observation cannot replace its primary error.
                recorder.failed = True

    return upstream


def admit_context(*, event, ref, attempt, platform, version):
    if (
        event != "push"
        or ref != "refs/heads/codex/uat390-391-controlled-qualification-20261203"
        or attempt != "1"
        or platform != "win32"
        or version not in ((3, 12), (3, 13))
    ):
        raise ValueError("Unadmitted Windows diagnostic context")


def verify_git(root, expected):
    git = shutil.which("git")
    if git is None:
        raise ValueError("Git unavailable")
    for args in (("rev-parse", "HEAD"), ("status", "--porcelain", "--untracked-files=no")):
        value = subprocess.check_output([git, *args], cwd=root, text=True, timeout=10).strip()
        if value != (expected if args[0] == "rev-parse" else ""):
            raise ValueError("Diagnostic checkout changed")


def verify_source(root):
    verify_git(root, SOURCE_SHA)
    for path, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((Path(root) / path).read_bytes()).hexdigest()
        if actual not in (expected, SOURCE_CRLF_HASHES.get(path)):
            raise ValueError("Original TCP test source changed")


def verify_observer():
    expected = os.environ.get("GITHUB_SHA", "")
    if len(expected) != 40 or any(value not in "0123456789abcdef" for value in expected):
        raise ValueError("Invalid observer source identity")
    verify_git(Path(__file__).resolve().parents[2], expected)


def pytest_configure(config):
    if not os.environ.get("WINDOWS_TCP_REPORT_DIR"):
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
    method = config.getoption("timeout_method") or config.getini("timeout_method")
    if float(timeout) != 300 or method != "thread":
        raise ValueError("Original Windows timeout profile changed")
    root = Path.cwd()
    verify_source(root)
    verify_observer()
    directory = Path(os.environ["WINDOWS_TCP_REPORT_DIR"])
    if os.path.normcase(str(directory.resolve())) != os.path.normcase(str(directory.absolute())):
        raise ValueError("Diagnostic output directory is aliased")
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    fd = os.open(directory / "phases.txt", os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o600)

    def write(line):
        append_phase(fd, line)

    try:
        STATE.update(recorder=Recorder(write), directory=directory, root=root, outcomes={}, fd=fd)
    except BaseException:
        os.close(fd)
        raise


def pytest_collection_modifyitems(items):
    if STATE and (len(items) != len(NODES) or {item.nodeid for item in items} != set(NODES)):
        raise ValueError("Unexpected diagnostic cases")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if not STATE:
        yield
        return
    case, recorder = NODES[item.nodeid], STATE["recorder"]
    recorder.emit(case, "test_begin")
    with ExitStack() as stack:
        try:
            if case == "ipv6":
                module = item.module.http_client
                original = module.create_aiohttp_session

                @functools.wraps(original)
                def create_session(*args, **kwargs):
                    session = original(*args, **kwargs)
                    try:
                        bind(stack, session, "request", observed_request(session.request, recorder, case))
                    except Exception:  # noqa: BLE001 -- Return the owned session even if observation cannot attach.
                        recorder.failed = True
                    return session

                bind(stack, module, "create_aiohttp_session", create_session)
            else:
                connections = []
                bind(
                    stack,
                    item.module,
                    "upstream",
                    observed_upstream(item.module.upstream, recorder, case, connections),
                )
                bind(
                    stack,
                    asyncio,
                    "start_server",
                    observed_start_server(asyncio.start_server, recorder, case, connections),
                )
        except Exception:  # noqa: BLE001 -- Broken observation must still yield the original test call.
            recorder.failed = True
        try:
            yield
        finally:
            if case == "ipv6":
                try:
                    recorder.emit(case, "server_request_count", count=len(item.funcargs["ipv4_only_server"][1]))
                except Exception:  # noqa: BLE001 -- Metadata-only failure cannot replace the test verdict.
                    recorder.failed = True
            recorder.emit(case, "test_end")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    result = yield
    if STATE:
        report = result.get_result()
        outcome = {"passed": 0, "failed": 1, "skipped": 2}[report.outcome]
        recorder = STATE["recorder"]
        recorder.emit(
            NODES[item.nodeid],
            "pytest_" + report.when,
            status=outcome,
            **(error_fields(call.excinfo.value, recorder) if call.excinfo is not None else {}),
        )
        STATE["outcomes"][(NODES[item.nodeid], report.when)] = outcome


def publish(directory, packet):
    data = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode("ascii")
    if len(data) > 131072:
        raise ValueError("Diagnostic capsule exceeds its bound")
    fd = os.open(directory / "capsule.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(data)
        while view:
            size = os.write(fd, view)
            if size <= 0:
                raise OSError("Incomplete diagnostic capsule write")
            view = view[size:]
        os.fsync(fd)
    finally:
        os.close(fd)


def pytest_sessionfinish(session, exitstatus):
    if not STATE:
        return
    recorder = STATE["recorder"]
    for guard in (lambda: verify_source(STATE["root"]), verify_observer):
        try:
            guard()
        except Exception:  # noqa: BLE001 -- Attempt both guards and preserve any original pytest failure.
            recorder.failed = True
    if len(STATE["outcomes"]) != 9:
        recorder.failed = True
    fd = STATE.pop("fd", None)
    if fd is not None:
        try:
            os.fsync(fd)
        except OSError:
            recorder.failed = True
        finally:
            try:
                os.close(fd)
            except OSError:
                recorder.failed = True
    try:
        for value in recorder.events:
            validate_event(value)
        publish(
            STATE["directory"],
            {
                "schema": 1,
                "diagnostic_only": True,
                "native_acceptance": False,
                "observer_failed": recorder.failed,
                "events": recorder.events,
            },
        )
    except Exception:  # noqa: BLE001 -- Publishing failure revokes success without masking pytest failure.
        recorder.failed = True
    if recorder.failed and not exitstatus:
        session.exitstatus = 1
