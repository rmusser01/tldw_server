"""Observe one unchanged fcab deadline test; never qualify native acceptance."""

from __future__ import annotations

import functools
import hashlib
import math
import os
import sys
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

import pytest
from windows_tcp_retirement_diagnostic import bind, publish, verify_git

SOURCE_SHA = "fcab5ada443c03e904d366677ff4676461fe6624"
PROFILE = "fcab-win312-strict-deadline"
SOURCE_PATH = "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py"
SOURCE_HASHES = frozenset(
    {
        "adfc82bba46620f3f8481d7bc93ccbf7eb7305b5860fb762b0ef8fe68b0cdb2d",
        "26ff74ebaaeb2f97289e47ed951e41370c4628e87b78461fbb5a2f16fd8079bb",
    }
)
NODE = SOURCE_PATH + "::test_strict_deadline_retires_socket_without_a_retry"
ERROR_CLASSES = frozenset(
    {
        "none",
        "other",
        "TimeoutError",
        "CancelledError",
        "ChatProviderError",
        "ChatConfigurationError",
        "AssertionError",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "OSError",
    }
)
OUTCOMES = frozenset({"passed", "failed", "skipped", "missing"})
STATE = {}


def exception_class(error):
    if error is None:
        return "none"
    name = type(error).__name__
    return name if name in ERROR_CLASSES else "other"


def empty_facts():
    return {
        "factory_entered": 0,
        "factory_returned": 0,
        "constructor_seconds": None,
        "constructor_exception": "none",
        "snapshot_before_cleanup": False,
        "received": None,
        "payload_count": None,
        "inference_closed": None,
        "client_closed_flag": None,
        "reader_eof": [],
        "writer_closing": [],
    }


class Observation:
    """Buffer test-owned facts without doing I/O inside the call deadline."""

    def __init__(self, *, clock=time.monotonic):
        self.clock = clock
        self.failed = False
        self.facts = empty_facts()
        self.client = None
        self.connections = []

    def sample_clock(self):
        try:
            return self.clock()
        except Exception:  # noqa: BLE001 -- Optional timing cannot prevent the observed operation.
            self.failed = True
            return None

    def elapsed(self, started):
        ended = self.sample_clock()
        return ended - started if started is not None and ended is not None else None

    def factory(self, original):
        @functools.wraps(original)
        def observed(*args, **kwargs):
            self.facts["factory_entered"] += 1
            started = self.sample_clock()
            try:
                client = original(*args, **kwargs)
            except BaseException as error:
                self.facts["constructor_exception"] = exception_class(error)
                self.facts["constructor_seconds"] = self.elapsed(started)
                raise
            self.facts["factory_returned"] += 1
            self.facts["constructor_seconds"] = self.elapsed(started)
            if self.client is not None:
                self.failed = True
            else:
                self.client = client
            return client

        return observed

    def asyncio_facade(self, original):
        observation = self

        class Facade:
            def __getattr__(self, name):
                return getattr(original, name)

            async def start_server(self, callback, *args, **kwargs):
                @functools.wraps(callback)
                async def connected(reader, writer):
                    if len(observation.connections) < 8:
                        observation.connections.append((reader, writer))
                    else:
                        observation.failed = True
                    return await callback(reader, writer)

                return await original.start_server(connected, *args, **kwargs)

        return Facade()

    def capture(self, value):
        try:
            _, received, closed, payloads = value
            facts = {
                "snapshot_before_cleanup": True,
                "received": received.is_set(),
                "payload_count": len(payloads),
                "inference_closed": closed.is_set(),
                # httpx sets this state before transport __aexit__ completes.
                # It is a state flag, never proof of completed socket cleanup.
                "client_closed_flag": self.client.is_closed if self.client is not None else None,
                "reader_eof": [reader.at_eof() for reader, _ in self.connections],
                "writer_closing": [writer.is_closing() for _, writer in self.connections],
            }
            self.facts.update(facts)
        except Exception:  # noqa: BLE001 -- Snapshot faults cannot replace the original body/cleanup error.
            self.failed = True

    def upstream(self, original):
        @functools.wraps(original)
        @asynccontextmanager
        async def observed(*args, **kwargs):
            async with original(*args, **kwargs) as value:
                try:
                    yield value
                finally:
                    self.capture(value)

        return observed


def admit_context(*, event, ref, attempt, platform, version):
    if (
        event != "push"
        or ref != "refs/heads/codex/uat390-391-controlled-qualification-20261203"
        or attempt != "1"
        or platform != "win32"
        or version != (3, 12)
    ):
        raise ValueError("Unadmitted current-fcab diagnostic context")


def verify_source(root):
    verify_git(root, SOURCE_SHA)
    if hashlib.sha256((Path(root) / SOURCE_PATH).read_bytes()).hexdigest() not in SOURCE_HASHES:
        raise ValueError("Current-fcab deadline source changed")


def observer_sha():
    value = os.environ.get("GITHUB_SHA", "")
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError("Invalid current observer identity")
    return value


def verify_observer():
    expected = observer_sha()
    if STATE and expected != STATE["observer"]:
        raise ValueError("Observer identity changed during the diagnostic")
    verify_git(Path(__file__).resolve().parents[2], expected)


def packet(observation, outcomes, call_exception, source_guards, observer):
    return {
        "schema": "fcab-strict-deadline-observation-v1",
        "profile": PROFILE,
        "source_sha": SOURCE_SHA,
        "observer_sha": observer,
        "diagnostic_only": True,
        "native_acceptance": False,
        "observer_failed": observation.failed,
        "source_guards": source_guards,
        "outcomes": {phase: outcomes.get(phase, "missing") for phase in ("setup", "call", "teardown")},
        "call_exception": call_exception,
        "facts": dict(observation.facts),
    }


def validate_packet(value):
    expected = packet(Observation(), {}, "none", [False] * 4, "0" * 40)
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("Invalid diagnostic capsule fields")
    for field in ("schema", "profile", "source_sha", "diagnostic_only", "native_acceptance"):
        if type(value[field]) is not type(expected[field]) or value[field] != expected[field]:
            raise ValueError("Invalid diagnostic identity or acceptance")
    observer = value["observer_sha"]
    if not isinstance(observer, str) or len(observer) != 40 or any(c not in "0123456789abcdef" for c in observer):
        raise ValueError("Invalid observer identity")
    if type(value["observer_failed"]) is not bool:
        raise ValueError("Invalid observer failure state")
    if (
        not isinstance(value["source_guards"], list)
        or len(value["source_guards"]) != 4
        or any(type(flag) is not bool for flag in value["source_guards"])
    ):
        raise ValueError("Invalid source guards")
    outcomes = value["outcomes"]
    if (
        not isinstance(outcomes, dict)
        or set(outcomes) != {"setup", "call", "teardown"}
        or any(type(outcome) is not str or outcome not in OUTCOMES for outcome in outcomes.values())
    ):
        raise ValueError("Invalid pytest phases")
    if type(value["call_exception"]) is not str or value["call_exception"] not in ERROR_CLASSES:
        raise ValueError("Invalid call exception class")
    facts = value["facts"]
    if not isinstance(facts, dict) or set(facts) != set(empty_facts()):
        raise ValueError("Invalid observation fields")
    for name in ("factory_entered", "factory_returned", "payload_count"):
        number = facts[name]
        if number is None and name == "payload_count":
            continue
        if type(number) is not int or not 0 <= number <= 1024:
            raise ValueError("Invalid observation count")
    if facts["factory_returned"] > facts["factory_entered"]:
        raise ValueError("Invalid factory ordering")
    seconds = facts["constructor_seconds"]
    if seconds is not None and (
        type(seconds) not in (float, int) or not math.isfinite(seconds) or not 0 <= seconds <= 600
    ):
        raise ValueError("Invalid constructor duration")
    if (
        type(facts["constructor_exception"]) is not str
        or facts["constructor_exception"] not in ERROR_CLASSES
        or type(facts["snapshot_before_cleanup"]) is not bool
    ):
        raise ValueError("Invalid constructor or snapshot state")
    for name in ("received", "inference_closed", "client_closed_flag"):
        if facts[name] is not None and type(facts[name]) is not bool:
            raise ValueError("Invalid state flag")
    for name in ("reader_eof", "writer_closing"):
        if (
            not isinstance(facts[name], list)
            or len(facts[name]) > 8
            or any(type(flag) is not bool for flag in facts[name])
        ):
            raise ValueError("Invalid connection state flags")
    if len(facts["reader_eof"]) != len(facts["writer_closing"]):
        raise ValueError("Invalid connection state pairing")
    if facts["snapshot_before_cleanup"] and (
        type(facts["received"]) is not bool
        or type(facts["inference_closed"]) is not bool
        or type(facts["payload_count"]) is not int
        or (facts["factory_returned"] and type(facts["client_closed_flag"]) is not bool)
    ):
        raise ValueError("Incomplete pre-cleanup observation")
    if not value["observer_failed"] and (
        not all(value["source_guards"]) or "missing" in outcomes.values() or not facts["snapshot_before_cleanup"]
    ):
        raise ValueError("Incomplete diagnostic cannot report observer success")
    return value


def pytest_configure(config):
    directory = os.environ.get("WINDOWS_STRICT_DEADLINE_REPORT_DIR")
    if not directory:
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
    output = Path(directory)
    if os.path.normcase(str(output.resolve())) != os.path.normcase(str(output.absolute())):
        raise ValueError("Aliased diagnostic output")
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    STATE.update(
        root=root,
        directory=output,
        observer=observer_sha(),
        observation=Observation(),
        outcomes={},
        call_exception="none",
        source_guards=[True, True, False, False],
    )


def pytest_collection_modifyitems(items):
    if STATE and (len(items) != 1 or items[0].nodeid != NODE):
        raise ValueError("Unexpected current-fcab diagnostic cases")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if not STATE:
        yield
        return
    observation = STATE["observation"]
    with ExitStack() as stack:
        try:
            bind(stack, item.module, "asyncio", observation.asyncio_facade(item.module.asyncio))
            bind(stack, item.module, "upstream", observation.upstream(item.module.upstream))
            bind(
                stack,
                item.module.local_adapters,
                "_hc_create_async_client",
                observation.factory(item.module.local_adapters._hc_create_async_client),
            )
        except Exception:  # noqa: BLE001 -- Broken observation still yields the unchanged original test.
            observation.failed = True
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    result = yield
    if STATE:
        report = result.get_result()
        if report.when in STATE["outcomes"]:
            STATE["observation"].failed = True
        STATE["outcomes"][report.when] = report.outcome
        if report.when == "call":
            STATE["call_exception"] = exception_class(call.excinfo.value if call.excinfo is not None else None)


def pytest_sessionfinish(session, exitstatus):
    if not STATE:
        return
    observation = STATE["observation"]
    for index, guard in enumerate((lambda: verify_source(STATE["root"]), verify_observer), start=2):
        try:
            guard()
            STATE["source_guards"][index] = True
        except Exception:  # noqa: BLE001 -- Both guards run without masking the original pytest verdict.
            observation.failed = True
    if set(STATE["outcomes"]) != {"setup", "call", "teardown"} or not observation.facts["snapshot_before_cleanup"]:
        observation.failed = True
    try:
        value = packet(
            observation, STATE["outcomes"], STATE["call_exception"], STATE["source_guards"], STATE["observer"]
        )
        publish(STATE["directory"], validate_packet(value))
    except Exception:  # noqa: BLE001 -- Invalid/unpublished metadata revokes only diagnostic success.
        observation.failed = True
    if observation.failed and not exitstatus:
        session.exitstatus = 1
