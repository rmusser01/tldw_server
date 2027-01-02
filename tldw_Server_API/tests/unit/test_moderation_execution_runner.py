"""Parent ownership tests; hostile expressions live only in isolated probes."""

import asyncio
import io
import threading
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Moderation.execution_models import (
    ExecutionBounds,
    ExecutionScope,
    SlotLine,
    SubstitutionBatchResult,
    WorkerResponse,
    execution_scope,
)
from tldw_Server_API.app.core.Moderation.execution_protocol import (
    READY,
    encode_response,
    snapshot_substitution_request,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_incident_reporting(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents

    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "review.db"))
    incidents.prepare_moderation_incident_store()
    yield
    thread = incidents._report_thread
    if thread is not None:
        thread.join(1)
        assert not thread.is_alive()


def request(bounds=None):
    return snapshot_substitution_request("hello", [], None, bounds or ExecutionBounds())


def scope(seconds=2):
    return ExecutionScope(time.monotonic() + seconds, threading.Event(), "test")


class Child:
    """Controlled Popen boundary, including a genuinely blocked pipe reader."""

    def __init__(self, data=None, *, stalled=False, started=True, unreapable=False, code=0):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(
            READY
            + (
                data
                if data is not None
                else encode_response(
                    WorkerResponse(
                        "custom_substitute",
                        reason="worker_unavailable",
                        resource_limits={"address_space": False, "cpu": False, "core": False},
                    )
                )
            )
        )
        self.returncode = None if stalled else code
        self.unreapable = unreapable
        self.killed = threading.Event()
        if stalled:
            owner = self

            class Reader(io.BytesIO):
                ready = started

                def read(self, count=-1):
                    if self.ready:
                        self.ready = False
                        return READY
                    owner.killed.wait(3)
                    return b""

            self.stdout = Reader()

    def kill(self):
        self.killed.set()
        if not self.unreapable:
            self.returncode = -9

    def poll(self):
        return self.returncode


def runner(factory, bounds=None, **kwargs):
    from tldw_Server_API.app.core.Moderation.execution_runner import ModerationExecutionRunner

    return ModerationExecutionRunner(bounds or ExecutionBounds(), process_factory=factory, **kwargs)


def test_trusted_restart_retains_quarantined_child_until_actual_settlement():
    from tldw_Server_API.app.core.Moderation import execution_runner

    child = Child(data=b"invalid frame", unreapable=True)
    child.returncode = None
    owner = runner(lambda *args, **kwargs: child)
    try:
        with pytest.raises(ModerationExecutionError):
            owner.execute(request(), scope())
        owner.close(timeout_s=0)
        entries = set(owner._entries)
        owned = execution_runner._owned_total
        quarantined = execution_runner._quarantined_total
        assert entries and owned > 0 and quarantined > 0
        assert owner._prepare_lifecycle() is False
        assert owner._closed
        assert owner._entries == entries
        assert execution_runner._owned_total == owned
        assert execution_runner._quarantined_total == quarantined
    finally:
        child.returncode = -9
        owner.close()
    assert not owner._entries
    assert owner._prepare_lifecycle() is True
    assert not owner._closed


def test_fifth_worker_is_refused_at_once_when_too_little_time_is_left_to_wait():
    entered = threading.Barrier(5)
    release = threading.Event()

    def factory(*args, **kwargs):
        entered.wait(2)
        release.wait(2)
        return Child(stalled=True)

    owner = runner(factory)
    errors = []

    def run():
        try:
            owner.execute(request(), scope())
        except (ModerationExecutionError, asyncio.CancelledError) as error:
            errors.append(getattr(error, "reason", "cancelled"))

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        entered.wait(2)
        start = time.monotonic()
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope())
        assert time.monotonic() - start < 0.2
    finally:
        owner.close(timeout_s=0)
        release.set()
        for thread in threads:
            thread.join(3)
    assert len(errors) == 4


def test_decision_and_redaction_share_original_deadline(monkeypatch):
    now = [10.0]
    child = Child()
    read = Mock(wraps=child.stdout.read)
    monkeypatch.setattr(child.stdout, "read", read)
    owner = runner(lambda *a, **k: child, clock=lambda: now[0])
    shared = ExecutionScope(11.0, threading.Event(), "shared")
    with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
        owner.execute(request(), shared)
    read.assert_called()
    assert all(0 < call.args[0] <= 65536 for call in read.call_args_list)
    now[0] = 11.01
    with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
        owner.execute(request(), shared)
    owner.close()


def allowed_response():
    return encode_response(
        WorkerResponse(
            "custom_substitute",
            SubstitutionBatchResult("hello", 0, ()),
            resource_limits={"address_space": True, "cpu": True, "core": True},
        )
    )


class TimedChild(Child):
    """Advance a fake clock while the child starts, and again while it matches."""

    def __init__(self, now, *, start_s, match_s):
        super().__init__(allowed_response())
        source = self.stdout

        class Reader(io.BytesIO):
            reads = 0

            def read(self, count=-1):
                self.reads += 1
                if self.reads <= 2:
                    now[0] += start_s if self.reads == 1 else match_s
                return source.read(count)

        self.stdout = Reader()


def test_slow_worker_start_is_not_charged_to_matching():
    now = [100.0]
    owner = runner(lambda *a, **k: TimedChild(now, start_s=5, match_s=0.1), clock=lambda: now[0])
    try:
        response = owner.execute(request(), ExecutionScope(112.0, threading.Event(), "slow start"))
        assert response.result == SubstitutionBatchResult("hello", 0, ())
    finally:
        owner.close()


def test_matching_limit_is_shared_by_every_worker_of_one_operation():
    now = [100.0]
    shared = ExecutionScope(112.0, threading.Event(), "two workers")
    owner = runner(lambda *a, **k: TimedChild(now, start_s=1, match_s=1.5), clock=lambda: now[0])
    try:
        owner.execute(request(), shared)
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), shared)
        assert now[0] < shared.deadline
    finally:
        owner.close()


def test_result_that_overran_while_the_owner_was_stalled_is_refused():
    """The child reports ready, matches and exits between the owner's two looks at the clock."""
    now = [100.0]
    looked, drained = threading.Event(), threading.Event()

    class LateChild(TimedChild):
        def __init__(self):
            super().__init__(now, start_s=0, match_s=5)
            source = self.stdout

            class Reader(io.BytesIO):
                def read(self, count=-1):
                    looked.wait(5)
                    data = source.read(count)
                    if not data:
                        drained.set()
                    return data

            self.stdout = Reader()

        def poll(self):
            if not looked.is_set():
                looked.set()
                assert drained.wait(5)
                end = time.monotonic() + 5
                while any(t.is_alive() for entry in owner._entries for t in entry.helpers) and time.monotonic() < end:
                    time.sleep(0.005)
            return self.returncode

    owner = runner(lambda *a, **k: LateChild(), clock=lambda: now[0])
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), ExecutionScope(112.0, threading.Event(), "stalled owner"))
    finally:
        owner.close()


def test_operation_without_matching_time_left_starts_no_worker():
    factory = Mock()
    owner = runner(factory)
    spent = scope(12)
    spent.match_left_s = 0
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), spent)
        factory.assert_not_called()
    finally:
        owner.close()


def test_worker_that_never_starts_is_killed_even_without_a_scope_deadline(monkeypatch):
    from tldw_Server_API.app.core.Moderation import execution_runner

    monkeypatch.setattr(execution_runner, "OPERATION_TIMEOUT_S", 0.3, raising=False)
    child = Child(stalled=True, started=False)
    owner = runner(lambda *a, **k: child)
    endless = ExecutionScope(time.monotonic() + 3600, threading.Event(), "endless")
    # Without the runner's own limit, this ends the wait as a cancellation instead.
    rescue = threading.Timer(3, endless.cancelled.set)
    rescue.start()
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), endless)
        assert child.killed.is_set()
    finally:
        rescue.cancel()
        owner.close()


def test_a_request_without_usable_limits_gives_its_slot_back():
    owner = runner(Mock())
    try:
        with pytest.raises((AttributeError, ModerationExecutionError)):
            owner.execute(replace(request(), bounds=None), scope())
        assert not owner._entries
    finally:
        owner.close()


def test_check_waits_out_a_quarantined_slot():
    stuck = Child(stalled=True, unreapable=True)
    children = [stuck, Child(allowed_response())]
    owner = runner(lambda *a, **k: children.pop(0))
    settle = threading.Timer(0.3, lambda: setattr(stuck, "returncode", -9))
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), scope(1))
        assert any(entry.quarantined for entry in owner._entries)
        settle.start()
        assert owner.execute(request(), scope(12)).result == SubstitutionBatchResult("hello", 0, ())
    finally:
        settle.cancel()
        stuck.returncode = -9
        owner.close()


def test_worker_that_never_starts_is_killed_at_the_operation_deadline():
    child = Child(stalled=True, started=False)
    owner = runner(lambda *a, **k: child)
    start = time.monotonic()
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), scope(0.3))
        assert child.killed.is_set()
        assert 0.3 <= time.monotonic() - start < 2
        assert not owner._entries
    finally:
        owner.close()


def test_real_worker_that_starts_slowly_still_returns_its_result():
    import subprocess

    def slow_start(argv, **kwargs):
        code = f"import runpy, time; time.sleep(2.2); runpy.run_path({argv[3]!r}, run_name='__main__')"
        return subprocess.Popen([*argv[:3], "-c", code], **kwargs)

    owner = runner(slow_start)
    try:
        with execution_scope() as shared:
            assert owner.execute(request(), shared).result == SubstitutionBatchResult("hello", 0, ())
    finally:
        owner.close()


def test_full_slots_are_waited_for_while_a_whole_match_still_fits():
    entered, release = threading.Event(), threading.Event()

    def factory(*a, **k):
        if not entered.is_set():
            entered.set()
            release.wait(5)
        return Child(allowed_response())

    owner = runner(factory, ExecutionBounds(max_workers=1))
    first = threading.Thread(target=lambda: owner.execute(request(), scope(12)))
    first.start()
    try:
        assert entered.wait(2)
        start = time.monotonic()
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope(2.2))
        assert 0.15 <= time.monotonic() - start < 2
        threading.Timer(0.2, release.set).start()
        assert owner.execute(request(), scope(12)).result == SubstitutionBatchResult("hello", 0, ())
    finally:
        release.set()
        first.join(5)
        owner.close()


def test_slots_go_to_whoever_has_waited_longest():
    line = SlotLine()
    assert line.turn("first", 10, now=0)
    assert not line.turn("second", 11, now=1)
    line.leave("first")
    assert not line.turn("newcomer", 12, now=2)
    assert line.turn("second", 11, now=2)


def test_waiter_that_vanished_cannot_block_others_past_its_own_deadline():
    line = SlotLine()
    assert line.turn("vanished", 10, now=0)
    assert not line.turn("next", 20, now=9)
    assert line.turn("next", 20, now=10)


def test_refused_check_leaves_the_line():
    entered, release = threading.Event(), threading.Event()
    owner = runner(lambda *a, **k: (entered.set(), release.wait(5), Child(allowed_response()))[2], ExecutionBounds(max_workers=1))
    first = threading.Thread(target=lambda: owner.execute(request(), scope(12)))
    first.start()
    try:
        assert entered.wait(2)
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope())
        release.set()
        first.join(5)
        assert owner.execute(request(), scope()).result == SubstitutionBatchResult("hello", 0, ())
    finally:
        release.set()
        first.join(5)
        owner.close()


def test_cancel_during_spawn_kills_eventual_child():
    entered, release = threading.Event(), threading.Event()
    child = Child(stalled=True)

    def factory(*a, **k):
        entered.set()
        release.wait(2)
        return child

    owner, shared, errors = runner(factory), scope(), []

    def run():
        try:
            owner.execute(request(), shared)
        except (ModerationExecutionError, asyncio.CancelledError) as error:
            errors.append(getattr(error, "reason", "cancelled"))

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(1)
        shared.cancelled.set()
        owner.close(timeout_s=0.01)
        release.set()
        thread.join(2)
        assert child.killed.is_set()
        assert errors == ["cancelled"]
    finally:
        release.set()
        thread.join(3)
        owner.close()


def test_unreaped_child_keeps_slot_quarantined():
    child = Child(stalled=True, unreapable=True)
    owner = runner(lambda *a, **k: child, ExecutionBounds(max_workers=1))
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), scope(1))
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope())
    finally:
        child.unreapable = False
        child.returncode = -9
        owner.close()


def test_quarantine_stops_pid_wide_admission_even_via_another_runner():
    child = Child(stalled=True, unreapable=True)
    owner = runner(lambda *a, **k: child)
    other = runner(lambda *a, **k: Child())
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), scope(1))
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            other.execute(request(), scope())
    finally:
        child.returncode = -9
        owner.close()
        other.close()


def test_oversize_header_is_rejected_before_payload_is_read(monkeypatch):
    child = Child(b"\xff\xff\xff\xffunread payload")
    read = Mock(wraps=child.stdout.read)
    monkeypatch.setattr(child.stdout, "read", read)
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="size_exceeded"):
            owner.execute(request(), scope())
        assert [call.args for call in read.call_args_list] == [(1,), (4,)]
        assert child.killed.is_set()
        assert not owner._entries
    finally:
        owner.close()


@pytest.mark.parametrize("data", [b"\x00\x00", b"\xff\xff\xff\xff", b"\x00\x00\x00\x02{}extra"])
def test_partial_oversize_and_trailing_frames_are_rejected(data):
    child = Child(data)
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="invalid_response|size_exceeded"):
            owner.execute(request(), scope())
        assert child.killed.is_set()
    finally:
        owner.close()


def test_response_without_the_ready_byte_is_rejected():
    child = Child()
    child.stdout = io.BytesIO(allowed_response())
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="invalid_response"):
            owner.execute(request(), scope())
    finally:
        owner.close()


def test_shutdown_rejects_admission_and_reaps_registry():
    child = Child(stalled=True)
    owner = runner(lambda *a, **k: child)
    owner.close()
    with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
        owner.execute(request(), scope())


def test_nested_scope_does_not_refresh_deadline():
    with execution_scope() as outer:
        with execution_scope(timeout_s=0.01) as inner:
            assert inner is outer


def test_tightened_worker_timeout_is_not_widened_by_scope():
    bounds = ExecutionBounds(timeout_s=0.02)
    child = Child(stalled=True)
    owner = runner(lambda *a, **k: child, bounds)
    start = time.monotonic()
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(bounds), scope(1))
        assert time.monotonic() - start < 0.3
    finally:
        owner.close()


def test_shutdown_kills_active_child_and_finishes_registry():
    child, entered = Child(stalled=True), threading.Event()
    owner = runner(lambda *a, **k: (entered.set(), child)[1])
    errors = []

    def run():
        try:
            owner.execute(request(), scope())
        except ModerationExecutionError as error:
            errors.append(error.reason)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(1)
        owner.close()
        thread.join(1)
        assert child.poll() == -9
        assert errors == ["worker_unavailable"]
        assert not owner._entries
    finally:
        owner.close()
        thread.join(3)


def test_launch_is_installed_path_isolated_and_environment_allowlisted(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Moderation.execution_runner import ModerationExecutionRunner

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "secret")
    monkeypatch.setenv("LD_PRELOAD", "secret")
    owner = ModerationExecutionRunner(ExecutionBounds())
    try:
        response = owner.execute(request(), scope())
        assert response.result == SubstitutionBatchResult("hello", 0, ())
        assert response.resource_limits is not None
        assert not owner._entries
    finally:
        owner.close()


@pytest.mark.parametrize("posture", [None, {"address_space": False, "cpu": False, "core": False}])
def test_success_with_missing_or_unsupported_resource_posture_fails_closed(posture):
    import os

    if os.name != "posix" and posture is not None:
        pytest.skip("Windows does not claim stdlib resource backstops")
    child = Child(
        encode_response(
            WorkerResponse(
                "custom_substitute",
                SubstitutionBatchResult("hello", 0, ()),
                resource_limits=posture,
            )
        )
    )
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            owner.execute(request(), scope())
    finally:
        owner.close()


def test_predecode_failure_operation_none_is_sanitized():
    child = Child(encode_response(WorkerResponse(None, reason="worker_unavailable")))
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            owner.execute(request(), scope())
    finally:
        owner.close()


def test_nonzero_exit_is_worker_crashed():
    owner = runner(lambda *a, **k: Child(code=12))
    try:
        with pytest.raises(ModerationExecutionError, match="worker_crashed"):
            owner.execute(request(), scope())
    finally:
        owner.close()


def test_io_thread_start_failure_is_typed_and_child_is_reaped(monkeypatch):
    original = threading.Thread.start

    def start(thread):
        if thread.name == "moderation-read":
            raise RuntimeError("thread allocation failed")
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    child = Child(stalled=True)
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            owner.execute(request(), scope())
        assert child.poll() == -9
        assert not owner._entries
    finally:
        owner.close()


def test_close_retries_quarantine_if_reaper_thread_cannot_start(monkeypatch):
    original = threading.Thread.start

    def start(thread):
        if thread.name == "moderation-reaper":
            raise RuntimeError("thread allocation failed")
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    child = Child(stalled=True, unreapable=True)
    owner = runner(lambda *a, **k: child)
    try:
        with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
            owner.execute(request(), scope(1))
        assert owner._entries
        child.returncode = -9
        owner.close()
        assert not owner._entries
    finally:
        child.returncode = -9
        owner.close()


def test_pathological_re_child_is_killed_and_next_safe_request_succeeds():
    import sys
    import tempfile
    from pathlib import Path

    from tldw_Server_API.tests.helpers.moderation_process_harness import run_isolated_probe

    # Re-prove controller containment before this test's adversarial invocation,
    # even when run alone or reordered by a test runner.
    from tldw_Server_API.tests.unit.test_moderation_process_harness import (
        test_outer_harness_timeout_kills_probe_and_grandchild,
        test_probe_hard_exit_and_invoker_disconnect_still_clean_tree,
    )

    with tempfile.TemporaryDirectory() as directory:
        test_outer_harness_timeout_kills_probe_and_grandchild(Path(directory))
        test_probe_hard_exit_and_invoker_disconnect_still_clean_tree(Path(directory))
    probe = Path(__file__).resolve().parents[1] / "helpers" / "moderation_supervisor_probe.py"
    result = run_isolated_probe([sys.executable, "-I", "-S", str(probe), "pathological"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(b"OK pathological")


@pytest.mark.parametrize("mode", ["cancel-spawn", "fork", "nonzero", "posture", "blocked-write", "redact-many"])
def test_independent_real_child_ownership_probes(mode):
    import os
    import sys
    from pathlib import Path

    from tldw_Server_API.tests.helpers.moderation_process_harness import run_isolated_probe

    if mode == "fork" and os.name != "posix":
        pytest.skip("fork is POSIX only")
    probe = Path(__file__).resolve().parents[1] / "helpers" / "moderation_supervisor_probe.py"
    result = run_isolated_probe([sys.executable, "-I", "-S", str(probe), mode])
    assert result.returncode == 0, result.stderr
    if mode == "redact-many":
        assert b"BATCH_PROVEN 102 launches 1" in result.stdout


def test_blocked_write_probe_reaches_child_after_slow_serialization():
    import sys
    from pathlib import Path

    from tldw_Server_API.tests.helpers.moderation_process_harness import run_isolated_probe

    probe = Path(__file__).resolve().parents[1] / "helpers" / "moderation_supervisor_probe.py"
    code = (
        "import runpy,time;from pathlib import Path;"
        f"probe=Path({str(probe)!r});ns=runpy.run_path(str(probe));"
        "ns['bootstrap'](probe.resolve().parents[3]);"
        "from tldw_Server_API.app.core.Moderation import execution_runner as runner;"
        "original=runner.encode_request;"
        "\ndef delayed(request):\n time.sleep(0.15)\n return original(request)\n"
        "runner.encode_request=delayed;ns['run']('blocked-write')"
    )
    result = run_isolated_probe([sys.executable, "-I", "-S", "-c", code])
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(b"OK blocked-write")


def test_fork_during_spawn_waits_for_descriptor_publication():
    import os
    import sys
    from pathlib import Path

    from tldw_Server_API.tests.helpers.moderation_process_harness import run_isolated_probe

    if os.name != "posix":
        pytest.skip("fork is POSIX only")
    probe = Path(__file__).resolve().parents[1] / "helpers" / "moderation_supervisor_probe.py"
    result = run_isolated_probe([sys.executable, "-I", "-S", str(probe), "fork-during-spawn"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(b"OK fork-during-spawn")
