"""Transport-only offload contract, independent of future incident reporting."""

import asyncio
import contextlib
import contextvars
import gc
import threading
import time

import pytest

from tldw_Server_API.app.core.Moderation.execution_models import ExecutionScope

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def scope():
    return ExecutionScope(time.monotonic() + 2, threading.Event(), "async")


async def test_callable_timeout_error_is_not_misreported_as_transport_deadline():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    shared = scope()

    def call():
        raise TimeoutError("trusted override timeout")

    with pytest.raises(TimeoutError, match="trusted override timeout"):
        await _run_moderation_offload(call, scope=shared)
    assert not shared.cancelled.is_set()


async def test_fixture_boundary_reopens_settled_execution_and_reporting(incident_store, monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution, execution_incidents, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds, FailureMetadata
    from tldw_Server_API.tests.helpers import app_main_state

    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)
    monkeypatch.setattr(async_execution, "_closed", False)
    monkeypatch.setattr(execution_incidents, "_closed", False)
    async_execution.close_moderation_offloads()
    owner.close()
    await execution_incidents.close_moderation_incident_reporting()
    with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
        await async_execution._run_moderation_offload(lambda: "unexpected", scope=scope())
    app_main_state.prepare_loaded_moderation_for_test()
    assert await async_execution._run_moderation_offload(lambda: "ready", scope=scope()) == "ready"
    assert execution_runner.get_execution_runner() is owner
    with pytest.raises(ModerationExecutionError, match="size_exceeded"):
        await async_execution.run_moderation_async(
            lambda: pytest.fail("oversized input admitted"),
            metadata=FailureMetadata("evaluate", None, 1_000_001),
        )
    [item] = incident_store.list_items()["items"]
    assert item["context"]["reason"] == "size_exceeded"
    assert item["excerpt"] == execution_incidents.ENGINE_FAILURE_EXCERPT


async def test_fixture_boundary_keeps_live_native_owner_closed(monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds
    from tldw_Server_API.tests.helpers import app_main_state

    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)
    monkeypatch.setattr(async_execution, "_closed", False)
    entered, release = threading.Event(), threading.Event()

    def call():
        entered.set()
        release.wait(2)

    task = asyncio.create_task(async_execution._run_moderation_offload(call, scope=scope()))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        async_execution.close_moderation_offloads()
        owner.close()
        app_main_state.prepare_loaded_moderation_for_test()
        assert async_execution._active == 1
        assert owner._closed
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            await async_execution._run_moderation_offload(lambda: "unexpected", scope=scope())
    finally:
        release.set()
        await task
        async_execution.prepare_moderation_execution()


async def test_fixture_preparation_does_not_import_moderation():
    # Fixed isolated interpreter probe; no shell or external input.
    import subprocess  # nosec B404
    import sys
    from pathlib import Path

    helper = Path(__file__).resolve().parents[1] / "helpers" / "app_main_state.py"
    code = (
        f"import runpy,sys; state=runpy.run_path({str(helper)!r});"
        "state['prepare_loaded_moderation_for_test']();"
        "assert not any(name.startswith('tldw_Server_API.app.core.Moderation') for name in sys.modules)"
    )
    # argv/code derive only from this trusted test and its sibling helper.
    result = subprocess.run(  # nosec B603
        [sys.executable, "-I", "-S", "-c", code], capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


async def test_fixture_review_store_is_separate_from_test_scratch_directory(tmp_path, tmp_path_factory):
    import os
    from pathlib import Path

    configured = os.environ.get("MODERATION_REVIEW_DB_PATH")
    assert configured is not None
    assert Path(configured).is_relative_to(tmp_path_factory.getbasetemp())
    assert not Path(configured).is_relative_to(tmp_path)
    assert list(tmp_path.iterdir()) == []


async def test_fixture_prepares_new_store_even_when_reporter_is_already_open(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import execution_incidents
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope
    from tldw_Server_API.tests.helpers import app_main_state

    path = tmp_path / "next-test-review.db"
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(path))
    monkeypatch.setattr(execution_incidents, "_closed", False)
    app_main_state.prepare_loaded_moderation_for_test()
    with execution_scope() as shared:
        await execution_incidents.report_execution_failure_async(
            ModerationExecutionError("worker_crashed"),
            metadata=FailureMetadata("evaluate", None, 7), scope=shared,
        )
    [item] = ModerationReviewStore(path).list_items()["items"]
    assert item["context"]["reason"] == "worker_crashed"
    assert item["excerpt"] == execution_incidents.ENGINE_FAILURE_EXCERPT


async def test_fixture_reporter_prepare_failure_preserves_block(incident_store, monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution, execution_incidents
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata
    from tldw_Server_API.tests.helpers import app_main_state

    def unavailable(*args, **kwargs):
        raise OSError("SECRET_STORE_FAILURE")

    monkeypatch.setattr(execution_incidents, "_closed", False)
    monkeypatch.setattr(execution_incidents, "_last_error", float("-inf"))
    await execution_incidents.close_moderation_incident_reporting()
    monkeypatch.setattr(execution_incidents, "ModerationReviewStore", unavailable)
    messages = []
    sink = logger.add(lambda message: messages.append(str(message)), level="ERROR")
    try:
        app_main_state.prepare_loaded_moderation_for_test()
        with pytest.raises(ModerationExecutionError, match="size_exceeded"):
            await async_execution.run_moderation_async(
                lambda: pytest.fail("oversized input admitted"),
                metadata=FailureMetadata("evaluate", None, 1_000_001),
            )
    finally:
        logger.remove(sink)
    assert execution_incidents._closed
    assert incident_store.list_items()["total"] == 0
    assert len(messages) == 1 and "enforcement remains blocked" in messages[0]
    assert "SECRET" not in str(messages)


async def test_trusted_restart_waits_for_native_offload_without_resetting_slots(monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution, execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds

    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds())
    monkeypatch.setattr(execution_runner, "_runner", owner)
    monkeypatch.setattr(async_execution, "_closed", False)
    entered, release = threading.Event(), threading.Event()

    def call():
        entered.set()
        return release.wait(2)

    task = asyncio.create_task(async_execution._run_moderation_offload(call, scope=scope()))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        async_execution.close_moderation_offloads()
        owner.close()
        assert async_execution.prepare_moderation_execution() is False
        assert async_execution._active == 1
        assert owner._closed
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            await async_execution._run_moderation_offload(lambda: "unexpected", scope=scope())
    finally:
        release.set()
        await task
    assert async_execution.prepare_moderation_execution() is True
    assert execution_runner.get_execution_runner() is owner
    assert await async_execution._run_moderation_offload(lambda: "restarted", scope=scope()) == "restarted"


async def test_async_heartbeat_runs_while_worker_stalls():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    release = threading.Event()
    task = asyncio.create_task(_run_moderation_offload(lambda: release.wait(1), scope=scope()))
    try:
        for _ in range(5):
            await asyncio.sleep(0.01)
        assert not task.done()
    finally:
        release.set()
        assert await task


async def test_cancelled_offload_signals_owner():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    shared, entered, finished = scope(), threading.Event(), threading.Event()

    def call():
        entered.set()
        shared.cancelled.wait(2)
        finished.set()

    task = asyncio.create_task(_run_moderation_offload(call, scope=shared))
    while not entered.is_set():
        await asyncio.sleep(0.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert shared.cancelled.is_set()
    assert await asyncio.to_thread(finished.wait, 1)


async def test_context_does_not_leak_between_concurrent_calls():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    current = contextvars.ContextVar("independent")

    async def one(value):
        token = current.set(value)
        try:
            return await _run_moderation_offload(current.get, scope=scope())
        finally:
            current.reset(token)

    assert await asyncio.gather(one("first"), one("second")) == ["first", "second"]


async def test_cancelled_offloads_retain_four_thread_slots_until_finished():
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    release = threading.Event()
    entered = [threading.Event() for _ in range(4)]

    def call(index):
        entered[index].set()
        release.wait(2)

    tasks = [asyncio.create_task(_run_moderation_offload(lambda i=i: call(i), scope=scope())) for i in range(4)]
    try:
        while not all(event.is_set() for event in entered):
            await asyncio.sleep(0.001)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        waiting = scope()
        waiting.deadline = time.monotonic() + 0.1
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            await _run_moderation_offload(lambda: None, scope=waiting)
    finally:
        release.set()
        await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def four_busy_slots():
    """Hold every offload slot; each yielded event frees one."""
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    release = [threading.Event() for _ in range(4)]
    entered = [threading.Event() for _ in range(4)]

    def call(index):
        entered[index].set()
        release[index].wait(5)

    tasks = [
        asyncio.create_task(execution._run_moderation_offload(lambda i=i: call(i), scope=scope())) for i in range(4)
    ]
    try:
        async with asyncio.timeout(2):
            while not all(event.is_set() for event in entered):
                await asyncio.sleep(0.001)
        yield release
    finally:
        for event in release:
            event.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        async with asyncio.timeout(2):
            while execution._active:
                await asyncio.sleep(0.001)
        assert not execution._waiting


async def _queued(count):
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    async with asyncio.timeout(1):
        while len(execution._waiting) < count:
            await asyncio.sleep(0.001)


async def test_checks_beyond_four_wait_for_a_slot_in_arrival_order():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    order = []
    async with four_busy_slots() as release:
        late = []
        for index in range(8):
            late.append(
                asyncio.create_task(_run_moderation_offload(lambda i=index: order.append(i) or i, scope=scope()))
            )
            await _queued(index + 1)
        assert not order
        release[0].set()  # one free slot, so the checks run one after another
        assert await asyncio.gather(*late) == list(range(8))
    assert order == list(range(8))


async def test_a_waiting_check_gives_up_while_a_late_slot_could_still_be_used(monkeypatch):
    """A slot that arrives with no time left is wasted, and under load every slot would be."""
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    assert execution._CHECK_TIME_S > 0
    monkeypatch.setattr(execution, "_CHECK_TIME_S", 1.9)  # a wide margin for slow runners
    async with four_busy_slots():
        waiting = scope()
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            await execution._run_moderation_offload(lambda: None, scope=waiting)
        assert waiting.deadline - time.monotonic() > 0


async def test_a_slot_granted_to_a_dead_event_loop_comes_back():
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    async with four_busy_slots() as release:
        dead = asyncio.new_event_loop()
        waiter = dead.create_task(execution._acquire_slot(scope()))

        def start_then_stop():
            dead.call_soon(dead.stop)
            dead.run_forever()

        await asyncio.to_thread(start_then_stop)
        assert len(execution._waiting) == 1
        release[0].set()
        async with asyncio.timeout(2):
            while execution._waiting:
                await asyncio.sleep(0.001)
        assert execution._active == 4  # granted to a loop that never runs again
        dead.close()
        waiter._log_destroy_pending = False
        del waiter
        async with asyncio.timeout(2):
            while execution._active != 3:  # the granting thread may still hold the slot object
                gc.collect()
                await asyncio.sleep(0.01)


async def test_a_cancelled_waiter_gives_its_place_to_the_next():
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload

    entered = []
    async with four_busy_slots() as release:
        gone = asyncio.create_task(_run_moderation_offload(lambda: entered.append("gone"), scope=scope()))
        await _queued(1)
        kept = asyncio.create_task(_run_moderation_offload(lambda: entered.append("kept") or "checked", scope=scope()))
        await _queued(2)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        release[0].set()
        assert await kept == "checked"
    assert entered == ["kept"]


async def test_a_waiter_cancelled_as_its_slot_arrives_returns_the_slot():
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    entered = []
    async with four_busy_slots() as release:
        waiter = asyncio.create_task(execution._run_moderation_offload(lambda: entered.append(True), scope=scope()))
        await _queued(1)
        release[0].set()
        while execution._waiting:  # Block the loop: the slot is granted, the waiter has not seen it.
            time.sleep(0.001)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
    assert not entered


async def test_closing_refuses_waiting_checks_at_once(monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution

    monkeypatch.setattr(execution, "_closed", False)
    async with four_busy_slots():
        waiter = asyncio.create_task(execution._run_moderation_offload(lambda: None, scope=scope()))
        await _queued(1)
        execution.close_moderation_offloads()
        with pytest.raises(ModerationExecutionError, match="worker_unavailable"):
            await asyncio.wait_for(waiter, 0.5)


async def test_quarantined_injected_runner_keeps_offload_admission_owned(incident_store):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation.async_execution import _run_moderation_offload
    from tldw_Server_API.tests.unit.test_moderation_execution_runner import Child, request, runner

    children = [Child(stalled=True, unreapable=True) for _ in range(4)]
    owners = [runner(lambda *a, child=child, **k: child) for child in children]
    scopes = [scope() for _ in range(4)]
    for shared in scopes:
        shared.deadline = time.monotonic() + 0.5
    tasks = [
        asyncio.create_task(
            _run_moderation_offload(
                lambda owner=owner, shared=shared: owner.execute(request(), shared),
                scope=shared,
            )
        )
        for owner, shared in zip(owners, scopes, strict=True)
    ]
    try:
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0.65)
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            await _run_moderation_offload(lambda: None, scope=scope())
    finally:
        for child in children:
            child.returncode = -9
        for owner in owners:
            owner.close()
        await asyncio.sleep(0.1)


@pytest.mark.timeout(30)
async def test_real_worker_heartbeat_in_independent_containment(tmp_path):
    import sys
    from pathlib import Path

    from tldw_Server_API.tests.helpers.moderation_process_harness import run_isolated_probe
    from tldw_Server_API.tests.unit.test_moderation_process_harness import (
        test_outer_harness_timeout_kills_probe_and_grandchild,
        test_probe_hard_exit_and_invoker_disconnect_still_clean_tree,
    )

    test_outer_harness_timeout_kills_probe_and_grandchild(tmp_path)
    test_probe_hard_exit_and_invoker_disconnect_still_clean_tree(tmp_path)
    probe = Path(__file__).resolve().parents[1] / "helpers" / "moderation_supervisor_probe.py"
    result = run_isolated_probe([sys.executable, "-I", "-S", str(probe), "heartbeat"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(b"OK heartbeat")


@pytest.fixture
def incident_store(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Moderation_Review_DB import ModerationReviewStore
    from tldw_Server_API.app.core.Moderation.execution_incidents import prepare_moderation_incident_store

    path = tmp_path / "review.db"
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(path))
    prepare_moderation_incident_store()
    return ModerationReviewStore(path)


async def test_async_admission_rejection_records_incident_without_invoking_callable(incident_store, monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata

    monkeypatch.setattr(execution, "_active", 4)
    entered = []
    with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
        await execution.run_moderation_async(
            lambda: entered.append(True), metadata=FailureMetadata("evaluate", None, 10)
        )
    assert not entered
    assert incident_store.list_items()["total"] == 1


async def test_oversized_input_is_reported_inside_admission_boundary(incident_store):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation.async_execution import run_moderation_async
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata

    entered = []
    with pytest.raises(ModerationExecutionError, match="size_exceeded"):
        await run_moderation_async(
            lambda: entered.append(True), metadata=FailureMetadata("redact", "output", 1_000_001)
        )
    assert not entered
    assert incident_store.list_items()["items"][0]["context"]["reason"] == "size_exceeded"


async def test_outer_and_sync_reporter_share_claim_and_occurrence_metric(incident_store, monkeypatch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents
    from tldw_Server_API.app.core.Moderation.async_execution import run_moderation_async
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope

    metrics = []
    monkeypatch.setattr(incidents, "log_counter", lambda name, **kw: metrics.append(name))

    def service():
        with execution_scope() as shared:
            error = ModerationExecutionError("worker_crashed")
            incidents.report_execution_failure(error, operation="evaluate", phase=None, scope=shared, input_chars=1)
            raise error

    with pytest.raises(ModerationExecutionError):
        await run_moderation_async(service, metadata=FailureMetadata("evaluate", None, 1))
    assert metrics.count("moderation_execution_failures_total") == 1
    assert incident_store.list_items()["total"] == 1


async def test_transport_timeout_reports_even_with_scope_cancelled(incident_store):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation.async_execution import run_moderation_async
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope

    release = threading.Event()
    try:
        with execution_scope(timeout_s=0.03) as shared:
            with pytest.raises(ModerationExecutionError, match="deadline_exceeded"):
                await run_moderation_async(lambda: release.wait(1), metadata=FailureMetadata("evaluate", None, 1))
            assert shared.cancelled.is_set()
        assert incident_store.list_items()["total"] == 1
    finally:
        release.set()
        await asyncio.sleep(0.03)


async def test_normal_disconnect_is_not_reported(incident_store):
    from tldw_Server_API.app.core.Moderation.async_execution import run_moderation_async
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope

    entered = threading.Event()

    def service():
        with execution_scope() as shared:
            entered.set()
            shared.cancelled.wait(1)

    task = asyncio.create_task(run_moderation_async(service, metadata=FailureMetadata("evaluate", None, 1)))
    while not entered.is_set():
        await asyncio.sleep(0.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert incident_store.list_items()["total"] == 0
    await asyncio.sleep(0.03)


@pytest.mark.parametrize("kill_fails", [False, True])
@pytest.mark.parametrize("batch", [False, True])
async def test_cancelled_unconfirmed_cleanup_reports_once_and_keeps_ownership(incident_store, monkeypatch, kill_fails, batch):
    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope
    from tldw_Server_API.tests.unit.test_moderation_execution_runner import Child, request, runner

    entered, publish = threading.Event(), threading.Event()
    child = Child(stalled=True, unreapable=True)
    metrics, io_threads = [], []
    persist = incidents._persist_failure

    def record(*args, **kwargs):
        io_threads.append(threading.current_thread().name)
        persist(*args, **kwargs)

    def kill():
        child.killed.set()
        if kill_fails:
            raise PermissionError("SECRET_KILL_EXCEPTION")

    def factory(*args, **kwargs):
        entered.set()
        assert publish.wait(2)
        return child

    child.kill = kill
    owner = runner(factory)
    submitted = request()
    operation, chars = "custom_substitute", 5
    if batch:
        from tldw_Server_API.app.core.Moderation.execution_protocol import snapshot_redaction_batch_request
        from tldw_Server_API.app.core.Moderation.models import ModerationPolicy
        from tldw_Server_API.app.core.Moderation.policy_evaluator import EvaluationLimits

        submitted = snapshot_redaction_batch_request(
            ["hello", "world"], ModerationPolicy(), None, EvaluationLimits(100, 0, 1000, None), submitted.bounds
        )
        operation, chars = "redact_many", 10
    monkeypatch.setattr(incidents, "_persist_failure", record)
    monkeypatch.setattr(incidents, "log_counter", lambda name, **kw: metrics.append((name, kw)))
    with execution_scope() as shared:
        task = asyncio.create_task(execution.run_moderation_async(
            lambda: owner.execute(submitted, shared), metadata=FailureMetadata(operation, None, chars)
        ))
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        publish.set()
        async with asyncio.timeout(1.5):
            while incident_store.list_items()["total"] == 0:
                await asyncio.sleep(0.005)
        [item] = incident_store.list_items()["items"]
        assert item["context"]["reason"] == "cleanup_failed"
        assert item["context"]["operation"] == operation
        assert item["context"]["input_chars"] == chars
        assert item["excerpt"] == incidents.ENGINE_FAILURE_EXCERPT
        assert "SECRET" not in str(item) + str(metrics)
        assert len(owner._entries) == 1
        assert execution._active == 1
        assert io_threads == ["moderation-incident"]
        assert len([m for m in metrics if m[0] == "moderation_execution_failures_total"]) == 1
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope())
        await asyncio.sleep(0.1)
        assert incident_store.list_items()["total"] == 1
    finally:
        publish.set()
        child.returncode = -9
        owner.close()
        async with asyncio.timeout(2):
            while execution._active or (incidents._report_thread and incidents._report_thread.is_alive()):
                await asyncio.sleep(0.005)
    assert not owner._entries


async def test_cancelled_runner_confirmed_cleanup_is_quiet(incident_store):
    from tldw_Server_API.app.core.Moderation import async_execution as execution
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope
    from tldw_Server_API.tests.unit.test_moderation_execution_runner import Child, request, runner

    entered = threading.Event()
    child = Child(stalled=True)

    def factory(*args, **kwargs):
        entered.set()
        return child

    owner = runner(factory)
    with execution_scope() as shared:
        task = asyncio.create_task(execution.run_moderation_async(
            lambda: owner.execute(request(), shared), metadata=FailureMetadata("custom_substitute", None, 5)
        ))
    try:
        async with asyncio.timeout(2):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with asyncio.timeout(2):
            while execution._active:
                await asyncio.sleep(0.005)
        assert not owner._entries
        assert child.killed.is_set()
        assert incident_store.list_items()["total"] == 0
    finally:
        owner.close()


@pytest.mark.parametrize("cancel_at", ["cleanup_started", "quarantined", None], ids=["during-cleanup", "after-quarantine", "not-cancelled"])
@pytest.mark.parametrize("primary_claimed", [False, True], ids=["unclaimed", "primary-claimed"])
async def test_cleanup_owner_reports_independently_of_cancellation_order(
    incident_store, monkeypatch, cancel_at, primary_claimed,
):
    import io
    import json

    from loguru import logger

    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds, FailureMetadata, execution_scope
    from tldw_Server_API.app.core.Moderation.execution_protocol import snapshot_redaction_batch_request
    from tldw_Server_API.app.core.Moderation.models import ModerationPolicy
    from tldw_Server_API.app.core.Moderation.policy_evaluator import EvaluationLimits
    from tldw_Server_API.tests.unit.test_moderation_execution_runner import Child, request, runner

    cleanup_started, runner_returned = threading.Event(), threading.Event()
    child = Child(stalled=True, unreapable=True)
    child.stdout = io.BytesIO(b"")  # EOF raises a typed error before cleanup/cancellation.
    submitted = snapshot_redaction_batch_request(
        ["PRIVATE_ALPHA", "PRIVATE_BETA"], ModerationPolicy(), "output",
        EvaluationLimits(100, 0, 1000, None), ExecutionBounds(),
    )
    metadata = FailureMetadata("redact_many", "output", 25)
    messages, metrics, io_threads, underlying_errors = [], [], [], []
    persist = incidents._persist_failure

    def record(*args, **kwargs):
        io_threads.append(threading.current_thread().name)
        persist(*args, **kwargs)

    def kill():
        cleanup_started.set()
        raise PermissionError("PRIVATE_KILL_EXCEPTION")

    child.kill = kill
    owner = runner(lambda *a, **k: child)
    monkeypatch.setattr(incidents, "_persist_failure", record)
    monkeypatch.setattr(incidents, "log_counter", lambda name, **kw: metrics.append((name, kw)))
    sink = logger.add(lambda message: messages.append(str(message)))

    def run():
        if primary_claimed:
            incidents.report_execution_failure_background(
                ModerationExecutionError("invalid_response"), metadata=metadata, scope=shared,
            )
        try:
            return owner.execute(submitted, shared)
        except ModerationExecutionError as error:
            underlying_errors.append(error.reason)
            raise
        finally:
            runner_returned.set()

    with execution_scope() as shared:
        task = asyncio.create_task(execution.run_moderation_async(run, metadata=metadata))
    try:
        async with asyncio.timeout(1.5):
            while not cleanup_started.is_set():
                await asyncio.sleep(0.001)
        with owner._lock:
            [entry] = owner._entries
            assert entry.reason == "invalid_response"
        if cancel_at == "quarantined":
            async with asyncio.timeout(1.5):
                while not runner_returned.is_set():
                    await asyncio.sleep(0.001)
            assert entry.quarantined and entry.owner_done
            assert execution._active == 1 and not task.done()
        if cancel_at is not None:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        async with asyncio.timeout(1.25):
            while not runner_returned.is_set() or incident_store.list_items()["total"] == 0:
                await asyncio.sleep(0.005)
        [item] = incident_store.list_items()["items"]
        assert item["context"]["reason"] == ("invalid_response" if primary_claimed else "cleanup_failed")
        assert item["context"]["operation"] == "redact_many"
        assert item["context"]["input_chars"] == 25
        assert item["phase"] == "output"
        assert item["excerpt"] == incidents.ENGINE_FAILURE_EXCERPT
        assert io_threads == ["moderation-incident"]
        assert len([m for m in metrics if m[0] == "moderation_execution_failures_total"]) == 1
        assert entry.quarantined and len(owner._entries) == 1 and execution._active == 1
        assert shared.cancelled.is_set() is (cancel_at is not None)
        with pytest.raises(ModerationExecutionError, match="capacity_exhausted"):
            owner.execute(request(), scope())
        assert "PRIVATE" not in json.dumps([item, metrics, messages])
    finally:
        child.returncode = -9
        owner.close()
        outcomes = await asyncio.gather(task, return_exceptions=True)
        async with asyncio.timeout(2):
            while execution._active or (incidents._report_thread and incidents._report_thread.is_alive()):
                await asyncio.sleep(0.005)
        logger.remove(sink)
    assert not owner._entries
    assert underlying_errors == ["invalid_response"]
    if cancel_at is None:
        assert isinstance(outcomes[0], ModerationExecutionError) and outcomes[0].reason == "invalid_response"
    else:
        assert isinstance(outcomes[0], asyncio.CancelledError)
    assert incident_store.list_items()["total"] == 1


async def test_closed_loop_delivery_retires_offload_without_warning(monkeypatch):
    import warnings
    from pathlib import Path

    from tldw_Server_API.app.core.Moderation import async_execution as execution

    entered, release, delivered = threading.Event(), threading.Event(), threading.Event()
    loop = asyncio.new_event_loop()
    schedule = loop.call_soon_threadsafe

    def delivery(*args):
        delivered.set()
        return schedule(*args)

    monkeypatch.setattr(loop, "call_soon_threadsafe", delivery)

    def call():
        entered.set()
        release.wait(2)

    async def start():
        task = asyncio.create_task(execution._run_moderation_offload(call, scope=scope()))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        await asyncio.to_thread(loop.run_until_complete, start())
        loop.close()
        release.set()
        assert await asyncio.to_thread(delivered.wait, 1)
        async with asyncio.timeout(2):
            while execution._active:
                await asyncio.sleep(0.001)
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(Path(execution.__file__).read_text(), execution.__file__, "exec")
    finally:
        release.set()
        if not loop.is_closed():
            loop.close()


@pytest.mark.parametrize("boundary", ["moderation_service", "supervised_policy"])
async def test_offloaded_boundaries_report_in_background_without_holding_offload_slot(
    incident_store, monkeypatch, boundary,
):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import async_execution as execution
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents
    from tldw_Server_API.app.core.Moderation import execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, RegexRuleSnapshot
    from tldw_Server_API.app.core.Moderation.supervised_policy import SupervisedPolicyEngine
    from tldw_Server_API.tests.unit.test_moderation_execution_service import make_policy, make_service

    persist_entered, release_persist = threading.Event(), threading.Event()
    io_threads, metrics = [], []
    persist = incidents._persist_failure

    def blocked_persist(*args, **kwargs):
        io_threads.append(threading.current_thread().name)
        persist_entered.set()
        release_persist.wait(2)
        return persist(*args, **kwargs)

    failing_runner = Mock()
    failing_runner.execute.side_effect = ModerationExecutionError("worker_crashed")
    monkeypatch.setattr(execution_runner, "get_execution_runner", lambda: failing_runner)
    monkeypatch.setattr(incidents, "_persist_failure", blocked_persist)
    monkeypatch.setattr(incidents, "log_counter", lambda name, **kw: metrics.append(name))

    if boundary == "moderation_service":
        service = make_service()
        policy = make_policy()
        call = lambda: service.evaluate_action("secret", policy, "input")
        metadata = FailureMetadata("evaluate", "input", 6)
    else:
        rules = [RegexRuleSnapshot(pattern="secret", flags=0, action="block", phase="input")]
        call = lambda: SupervisedPolicyEngine._execute_supervised_batch("secret", rules, "input")
        metadata = FailureMetadata("supervised_evaluate", "input", 6)

    try:
        with pytest.raises(ModerationExecutionError, match="worker_crashed"):
            await execution.run_moderation_async(call, metadata=metadata)
        assert await asyncio.to_thread(persist_entered.wait, 1)
        assert execution._active == 0
        assert await execution.run_moderation_async(lambda: "ok", metadata=FailureMetadata("evaluate", "input", 2)) == "ok"
        release_persist.set()
        async with asyncio.timeout(2):
            while incidents._report_thread and incidents._report_thread.is_alive():
                await asyncio.sleep(0.005)
        assert io_threads == ["moderation-incident"]
        assert metrics.count("moderation_execution_failures_total") == 1
        assert incident_store.list_items()["total"] == 1
    finally:
        release_persist.set()
        async with asyncio.timeout(2):
            while execution._active or (incidents._report_thread and incidents._report_thread.is_alive()):
                await asyncio.sleep(0.005)


@pytest.mark.parametrize("boundary", ["moderation_service", "supervised_policy"])
def test_direct_sync_boundaries_retain_inline_reporting(incident_store, monkeypatch, boundary):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.exception_types import ModerationExecutionError
    from tldw_Server_API.app.core.Moderation import execution_incidents as incidents
    from tldw_Server_API.app.core.Moderation import execution_runner
    from tldw_Server_API.app.core.Moderation.execution_models import RegexRuleSnapshot
    from tldw_Server_API.app.core.Moderation.supervised_policy import SupervisedPolicyEngine
    from tldw_Server_API.tests.unit.test_moderation_execution_service import make_policy, make_service

    io_threads = []
    persist = incidents._persist_failure

    def record_persist(*args, **kwargs):
        io_threads.append(threading.current_thread().name)
        return persist(*args, **kwargs)

    failing_runner = Mock()
    failing_runner.execute.side_effect = ModerationExecutionError("worker_crashed")
    monkeypatch.setattr(execution_runner, "get_execution_runner", lambda: failing_runner)
    monkeypatch.setattr(incidents, "_persist_failure", record_persist)

    if boundary == "moderation_service":
        with pytest.raises(ModerationExecutionError, match="worker_crashed"):
            make_service().evaluate_action("secret", make_policy(), "input")
    else:
        rules = [RegexRuleSnapshot(pattern="secret", flags=0, action="block", phase="input")]
        with pytest.raises(ModerationExecutionError, match="worker_crashed"):
            SupervisedPolicyEngine._execute_supervised_batch("secret", rules, "input")

    assert io_threads == [threading.current_thread().name]
    assert incident_store.list_items()["total"] == 1
