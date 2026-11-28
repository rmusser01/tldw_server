"""Real children exercise bounded worker ownership, not thread cancellation."""

import asyncio
import os
import sqlite3
import subprocess
import sys
import time
from threading import Event

import pytest

from tldw_Server_API.app.core.Evaluations import rate_limit_config_process as workers

pytestmark = pytest.mark.unit


def child_factory(script, children):
    """Replace only the child program; retain production supervision."""

    def start(*args, **kwargs):
        proc = subprocess.Popen([sys.executable, "-c", script], **kwargs)
        children.append(proc)
        return proc

    return start


async def wait_file(path):
    """Wait for a child-owned barrier with a bounded failure deadline."""
    async with asyncio.timeout(5):
        while not path.exists():
            await asyncio.sleep(0.01)


async def test_success_requires_confirmed_reap():
    children = []
    runner = workers.ConfigProcessRunner(process_factory=child_factory('print(\'{"ok":true,"value":7}\')', children))
    assert await runner.run("read", {}) == 7
    assert children[0].returncode == 0


async def test_child_failure_is_sanitized():
    runner = workers.ConfigProcessRunner(
        process_factory=child_factory('raise RuntimeError("private-config-secret")', [])
    )
    with pytest.raises(workers.ConfigProcessError) as caught:
        await runner.run("read", {})
    assert "private-config-secret" not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_timeout_terminates_reaps_and_cannot_commit_late(tmp_path):
    path = tmp_path / "write.db"
    ready = tmp_path / "ready"
    script = """
import os, sqlite3, time, pathlib
c = sqlite3.connect(os.environ['TASK12_DB'])
c.execute('CREATE TABLE result(value INTEGER)')
c.commit()
c.execute('INSERT INTO result VALUES(1)')
pathlib.Path(os.environ['TASK12_BARRIER']).touch()
time.sleep(30)
c.commit()
"""
    children = []

    def start(*args, **kwargs):
        kwargs["env"] = {**os.environ, "TASK12_DB": str(path), "TASK12_BARRIER": str(ready)}
        return child_factory(script, children)(*args, **kwargs)

    runner = workers.ConfigProcessRunner(
        timeout=0.5,
        terminate_timeout=0.2,
        kill_timeout=0.2,
        process_factory=start,
    )
    task = asyncio.create_task(runner.run("apply", {}))
    await wait_file(ready)
    ticks = 0
    while not task.done():
        ticks += 1
        await asyncio.sleep(0.01)
    with pytest.raises(workers.ConfigProcessError):
        await task
    assert ticks > 3
    assert children[0].returncode is not None
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM result").fetchone()[0] == 0


async def test_repeated_cancellation_kills_ignored_terminate_before_propagating(tmp_path):
    ready = tmp_path / "ready"
    script = (
        "import signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        f"pathlib.Path({str(ready)!r}).touch();time.sleep(30)"
    )
    children = []
    runner = workers.ConfigProcessRunner(
        terminate_timeout=0.2,
        kill_timeout=0.5,
        process_factory=child_factory(script, children),
    )
    task = asyncio.create_task(runner.run("reserve", {}))
    await wait_file(ready)
    task.cancel()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert children[0].returncode == -9


async def test_unconfirmed_reap_removes_readiness_and_invokes_fatal(tmp_path, monkeypatch):
    ready = tmp_path / "ready"
    script = f"import pathlib,time;pathlib.Path({str(ready)!r}).touch();time.sleep(30)"
    children = []
    calls = []

    class Unconfirmed:
        """An actual child whose exit cannot be confirmed by the supervisor."""

        def __init__(self, proc):
            self.proc = proc

        def poll(self):
            self.proc.poll()
            return None

        def terminate(self):
            self.proc.terminate()

        def kill(self):
            self.proc.kill()

    def start(*args, **kwargs):
        return Unconfirmed(child_factory(script, children)(*args, **kwargs))

    monkeypatch.setattr(workers, "_UNREAPED_WORKER", Event())
    runner = workers.ConfigProcessRunner(
        timeout=0.3,
        terminate_timeout=0.1,
        kill_timeout=0.1,
        process_factory=start,
        fatal_callback=lambda: calls.append(workers.workers_ready()),
    )
    started = time.monotonic()
    try:
        with pytest.raises(workers.ConfigWorkerUnreaped):
            await runner.run("reserve", {})
        assert calls == [False]
        assert not workers.workers_ready()
        assert time.monotonic() - started < 3
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=3)


def test_production_fatal_callback_exits_without_logging_payload(monkeypatch):
    codes = []
    monkeypatch.setattr(workers.os, "_exit", codes.append)
    workers.fatal_worker_exit()
    assert codes == [70]


_BARRIER_WORKER = """
import json, os, pathlib, signal, sqlite3, sys, time
from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import run_config_operation
request = json.load(sys.stdin)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
original = sqlite3.connect
class BarrierConnection(sqlite3.Connection):
    def execute(self, sql, *args, **kwargs):
        phase = os.environ['TASK12_PHASE']
        blocked = (phase == 'reserve' and sql == 'BEGIN IMMEDIATE') or (
            phase == 'apply' and 'SET applied_generation=?' in sql) or (
            phase == 'read' and sql == 'BEGIN')
        if blocked:
            pathlib.Path(os.environ['TASK12_BARRIER']).touch()
            time.sleep(30)
        return super().execute(sql, *args, **kwargs)
def connect(*args, **kwargs):
    return original(*args, **kwargs, factory=BarrierConnection)
sqlite3.connect = connect
value = run_config_operation(request['operation'], request['payload'])
json.dump({'ok': True, 'value': value}, sys.stdout)
"""


@pytest.mark.parametrize("phase", ["reserve", "apply", "read"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_real_repository_child_cannot_commit_after_timeout_or_cancel(tmp_path, phase, cancel):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import RateLimitConfig, UserTier
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    repo = RateLimitConfigRepository(path)
    ready = tmp_path / "barrier"
    children = []
    token = repo.reserve("user", ()) if phase == "apply" else None

    def start(*args, **kwargs):
        kwargs["env"] = {**os.environ, "TASK12_PHASE": phase, "TASK12_BARRIER": str(ready)}
        return child_factory(_BARRIER_WORKER, children)(*args, **kwargs)

    gateway = workers.ConfigWriteGateway(
        path,
        evict=lambda _uid: None,
        runner=workers.ConfigProcessRunner(
            timeout=0.6,
            terminate_timeout=0.1,
            kill_timeout=0.5,
            process_factory=start,
        ),
    )
    if phase == "apply":
        operation = gateway.apply(token, intent="tier", config=RateLimitConfig.for_tier(UserTier.PREMIUM))
    elif phase == "reserve":
        operation = gateway.reserve("user", ())
    else:
        operation = gateway.read("user")
    task = asyncio.create_task(operation)
    await wait_file(ready)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(workers.ConfigProcessError):
            await task
    assert children[0].returncode == -9
    # A new writer can commit immediately after return: no lingering lock/writer.
    later = repo.reserve("user", ())
    repo.apply(later, intent="tier", config=RateLimitConfig.for_tier(UserTier.FREE))
    state = repo.read("user")
    assert state.config.tier is UserTier.FREE
    assert state.applied_generation == (2 if phase == "apply" else 1)


async def test_actual_sqlite_busy_wait_is_finite_and_does_not_publish_config(tmp_path):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    gateway = workers.ConfigWriteGateway(path, evict=lambda _uid: None)
    with sqlite3.connect(path) as lock:
        lock.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        task = asyncio.create_task(gateway.reserve("user", ()))
        ticks = 0
        while not task.done():
            ticks += 1
            await asyncio.sleep(0.01)
        with pytest.raises(workers.ConfigProcessError):
            await task
        assert ticks > 3
        assert time.monotonic() - started < 2
    state = RateLimitConfigRepository(path).read("user")
    assert state.config is None
    assert state.reserved_generation == 0


async def test_signal_errors_still_require_fatal_handling_if_child_is_not_reaped(monkeypatch):
    children = []
    calls = []

    class SignalFailure:
        def __init__(self, child):
            self.child = child

        def poll(self):
            return self.child.poll()

        def terminate(self):
            raise OSError("private signal failure")

        def kill(self):
            raise OSError("private signal failure")

    def start(*args, **kwargs):
        return SignalFailure(child_factory("import time;time.sleep(30)", children)(*args, **kwargs))

    monkeypatch.setattr(workers, "_UNREAPED_WORKER", Event())
    runner = workers.ConfigProcessRunner(
        timeout=0.1,
        terminate_timeout=0.1,
        kill_timeout=0.1,
        process_factory=start,
        fatal_callback=lambda: calls.append(workers.workers_ready()),
    )
    try:
        with pytest.raises(workers.ConfigWorkerUnreaped):
            await runner.run("reserve", {})
        assert calls == [False]
        assert workers.workers_ready() is False
    finally:
        for child in children:
            child.kill()
            child.wait(timeout=3)


async def test_gateway_uses_two_distinct_reaped_children_then_evicts(tmp_path):
    import json

    from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
        EvaluationLimitChange,
        RateLimitConfig,
        StaleConfigWriteError,
        UserTier,
    )
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    children = []
    operations = []
    evictions = []

    def start(*args, **kwargs):
        request = kwargs["stdin"]
        operations.append(json.load(request)["operation"])
        request.seek(0)
        child = subprocess.Popen(*args, **kwargs)
        children.append(child)
        return child

    def evict(user_id):
        evictions.append((user_id, tuple(child.returncode for child in children)))

    gateway = workers.ConfigWriteGateway(path, evict=evict, runner=workers.ConfigProcessRunner(process_factory=start))
    result = await gateway.write(
        "user",
        intent="limits",
        config=RateLimitConfig.for_tier(UserTier.FREE),
        changes=(
            EvaluationLimitChange(field="burst_size", value=3),
            EvaluationLimitChange(field="burst_size", value=1),
        ),
    )
    assert result.config.burst_size == 1
    assert operations == ["reserve", "apply"]
    assert children[0].pid != children[1].pid
    assert evictions == [("user", (0, 0))]
    old = await gateway.reserve("user", ())
    await gateway.reserve("user", ())
    with pytest.raises(StaleConfigWriteError):
        await gateway.apply(old, intent="tier", config=RateLimitConfig.for_tier(UserTier.PREMIUM))
    assert len(evictions) == 1


async def test_gateway_readiness_verification_is_readonly(tmp_path):
    path = tmp_path / "absent.db"
    gateway = workers.ConfigWriteGateway(str(path), evict=lambda _uid: None)
    assert not path.exists()
    with pytest.raises(workers.ConfigProcessError):
        await gateway.verify_ready()
    assert not path.exists()
