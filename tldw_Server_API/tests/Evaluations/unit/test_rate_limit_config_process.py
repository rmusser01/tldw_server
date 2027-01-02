"""Lifecycle checks for bounded configuration writers."""

import asyncio
import os
import sqlite3
import sys
from contextlib import closing
from threading import BoundedSemaphore

import pytest

from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_repo import StoredRateLimitConfig
from tldw_Server_API.app.core.Evaluations import rate_limit_config_process as worker
from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

pytestmark = pytest.mark.unit
FREE = StoredRateLimitConfig("free", 1, 2, 3, 4, 5, None)


async def test_children_and_contention(tmp_path):
    path = str(tmp_path / "eval.db")
    UserRateLimiter(path)
    gateway = worker.ConfigWriteGateway(path)
    await gateway.verify_ready()
    results = await asyncio.gather(*(gateway.ensure("7", FREE) for _ in range(3)))
    assert all(x.applied_generation == 1 for x in results)
    with closing(sqlite3.connect(path)) as c:
        c.execute("BEGIN IMMEDIATE")
        task = asyncio.create_task(gateway.write("7", FREE))
        await asyncio.sleep(0)
        assert not task.done()
        with pytest.raises(worker.ConfigProcessError):
            await task
    assert (await gateway.read("7")).reserved_generation == 1


async def test_worker_succeeds_from_non_repo_cwd(tmp_path, monkeypatch):
    path = tmp_path / "eval.db"
    UserRateLimiter(str(path))
    monkeypatch.chdir(tmp_path)
    gateway = worker.ConfigWriteGateway("eval.db")
    ensured = await gateway.ensure("7", FREE)
    assert ensured is not None and ensured.applied_generation == 1
    written = await gateway.write("7", FREE)
    assert written.applied_generation == 2


@pytest.mark.skipif(os.name == "nt", reason="Only runs on POSIX signal handling")
@pytest.mark.parametrize("cancel", [True, False])
async def test_owned_child_ignores_terminate(monkeypatch, cancel):
    started = asyncio.Event()
    release = asyncio.Event()
    children = []
    real = asyncio.create_subprocess_exec

    async def launch(*args, **kw):
        child = await real(
            sys.executable,
            "-c",
            "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('ready',flush=True);time.sleep(30)",
            **kw,
        )
        children.append(child)
        assert await child.stdout.readline() == b"ready\n"
        started.set()
        await release.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(worker, "_slots", BoundedSemaphore(1))
    runner = worker.ConfigProcessRunner(timeout=1)
    task = asyncio.create_task(runner.run("reserve", {}))
    await asyncio.wait_for(started.wait(), 3)
    with pytest.raises(worker.ConfigProcessError):
        await runner.run("reserve", {})
    if cancel:
        task.cancel()
        await asyncio.sleep(0)
    release.set()
    if cancel:
        asyncio.get_running_loop().call_later(0.05, task.cancel)
    with pytest.raises(asyncio.CancelledError if cancel else worker.ConfigProcessError):
        await task
    assert children[0].returncode == -9


async def test_unreaped_fatal(monkeypatch):
    monkeypatch.setattr(worker, "_ready", True)
    exits = []
    monkeypatch.setattr(worker.os, "_exit", exits.append)

    class Stuck:
        returncode = None

        def terminate(self):
            pass

        def kill(self):
            pass

        async def wait(self):
            await asyncio.Event().wait()

    with pytest.raises(worker.ConfigProcessError):
        await worker.ConfigProcessRunner(terminate_timeout=0.01, kill_timeout=0.01)._stop(Stuck())
    assert exits == [70]
    assert not worker.workers_ready()


async def test_malformed_result_is_not_success(monkeypatch):
    real = asyncio.create_subprocess_exec

    async def launch(*args, **kwargs):
        return await real(sys.executable, "-c", "print('private')", **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    with pytest.raises(worker.ConfigProcessError) as err:
        await worker.ConfigProcessRunner().run("reserve", {})
    assert "private" not in str(err.value)


async def test_cancelled_cleanup_escalates(monkeypatch):
    monkeypatch.setattr(worker, "_ready", True)
    exits = []
    monkeypatch.setattr(worker.os, "_exit", exits.append)
    runner = worker.ConfigProcessRunner()

    async def cancelled(launch):
        await launch
        raise asyncio.CancelledError

    async def launched(*args, **kw):
        class Child:
            returncode = 0

            async def communicate(self, data):
                return b"1", None

        return Child()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launched)
    monkeypatch.setattr(runner, "_cleanup", cancelled)
    with pytest.raises(worker.ConfigProcessError):
        await runner.run("reserve", {})
    assert exits == [70]
