"""Exercise ACP sandbox lifecycle ownership with no real sandbox, SSH or network."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections import Counter
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client as runner

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
async def lifecycle(monkeypatch):
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    calls = Counter()
    controls = {}
    stalled = []
    entered = asyncio.Event()
    resume = threading.Event()
    gate = SimpleNamespace(block=None, fail=None, probe=False)

    def work(stage):
        calls[stage] += 1
        if gate.probe:
            heartbeat = threading.Event()
            loop.call_soon_threadsafe(heartbeat.set)
            if not heartbeat.wait(0.25):
                stalled.append(stage)
        if stage == gate.block:
            loop.call_soon_threadsafe(entered.set)
            if threading.get_ident() == owner or not resume.wait(5):
                raise RuntimeError("blocked the loop or timed out")
        if stage == gate.fail:
            raise sqlite3.OperationalError("synthetic dependency failure")

    def store(**record):
        controls[record["session_id"]] = record
        work("store")

    def delete(session_id):
        work("delete")
        controls.pop(session_id, None)
        return True

    def load(session_id):
        work("load")
        return controls.get(session_id)

    class Service:
        def create_session(self, **kwargs):
            work("create")
            return SimpleNamespace(id="sandbox")

        def start_run_scaffold(self, **kwargs):
            work("launch")
            return SimpleNamespace(id="run")

        def cancel_run(self, run_id):
            assert run_id == "run"
            work("cancel")

        def destroy_session(self, sandbox_id):
            assert sandbox_id == "sandbox"
            work("destroy")

    class Hub:
        def subscribe_with_buffer(self, run_id):
            assert asyncio.get_running_loop() is loop
            calls["subscribe"] += 1
            return asyncio.Queue()

        def unsubscribe(self, run_id, queue):
            assert asyncio.get_running_loop() is loop
            calls["unsubscribe"] += 1

    class Client:
        def __init__(self, send_bytes):
            assert asyncio.get_running_loop() is loop

        def set_notification_handler(self, handler):
            pass

        def set_request_handler(self, handler):
            pass

        async def start(self):
            if gate.fail == "start":
                raise RuntimeError("stream setup failed")

        async def call(self, method, payload):
            assert asyncio.get_running_loop() is loop
            calls[method] += 1
            if method == gate.block:
                entered.set()
                await asyncio.Future()
            if method == gate.fail:
                raise RuntimeError("RPC failed")
            return SimpleNamespace(result={"sessionId": "acp", "agentCapabilities": {"test": True}})

        async def close(self):
            assert asyncio.get_running_loop() is loop
            calls["closed"] += 1

    manager = runner.ACPSandboxRunnerManager(
        runner.ACPSandboxConfig(
            enabled=True, agent_command="fake", ssh_enabled=True, ssh_port_min=4044, ssh_port_max=4044
        )
    )
    release = manager._release_ssh_port

    async def counted_release(port):
        assert asyncio.get_running_loop() is loop and port == 4044
        calls["release"] += 1
        await release(port)

    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "1")
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "1")
    monkeypatch.setattr(manager, "_validate_runtime_requirements", lambda runtime: work("preflight"))
    monkeypatch.setattr(manager, "_generate_ssh_keypair", lambda: work("keys") or ("private", "public"))
    monkeypatch.setattr(manager, "_port_available", lambda *args: work("port") or True)
    monkeypatch.setattr(manager, "_release_ssh_port", counted_release)
    monkeypatch.setattr(runner, "get_hub", lambda: hub)
    monkeypatch.setattr(runner, "ACPStreamClient", Client)
    hub = Hub()
    service = Service()
    service._orch = SimpleNamespace(
        _store=SimpleNamespace(
            put_acp_session_control=store, get_acp_session_control=load, delete_acp_session_control=delete
        )
    )
    monkeypatch.setattr(runner._sandbox_default, "sandbox_service", service)

    def launch():
        return manager.create_session("/workspace", user_id=17, workspace_id="workspace")

    def check(*, started=True, allocated=True, transport=True):
        assert not manager._sessions and not manager._ssh_ports_in_use and not controls
        assert calls["destroy"] == 1
        assert calls["cancel"] == int(started)
        assert calls["release"] == int(allocated)
        assert calls["closed"] == int(transport)
        assert calls["unsubscribe"] == calls["subscribe"]

    try:
        yield SimpleNamespace(
            manager=manager,
            gate=gate,
            calls=calls,
            entered=entered,
            resume=resume,
            launch=launch,
            check=check,
            stalled=stalled,
            controls=controls,
        )
    finally:
        resume.set()


async def test_heartbeat_during_every_sync_stage_and_preserved_control(lifecycle):
    f = lifecycle
    f.gate.probe = True
    assert await f.launch() == "acp"
    record = f.controls["acp"]
    assert (record["user_id"], record["workspace_id"], record["ssh_port"]) == (17, "workspace", 4044)
    assert record["ssh_private_key"] is None
    assert f.manager.agent_capabilities == {"test": True}
    reader = f.manager._sessions["acp"].reader_task
    await f.manager.close_session("acp")
    assert not await f.manager.verify_session_access("acp", 17)
    assert not f.stalled
    assert reader.done()
    f.check()


@pytest.mark.parametrize("stage", ["create", "keys", "port", "launch", "initialize", "session/new", "store"])
async def test_cancellation_drains_inflight_acquisition_and_compensates_once(lifecycle, stage):
    f = lifecycle
    f.gate.block = stage
    task = asyncio.create_task(f.launch())
    await asyncio.wait_for(f.entered.wait(), 3)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    f.resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    f.check(
        started=stage not in ("create", "keys", "port"),
        allocated=stage not in ("create", "keys", "port"),
        transport=stage in ("initialize", "session/new", "store"),
    )


@pytest.mark.parametrize("stage", ["keys", "launch", "start", "initialize", "session/new", "store"])
async def test_failure_at_each_stage_unwinds_only_acquired_resources(lifecycle, stage):
    f = lifecycle
    f.gate.fail = stage
    with pytest.raises((RuntimeError, sqlite3.OperationalError, runner.ACPResponseError)):
        await f.launch()
    f.check(
        started=stage not in ("keys", "launch"), allocated=stage != "keys", transport=stage not in ("keys", "launch")
    )


@pytest.mark.parametrize("stage", ["cancel", "destroy", "delete"])
async def test_concurrent_close_survives_caller_cancellation(lifecycle, stage):
    f = lifecycle
    session = await f.launch()
    f.gate.block = stage
    closing = asyncio.create_task(f.manager.close_session(session))
    await asyncio.wait_for(f.entered.wait(), 3)
    duplicate = asyncio.create_task(f.manager.close_session(session))
    closing.cancel()
    await asyncio.sleep(0)
    closing.cancel()
    f.resume.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await duplicate
    f.check()
    assert f.calls["delete"] == 1


async def test_shutdown_during_launch_cannot_leave_a_late_session(lifecycle):
    f = lifecycle
    f.gate.block = "launch"
    opening = asyncio.create_task(f.launch())
    await asyncio.wait_for(f.entered.wait(), 3)
    shutdown = asyncio.create_task(f.manager.shutdown())
    await asyncio.sleep(0)
    f.resume.set()
    await shutdown
    await asyncio.gather(opening, return_exceptions=True)
    assert not f.calls["subscribe"]
    f.check(transport=False)


async def test_blocked_workers_retain_slots_and_queued_cancellation_never_submits(lifecycle):
    f = lifecycle
    f.gate.block = "create"
    tasks = [asyncio.create_task(f.launch()) for _ in range(4)]

    async def wait_for_workers():
        while f.calls["create"] < 4:
            await asyncio.sleep(0.001)

    try:
        await asyncio.wait_for(wait_for_workers(), 3)
        tasks[0].cancel()
        await asyncio.sleep(0)
        tasks.append(asyncio.create_task(f.launch()))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        for task in tasks:
            task.cancel()
        f.resume.set()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

    assert all(isinstance(result, asyncio.CancelledError) for result in outcomes)
    assert f.calls["preflight"] == f.calls["create"] == f.calls["destroy"] == 4
    assert not f.calls["keys"]


async def test_backend_cancel_failure_does_not_strand_other_resources(lifecycle):
    f = lifecycle
    session = await f.launch()
    f.gate.fail = "cancel"
    await f.manager.close_session(session)
    f.check()


@pytest.mark.parametrize("stage", ["initialize", "store"])
async def test_cancelled_restore_preserves_existing_run_without_publishing_transport(lifecycle, stage):
    f = lifecycle
    f.controls["acp"] = {"id": "acp", "user_id": 17, "sandbox_session_id": "sandbox", "run_id": "run", "ssh_port": 4044}
    f.gate.block = stage
    restore = asyncio.create_task(f.manager._get_session("acp"))
    await asyncio.wait_for(f.entered.wait(), 3)
    restore.cancel()
    f.resume.set()
    with pytest.raises(asyncio.CancelledError):
        await restore
    assert not f.manager._sessions and not f.manager._ssh_ports_in_use
    assert not f.manager.agent_capabilities
    assert f.controls["acp"]["run_id"] == "run"
    assert not f.calls["destroy"] and not f.calls["cancel"]
    assert f.calls["closed"] == f.calls["unsubscribe"] == 1
