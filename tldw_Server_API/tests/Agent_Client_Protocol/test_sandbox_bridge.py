"""Exercise the async bridge with an isolated SandboxService and synthetic runner."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_bridge import SandboxBridge, SandboxProvisionRequest
from tldw_Server_API.app.core.config import clear_config_cache, settings
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RunStatus, RuntimeType, TrustLevel
from tldw_Server_API.app.core.Sandbox.orchestrator import SessionActiveRunsConflict
from tldw_Server_API.app.core.Sandbox.policy import SandboxPolicy
from tldw_Server_API.app.core.Sandbox.runners.docker_runner import DockerRunner
from tldw_Server_API.app.core.Sandbox.runtime_capabilities import RuntimePreflightResult
from tldw_Server_API.app.core.Sandbox.service import SandboxService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def service(tmp_path: Path, monkeypatch):
    """Keep real storage, workspace locks and snapshots local to the test."""
    for name, value in {
        "SANDBOX_STORE_BACKEND": "sqlite",
        "SANDBOX_STORE_DB_PATH": str(tmp_path / "sandbox.db"),
        "SANDBOX_ROOT_DIR": str(tmp_path / "workspaces"),
        "SANDBOX_SNAPSHOT_PATH": str(tmp_path / "snapshots"),
        "SANDBOX_ENABLE_EXECUTION": "1",
        "SANDBOX_BACKGROUND_EXECUTION": "0",
        "ACP_SANDBOX_BASE_IMAGE": "local/synthetic:1",
        "ACP_SANDBOX_RUNTIME": "docker",
    }.items():
        monkeypatch.setenv(name, value)
    clear_config_cache()
    monkeypatch.setitem(settings, "SANDBOX_ROOT_DIR", str(tmp_path / "workspaces"))
    sandbox = SandboxService()
    preflight = RuntimePreflightResult(
        runtime=RuntimeType.docker,
        available=True,
        reasons=[],
        enforcement_ready={"deny_all": True, "allowlist": False},
    )
    monkeypatch.setattr(sandbox, "_collect_runtime_preflights", lambda **kwargs: {RuntimeType.docker: preflight})
    try:
        yield sandbox
    finally:
        sandbox.shutdown()
        clear_config_cache()


@pytest.fixture
def runner(monkeypatch):
    """Replace only runtime dispatch. No process or container should start."""

    def finish(run_id: str, spec: RunSpec, workspace: str) -> RunStatus:
        return RunStatus(id=run_id, phase=RunPhase.completed, exit_code=0)

    synthetic = Mock(side_effect=finish)
    monkeypatch.setattr(DockerRunner, "start_run", synthetic)
    return synthetic


@pytest.fixture
def provision_request():
    return SandboxProvisionRequest(
        user_id=27,
        agent_command=["synthetic-agent", "--stdio"],
        agent_env={"LANG": "C"},
        ttl_sec=12,
        trust_level="trusted",
    )


async def test_session_and_run_use_effective_policy_and_distinct_ids(service, runner, provision_request, tmp_path):
    bridge = SandboxBridge(service)
    first = await bridge.provision(provision_request)
    second = await bridge.provision(provision_request)
    assert len({first.run_id, second.run_id, first.sandbox_session_id, second.sandbox_session_id}) == 4
    session = service.get_session(first.sandbox_session_id)
    assert service.get_session_owner(session.id) == "27"
    assert service.get_run(first.run_id).session_id == session.id
    run_id, spec, workspace = runner.call_args_list[0].args
    assert run_id == first.run_id
    assert spec.session_id == session.id
    assert Path(workspace).is_relative_to(tmp_path)
    assert spec.base_image == session.base_image == "local/synthetic:1"
    assert spec.runtime == session.runtime == RuntimeType.docker
    assert spec.trust_level == session.trust_level == TrustLevel.trusted
    assert spec.timeout_sec == session.timeout_sec == 12
    assert spec.network_policy == session.network_policy == "deny_all"
    assert spec.command == provision_request.agent_command
    assert spec.env == provision_request.agent_env
    await bridge.teardown(first)
    assert service.get_session(first.sandbox_session_id) is None
    assert service.get_session(second.sandbox_session_id) is not None
    await bridge.teardown(second)


async def test_snapshot_and_restore_use_service_results_and_active_run_guard(service, runner, provision_request):
    bridge = SandboxBridge(service)
    handle = await bridge.provision(provision_request)
    sid = handle.sandbox_session_id
    state = Path(runner.call_args.args[2]) / "state.txt"
    state.write_text("original")
    snapshot = await bridge.snapshot(handle)
    snapshot_id = snapshot["snapshot_id"]
    assert snapshot["size_bytes"] > 0
    assert service.get_snapshot_info(sid, snapshot_id)["session_id"] == sid
    state.write_text("changed")
    assert await bridge.restore(handle, snapshot_id) is True
    assert state.read_text() == "original"
    queued = service._orch.enqueue_run(
        user_id=27, spec=runner.call_args.args[1], spec_version="1.0", idem_key=None, body={}
    )
    try:
        with pytest.raises(SessionActiveRunsConflict):
            await bridge.snapshot(handle)
        with pytest.raises(SessionActiveRunsConflict):
            await bridge.restore(handle, snapshot_id)
    finally:
        service.cancel_run(queued.id)
        await bridge.teardown(handle)


async def test_failed_start_destroys_only_partial_session(service, runner, provision_request, monkeypatch):
    bridge = SandboxBridge(service)
    live = await bridge.provision(provision_request)
    start = Mock(side_effect=ValueError("admission denied"))
    monkeypatch.setattr(service, "start_run_scaffold", start)
    with pytest.raises(ValueError, match="admission denied"):
        await bridge.provision(provision_request)
    assert service.get_session(start.call_args.kwargs["spec"].session_id) is None
    assert service.get_session(live.sandbox_session_id) is not None
    await bridge.teardown(live)


async def test_failed_runner_status_is_not_a_provisioned_session(service, runner, provision_request):
    runner.side_effect = RuntimeError("runner failed")
    with pytest.raises(RuntimeError, match="failed"):
        await SandboxBridge(service).provision(provision_request)
    assert service.get_session(runner.call_args.args[1].session_id) is None


async def test_service_operations_never_run_on_the_event_loop(service, runner, provision_request, monkeypatch):
    bridge = SandboxBridge(service)
    threads = {}

    def record(name):
        original = getattr(service, name)

        def call(*args, **kwargs):
            threads[name] = threading.get_ident()
            return original(*args, **kwargs)

        monkeypatch.setattr(service, name, call)

    operations = {"create_session", "start_run_scaffold", "destroy_session", "create_snapshot", "restore_snapshot"}
    for operation in operations:
        record(operation)
    handle = await bridge.provision(provision_request)
    snapshot = await bridge.snapshot(handle)
    await bridge.restore(handle, snapshot["snapshot_id"])
    await bridge.teardown(handle)
    assert set(threads) == operations
    assert threading.get_ident() not in threads.values()


async def test_cancelled_provision_cleans_up_after_the_worker_returns(service, runner, provision_request):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def pause(run_id, spec, workspace):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(timeout=5):
            raise TimeoutError("runner blocked the event loop")
        return RunStatus(id=run_id, phase=RunPhase.completed, exit_code=0)

    runner.side_effect = pause
    task = asyncio.create_task(SandboxBridge(service).provision(provision_request))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
    finally:
        task.cancel()
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert service.get_session(runner.call_args.args[1].session_id) is None


async def test_untrusted_request_obeys_runtime_policy(service, runner, provision_request):
    provision_request.trust_level = "untrusted"
    provision_request.runtime = "docker"
    with pytest.raises(SandboxPolicy.PolicyUnsupported):
        await SandboxBridge(service).provision(provision_request)
    runner.assert_not_called()


async def test_cancel_during_creation_does_not_launch_a_late_run(service, runner, provision_request, monkeypatch):
    loop = asyncio.get_running_loop()
    created = asyncio.Event()
    release = threading.Event()
    sessions = []
    original = service.create_session

    def pause(**kwargs):
        session = original(**kwargs)
        sessions.append(session)
        loop.call_soon_threadsafe(created.set)
        if not release.wait(timeout=5):
            raise TimeoutError("session creation blocked the event loop")
        return session

    monkeypatch.setattr(service, "create_session", pause)
    task = asyncio.create_task(SandboxBridge(service).provision(provision_request))
    try:
        await asyncio.wait_for(created.wait(), timeout=3)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    runner.assert_not_called()
    assert service.get_session(sessions[0].id) is None


async def test_teardown_reports_a_destroy_failure(service, runner, provision_request, monkeypatch):
    bridge = SandboxBridge(service)
    handle = await bridge.provision(provision_request)
    with monkeypatch.context() as m:
        m.setattr(service, "destroy_session", Mock(side_effect=RuntimeError("close failed")))
        with pytest.raises(RuntimeError, match="close failed"):
            await bridge.teardown(handle)
    assert await bridge.teardown(handle) is True


async def test_second_cancellation_during_cleanup_still_drains_destroy(
    service, runner, provision_request, monkeypatch
):
    loop = asyncio.get_running_loop()
    run_entered = asyncio.Event()
    release_run = threading.Event()
    destroy_entered = asyncio.Event()
    release_destroy = threading.Event()
    destroyed = []
    original_destroy = service.destroy_session

    def slow_run(run_id, spec, workspace):
        loop.call_soon_threadsafe(run_entered.set)
        if not release_run.wait(timeout=5):
            raise TimeoutError("runner blocked")
        return RunStatus(id=run_id, phase=RunPhase.completed, exit_code=0)

    def slow_destroy(session_id):
        loop.call_soon_threadsafe(destroy_entered.set)
        if not release_destroy.wait(timeout=5):
            raise TimeoutError("destroy blocked")
        destroyed.append(session_id)
        return original_destroy(session_id)

    runner.side_effect = slow_run
    monkeypatch.setattr(service, "destroy_session", slow_destroy)

    task = asyncio.create_task(SandboxBridge(service).provision(provision_request))
    try:
        await asyncio.wait_for(run_entered.wait(), timeout=3)
        task.cancel()
        release_run.set()
        await asyncio.wait_for(destroy_entered.wait(), timeout=3)
        # Deliver a second cancellation while cleanup is in flight.
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release_run.set()
        release_destroy.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(destroyed) == 1
    assert service.get_session(destroyed[0]) is None
