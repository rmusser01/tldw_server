"""Regression tests for worker ownership, remote cancellation and publication."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RunStatus, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners.docker_runner import DockerRunner
from tldw_Server_API.app.core.Sandbox.service import SandboxService
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, PostgresStore, SQLiteStore
from tldw_Server_API.tests.sandbox.test_run_claim_heartbeat import (
    _configure_sqlite_store,
    _force_docker_preflight_available,
)

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
pytestmark = pytest.mark.unit


@pytest.fixture(params=["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def pair(request, tmp_path):
    """Use independent clients for both persistent backends."""
    if request.param == "memory":
        store = InMemoryStore()
        return store, store
    if request.param == "sqlite":
        path = str(tmp_path / "sandbox.db")
        return SQLiteStore(path), SQLiteStore(path)
    dsn = request.getfixturevalue("pg_temp_db")["dsn"]
    return PostgresStore(dsn), PostgresStore(dsn)


def test_expired_worker_cannot_renew_or_complete(pair):
    first, other = pair
    first.put_run(
        "alice",
        RunStatus(
            id="expired",
            phase=RunPhase.running,
            runtime=RuntimeType.docker,
            claim_owner="old",
            claim_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        ),
    )
    stale = first.get_run("expired")
    stale.phase = RunPhase.completed
    first.update_run(stale)
    assert other.get_run("expired").phase == RunPhase.running
    assert not first.renew_run_claim("expired", worker_id="old")


def test_late_claim_cannot_overwrite_another_execution(pair):
    first, other = pair
    first.put_run("alice", RunStatus(id="run", phase=RunPhase.queued, runtime=RuntimeType.docker))
    stale = first.try_claim_run("run", worker_id="old")
    assert first.release_run_claim("run", worker_id="old")
    other.try_claim_run("run", worker_id="new")
    other.try_admit_run_start("run", worker_id="new", max_active_runs=1)
    stale.phase = RunPhase.failed
    first.update_run(stale)
    assert other.get_run("run").claim_owner == "new"


@pytest.fixture
def services(monkeypatch, tmp_path):
    _configure_sqlite_store(monkeypatch, tmp_path)
    _force_docker_preflight_available(monkeypatch)
    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "true")
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "false")
    worker, peer = SandboxService(), SandboxService()
    monkeypatch.setattr(worker, "_effective_claim_lease_seconds", lambda: 1)
    monkeypatch.setattr(worker._orch, "store_artifacts", Mock())
    monkeypatch.setattr(worker, "_audit_run_completion", Mock())
    return worker, peer


def run(service, key=None):
    spec = RunSpec(session_id=None, runtime=RuntimeType.docker, base_image="python:3.11", command=["true"])
    return service.start_run_scaffold(
        user_id="alice", spec=spec, spec_version="1.0", idem_key=key, raw_body={"command": ["true"]}
    )


@pytest.mark.parametrize("mode", ["same_host", "remote", "renewal"])
def test_late_result_never_publishes_after_stop(services, monkeypatch, mode):
    worker, peer = services
    launched, stopped, release = Event(), Event(), Event()
    ids = []

    def start(self, run_id, spec, workspace):
        ids.append(run_id)
        launched.set()
        assert release.wait(8)
        return RunStatus(id=run_id, phase=RunPhase.completed, exit_code=0, artifacts={"stale.txt": b"late"})

    def cancel(run_id):
        assert run_id == ids[0]
        stopped.set()
        return True

    monkeypatch.setattr(DockerRunner, "start_run", start)
    monkeypatch.setattr(DockerRunner, "cancel_run", staticmethod(cancel))
    if mode == "remote":
        monkeypatch.setattr(peer, "_backend_host_identity", lambda: "different-host")
    if mode == "renewal":
        monkeypatch.setattr(worker._orch, "renew_run_claim", lambda *args, **kwargs: False)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run, worker)
        try:
            assert launched.wait(5)
            if mode != "renewal":
                confirmed = peer.cancel_run(ids[0])
                assert confirmed is (mode == "same_host")
            assert stopped.wait(3)
        finally:
            release.set()
        result = future.result(timeout=5)
    assert peer.get_run(ids[0]).phase == RunPhase.killed
    assert result.phase == RunPhase.killed
    worker._orch.store_artifacts.assert_not_called()
    worker._audit_run_completion.assert_not_called()


def test_replay_of_queued_run_does_not_submit_another_worker(services, monkeypatch):
    worker, peer = services
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "true")
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", "0")
    submissions = []
    for service in services:
        monkeypatch.setattr(service, "_submit_background_worker", submissions.append)
    original = run(worker, "same-request")
    replay = run(peer, "same-request")
    assert original.id == replay.id
    assert len(submissions) == 1


@pytest.mark.asyncio
async def test_remote_request_is_pending_until_exit(services, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints import sandbox as endpoint
    from tldw_Server_API.app.core.Sandbox import default_service

    worker, peer = services
    monkeypatch.setattr(peer, "_backend_host_identity", lambda: "different-host")
    monkeypatch.setattr(default_service, "sandbox_service", peer)
    monkeypatch.setattr(worker, "_effective_claim_lease_seconds", lambda: 60)
    launched, release = Event(), Event()
    ids = []

    def start(self, run_id, spec, workspace):
        ids.append(run_id)
        launched.set()
        assert release.wait(6)
        return RunStatus(id=run_id, phase=RunPhase.completed, artifacts={"late": b"data"})

    monkeypatch.setattr(DockerRunner, "start_run", start)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run, worker)
        try:
            assert launched.wait(4)
            response = await endpoint.cancel_run(ids[0], current_user=SimpleNamespace(id="alice", is_admin=False))
            assert not response.cancelled
            assert response.message == "cancellation_requested"
            assert peer.get_run(ids[0]).claim_owner == worker._claim_worker_id
        finally:
            release.set()
        assert future.result(timeout=4).phase == RunPhase.killed
    assert not peer.get_run(ids[0]).claim_owner
    worker._orch.store_artifacts.assert_not_called()
    worker._audit_run_completion.assert_not_called()


def test_unconfirmed_stop_retains_capacity_after_renewal_failure(services, monkeypatch):
    worker, peer = services
    attempted = Event()

    def start(self, run_id, spec, workspace):
        assert attempted.wait(4)
        return RunStatus(id=run_id, phase=RunPhase.running, artifacts={"unconfirmed": b"data"})

    def cancel(run_id):
        attempted.set()
        return False

    monkeypatch.setattr(worker._orch, "renew_run_claim", lambda *args, **kwargs: False)
    monkeypatch.setattr(DockerRunner, "start_run", start)
    monkeypatch.setattr(DockerRunner, "cancel_run", staticmethod(cancel))
    result = run(worker)
    held = peer.get_run(result.id)
    assert held.phase in (RunPhase.starting, RunPhase.running)
    assert held.claim_owner == worker._claim_worker_id
    worker._orch.store_artifacts.assert_not_called()
    worker._audit_run_completion.assert_not_called()


def test_expired_worker_report_cannot_fake_confirmed_termination(pair):
    first, other = pair
    first.put_run(
        "alice",
        RunStatus(
            id="expired",
            phase=RunPhase.running,
            runtime=RuntimeType.docker,
            claim_owner="old",
            claim_expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        ),
    )
    stale = first.get_run("expired")
    stale.phase = RunPhase.killed
    stale.message = "runner_finished"
    first.update_run(stale)
    assert other.get_run("expired").phase == RunPhase.running


@pytest.mark.parametrize("mode", ["remote", "renewal"])
def test_exception_after_unconfirmed_stop_is_not_proof_of_exit(services, monkeypatch, mode):
    worker, peer = services
    attempted = Event()
    ids = []

    def start(self, run_id, spec, workspace):
        ids.append(run_id)
        if mode == "remote":
            assert not peer.cancel_run(run_id)
        assert attempted.wait(4)
        raise RuntimeError("lost contact with runtime")

    def cancel(run_id):
        attempted.set()
        return False

    if mode == "renewal":
        monkeypatch.setattr(worker._orch, "renew_run_claim", lambda *args, **kwargs: False)
    else:
        monkeypatch.setattr(peer, "_backend_host_identity", lambda: "other-host")
    monkeypatch.setattr(DockerRunner, "start_run", start)
    monkeypatch.setattr(DockerRunner, "cancel_run", staticmethod(cancel))
    result = run(worker)
    assert attempted.is_set()
    held = peer.get_run(ids[0])
    assert held.phase in (RunPhase.starting, RunPhase.running)
    assert held.phase == result.phase
    assert held.claim_owner == worker._claim_worker_id
    worker._orch.store_artifacts.assert_not_called()
    worker._audit_run_completion.assert_not_called()


def test_lease_expiry_between_heartbeats_confirms_stop_on_runner_exit(services, monkeypatch):
    """If a claim expires before start_run exits without heartbeat renewal failing first, release the slot."""
    worker, peer = services
    monkeypatch.setattr(worker, "_effective_claim_lease_seconds", lambda: 60)
    ids = []

    def start(self, run_id, spec, workspace):
        ids.append(run_id)
        # Expire the claim in durable storage right before start_run returns normally,
        # before any heartbeat tick fires (heartbeat_interval = 10s).
        expired_at = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
        with worker._orch._store._conn() as conn:
            conn.execute(
                "UPDATE sandbox_runs SET claim_expires_at = ? WHERE id = ?",
                (expired_at, run_id),
            )
        return RunStatus(
            id=run_id,
            phase=RunPhase.completed,
            runtime=RuntimeType.docker,
            exit_code=0,
            artifacts={"out.txt": b"should-not-publish"},
        )

    monkeypatch.setattr(DockerRunner, "start_run", start)
    result = run(worker)
    assert result.phase == RunPhase.killed
    assert result.message == "execution_lease_lost"
    assert result.claim_owner is None
    stored = peer.get_run(ids[0])
    assert stored.phase == RunPhase.killed
    assert stored.message == "execution_lease_lost"
    assert stored.claim_owner is None
    worker._orch.store_artifacts.assert_not_called()
    worker._audit_run_completion.assert_not_called()
