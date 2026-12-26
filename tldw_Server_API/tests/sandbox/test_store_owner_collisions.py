"""Owner collisions must never replace persisted sandbox jobs or sessions."""

import pytest

from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, SQLiteStore

pytestmark = pytest.mark.unit


@pytest.fixture(params=["memory", "sqlite", pytest.param("pg", marks=pytest.mark.postgres)])
def store(request, tmp_path):
    """Run the same isolation contract on transient and persisted storage."""
    if request.param == "pg":
        from tldw_Server_API.app.core.Sandbox.store import PostgresStore

        return PostgresStore(dsn=request.getfixturevalue("pg_temp_db")["dsn"])
    return InMemoryStore() if request.param == "memory" else SQLiteStore(str(tmp_path / "runs.db"))


def test_run_owner_immutable(store):
    """Same-owner retries are allowed, while a different account cannot overwrite the run."""
    store.put_run("one", RunStatus(id="r", phase=RunPhase.queued))
    store.put_run("one", RunStatus(id="r", phase=RunPhase.running))
    with pytest.raises(PermissionError):
        store.put_run("two", RunStatus(id="r", phase=RunPhase.failed))
    assert store.get_run_owner("r") == "one"
    assert store.get_run("r").phase == RunPhase.running


def test_session_owner_immutable(store):
    """A session upsert must not transfer ownership."""
    args = {
        "session_id": "s",
        "runtime": None,
        "base_image": None,
        "cpu_limit": None,
        "memory_mb": None,
        "timeout_sec": None,
        "network_policy": None,
        "env": None,
        "labels": None,
        "trust_level": None,
        "expires_at_iso": None,
        "workspace_path": None,
    }
    store.put_session("one", **args)
    store.put_session("one", **args)
    with pytest.raises(PermissionError):
        store.put_session("two", **args)
    assert store.get_session_owner("s") == "one"


def test_queue_cannot_reassign_run(store):
    """Queue recovery may only persist the recorded run owner."""
    store.put_run("one", RunStatus(id="r", phase=RunPhase.queued))
    store.enqueue_run("r", "one")
    with pytest.raises(PermissionError):
        store.enqueue_run("r", "two", priority=10)
    assert store.dequeue_run("worker")["user_id"] == "one"
    assert store.dequeue_run("worker") is None


def test_acp_control_owner_immutable(store):
    """A colliding control ID cannot be reassigned to a different principal."""
    args = {"session_id": "control", "sandbox_session_id": None, "run_id": None}
    store.put_acp_session_control(user_id="one", **args)
    with pytest.raises(PermissionError):
        store.put_acp_session_control(user_id="two", **args)
    assert store.get_acp_session_control("control")["user_id"] == "one"


def test_volume_owner_immutable(store):
    """Worker retries must retain both account and workspace."""
    from tldw_Server_API.app.core.Sandbox.models import WorkspaceVolume, WorkspaceVolumeState

    store.put_workspace_volume(WorkspaceVolume("v", "w", "one", WorkspaceVolumeState.ready))
    for workspace, owner in (("w", "two"), ("other", "one")):
        with pytest.raises(PermissionError):
            store.put_workspace_volume(WorkspaceVolume("v", workspace, owner, WorkspaceVolumeState.ready))
    assert store.get_workspace_volume("v").user_id == "one"
