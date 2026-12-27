from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.Sandbox.models import WorkspaceVolumeState
from tldw_Server_API.app.core.Sandbox.store import IdempotencyConflict, InMemoryStore
from tldw_Server_API.app.core.Sandbox.workspace_volumes import SandboxWorkspaceVolumeService
from tldw_Server_API.app.core.Workspaces.sandbox_root_provisioning import (
    WORKSPACE_SANDBOX_ROOT_COMMAND,
    WorkspaceSandboxRootProvisionRequestData,
    provision_and_attach_sandbox_root,
)
from tldw_Server_API.app.core.Workspaces.root_binding_service import WorkspaceRootConflictError


@pytest.fixture
def db(tmp_path) -> CharactersRAGDB:
    database = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    database.workspace_store.upsert_workspace("ws-project", "Project Workspace")
    return database


@pytest.fixture
def volume_service() -> SandboxWorkspaceVolumeService:
    return SandboxWorkspaceVolumeService(store=InMemoryStore())


class _ConflictingSandboxVolumeService:
    def provision_workspace_volume(self, **kwargs: object) -> None:
        _ = kwargs
        raise IdempotencyConflict("volume-previous", key="workspace-root:previous")


def test_provision_and_attach_sandbox_root_creates_active_operation_and_project_root(db, volume_service):
    result = provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request=WorkspaceSandboxRootProvisionRequestData(
            display_name="Project root",
            requested_runtime="docker",
        ),
        idempotency_key="root-key",
    )

    assert result.http_status_code == 202
    assert result.operation["status"] == "running"
    assert result.operation["retryable"] is True
    assert result.primary_root is not None
    assert result.primary_root["backend"] == "sandbox_volume"
    assert result.primary_root["sandbox_mount_state"] == "not_configured"
    assert db.workspace_store.get_workspace("ws-project")["workspace_profile"] == "project"
    assert db.workspace_store.list_active_workspace_operations("ws-project")[0]["id"] == result.operation["operation_id"]


def test_provision_and_attach_sandbox_root_retries_return_same_operation(db, volume_service):
    request = WorkspaceSandboxRootProvisionRequestData(
        display_name="Project root",
        requested_runtime="docker",
    )
    first = provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request=request,
        idempotency_key="root-key",
    )
    retry = provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request=request,
        idempotency_key="root-key",
    )

    assert retry.operation["operation_id"] == first.operation["operation_id"]
    assert retry.primary_root["sandbox_mount_state"] == "not_configured"
    volumes = volume_service.store.list_workspace_volumes_for_workspace("ws-project")
    assert len(volumes) == 1
    assert volumes[0].root_id == retry.primary_root["root_id"]


def test_provision_and_attach_sandbox_root_rejects_changed_request_for_same_key(db, volume_service):
    provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request=WorkspaceSandboxRootProvisionRequestData(
            display_name="Project root",
            requested_runtime="docker",
        ),
        idempotency_key="root-key",
    )

    with pytest.raises(ConflictError):
        provision_and_attach_sandbox_root(
            db=db,
            sandbox_volume_service=volume_service,
            workspace_id="ws-project",
            user_id="user-1",
            request=WorkspaceSandboxRootProvisionRequestData(
                display_name="Project root",
                requested_runtime="vz_linux",
            ),
            idempotency_key="root-key",
        )


def test_provision_and_attach_sandbox_root_maps_sandbox_idempotency_conflict(db: CharactersRAGDB) -> None:
    with pytest.raises(ConflictError):
        provision_and_attach_sandbox_root(
            db=db,
            sandbox_volume_service=_ConflictingSandboxVolumeService(),
            workspace_id="ws-project",
            user_id="user-1",
            request=WorkspaceSandboxRootProvisionRequestData(
                display_name="Project root",
                requested_runtime="docker",
            ),
            idempotency_key="root-key",
        )

    operation = db.workspace_store.get_workspace_operation_by_idempotency(
        workspace_id="ws-project",
        user_id="user-1",
        command=WORKSPACE_SANDBOX_ROOT_COMMAND,
        idempotency_key="root-key",
    )
    assert operation is not None
    assert operation["status"] == "conflicted"
    assert operation["diagnostics"]["code"] == "workspace_sandbox_volume_idempotency_conflict"
    assert operation["diagnostics"]["retryable"] is False


def test_provision_and_attach_sandbox_root_parses_string_false_replace_existing(db, volume_service):
    first = provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request=WorkspaceSandboxRootProvisionRequestData(
            display_name="Project root",
            requested_runtime="docker",
        ),
        idempotency_key="root-key",
    )

    with pytest.raises(WorkspaceRootConflictError):
        provision_and_attach_sandbox_root(
            db=db,
            sandbox_volume_service=volume_service,
            workspace_id="ws-project",
            user_id="user-1",
            request={
                "display_name": "Replacement",
                "requested_runtime": "docker",
                "root_id": "replacement",
                "replace_existing": "false",
                "expected_workspace_version": first.primary_root["version"],
            },
            idempotency_key="replacement-key",
        )


def _provision(db, volume_service):
    return provision_and_attach_sandbox_root(
        db=db,
        sandbox_volume_service=volume_service,
        workspace_id="ws-project",
        user_id="user-1",
        request={},
        idempotency_key="root-key",
    )


@pytest.mark.parametrize("state,expected", [("ready", "succeeded"), ("failed", "failed")])
def test_replay_advances_operation_without_reprovision_or_rebind(db, volume_service, monkeypatch, state, expected):
    first = _provision(db, volume_service)
    volume_id = first.primary_root["sandbox_volume_id"]

    def unexpected_call(**kwargs):
        pytest.fail("Replay cannot provision or rebind a volume")

    monkeypatch.setattr(volume_service, "provision_workspace_volume", unexpected_call)
    monkeypatch.setattr(volume_service, "bind_workspace_volume_root", unexpected_call)
    unchanged = _provision(db, volume_service)
    assert unchanged.operation == first.operation
    assert unchanged.primary_root == first.primary_root

    volume_service.store.update_workspace_volume_state(
        volume_id, state=WorkspaceVolumeState(state), mount_path="/workspace/project", diagnostics={}
    )
    replay = _provision(db, volume_service)
    assert replay.http_status_code == 200
    assert replay.operation["operation_id"] == first.operation["operation_id"]
    assert replay.operation["status"] == expected
    assert replay.primary_root["sandbox_volume_id"] == volume_id
    assert replay.primary_root["sandbox_mount_state"] == state
    assert db.workspace_store.list_active_workspace_operations("ws-project") == []


def test_replay_rejects_volume_rebound_to_a_different_root(db, volume_service):
    first = _provision(db, volume_service)
    volume_id = first.primary_root["sandbox_volume_id"]
    volume_service.store.bind_workspace_volume_root(volume_id, root_id="different")
    volume_service.store.update_workspace_volume_state(volume_id, state=WorkspaceVolumeState.ready)
    result = _provision(db, volume_service)
    assert result.operation["status"] == "conflicted"
    assert result.primary_root is None
    assert db.workspace_store.get_workspace_primary_root("ws-project") == first.primary_root
    assert volume_service.store.get_workspace_volume(volume_id).root_id == "different"


def test_initial_volume_failure_is_terminal(db, volume_service, monkeypatch):
    provision = volume_service.provision_workspace_volume

    def failed_volume(**kwargs):
        volume = provision(**kwargs)
        return volume_service.store.update_workspace_volume_state(volume.id, state=WorkspaceVolumeState.failed)

    monkeypatch.setattr(volume_service, "provision_workspace_volume", failed_volume)
    result = _provision(db, volume_service)
    assert result.operation["status"] == "failed"
    assert result.operation["retryable"] is False
    assert db.workspace_store.list_active_workspace_operations("ws-project") == []


def test_replay_recovers_running_receipt_with_existing_failed_diagnostics(db, volume_service):
    first = _provision(db, volume_service)
    volume_service.store.update_workspace_volume_state(
        first.primary_root["sandbox_volume_id"], state=WorkspaceVolumeState.failed,
    )
    # Older receipts could persist a failed volume as a running operation.
    db.workspace_store.update_workspace_operation(
        "ws-project", first.operation["operation_id"],
        status="running", diagnostics={"sandbox_volume_state": "failed", "retryable": True},
    )
    assert _provision(db, volume_service).operation["status"] == "failed"


def test_replay_rolls_back_mount_state_if_operation_update_fails(db, volume_service, monkeypatch):
    first = _provision(db, volume_service)
    volume_service.store.update_workspace_volume_state(
        first.primary_root["sandbox_volume_id"], state=WorkspaceVolumeState.ready,
    )

    def reject_transition(*args, **kwargs):
        raise ConflictError("Concurrent update", entity="workspace_operations", entity_id="receipt")

    monkeypatch.setattr(db.workspace_store, "update_workspace_operation", reject_transition)
    with pytest.raises(ConflictError, match="Concurrent update"):
        _provision(db, volume_service)
    assert db.workspace_store.get_workspace_primary_root("ws-project") == first.primary_root
