"""Provision Sandbox-owned durable roots and attach them to Project Workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.Sandbox.store import IdempotencyConflict
from tldw_Server_API.app.core.Sandbox.workspace_volumes import SandboxWorkspaceVolumeService
from tldw_Server_API.app.core.Workspaces.operations import (
    WORKSPACE_OPERATION_ACTIVE_STATUSES,
    fingerprint_workspace_command,
    workspace_operation_response_payload,
)
from tldw_Server_API.app.core.Workspaces.root_binding_service import (
    WorkspaceRootAttachRequest,
    WorkspaceRootServiceError,
    attach_primary_workspace_root,
)

WORKSPACE_SANDBOX_ROOT_COMMAND = "provision_sandbox_root"


@dataclass(frozen=True)
class WorkspaceSandboxRootProvisionRequestData:
    display_name: str | None = None
    requested_runtime: str | None = None
    root_id: str | None = None
    replace_existing: bool = False
    expected_workspace_version: int | None = None


@dataclass(frozen=True)
class WorkspaceSandboxRootProvisionResult:
    workspace_id: str
    workspace_profile: str
    operation: dict[str, Any]
    primary_root: dict[str, Any] | None
    http_status_code: int


def provision_and_attach_sandbox_root(
    *,
    db: CharactersRAGDB,
    sandbox_volume_service: SandboxWorkspaceVolumeService,
    workspace_id: str,
    user_id: str,
    request: WorkspaceSandboxRootProvisionRequestData | Mapping[str, Any] | Any,
    idempotency_key: str,
) -> WorkspaceSandboxRootProvisionResult:
    """Provision a Sandbox-owned Workspace volume and attach it as the primary project root."""
    request_data = _coerce_request_data(request)
    workspace_key = str(workspace_id or "").strip()
    user_key = str(user_id or "").strip()
    key = str(idempotency_key or "").strip()
    if not workspace_key or not user_key or not key:
        raise InputError("workspace_id, user_id, and idempotency_key are required.")  # noqa: TRY003

    fingerprint = fingerprint_workspace_command(
        {
            "workspace_id": workspace_key,
            "user_id": user_key,
            "display_name": request_data.display_name,
            "requested_runtime": request_data.requested_runtime,
            "root_id": request_data.root_id,
            "replace_existing": request_data.replace_existing,
            "expected_workspace_version": request_data.expected_workspace_version,
        }
    )
    operation = db.workspace_store.create_workspace_operation(
        workspace_id=workspace_key,
        user_id=user_key,
        command=WORKSPACE_SANDBOX_ROOT_COMMAND,
        idempotency_key=key,
        request_fingerprint=fingerprint,
        linked_idempotency_key=f"sandbox-volume:{key}",
        status="running",
        diagnostics={"message": "Sandbox project root provisioning is active.", "retryable": True},
    )
    if operation.get("request_fingerprint") != fingerprint:
        raise ConflictError(
            "Workspace operation idempotency key was reused with a different request.",
            entity="workspace_operations",
            entity_id=str(operation.get("id") or ""),
        )
    if operation["result_ref"].get("sandbox_volume_id") or operation["status"] == "succeeded":
        operation, root = reconcile_sandbox_root_operation(
            db=db, sandbox_volume_service=sandbox_volume_service, operation=operation,
        )
        return _result(
            db=db,
            workspace_id=workspace_key,
            operation=operation,
            primary_root=root,
        )

    try:
        volume = sandbox_volume_service.provision_workspace_volume(
            workspace_id=workspace_key,
            user_id=user_key,
            display_name=request_data.display_name,
            idempotency_key=f"workspace-root:{operation['id']}",
            requested_runtime=request_data.requested_runtime,
        )
        primary_root = attach_primary_workspace_root(
            db=db,
            workspace_id=workspace_key,
            user_id=user_key,
            request=WorkspaceRootAttachRequest(
                backend="sandbox_volume",
                root_id=request_data.root_id,
                sandbox_volume_id=volume.id,
                display_name=request_data.display_name or volume.display_name,
                replace_existing=request_data.replace_existing,
                expected_workspace_version=request_data.expected_workspace_version,
                strict_sandbox_validation=False,
            ),
            sandbox_resolver=sandbox_volume_service,
        )
        sandbox_volume_service.bind_workspace_volume_root(
            sandbox_volume_id=volume.id,
            workspace_id=workspace_key,
            root_id=str(primary_root.get("root_id") or ""),
        )
    except WorkspaceRootServiceError as exc:
        logger.warning(
            "Workspace sandbox root attachment failed for workspace {}: {}",
            workspace_key,
            exc,
        )
        db.workspace_store.update_workspace_operation(
            workspace_key,
            str(operation["id"]),
            status="failed",
            diagnostics={
                "message": "Attachment provisioning failed.",
                "code": exc.code,
                "retryable": True,
            },
        )
        raise
    except IdempotencyConflict as exc:
        logger.warning(
            "Workspace sandbox root idempotency conflict for workspace {} and key {}",
            workspace_key,
            exc.key,
        )
        db.workspace_store.update_workspace_operation(
            workspace_key,
            str(operation["id"]),
            status="conflicted",
            diagnostics={
                "message": "Sandbox project root provisioning conflicted with a prior request.",
                "code": "workspace_sandbox_volume_idempotency_conflict",
                "retryable": False,
            },
        )
        raise ConflictError(
            "Sandbox project root provisioning idempotency key was reused with a different request.",
            entity="workspace_sandbox_volume",
            entity_id=exc.original_id,
        ) from exc
    except (ConflictError, InputError, CharactersRAGDBError):
        raise

    status, diagnostics = _volume_progress(volume.state.value, volume.diagnostics.get("reason_code"))
    operation = db.workspace_store.update_workspace_operation(
        workspace_key,
        str(operation["id"]),
        status=status,
        result_ref={"root_id": primary_root.get("root_id"), "sandbox_volume_id": volume.id},
        diagnostics=diagnostics,
    )
    return _result(
        db=db,
        workspace_id=workspace_key,
        operation=operation,
        primary_root=primary_root,
    )


def _volume_progress(state: str, reason_code: object) -> tuple[str, dict[str, Any]]:
    """Use the same operation semantics on first attachment, poll and replay."""
    if state == "ready":
        return "succeeded", {"message": "Sandbox project root is ready.", "retryable": False}
    failed = state in {"failed", "cleanup_pending"}
    return ("failed" if failed else "running"), {
        "message": (
            "Sandbox project root provisioning failed."
            if failed else "Sandbox project root is attached but the durable runtime mount is not ready."
        ),
        "sandbox_volume_state": state,
        "reason_code": reason_code,
        "retryable": not failed,
    }


def reconcile_sandbox_root_operation(
    *,
    db: CharactersRAGDB,
    sandbox_volume_service: SandboxWorkspaceVolumeService,
    operation: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Refresh a pending receipt without provisioning, rebinding or returning a replacement root."""
    ref = operation["result_ref"]
    volume_id = ref.get("sandbox_volume_id")
    if not volume_id:
        return operation, None

    workspace_id = operation["workspace_id"]
    store = db.workspace_store
    binding = None
    if operation["status"] in WORKSPACE_OPERATION_ACTIVE_STATUSES:
        binding = sandbox_volume_service.validate_workspace_volume(
            workspace_id=workspace_id, user_id=operation["user_id"], sandbox_volume_id=volume_id,
        )

    # Recheck the primary and the receipt after the external read. Commit the
    # mount state and the operation transition together.
    with db.transaction():
        current = store.get_workspace_operation(workspace_id, operation["id"])
        if current is None or current["result_ref"] != ref:
            raise ConflictError(
                "Workspace operation changed while checking the sandbox root.",
                entity="workspace_operations",
                entity_id=operation["id"],
            )
        root = store.get_workspace_primary_root(workspace_id)
        if (
            root is None
            or root["backend"] != "sandbox_volume"
            or root["root_id"] != ref.get("root_id")
            or root["sandbox_volume_id"] != volume_id
            or current["status"] == "conflicted"
        ):
            root = None
        if binding is None or current["status"] not in WORKSPACE_OPERATION_ACTIVE_STATUSES:
            return current, root
        if (
            root is None
            or binding.sandbox_volume_id != volume_id
            or (binding.root_id is not None and binding.root_id != root["root_id"])
            or binding.reason_code == "workspace_sandbox_volume_owner_mismatch"
        ):
            return store.update_workspace_operation(
                workspace_id,
                current["id"],
                status="conflicted",
                diagnostics={
                    "message": "The sandbox volume no longer matches the primary project root.",
                    "code": "workspace_sandbox_root_mismatch",
                    "retryable": False,
                },
            ), None

        if root["sandbox_mount_state"] != binding.state:
            root = store.update_workspace_project_root_state(
                workspace_id, root["root_id"], {"sandbox_mount_state": binding.state}, root["version"],
            )
        status, diagnostics = _volume_progress(binding.state, binding.reason_code)
        if current["status"] != status or current["diagnostics"].get("sandbox_volume_state") != binding.state:
            current = store.update_workspace_operation(
                workspace_id, current["id"], status=status, diagnostics=diagnostics,
            )
        return current, root


def _coerce_request_data(
    request: WorkspaceSandboxRootProvisionRequestData | Mapping[str, Any] | Any,
) -> WorkspaceSandboxRootProvisionRequestData:
    if isinstance(request, WorkspaceSandboxRootProvisionRequestData):
        return request
    if hasattr(request, "model_dump"):
        return _coerce_request_data(request.model_dump())
    if isinstance(request, Mapping):
        return WorkspaceSandboxRootProvisionRequestData(
            display_name=request.get("display_name"),
            requested_runtime=request.get("requested_runtime"),
            root_id=request.get("root_id"),
            replace_existing=_parse_replace_existing(request.get("replace_existing")),
            expected_workspace_version=request.get("expected_workspace_version"),
        )
    return WorkspaceSandboxRootProvisionRequestData(
        display_name=getattr(request, "display_name", None),
        requested_runtime=getattr(request, "requested_runtime", None),
        root_id=getattr(request, "root_id", None),
        replace_existing=_parse_replace_existing(getattr(request, "replace_existing", False)),
        expected_workspace_version=getattr(request, "expected_workspace_version", None),
    )


def _parse_replace_existing(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value > 0
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off", ""}:
        return False
    return False


def _result(
    *,
    db: CharactersRAGDB,
    workspace_id: str,
    operation: Mapping[str, Any],
    primary_root: dict[str, Any] | None,
) -> WorkspaceSandboxRootProvisionResult:
    workspace = db.workspace_store.get_workspace(workspace_id) or {}
    return WorkspaceSandboxRootProvisionResult(
        workspace_id=workspace_id,
        workspace_profile=str(workspace.get("workspace_profile") or "research"),
        operation=workspace_operation_response_payload(operation),
        primary_root=primary_root,
        http_status_code=202 if operation["status"] in WORKSPACE_OPERATION_ACTIVE_STATUSES else 200,
    )
