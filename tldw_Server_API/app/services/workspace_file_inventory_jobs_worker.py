from __future__ import annotations

import asyncio
import contextlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env as _jobs_manager
from tldw_Server_API.app.core.Workspaces.file_inventory_ignore import resolve_inventory_ignore_policy
from tldw_Server_API.app.core.Workspaces.file_inventory_jobs import (
    WORKSPACE_FILE_INVENTORY_JOB_TYPE,
    WORKSPACE_JOBS_DOMAIN,
    workspace_file_inventory_jobs_queue,
)
from tldw_Server_API.app.core.Workspaces.file_inventory_models import normalize_inventory_counts
from tldw_Server_API.app.core.Workspaces.file_inventory_scanner import (
    InventoryScanBounds,
    scan_workspace_file_inventory,
)
from tldw_Server_API.app.core.Workspaces.root_binding_service import SandboxInventoryMountResolver


class WorkspaceFileInventoryJobError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        failure_code: str = "workspace_file_inventory_job_failed",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failure_code = failure_code


@owns_chacha_checkouts
async def handle_workspace_file_inventory_job(
    job: dict[str, Any],
    *,
    db: Any | None = None,
    allowed_roots: Sequence[Path | str] | None = None,
    sandbox_mount_resolver: SandboxInventoryMountResolver | None = None,
) -> dict[str, Any]:
    payload = _validate_job_payload(job)
    worker_db = db
    loaded_db = False
    if worker_db is None:
        worker_db = await _get_database_for_job(job)
        loaded_db = True
    try:
        return await asyncio.to_thread(
            _handle_workspace_file_inventory_job_sync,
            payload,
            worker_db,
            allowed_roots,
            sandbox_mount_resolver,
            job,
        )
    except ConflictError:
        # A replaced root can cascade-delete the scan. A newer acquisition
        # also owns its own failure transition. Neither may be updated here.
        return {
            "scan_id": payload["scan_id"],
            "state": "failed",
            "counts": normalize_inventory_counts({}),
            "diagnostics": [
                {"code": "inventory_scan_superseded", "message": "The inventory scan is no longer current."}
            ],
            "items_written": 0,
        }
    finally:
        if loaded_db:
            _close_worker_database(worker_db)


def _handle_workspace_file_inventory_job_sync(
    payload: dict[str, Any],
    db: Any,
    allowed_roots: Sequence[Path | str] | None,
    sandbox_mount_resolver: SandboxInventoryMountResolver | None,
    job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    workspace_id = str(payload["workspace_id"])
    root_id = str(payload["root_id"])
    scan_id = str(payload["scan_id"])
    root_version = int(payload["root_version"])
    policy_fingerprint = str(payload["ignore_policy_fingerprint"])

    store = db.workspace_store
    claimed = store.mark_workspace_file_inventory_scanning(scan_id, payload=payload, job=job)
    if claimed["state"] != "scanning":
        return _inventory_result(claimed, items_written=0)

    def failed(code: str, message: str) -> dict[str, Any]:
        completed = store.complete_workspace_file_inventory_scan(
            scan_id, "failed", {}, [{"code": code, "message": message}], expected_version=claimed["version"]
        )
        return _inventory_result(completed, items_written=0)

    try:
        root = store.get_workspace_primary_root(workspace_id)
        if root is None or root["root_id"] != root_id or root["version"] != root_version:
            return failed("root_version_mismatch", "Workspace project root changed before scan started.")
        resolution, policy = resolve_inventory_ignore_policy(
            root=root, allowed_roots=allowed_roots, sandbox_mount_resolver=sandbox_mount_resolver
        )
        if not resolution.ok or resolution.local_path is None:
            return failed(
                resolution.failure_code or "workspace_project_root_unavailable",
                resolution.message or "Workspace project root is unavailable.",
            )
        if policy.fingerprint != policy_fingerprint:
            return failed("ignore_policy_fingerprint_mismatch", "Inventory ignore policy changed before scan started.")

        scan_result = scan_workspace_file_inventory(resolution.local_path, policy=policy, bounds=InventoryScanBounds())
        latest, latest_policy = resolve_inventory_ignore_policy(
            root=root, allowed_roots=allowed_roots, sandbox_mount_resolver=sandbox_mount_resolver
        )
        if latest.local_path != resolution.local_path or latest_policy.fingerprint != policy_fingerprint:
            return failed("ignore_policy_fingerprint_mismatch", "Inventory root or policy changed during the scan.")
        completed = store.complete_workspace_file_inventory_scan(
            scan_id,
            "current" if scan_result.coverage_complete else "partial",
            scan_result.counts,
            scan_result.diagnostics,
            root_snapshot_token=resolution.root_snapshot_token,
            items=scan_result.items,
            expected_version=claimed["version"],
        )
        return _inventory_result(
            completed, items_written=len(scan_result.items) if completed["state"] != "failed" else 0
        )
    except ConflictError:
        raise
    except Exception:  # noqa: BLE001 - retain a sanitized failure on the owned attempt.
        logger.warning(f"Workspace file inventory scan failed for scan_id={scan_id}")
        return failed("workspace_file_inventory_job_failed", "Workspace file inventory scan failed.")


def _inventory_result(scan: dict[str, Any], *, items_written: int) -> dict[str, Any]:
    """Return durable values even for a replay or rejected publication."""
    return {
        "scan_id": scan["scan_id"],
        "state": scan["state"],
        "counts": json.loads(scan["counts_json"]),
        "diagnostics": json.loads(scan["diagnostics_json"]),
        "items_written": items_written,
        "ignore_policy_fingerprint": scan["ignore_policy_fingerprint"],
    }


def _validate_job_payload(job: dict[str, Any]) -> dict[str, Any]:
    job_type = str(job.get("job_type") or "").strip()
    if job_type != WORKSPACE_FILE_INVENTORY_JOB_TYPE:
        raise WorkspaceFileInventoryJobError(
            f"unsupported job_type: {job_type or '<missing>'}",
            retryable=False,
            failure_code="unsupported_job_type",
        )
    payload = _coerce_payload(job.get("payload"))
    required = ("workspace_id", "root_id", "scan_id", "root_version", "ignore_policy_fingerprint")
    for field_name in required:
        if payload.get(field_name) in (None, ""):
            raise WorkspaceFileInventoryJobError(
                f"missing {field_name}",
                retryable=False,
                failure_code="invalid_job_payload",
            )
    try:
        payload["root_version"] = int(payload["root_version"])
    except (TypeError, ValueError) as exc:
        raise WorkspaceFileInventoryJobError(
            "invalid root_version",
            retryable=False,
            failure_code="invalid_job_payload",
        ) from exc
    return payload


def _coerce_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise WorkspaceFileInventoryJobError(
                "payload must be an object",
                retryable=False,
                failure_code="invalid_job_payload",
            ) from exc
        if isinstance(loaded, dict):
            return dict(loaded)
    raise WorkspaceFileInventoryJobError(
        "payload must be an object",
        retryable=False,
        failure_code="invalid_job_payload",
    )


async def _get_database_for_job(job: dict[str, Any]) -> Any:
    owner_user_id = str(job.get("owner_user_id") or "").strip()
    if not owner_user_id:
        raise WorkspaceFileInventoryJobError(
            "missing owner_user_id",
            retryable=False,
            failure_code="invalid_job_payload",
        )
    try:
        normalized_user_id = int(owner_user_id)
    except ValueError as exc:
        raise WorkspaceFileInventoryJobError(
            "invalid owner_user_id",
            retryable=False,
            failure_code="invalid_job_payload",
        ) from exc
    return await get_chacha_db_for_user_id(
        normalized_user_id,
        client_id=f"workspace-file-inventory-worker-{normalized_user_id}",
    )


def _close_worker_database(db: Any) -> None:
    if db is None:
        return
    if hasattr(db, "release_context_connection"):
        db.release_context_connection()
        return
    if hasattr(db, "close_connection"):
        db.close_connection()


async def _should_cancel(job: dict[str, Any], *, job_manager: JobManager) -> bool:
    current = job_manager.get_job(int(job["id"]))
    if not current:
        return False
    if str(current.get("status") or "").strip().lower() == "cancelled":
        return True
    return bool(current.get("cancel_requested_at"))


async def run_workspace_file_inventory_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    worker_id = (
        os.getenv("WORKSPACE_FILE_INVENTORY_JOBS_WORKER_ID")
        or f"workspace-file-inventory-worker-{os.getpid()}"
    ).strip()
    cfg = WorkerConfig(
        domain=WORKSPACE_JOBS_DOMAIN,
        queue=workspace_file_inventory_jobs_queue(),
        worker_id=worker_id,
        lease_seconds=_coerce_int(
            os.getenv("WORKSPACE_FILE_INVENTORY_JOBS_LEASE_SECONDS") or os.getenv("JOBS_LEASE_SECONDS"),
            60,
        ),
        renew_jitter_seconds=_coerce_int(
            os.getenv("WORKSPACE_FILE_INVENTORY_JOBS_RENEW_JITTER_SECONDS")
            or os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS"),
            5,
        ),
        renew_threshold_seconds=_coerce_int(
            os.getenv("WORKSPACE_FILE_INVENTORY_JOBS_RENEW_THRESHOLD_SECONDS")
            or os.getenv("JOBS_LEASE_RENEW_THRESHOLD_SECONDS"),
            10,
        ),
    )
    jm = _jobs_manager()
    sdk = WorkerSDK(jm, cfg)
    stop_watcher_task: asyncio.Task[None] | None = None

    if stop_event is not None:

        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()

        stop_watcher_task = asyncio.create_task(_watch_stop())

    logger.info("Workspace file inventory Jobs worker starting: queue={} worker_id={}", cfg.queue, worker_id)
    try:
        await sdk.run(
            handler=handle_workspace_file_inventory_job,
            cancel_check=lambda job_row: _should_cancel(job_row, job_manager=jm),
        )
    finally:
        if stop_watcher_task is not None and not stop_watcher_task.done():
            stop_watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_watcher_task


__all__ = [
    "WorkspaceFileInventoryJobError",
    "handle_workspace_file_inventory_job",
    "run_workspace_file_inventory_jobs_worker",
]
