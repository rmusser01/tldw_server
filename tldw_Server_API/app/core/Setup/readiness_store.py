"""Persistence helpers for first-run setup readiness state."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

import psutil
from loguru import logger
from pydantic import BaseModel, Field, model_validator

from tldw_Server_API.app.core.Setup import setup_manager
from tldw_Server_API.app.core.Setup.readiness_models import LANE_IDS, LANE_STATUSES, OVERLAY_IDS
from tldw_Server_API.app.core.exceptions import SetupLockTimeoutError
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc, utc_now_iso as _utc_now

CONFIG_ROOT = setup_manager.CONFIG_RELATIVE_PATH.parent
READINESS_FILENAME = "setup_readiness.json"
_STORE: SetupReadinessStore | None = None
_READINESS_LOCK_TIMEOUT_SECONDS = 10.0
_READINESS_LOCK_STALE_SECONDS = 300.0
# A delayed background task may still start, so this threshold only surfaces a recovery action.
_QUEUE_RECOVERY_HINT_SECONDS = 300.0
_RETRY_PROVISION = "Review the configuration and submit provisioning again."


class SetupReadinessRecord(BaseModel):
    """Persisted first-run setup readiness snapshot."""

    status: Literal[
        "not_started",
        "previewed",
        "provisioning",
        "ready",
        "ready_with_warnings",
        "failed",
        "blocked",
    ] = "not_started"
    selected_profile_id: str | None = None
    lanes: list[dict[str, Any]] = Field(default_factory=list)
    overlays: list[str] = Field(default_factory=list)
    last_preview: dict[str, Any] | None = None
    last_provision: dict[str, Any] | None = None
    last_verification: dict[str, Any] | None = None
    operation_owner: tuple[int, float] | None = None
    operation_id: str | None = None
    operation_status: Literal["queued", "running", "completed", "failed"] | None = None
    errors: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def validate_lanes_and_overlays(self) -> "SetupReadinessRecord":
        """Reject unknown lane/status/overlay values before persisting."""

        for lane in self.lanes:
            lane_id = lane.get("lane_id")
            lane_status = lane.get("status")
            if lane_id not in LANE_IDS:
                raise ValueError(f"Unsupported setup readiness lane: {lane_id}")
            if lane_status not in LANE_STATUSES:
                raise ValueError(f"Unsupported setup readiness lane status: {lane_status}")

        unknown_overlays = [overlay for overlay in self.overlays if overlay not in OVERLAY_IDS]
        if unknown_overlays:
            raise ValueError(f"Unsupported setup readiness overlay: {unknown_overlays[0]}")
        return self


def _candidate_readiness_files() -> list[Path]:
    candidates: list[Path] = []

    override_file = os.getenv("TLDW_SETUP_READINESS_FILE")
    if override_file:
        candidates.append(Path(override_file))

    override_dir = os.getenv("TLDW_INSTALL_STATE_DIR")
    if override_dir:
        candidates.append(Path(override_dir) / READINESS_FILENAME)

    candidates.append(CONFIG_ROOT / READINESS_FILENAME)

    try:
        home = Path.home()
    except Exception:  # noqa: BLE001
        home = None
    if home:
        candidates.append(home / ".cache" / "tldw_server" / READINESS_FILENAME)

    candidates.append(Path(tempfile.gettempdir()) / "tldw_server" / READINESS_FILENAME)
    return candidates


def _resolve_readiness_file() -> Path | None:
    for path in _candidate_readiness_files():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=path.parent,
                prefix=".write_test.",
                delete=True,
            ) as probe:
                probe.write("ok")
                probe.flush()
            return path
        except Exception as exc:  # noqa: BLE001
            logger.debug("Setup readiness candidate path not writable: {} ({})", path.parent, exc)

    logger.warning("No writable location found for setup readiness persistence.")
    return None


@contextlib.contextmanager
def _readiness_file_lock(path: Path | None):
    if path is None:
        yield
        return

    lock_path = path.with_name(f"{path.name}.lock")
    deadline = time.monotonic() + _READINESS_LOCK_TIMEOUT_SECONDS
    fd: int | None = None
    while fd is None:
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if time.time() - lock_path.stat().st_mtime > _READINESS_LOCK_STALE_SECONDS:
                    lock_path.unlink()
                    continue
            if time.monotonic() >= deadline:
                raise SetupLockTimeoutError("Timed out waiting for setup readiness lock")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            lock_path.unlink()


def _operation_owner_alive(record: dict[str, Any]) -> bool:
    owner = record.get("operation_owner")
    if not owner:
        return False
    try:
        return psutil.Process(owner[0]).create_time() == owner[1]
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _with_install_progress(record: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    """Keep terminal receipts and prevent a delayed step from rolling progress back."""
    if (
        record.get("operation_id") != snapshot.get("operation_id")
        or record.get("operation_status") not in {"queued", "running"}
    ):
        return record
    provision = record.get("last_provision") or {}
    previous = provision.get("install_status") or {}
    status = snapshot.get("status")
    errors = snapshot.get("errors") or []
    if status == "in_progress":
        if len(snapshot.get("steps", [])) < len(previous.get("steps", [])):
            return record
        operation_status, readiness = "running", "provisioning"
    elif status == "completed":
        operation_status = "completed"
        readiness = "ready_with_warnings" if errors or record.get("errors") or record.get("overlays") else "ready"
    elif status == "failed":
        operation_status, readiness = "failed", "failed"
    else:
        return record
    return {
        **record,
        "status": readiness,
        "operation_status": operation_status,
        "errors": errors,
        "last_provision": {**provision, "operation_status": operation_status, "install_status": snapshot},
    }


class SetupReadinessStore:
    """Read and write the first-run setup readiness snapshot."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._active_operations: dict[str, dict[str, Any]] = {}
        self._unpersisted: set[str] = set()

    def _operation_store(self, operation_id: str) -> SetupReadinessStore:
        """Select a receipt in the same storage domain as the latest readiness view."""
        if self.path is None:
            raise OSError("Setup readiness persistence unavailable")
        key = hashlib.sha256(operation_id.encode()).hexdigest()
        return SetupReadinessStore(self.path.parent / (self.path.name + ".operations") / (key + ".json"))

    def start_operation(self, readiness: dict[str, Any]) -> dict[str, Any]:
        """Durably admit an identified operation before a worker can start it."""
        operation = self._operation_store(readiness["operation_id"])
        if readiness["operation_status"] == "queued":
            owner = psutil.Process()
            readiness = {**readiness, "operation_owner": (owner.pid, owner.create_time())}
        saved = operation.save(readiness)
        with self._lock:
            self.save(saved)
            if saved["operation_status"] == "queued":
                self._active_operations[saved["operation_id"]] = saved
        return saved

    def apply_install_progress(self, snapshot: dict[str, Any]) -> None:
        """Apply progress only to the accepted operation, never to another run's latest view."""
        operation_id = snapshot["operation_id"]
        receipt = self._operation_store(operation_id)
        with self._lock:
            local = self._active_operations.get(operation_id)
            try:
                with _readiness_file_lock(receipt.path):
                    current = receipt.load()
                    if current.get("operation_id") != operation_id:
                        if local is None:
                            return
                        current = local
                    elif local and operation_id in self._unpersisted:
                        current = _with_install_progress(current, local["last_provision"]["install_status"])
                    updated = _with_install_progress(current, snapshot)
                    if updated is current and operation_id not in self._unpersisted:
                        return
                    self._active_operations[operation_id] = updated
                    self._unpersisted.add(operation_id)
                    receipt._save_locked(updated)
                    self._unpersisted.discard(operation_id)
                    if updated["operation_status"] in {"completed", "failed"}:
                        self._active_operations.pop(operation_id, None)
            except (OSError, SetupLockTimeoutError):
                if local is not None:
                    self._active_operations[operation_id] = _with_install_progress(local, snapshot)
                    self._unpersisted.add(operation_id)
                logger.warning("Failed to persist setup operation progress")

    def operation_status(self, operation_id: str | None = None) -> dict[str, Any] | None:
        """Load a named receipt or overlay the active receipt on the latest global view."""
        latest = self.load()
        selected = latest.get("operation_id") if operation_id is None else operation_id
        if not selected:
            return latest if operation_id is None else None
        with self._lock:
            local = self._active_operations.get(selected)
            if local and selected in self._unpersisted:
                self.apply_install_progress(local["last_provision"]["install_status"])
            receipt = self._operation_store(selected).load() if self.path else None
            if selected in self._unpersisted or not receipt or not receipt.get("operation_id"):
                receipt = self._active_operations.get(selected)
        if not receipt or receipt.get("operation_id") != selected:
            if selected != latest.get("operation_id"):
                return None
            receipt = latest  # Pre-upgrade operations have only the global record.
        if receipt.get("operation_status") in {"queued", "running"}:
            if not _operation_owner_alive(receipt):
                receipt = _with_install_progress(receipt, {
                    "operation_id": selected, "status": "failed",
                    "errors": [f"Installer interrupted. {_RETRY_PROVISION}"],
                })
                recovery = _RETRY_PROVISION
            else:
                accepted = parse_iso_utc(receipt.get("updated_at"))
                stalled = receipt["operation_status"] == "queued" and accepted and (
                    time.time() - accepted.timestamp() > _QUEUE_RECOVERY_HINT_SECONDS
                )
                recovery = f"Installer has not started. {_RETRY_PROVISION}" if stalled else None
            if recovery:
                receipt = {**receipt, "last_provision": {**(receipt.get("last_provision") or {}), "recovery": recovery}}
        if operation_id is not None or receipt is latest:
            return receipt
        fields = {"operation_status": receipt["operation_status"], "last_provision": receipt["last_provision"]}
        if not latest.get("last_verification") or latest["updated_at"] < receipt["updated_at"]:
            fields.update(status=receipt["status"], errors=receipt["errors"])
        return {**latest, **fields}

    def load(self) -> dict[str, Any]:
        default_record = SetupReadinessRecord()
        if not self.path or not self.path.is_file():
            return default_record.model_dump()

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return SetupReadinessRecord.model_validate(data).model_dump()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read setup readiness from {}: {}", self.path, exc)
            return default_record.model_dump()

    def save(self, readiness: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            with _readiness_file_lock(self.path):
                return self._save_locked(readiness)

    def _save_locked(self, readiness: dict[str, Any]) -> dict[str, Any]:
        payload = dict(readiness)
        payload["updated_at"] = _utc_now()
        record = SetupReadinessRecord.model_validate(payload)
        data = record.model_dump()

        if not self.path:
            return data

        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f"{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = handle.name
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path:
                with contextlib.suppress(FileNotFoundError):
                    Path(tmp_path).unlink()
            raise
        return data

    def update(self, **fields: Any) -> dict[str, Any]:
        with self._lock:
            with _readiness_file_lock(self.path):
                current = self.load()
                current.update(fields)
                return self._save_locked(current)

    def reset(self) -> dict[str, Any]:
        return self.save(SetupReadinessRecord().model_dump())


def get_setup_readiness_store() -> SetupReadinessStore:
    global _STORE
    if _STORE is None:
        _STORE = SetupReadinessStore(_resolve_readiness_file())
    return _STORE


def reset_setup_readiness_store() -> None:
    global _STORE
    _STORE = None


__all__ = [
    "READINESS_FILENAME",
    "SetupReadinessRecord",
    "SetupReadinessStore",
    "get_setup_readiness_store",
    "reset_setup_readiness_store",
]
