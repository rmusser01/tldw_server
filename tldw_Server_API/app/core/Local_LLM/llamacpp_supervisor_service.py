"""Supervisor for managed llama.cpp runtime profiles."""

from __future__ import annotations

import asyncio
import os
import weakref
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Callable, Protocol
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.Local_LLM import handler_utils, llamacpp_inventory_service
from tldw_Server_API.app.core.Local_LLM.llamacpp_metrics import new_llamacpp_metrics
from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import (
    LlamaCppProcessRunner,
    validate_profile_server_args,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_capabilities import (
    LlamaCppResolvedProfileLaunch,
    resolve_profile_launch,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import (
    DEFAULT_PROFILE_ID,
    DEFAULT_PROFILE_NAME,
    JsonLlamaCppProfileStore,
    default_profile_store_path,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppPortPolicy,
    LlamaCppProfile,
    LlamaCppProfileConflictError,
    LlamaCppProfileMode,
    LlamaCppProfileNotFoundError,
    LlamaCppRuntime,
    LlamaCppRuntimeState,
)
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig

from .llamacpp_snapshot_models import OperationReceipt, SnapshotRequest
from .llamacpp_snapshot_operations import SnapshotOperationError, SnapshotOperations, disk_call
from .llamacpp_snapshot_store import SnapshotStore

RunnerFactory = Callable[[LlamaCppConfig, str], Any]

_MAX_FAILURE_TEXT_LENGTH = 500


class LlamaCppProfileCreateInput(Protocol):
    """Structural input for creating a managed llama.cpp profile."""

    profile_id: str | None
    name: str
    enabled: bool
    mode: LlamaCppProfileMode
    model_id: str | None
    model_path: str | None
    mmproj_model_id: str | None
    host: str
    port: int
    port_policy: LlamaCppPortPolicy
    server_args: dict[str, object]
    autostart: bool
    restart_policy: dict[str, object]
    provider_alias: str | None
    tags: list[str]
    snapshots_enabled: bool
    snapshot_retention: int


class LlamaCppProfileUpdateInput(Protocol):
    """Structural input for partially updating a managed llama.cpp profile."""

    model_fields_set: set[str]


def _normalize_host_for_conflict(host: str | None) -> str:
    return handler_utils.strip_host_brackets(str(host or "127.0.0.1")).strip().lower()


def _is_wildcard_host(host: str) -> bool:
    try:
        return ip_address(host).is_unspecified
    except ValueError:
        return host in {"*", "all"}


def _hosts_conflict(first: str, second: str) -> bool:
    return first == second or _is_wildcard_host(first) or _is_wildcard_host(second)


class LlamaCppSupervisor:
    """Coordinate llama.cpp profiles and their owned process runners."""

    def __init__(
        self,
        *,
        config: LlamaCppConfig,
        store: JsonLlamaCppProfileStore,
        runner_factory: RunnerFactory = LlamaCppProcessRunner,
    ):
        self.config = config
        self.store = store
        self.runner_factory = runner_factory
        # Retain totals across profile deletion and process replacement.
        self.metrics = new_llamacpp_metrics()
        self._runners: dict[str, Any] = {}
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._store_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._paused: set[str] = set()
        self._snapshots: SnapshotOperations | None = None
        self._snapshot_init_lock = asyncio.Lock()
        self._snapshot_cleanup_lock = asyncio.Lock()
        self._snapshot_launches: list[tuple[str, str, Any]] = []
        self._shutting_down = False

    @classmethod
    def from_manager(cls, manager: Any) -> LlamaCppSupervisor:
        config = getattr(getattr(manager, "config", None), "llamacpp", None)
        if config is None:
            raise ServerError("Llama.cpp config is not available.")
        return cls(config=config, store=JsonLlamaCppProfileStore(default_profile_store_path()))

    def list_profiles(self) -> list[LlamaCppProfile]:
        return self.store.list_profiles()

    async def create_profile(self, request: LlamaCppProfileCreateInput) -> LlamaCppProfile:
        profile_id = request.profile_id or uuid4().hex
        async with self._lock_for(profile_id):
            return await self._create_profile_unlocked(profile_id, request)

    async def _create_profile_unlocked(
        self,
        profile_id: str,
        request: LlamaCppProfileCreateInput,
    ) -> LlamaCppProfile:
        self._guard_snapshots(profile_id)
        profile = LlamaCppProfile(
            profile_id=profile_id,
            name=request.name,
            enabled=request.enabled,
            mode=request.mode,
            model_id=request.model_id,
            model_path=request.model_path,
            mmproj_model_id=request.mmproj_model_id,
            host=request.host,
            port=request.port,
            port_policy=request.port_policy,
            server_args=dict(request.server_args),
            autostart=request.autostart,
            restart_policy=dict(request.restart_policy),
            provider_alias=request.provider_alias,
            tags=list(request.tags),
            snapshots_enabled=request.snapshots_enabled,
            snapshot_retention=request.snapshot_retention,
        )
        self._validate_profile_launch_definition(profile)
        self._validate_runtime_port_available(profile)
        async with self._store_lock:
            created: LlamaCppProfile = await disk_call(self.store.upsert, profile, create_only=True)
            return created

    async def update_profile(self, profile_id: str, request: LlamaCppProfileUpdateInput) -> LlamaCppProfile:
        async with self._lock_for(profile_id):
            return await self._update_profile_unlocked(profile_id, request)

    async def _update_profile_unlocked(
        self,
        profile_id: str,
        request: LlamaCppProfileUpdateInput,
    ) -> LlamaCppProfile:
        self._guard_snapshots(profile_id)
        updates = {field: getattr(request, field) for field in request.model_fields_set}
        if "server_args" in updates and updates["server_args"] is not None:
            updates["server_args"] = dict(updates["server_args"])
        if "restart_policy" in updates and updates["restart_policy"] is not None:
            updates["restart_policy"] = dict(updates["restart_policy"])
        if "tags" in updates and updates["tags"] is not None:
            updates["tags"] = list(updates["tags"])
        return await self._store_update(profile_id, updates, validate_launch=True)

    async def delete_profile(self, profile_id: str) -> bool:
        async with self._lock_for(profile_id):
            return await self._delete_profile_unlocked(profile_id)

    async def _delete_profile_unlocked(self, profile_id: str) -> bool:
        self._guard_snapshots(profile_id)
        snapshot_root = self.store.path.parent.resolve() / "llamacpp-snapshots"
        storage_absent = self._snapshots is None and await disk_call(
            SnapshotStore.profile_state_proven_absent,
            snapshot_root,
            profile_id,
        )
        if not storage_absent:
            snapshots = await self._snapshot_service()
            if await disk_call(snapshots.store.has_retained_state, profile_id):
                raise SnapshotOperationError("delete_snapshots_first")
        runner = self._runners.get(profile_id)
        if runner is not None:
            await runner.stop()
            self._runners.pop(profile_id, None)
        self._paused.discard(profile_id)
        return await self._store_delete(profile_id)

    async def start_profile(self, profile_id: str) -> LlamaCppRuntime:
        async with self._lock_for(profile_id):
            return await self._start_profile_unlocked(profile_id)

    async def _start_profile_unlocked(self, profile_id: str, *, restart: bool = False) -> LlamaCppRuntime:
        self._guard_snapshots(profile_id)
        profile = await self._store_update(profile_id, {"enabled": True})
        self._paused.discard(profile_id)
        runner = self._runner_for(profile_id)
        async with self._start_lock:
            status = runner.status()
            if status.state == LlamaCppRuntimeState.RUNNING:
                if not restart:
                    return status
                await runner.stop()
            self._validate_runtime_port_available(profile)
            resolved = self._validate_profile_launch_definition(profile)
            launch_profile = profile.model_copy(update={"server_args": resolved.server_args})
            if profile.snapshots_enabled:
                runner.snapshot_store = (await self._snapshot_service()).store
            await self._cleanup_dead_snapshot_launches()
            try:
                runtime = await runner.start(resolved.model_path, launch_profile)
            finally:
                if getattr(runner, "snapshot_process", None) is not None and getattr(runner, "snapshot_working", None):
                    launch = (profile_id, runner.snapshot_generation, runner.snapshot_process)
                    if launch not in self._snapshot_launches:
                        self._snapshot_launches.append(launch)
            if profile.last_runtime_failure:
                # A different supervisor may have recorded a newer failure during startup.
                try:
                    await self._store_update(
                        profile_id,
                        lambda current: (
                            {"last_runtime_failure": {}}
                            if current.last_runtime_failure == profile.last_runtime_failure
                            else {}
                        ),
                    )
                except LlamaCppProfileNotFoundError:
                    await runner.stop()
                    self._runners.pop(profile_id, None)
                    raise
                except LlamaCppProfileConflictError:
                    logger.debug(
                        "Skipping stale last_runtime_failure clear for llama.cpp profile '{}' due to concurrent edit",
                        profile_id,
                    )
            return runtime

    async def stop_profile(self, profile_id: str, disable: bool = False) -> LlamaCppRuntime:
        async with self._lock_for(profile_id):
            self._guard_snapshots(profile_id, stop=True)
            if disable:
                await self._store_update(profile_id, {"enabled": False})
            else:
                self._require_profile(profile_id)
            self._paused.discard(profile_id)
            runner = self._runners.get(profile_id)
            if runner is None:
                return LlamaCppRuntime(profile_id=profile_id, state=LlamaCppRuntimeState.STOPPED, message="Stopped")
            result = await runner.stop()
            await self._cleanup_dead_snapshot_launches()
            return result

    async def pause_profile(self, profile_id: str) -> LlamaCppRuntime:
        async with self._lock_for(profile_id):
            self._guard_snapshots(profile_id)
            self._require_profile(profile_id)
            runner = self._runners.get(profile_id)
            if runner is not None:
                runtime = runner.status()
                if runtime.pid is not None or runtime.state == LlamaCppRuntimeState.RUNNING:
                    await runner.stop()
            await self._store_update(profile_id, {"enabled": False})
            self._paused.add(profile_id)
            return LlamaCppRuntime(profile_id=profile_id, state=LlamaCppRuntimeState.PAUSED, message="Paused")

    async def resume_profile(self, profile_id: str) -> LlamaCppRuntime:
        async with self._lock_for(profile_id):
            self._guard_snapshots(profile_id)
            await self._store_update(profile_id, {"enabled": True})
            self._paused.discard(profile_id)
            return await self._start_profile_unlocked(profile_id)

    def list_runtimes(self, profiles: list[LlamaCppProfile] | None = None) -> list[LlamaCppRuntime]:
        """Resolve statuses in store order from a single profile snapshot."""
        if profiles is None:
            profiles = self.list_profiles()
        return [self.runtime_for_profile(profile) for profile in profiles]

    def runtime_for_profile(self, profile: LlamaCppProfile) -> LlamaCppRuntime:
        """Prefer current process state over the supplied durable profile."""
        return self._resolve_runtime(profile.profile_id, profile)

    def get_runtime(self, profile_id: str) -> LlamaCppRuntime:
        """Look up a single runtime, loading its profile only if needed."""
        return self._resolve_runtime(profile_id)

    def _resolve_runtime(self, profile_id: str, profile: LlamaCppProfile | None = None) -> LlamaCppRuntime:
        """Consult the store only for inactive runtimes without a snapshot."""
        if profile_id in self._paused:
            return LlamaCppRuntime(profile_id=profile_id, state=LlamaCppRuntimeState.PAUSED, message="Paused")
        runner = self._runners.get(profile_id)
        if runner is not None:
            return runner.status()
        if profile is None:
            profile = self._require_profile(profile_id)
        if profile.last_runtime_failure:
            return self.runtime_from_last_failure(profile)
        return LlamaCppRuntime(profile_id=profile_id, state=LlamaCppRuntimeState.DEFINED)

    def is_profile_paused(self, profile_id: str) -> bool:
        """Return True when a profile is paused in the current process."""
        return profile_id in self._paused

    async def record_runtime_failure(
        self,
        profile_id: str,
        *,
        runtime: LlamaCppRuntime | None = None,
        error: BaseException | None = None,
        restart_count: int | None = None,
    ) -> LlamaCppRuntime:
        """Persist bounded failure metadata for one managed runtime profile."""
        async with self._lock_for(profile_id):
            updated = await self._store_update(
                profile_id,
                lambda current: {
                    "last_runtime_failure": self._failure_metadata(
                        profile=current, runtime=runtime, error=error, restart_count=restart_count
                    )
                },
            )
            return self.runtime_from_last_failure(updated)

    async def clear_runtime_failure(self, profile_id: str) -> LlamaCppProfile:
        """Clear durable failure metadata for one managed runtime profile."""
        async with self._lock_for(profile_id):
            return await self._store_update(profile_id, {"last_runtime_failure": {}})

    def runtime_from_last_failure(self, profile: LlamaCppProfile) -> LlamaCppRuntime:
        """Build runtime status from a profile's durable failure metadata."""
        failure = profile.last_runtime_failure
        return LlamaCppRuntime(
            profile_id=profile.profile_id,
            state=LlamaCppRuntimeState.FAILED,
            host=profile.host,
            port=profile.port,
            endpoint=f"http://{profile.host}:{profile.port}" if profile.host and profile.port else None,
            model_id=profile.model_id,
            model_path=_str_or_none(failure.get("model_path")) or profile.model_path,
            stopped_at=_str_or_none(failure.get("stopped_at")),
            restart_count=_non_negative_int(failure.get("restart_count")),
            exit_code=_optional_int(failure.get("exit_code")),
            last_error=_str_or_none(failure.get("last_error")),
            health={"ready": False},
            message=_str_or_none(failure.get("last_error")) or "Last llama.cpp start failed.",
        )

    def tail_logs(self, profile_id: str, lines: int) -> dict[str, object]:
        self._require_profile(profile_id)
        runner = self._runners.get(profile_id)
        if runner is None:
            return {"lines": [], "truncated": False, "warnings": ["No active managed llama.cpp log file is available."]}
        return runner.tail_logs(lines)

    async def tail_logs_if_running(self, profile_id: str, lines: int) -> dict[str, object]:
        """Tail logs only when the supervised runtime is still running.

        The check and tail are protected by the same profile lock used by
        lifecycle mutations so a stop cannot race between the state check and
        the log read. The file read itself runs off the event loop.
        """
        async with self._lock_for(profile_id):
            runner = self._runners.get(profile_id)
            if runner is None:
                raise LlamaCppProfileConflictError("Managed llama.cpp server is not running.")
            runtime = runner.status()
            if runtime.state != LlamaCppRuntimeState.RUNNING:
                raise LlamaCppProfileConflictError("Managed llama.cpp server is not running.")
            return await asyncio.to_thread(runner.tail_logs, lines)

    async def shutdown(self) -> None:
        self._shutting_down = True
        # A request can be constructing the service while shutdown starts. Its
        # owner must become visible before we drain admissions or stop children.
        async with self._snapshot_init_lock:
            if self._snapshots is not None:
                await self._snapshots.drain()
        failures: list[tuple[str, BaseException]] = []
        for profile_id in list(self._runners):
            try:
                async with self._lock_for(profile_id):
                    runner = self._runners.get(profile_id)
                    if runner is not None:
                        await runner.stop()
            except Exception as exc:  # noqa: BLE001 - shutdown should attempt every owned runner.
                failures.append((profile_id, exc))
        await self._cleanup_dead_snapshot_launches()
        if self._snapshots is not None and not self._snapshot_launches:
            await disk_call(self._snapshots.store.close)
        if failures:
            failed_ids = ", ".join(profile_id for profile_id, _exc in failures)
            raise RuntimeError(f"Failed to stop llama.cpp runner(s): {failed_ids}") from failures[0][1]

    def cleanup_sync(self) -> None:
        if self._snapshots is not None:
            self._shutting_down = True
            self._snapshots.accepting = False
        for runner in list(self._runners.values()):
            runner.cleanup_sync()
        # The fallback sends signals only. Keep the ownership fence until confirmed death.
        if (
            self._snapshots is not None
            and not self._snapshots.tasks
            and all(process.returncode is not None for _, _, process in self._snapshot_launches)
        ):
            self._snapshots.store.close()

    def _guard_snapshots(self, profile_id: str, *, stop: bool = False):
        if self._shutting_down:
            raise SnapshotOperationError("server_shutting_down", 503)
        if self._snapshots is not None:
            self._snapshots.guard_lifecycle(profile_id, stop=stop)

    async def _snapshot_service(self) -> SnapshotOperations:
        async with self._snapshot_init_lock:
            if self._snapshots is None:
                if self._shutting_down:
                    raise SnapshotOperationError("server_shutting_down", 503)
                root = self.store.path.parent.resolve() / "llamacpp-snapshots"

                def create():
                    store = SnapshotStore(root)
                    try:
                        concurrency = int(os.environ.get("TLDW_LLAMACPP_SNAPSHOT_CONCURRENCY", "1"))
                        if not 1 <= concurrency <= 32:
                            raise ValueError("snapshot concurrency must be 1..32")
                        return SnapshotOperations(store, concurrency=concurrency)
                    except BaseException:
                        store.close()
                        raise

                creation = asyncio.create_task(asyncio.to_thread(create))
                try:
                    self._snapshots = await asyncio.shield(creation)
                except asyncio.CancelledError:
                    # A completed factory owns a lock descriptor: retain it for shutdown
                    # even when the request that initialized it has disconnected.
                    while not creation.done():
                        try:
                            await asyncio.shield(creation)
                        except asyncio.CancelledError:
                            continue
                    self._snapshots = creation.result()
                    raise
            return self._snapshots

    async def _cleanup_dead_snapshot_launches(self):
        if self._snapshots is None:
            return
        async with self._snapshot_cleanup_lock:
            # Registration is synchronous on this event loop. Remove only the
            # proven-dead entry after cleanup; never replace a ledger to which
            # another profile may have appended while disk work was awaited.
            for launch in tuple(self._snapshot_launches):
                profile_id, generation, process = launch
                if process.returncode is None:
                    continue
                await disk_call(self._snapshots.store.cleanup_launch, profile_id, generation)
                self._snapshot_launches.remove(launch)
                if self._snapshots.quarantined.get(profile_id) == generation:
                    self._snapshots.quarantined.pop(profile_id, None)

    async def snapshot_slots(self, profile_id: str) -> dict[str, object]:
        async with self._lock_for(profile_id):
            profile = self._require_profile(profile_id)
            return await (await self._snapshot_service()).slots(profile, self._runners.get(profile_id))

    async def snapshot_catalog(self, profile_id: str, offset: int, limit: int) -> dict[str, object]:
        profile = self._require_profile(profile_id)
        return await (await self._snapshot_service()).catalog(profile, self._runners.get(profile_id), offset, limit)

    async def save_snapshot(self, profile_id: str, request: SnapshotRequest, actor_id: str) -> OperationReceipt:
        async with self._lock_for(profile_id):
            profile = self._require_profile(profile_id)
            return await (await self._snapshot_service()).admit(
                profile, self._runners.get(profile_id), request, actor_id, "save"
            )

    async def restore_snapshot(
        self, profile_id: str, snapshot_id: str, request: SnapshotRequest, actor_id: str
    ) -> OperationReceipt:
        async with self._lock_for(profile_id):
            profile = self._require_profile(profile_id)
            return await (await self._snapshot_service()).admit(
                profile, self._runners.get(profile_id), request, actor_id, "restore", snapshot_id
            )

    async def delete_snapshot(self, profile_id: str, snapshot_id: str) -> None:
        async with self._lock_for(profile_id):
            self._require_profile(profile_id)
            await (await self._snapshot_service()).delete(profile_id, snapshot_id)

    async def snapshot_operation(self, profile_id: str, operation_id: str) -> OperationReceipt:
        self._require_profile(profile_id)
        return await (await self._snapshot_service()).operation(profile_id, operation_id)

    async def ensure_default_profile_from_model(
        self,
        model_id: str,
        server_args: dict[str, object],
    ) -> LlamaCppProfile:
        async with self._lock_for(DEFAULT_PROFILE_ID):
            return await self._ensure_default_profile_from_model_unlocked(model_id, server_args)

    async def _ensure_default_profile_from_model_unlocked(
        self,
        model_id: str,
        server_args: dict[str, object],
    ) -> LlamaCppProfile:
        self._guard_snapshots(DEFAULT_PROFILE_ID)
        model_path = llamacpp_inventory_service.resolve_model_id(model_id)
        return await self._save_default_profile(model_id, model_path, server_args)

    async def ensure_default_profile_from_path(
        self,
        model_path: Path,
        server_args: dict[str, object],
        *,
        model_label: str | None = None,
    ) -> LlamaCppProfile:
        async with self._lock_for(DEFAULT_PROFILE_ID):
            return await self._ensure_default_profile_from_path_unlocked(
                model_path,
                server_args,
                model_label=model_label,
            )

    async def _ensure_default_profile_from_path_unlocked(
        self,
        model_path: Path,
        server_args: dict[str, object],
        *,
        model_label: str | None = None,
    ) -> LlamaCppProfile:
        self._guard_snapshots(DEFAULT_PROFILE_ID)
        _ = model_label
        try:
            resolved_model_path = Path(model_path).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ServerError("Model path could not be resolved.") from exc
        return await self._save_default_profile(None, resolved_model_path, server_args)

    async def _save_default_profile(
        self, model_id: str | None, model_path: Path, server_args: dict[str, object]
    ) -> LlamaCppProfile:
        """Update only the launch fields owned by the legacy default-profile bridge."""
        host, port = self._resolve_default_host_port(server_args)
        return await self._store_update(
            DEFAULT_PROFILE_ID,
            {
                "enabled": True,
                "model_id": model_id,
                "model_path": str(model_path),
                "host": host,
                "port": port,
                "port_policy": LlamaCppPortPolicy.EXPLICIT,
                "server_args": dict(server_args),
            },
            validate_launch=True,
            default=LlamaCppProfile(profile_id=DEFAULT_PROFILE_ID, name=DEFAULT_PROFILE_NAME),
        )

    async def start_default_by_model(self, model_id: str, server_args: dict[str, object]) -> LlamaCppRuntime:
        async with self._lock_for(DEFAULT_PROFILE_ID):
            profile = await self._ensure_default_profile_from_model_unlocked(model_id, server_args)
            return await self._start_profile_unlocked(profile.profile_id, restart=True)

    async def start_default_by_path(
        self,
        model_path: Path,
        server_args: dict[str, object],
        *,
        model_label: str | None = None,
    ) -> LlamaCppRuntime:
        async with self._lock_for(DEFAULT_PROFILE_ID):
            profile = await self._ensure_default_profile_from_path_unlocked(
                model_path,
                server_args,
                model_label=model_label,
            )
            return await self._start_profile_unlocked(profile.profile_id, restart=True)

    async def stop_default(self) -> LlamaCppRuntime:
        return await self.stop_profile(DEFAULT_PROFILE_ID)

    def default_status_compat(self) -> dict[str, object]:
        try:
            runtime = self.get_runtime(DEFAULT_PROFILE_ID)
        except LlamaCppProfileNotFoundError:
            runtime = LlamaCppRuntime(profile_id=DEFAULT_PROFILE_ID, state=LlamaCppRuntimeState.STOPPED)
        status = "running" if runtime.state == LlamaCppRuntimeState.RUNNING else runtime.state.value
        return {
            "status": status,
            "backend": "llamacpp",
            "model": runtime.model_path,
            "path": runtime.model_path,
            "host": runtime.host,
            "port": runtime.port,
            "pid": runtime.pid,
            "message": runtime.message,
        }

    def _lock_for(self, profile_id: str) -> asyncio.Lock:
        lock = self._locks.get(profile_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[profile_id] = lock
        return lock

    def _runner_for(self, profile_id: str) -> Any:
        runner = self._runners.get(profile_id)
        if runner is None:
            runner = self.runner_factory(self.config, profile_id)
            if isinstance(runner, LlamaCppProcessRunner):
                runner.metrics = self.metrics
            self._runners[profile_id] = runner
        return runner

    async def _store_update(
        self,
        profile_id: str,
        changes: dict[str, Any] | Callable[[LlamaCppProfile], dict[str, Any]],
        *,
        validate_launch: bool = False,
        default: LlamaCppProfile | None = None,
    ) -> LlamaCppProfile:
        """Reapply edits to the latest definition if another supervisor won the write.

        Runner checks stay on their owning event loop. The store compares the
        validated snapshot under its file lock before publishing the result.
        """
        async with self._store_lock:
            for _ in range(3):
                existing = await disk_call(self.store.get, profile_id)
                current = existing or default
                if current is None:
                    raise LlamaCppProfileNotFoundError(f"Llama.cpp profile '{profile_id}' was not found.")
                updates = changes(current) if callable(changes) else changes
                profile: LlamaCppProfile = LlamaCppProfile.model_validate(current.model_dump(mode="python") | updates)
                if validate_launch:
                    self._validate_profile_launch_definition(profile)
                    self._validate_runtime_port_available(profile)
                if profile == existing or await disk_call(self.store.replace_if_unchanged, profile, existing):
                    return profile
        raise LlamaCppProfileConflictError(f"Llama.cpp profile '{profile_id}' changed concurrently. Retry the update.")

    async def _store_delete(self, profile_id: str) -> bool:
        async with self._store_lock:
            deleted: bool = await disk_call(self.store.delete, profile_id)
            return deleted

    def _resolve_default_host_port(self, server_args: dict[str, object]) -> tuple[str, int]:
        host = str(server_args.get("host") or self.config.default_host or "127.0.0.1")
        raw_port = server_args.get("port")
        if raw_port is None or raw_port == "":
            raw_port = self.config.default_port
        if raw_port is None or raw_port == "":
            raise ServerError("Llama.cpp default port is not configured.")
        try:
            return host, int(raw_port)
        except (TypeError, ValueError) as exc:
            raise ServerError("Llama.cpp default port must be an integer.") from exc

    def _require_profile(self, profile_id: str) -> LlamaCppProfile:
        profile = self.store.get(profile_id)
        if profile is None:
            raise LlamaCppProfileNotFoundError(f"Llama.cpp profile '{profile_id}' was not found.")
        return profile

    def _profile_for_launch_resolution(self, profile: LlamaCppProfile) -> LlamaCppProfile:
        """Return the profile shape used only for launch-time resolution.

        The default-profile compatibility path persists both `model_id` and a
        resolved `model_path` after `/start-by-model`. Clearing `model_id` here
        keeps start-by-model/start-by-path bridge launches path-based without
        mutating the stored profile. Other profiles keep their original asset
        selection so invalid IDs still fail before runner spawn.
        """
        if profile.profile_id == DEFAULT_PROFILE_ID and profile.model_path:
            return profile.model_copy(update={"model_id": None})
        return profile

    def _validate_profile_launch_definition(self, profile: LlamaCppProfile) -> LlamaCppResolvedProfileLaunch:
        """Resolve and validate launch assets and server args for a profile."""
        resolved = resolve_profile_launch(
            self._profile_for_launch_resolution(profile),
            path_resolver=self._resolve_launch_asset_path,
        )
        validate_profile_server_args(
            self.config,
            profile.model_copy(update={"server_args": resolved.server_args}),
            allowed_structured_args=self._allowed_structured_server_args(profile),
        )
        return resolved

    @staticmethod
    def _allowed_structured_server_args(profile: LlamaCppProfile) -> set[str]:
        if profile.profile_id == DEFAULT_PROFILE_ID:
            return {"host", "port"}
        return set()

    def _resolve_launch_asset_path(self, raw_path: str | Path, expected_kind: str, label: str) -> Path:
        """Resolve a launch asset path using the inventory service contract.

        The inventory service reads the current saved llama.cpp config for
        canonicalization, asset-kind validation, and allowlist enforcement. This
        avoids stale supervisor config snapshots and preserves the standard
        `ModelNotFoundError`/`ServerError` behavior used by Admin endpoints.
        """
        return llamacpp_inventory_service.resolve_asset_path(
            raw_path,
            expected_kind=expected_kind,
            label=label,
        )

    def _validate_runtime_port_available(self, profile: LlamaCppProfile) -> None:
        if not profile.enabled or profile.port_policy != LlamaCppPortPolicy.EXPLICIT:
            return
        host = _normalize_host_for_conflict(profile.host)
        for other_id, runner in self._runners.items():
            if other_id == profile.profile_id:
                continue
            runtime = runner.status()
            if runtime.state != LlamaCppRuntimeState.RUNNING or runtime.port != profile.port:
                continue
            runtime_host = _normalize_host_for_conflict(runtime.host)
            if _hosts_conflict(host, runtime_host):
                raise LlamaCppProfileConflictError(
                    f"Running llama.cpp profile '{other_id}' already uses {runtime.host}:{runtime.port}."
                )

    def _failure_metadata(
        self,
        *,
        profile: LlamaCppProfile,
        runtime: LlamaCppRuntime | None,
        error: BaseException | None,
        restart_count: int | None,
    ) -> dict[str, object]:
        existing = profile.last_runtime_failure
        last_error = (
            (runtime.last_error if runtime is not None else None)
            or (str(error) if error is not None else None)
            or "Llama.cpp runtime failed."
        )
        metadata: dict[str, object] = {
            "state": LlamaCppRuntimeState.FAILED.value,
            "last_error": last_error[:_MAX_FAILURE_TEXT_LENGTH],
            "restart_count": _non_negative_int(
                restart_count if restart_count is not None else _non_negative_int(existing.get("restart_count")) + 1
            ),
            "recorded_at": datetime.now(UTC).isoformat(),
        }
        if runtime is not None:
            if runtime.exit_code is not None:
                metadata["exit_code"] = runtime.exit_code
            if runtime.stopped_at:
                metadata["stopped_at"] = runtime.stopped_at
            if runtime.model_path:
                metadata["model_path"] = runtime.model_path
        return metadata


__all__ = ["LlamaCppSupervisor"]


def _non_negative_int(value: object) -> int:
    """Coerce a value to a non-negative integer, defaulting invalid values to zero."""
    try:
        parsed = int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _optional_int(value: object) -> int | None:
    """Coerce a value to int when possible, preserving missing or invalid values as None."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _str_or_none(value: object) -> str | None:
    """Coerce a non-empty value to string while keeping missing values as None."""
    if value in (None, ""):
        return None
    return str(value)
