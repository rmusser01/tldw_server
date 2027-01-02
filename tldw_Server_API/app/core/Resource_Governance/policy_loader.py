from __future__ import annotations

import asyncio
import contextlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import yaml
from loguru import logger

_PolicyData = tuple[int, dict[str, Any], dict[str, Any], float] | tuple[
    int, dict[str, Any], dict[str, Any], dict[str, Any], float
]


class PolicyStoreNotInitialized(RuntimeError):
    """The backing policy table has not been created yet."""


@dataclass
class PolicyReloadConfig:
    enabled: bool = True
    interval_sec: int = 10


@dataclass(frozen=True)
class PolicySnapshot:
    version: int
    policies: dict[str, Any]
    tenant: dict[str, Any]
    route_map: dict[str, Any]
    source_path: Path
    loaded_at_monotonic: float
    mtime: float


class PolicyLoader:
    """
    Minimal policy loader with optional hot‑reload.

    - Reads YAML from `path`.
    - Exposes a fast, thread‑safe snapshot via `get_snapshot()`.
    - Optional async reload loop (`start_auto_reload`) that polls mtime.
    - Designed to be integrated into FastAPI lifespan startup/shutdown.
    """

    def __init__(
        self,
        path: str | Path,
        reload: PolicyReloadConfig | None = None,
        *,
        time_source: Callable[[], float] = time.monotonic,
        store: PolicyStoreProtocol | None = None,
    ) -> None:
        self._path = Path(path)
        self._reload_cfg = reload or PolicyReloadConfig(enabled=True, interval_sec=10)
        self._time_source = time_source

        self._snapshot: PolicySnapshot | None = None
        self._lock = asyncio.Lock()
        self._reload_task: asyncio.Task | None = None
        self._on_change: list[Callable[[PolicySnapshot], None]] = []
        self._store: PolicyStoreProtocol | None = store
        self._store_revision: bytes | None = None
        self._store_data: _PolicyData | None = None
        self._store_initialized: bool = False
        self._overlay_stamp: tuple[int, int, int] | None = None

    def add_on_change(self, func: Callable[[PolicySnapshot], None]) -> None:
        self._on_change.append(func)

    async def load_once(self) -> PolicySnapshot:
        """Force a fresh read, serialized with background reloads."""
        async with self._lock:
            return await self._load(force=True)

    async def _load(self, *, force: bool) -> PolicySnapshot:
        """Read each changed source once and commit its change marker with the snapshot."""
        if self._store is not None:
            try:
                stat = self._path.stat()
            except FileNotFoundError:
                stat = None
            stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size) if stat else None
            revision_reader = getattr(self._store, "get_policy_revision", None)
            store_ready = False
            try:
                revision = await revision_reader() if revision_reader is not None else None
            except PolicyStoreNotInitialized:
                if self._store_initialized:
                    raise
                if not force and self._snapshot is not None and stamp == self._overlay_stamp:
                    return self.get_snapshot()
                # Before the store is seeded, keep file routes active.
                revision = None
                res: _PolicyData = (1, {}, {}, 0.0)
            else:
                store_ready = True
                if (
                    not force
                    and revision is not None
                    and revision == self._store_revision
                    and self._store_data is not None
                ):
                    if stamp == self._overlay_stamp:
                        return self.get_snapshot()
                    res = self._store_data
                else:
                    # Reuse the poll result for stores with no revision support.
                    # On forced reloads, retry briefly if a write races between revision and read.
                    attempts = 3 if (force and revision_reader is not None) else 1
                    for attempt in range(attempts):
                        if attempt > 0 and revision_reader is not None:
                            revision = await revision_reader()
                        res = await self._store.get_latest_policy()
                        if revision_reader is None or await revision_reader() == revision:
                            break
                        if not force and self._snapshot is not None:
                            return self._snapshot
                        revision = None
                    if not force and revision is None and stamp == self._overlay_stamp and res == self._store_data:
                        return self.get_snapshot()
            version = int(res[0])
            policies = dict(res[1] or {})
            tenant = dict(res[2] or {})
            # Tuple shapes supported:
            #  - (version, policies, tenant, updated_at)
            #  - (version, policies, tenant, route_map, updated_at)
            if len(res) == 5:
                db_route_map = dict(res[3] or {})
                updated_at = float(res[4])
            else:
                db_route_map = {}
                updated_at = float(res[3]) if len(res) >= 4 else self._time_source()
            mtime = float(updated_at)
            file_route_map: dict[str, Any] = {}
            if stat is not None:
                with self._path.open("r", encoding="utf-8") as f:
                    try:
                        data = yaml.safe_load(f) or {}
                    except yaml.YAMLError as exc:
                        raise ValueError(f"Invalid policy overlay YAML: {exc}") from exc
                file_route_map = dict(data.get("route_map") or {})
                mtime = max(mtime, stat.st_mtime)

            def _merge_route_map(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                base = dict(base or {})
                override = dict(override or {})
                # Merge known nested maps with override precedence
                by_path = dict(base.get("by_path") or {})
                by_path.update(dict(override.get("by_path") or {}))
                by_tag = dict(base.get("by_tag") or {})
                by_tag.update(dict(override.get("by_tag") or {}))
                # Start with base and overlay override keys
                out.update(base)
                out.update(override)
                if by_path:
                    out["by_path"] = by_path
                if by_tag:
                    out["by_tag"] = by_tag
                return out

            # Precedence: file route_map overrides DB route_map on conflicts (per README)
            route_map = _merge_route_map(db_route_map, file_route_map)
        else:
            if not self._path.exists():
                raise FileNotFoundError(f"Policy file not found: {self._path}")
            mtime = self._path.stat().st_mtime
            with self._path.open("r", encoding="utf-8") as f:
                try:
                    data = yaml.safe_load(f) or {}
                except yaml.YAMLError as exc:
                    raise ValueError(f"Invalid policy YAML: {exc}") from exc
            _consumed = {"version", "policies", "tenant", "route_map", "templates", "schema_version"}
            for key in sorted(set(data) - _consumed):
                logger.warning("RG policy file key {!r} is ignored by the loader", key)
            for key in sorted(set(dict(data.get("route_map") or {})) - {"by_path", "by_tag"}):
                logger.warning("RG route_map key {!r} is ignored by the loader", key)
            version = int(data.get("version") or 1)
            policies = dict(data.get("policies") or {})
            tenant = dict(data.get("tenant") or {})
            route_map = dict(data.get("route_map") or {})

        snap = PolicySnapshot(
            version=version,
            policies=policies,
            tenant=tenant,
            route_map=route_map,
            source_path=self._path,
            loaded_at_monotonic=self._time_source(),
            mtime=mtime,
        )

        if self._store is not None:
            self._store_revision = revision
            self._store_data = res
            self._overlay_stamp = stamp
            if store_ready:
                self._store_initialized = True
        self._snapshot = snap
        logger.info(
            "ResourceGovernor policy loaded: version={}, policies={}, path={}",
            version,
            len(policies),
            str(self._path),
        )
        for cb in self._on_change:
            try:
                cb(snap)
            except Exception as e:  # noqa: BLE001
                logger.warning("Policy on_change callback error: {}", e)
        return snap

    def get_snapshot(self) -> PolicySnapshot:
        snap = self._snapshot
        if snap is None:
            raise RuntimeError("PolicyLoader not initialized. Call load_once() first.")
        return snap

    def get_policy(self, policy_id: str) -> dict[str, Any] | None:
        snap = self.get_snapshot()
        return snap.policies.get(policy_id)

    async def start_auto_reload(self) -> None:
        if not self._reload_cfg.enabled:
            return
        if self._reload_task and not self._reload_task.done():
            return
        self._reload_task = asyncio.create_task(self._reload_loop(), name="rg_policy_reload")

    async def _reload_loop(self) -> None:
        interval = max(1, int(self._reload_cfg.interval_sec))
        # Ensure one initial snapshot exists
        if self._snapshot is None:
            try:
                await self.load_once()
            except Exception as e:  # noqa: BLE001
                logger.error("Initial policy load failed: {}", e)
        while True:
            await asyncio.sleep(interval)
            try:
                await self._maybe_reload()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.warning("Policy reload tick failed: {}", e)

    async def _maybe_reload(self) -> None:
        async with self._lock:
            if self._store is not None:
                try:
                    await self._load(force=False)
                except Exception as exc:
                    logger.warning("Resource policy reload failed, retaining prior snapshot: {}", type(exc).__name__)
            elif self._snapshot is None or (self._path.stat().st_mtime if self._path.exists() else 0) > self._snapshot.mtime:
                await self._load(force=False)

    async def shutdown(self) -> None:
        task = self._reload_task
        if task and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


# Optional helper to construct from default location & env
def default_policy_loader() -> PolicyLoader:
    try:
        from tldw_Server_API.app.core.config import (
            resolve_repo_relative_path,
            rg_policy_path,  # type: ignore
            rg_policy_path_default,
            rg_repo_root,
        )
    except Exception:
        rg_policy_path = None  # type: ignore
        rg_policy_path_default = None  # type: ignore
        resolve_repo_relative_path = None  # type: ignore
        rg_repo_root = None  # type: ignore
    if rg_policy_path:
        raw_path = rg_policy_path()
    else:
        if rg_policy_path_default:
            default_path = rg_policy_path_default()
        else:
            default_path = "Config_Files/resource_governor_policies.yaml"
        raw_path = os.getenv("RG_POLICY_PATH", default_path)
    try:
        if resolve_repo_relative_path:
            cfg_path = Path(resolve_repo_relative_path(raw_path))
        else:
            cfg_path = Path(raw_path).expanduser()
            if not cfg_path.is_absolute():
                base = rg_repo_root() if rg_repo_root else Path(__file__).resolve().parents[4]
                cfg_path = (base / cfg_path).resolve()
        if not cfg_path.exists():
            logger.warning("ResourceGovernor policy file not found at {}", str(cfg_path))
    except (OSError, RuntimeError, ValueError) as exc:
        logger.debug("Failed to resolve RG policy path '{}': {}", raw_path, exc)
        cfg_path = Path(raw_path)
    reload_enabled = os.getenv("RG_POLICY_RELOAD_ENABLED", "true").lower() in {"1", "true", "yes"}
    reload_interval = int(os.getenv("RG_POLICY_RELOAD_INTERVAL_SEC", "10"))
    return PolicyLoader(str(cfg_path), PolicyReloadConfig(reload_enabled, reload_interval))


@runtime_checkable
class PolicyStoreProtocol(Protocol):
    async def get_latest_policy(self) -> _PolicyData:
        """
        Return version, policies, tenant, optional route map and update time.
        """
        ...


def db_policy_loader(store: PolicyStoreProtocol, reload: PolicyReloadConfig | None = None) -> PolicyLoader:
    """Use the configured file for route mappings and the DB for policy values."""
    from tldw_Server_API.app.core.config import rg_policy_path

    return PolicyLoader(rg_policy_path(), reload or PolicyReloadConfig(), store=store)
