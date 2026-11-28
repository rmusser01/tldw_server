"""Passive per-user evaluations routing and eviction of existing local limiters.

Importing the active limiter module would construct its legacy global store.
This capability deliberately inspects only already-loaded instances instead.
Schema provisioning remains exclusively with existing store owners.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Evaluations.identity import canonical_evaluations_user_scope
from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigProcessRunner, ConfigWriteGateway


def evict_existing_limiter(db_path: Path, user_id: str) -> None:
    """Evict matching live caches, never obtain a cold limiter or initialize one."""
    module = sys.modules.get("tldw_Server_API.app.core.Evaluations.user_rate_limiter")
    if module is None:
        return
    with getattr(module, "_user_rate_limiter_lock", None) or nullcontext():
        instances = list(getattr(module, "_user_rate_limiter_instances", {}).values())
        instances.append(getattr(module, "user_rate_limiter", None))
    seen: set[int] = set()
    for instance in instances:
        if instance is not None and id(instance) not in seen and Path(instance.db_path).resolve() == db_path.resolve():
            instance._evict_config(user_id)
            seen.add(id(instance))


class ExistingEvaluationStores:
    """Resolve the same per-user authority without directory/table creation."""

    def __init__(self, *, base_directory: Path | None = None, runner: ConfigProcessRunner | None = None) -> None:
        self._base = Path(base_directory) if base_directory is not None else DatabasePaths.resolve_user_db_base_dir()
        self._runner = runner or ConfigProcessRunner()
        self._gateways: dict[str, ConfigWriteGateway] = {}

    def for_user(self, user_id: str | int) -> ConfigWriteGateway:
        """Return one passive process gateway per canonical user/store."""
        key = canonical_evaluations_user_scope(user_id)
        if key not in self._gateways:
            path = (
                DatabasePaths.resolve_user_base_directory(key, base_dir_override=self._base)
                / DatabasePaths.EVALUATIONS_SUBDIR
                / DatabasePaths.EVALUATIONS_DB_NAME
            )
            self._gateways[key] = ConfigWriteGateway(
                str(path), runner=self._runner, evict=lambda uid: evict_existing_limiter(path, uid)
            )
        return self._gateways[key]

    async def verify_ready(self) -> None:
        """Verify existing stores only; absent per-user stores remain absent."""
        if not self._base.exists():
            return
        for directory in sorted(self._base.iterdir()):
            if directory.is_dir():
                path = directory / DatabasePaths.EVALUATIONS_SUBDIR / DatabasePaths.EVALUATIONS_DB_NAME
                if path.exists():
                    await self.for_user(directory.name).verify_ready()
