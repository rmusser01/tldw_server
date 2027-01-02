"""Shared, sanitized dependency readiness collection for operator probes."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import sqlite3
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Request
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state

_READINESS_GUARD_EXCEPTIONS = (
    AttributeError,
    DatabaseError,
    ImportError,
    KeyError,
    ModuleNotFoundError,
    OSError,
    RuntimeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


@dataclass(frozen=True)
class ReadinessSnapshot:
    """Sanitized dependency readiness result shared by all readiness surfaces."""

    ready: bool
    reason: str | None
    details: Mapping[str, Any]


def internal_readiness_payload(snapshot: ReadinessSnapshot) -> dict[str, str]:
    """Return the detail-free payload used by the loopback readiness probe."""

    return {"status": "ready" if snapshot.ready else "not_ready"}


def operator_readiness_payload(snapshot: ReadinessSnapshot) -> dict[str, Any]:
    """Return the sanitized diagnostic payload used by authenticated routes."""

    return {
        "status": "ready" if snapshot.ready else "not_ready",
        **dict(snapshot.details),
        **({"reason": snapshot.reason} if snapshot.reason else {}),
    }


def is_loopback_peer(request: Request) -> bool:
    """Trust only the ASGI peer address when admitting internal probes."""

    client = request.scope.get("client")
    if not client:
        return False
    try:
        return ipaddress.ip_address(client[0]).is_loopback
    except ValueError:
        return False


def _public_database_health(health: object) -> dict[str, Any]:
    """Allowlist database details suitable for authenticated readiness output."""

    if not isinstance(health, dict):
        return {"status": "unhealthy", "type": "unknown", "error": "database_unavailable"}
    database_type = health.get("type")
    if database_type not in {"postgresql", "sqlite"}:
        database_type = "unknown"
    if health.get("status") != "healthy":
        return {"status": "unhealthy", "type": database_type, "error": "database_unavailable"}
    public_health: dict[str, Any] = {"status": "healthy", "type": database_type}
    for metric in ("pool_size", "idle_connections", "active_connections", "database_size_mb"):
        value = health.get(metric)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            public_health[metric] = value
    return public_health


def _load_resource_governor_policy(policy_path: Path) -> dict[str, Any] | None:
    """Synchronously load sanitized policy metadata for a worker thread."""

    try:
        if not policy_path.exists():
            return None
        with policy_path.open("r", encoding="utf-8") as policy_file:
            policy = yaml.safe_load(policy_file) or {}
        return {
            "version": int(policy.get("version") or 1),
            "store": os.getenv("RG_POLICY_STORE", "file"),
            "policies": len((policy.get("policies") or {}).keys()),
        }
    except _READINESS_GUARD_EXCEPTIONS:
        return None


async def _resource_governor_policy(app: FastAPI) -> dict[str, Any] | None:
    """Read sanitized Resource Governor metadata without blocking the event loop."""

    try:
        version = getattr(app.state, "rg_policy_version", None)
        if version is not None:
            return {
                "version": int(version),
                "store": getattr(app.state, "rg_policy_store", None),
                "policies": getattr(app.state, "rg_policy_count", None),
            }
        policy_path = os.getenv("RG_POLICY_PATH")
        if policy_path:
            return await asyncio.to_thread(_load_resource_governor_policy, Path(policy_path))
    except _READINESS_GUARD_EXCEPTIONS:
        return None
    return None


# Hold the slot in the worker until cleanup, even when the HTTP request times out.
_WORKFLOW_PROBES = threading.BoundedSemaphore(2)
_WORKFLOW_PROBE_TIMEOUT = 2.0


def probe_workflows_database() -> dict[str, Any]:
    """Inspect the configured database with bounded synchronous resource ownership."""
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase, WorkflowsSchemaError

    if not _WORKFLOW_PROBES.acquire(blocking=False):
        raise WorkflowsSchemaError("Workflow probes are busy")
    try:
        backend = DB_Manager.get_content_backend_instance()
        result = WorkflowsDatabase.probe_schema(db_path=DB_Manager.single_user_workflows_path, backend=backend)
        if backend and backend.backend_type == BackendType.POSTGRESQL:
            version, expected = result["schema_version"], result["expected_version"]
            if type(version) is not int or type(expected) is not int or version != expected:
                raise WorkflowsSchemaError("Workflows schema requires owner migration")
        return {"backend": backend.backend_type.name if backend else "sqlite", **result}
    except (sqlite3.Error, BackendDatabaseError) as exc:
        raise WorkflowsSchemaError("Workflow database health check failed") from exc
    finally:
        _WORKFLOW_PROBES.release()


async def collect_readiness_snapshot(app: FastAPI) -> ReadinessSnapshot:
    """Collect one sanitized readiness snapshot without exposing exception text."""

    try:
        lifecycle = get_or_create_lifecycle_state(app)
        if lifecycle.draining or lifecycle.phase == "draining":
            return ReadinessSnapshot(False, "shutdown_in_progress", {})

        try:
            from tldw_Server_API.app.core.Workflows.engine import WorkflowScheduler

            engine_stats = WorkflowScheduler.instance().stats()
        except _READINESS_GUARD_EXCEPTIONS:
            engine_stats = {"queue_depth": None, "active_tenants": None, "active_workflows": None}

        from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

        db_pool = await get_db_pool()
        db_health = _public_database_health(await db_pool.health_check())
        if "active_connections" in db_health:
            from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

            get_metrics_registry().set_gauge("db_connections_active", db_health["active_connections"], {"database": "authnz"})

        try:
            workflow_health = await asyncio.wait_for(
                asyncio.to_thread(probe_workflows_database), timeout=_WORKFLOW_PROBE_TIMEOUT,
            )
            schema_version = workflow_health["schema_version"]
            expected_version = workflow_health["expected_version"]
        except _READINESS_GUARD_EXCEPTIONS:
            return ReadinessSnapshot(False, "workflows_schema_not_ready", {})

        try:
            from tldw_Server_API.app.core.Chat.provider_manager import get_provider_manager

            provider_manager = get_provider_manager()
            provider_health = provider_manager.get_health_report() if provider_manager else {}
            providers_initialized = provider_manager is not None
        except _READINESS_GUARD_EXCEPTIONS:
            provider_health = {}
            providers_initialized = False

        from tldw_Server_API.app.core.Metrics import OTEL_AVAILABLE

        ready = db_health.get("status") == "healthy"
        if schema_version is not None and expected_version is not None:
            ready = ready and schema_version == expected_version
        details: dict[str, Any] = {
            "database": db_health,
            "workflows_db": {"schema_version": schema_version, "expected_version": expected_version},
            "engine": engine_stats,
            "providers_initialized": providers_initialized,
            "provider_health": provider_health,
            "otel_available": bool(OTEL_AVAILABLE),
        }
        resource_governor_policy = await _resource_governor_policy(app)
        if resource_governor_policy is not None:
            details["rg_policy"] = resource_governor_policy
        return ReadinessSnapshot(ready, None, details)
    except _READINESS_GUARD_EXCEPTIONS as exc:
        logger.bind(exception_type=type(exc).__name__).debug("Readiness check failed")
        return ReadinessSnapshot(False, "dependency_check_failed", {})
