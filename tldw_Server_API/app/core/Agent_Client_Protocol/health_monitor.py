"""Agent health monitoring with auto-disable and recovery.

Periodically checks agent availability via the registry and tracks
health status with consecutive failure counting.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from loguru import logger


@dataclass
class AgentHealthStatus:
    """Health status for a single agent."""

    agent_type: str
    health: str  # "healthy" | "degraded" | "unavailable" | "unknown"
    consecutive_failures: int = 0
    last_check: str | None = None
    last_healthy: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


class AgentHealthMonitor:
    """Monitors agent health by periodically calling check_availability().

    Auto-disables agents after consecutive failures hit threshold,
    auto-recovers when they come back online.
    """

    def __init__(
        self,
        registry: Any = None,
        db: Any = None,
        check_interval: float = 60.0,
        failure_threshold: int = 3,
    ) -> None:
        self._registry = registry
        self._db = db
        self._check_interval = check_interval
        self._failure_threshold = failure_threshold
        self._statuses: dict[str, AgentHealthStatus] = {}
        self._check_lock = threading.Lock()
        self._lock = threading.Lock()
        self._task: asyncio.Task | None = None
        self._running = False

    def check_all(self, *, periodic: bool = False) -> dict[str, AgentHealthStatus]:
        """Probe locally, then publish the pass with one shared write transaction."""
        if self._registry is None:
            return {}

        with self._check_lock:
            now = _utcnow_iso()
            observations: dict[str, dict[str, Any]] = {}
            for entry in self._registry.entries:
                try:
                    observations[entry.type] = entry.check_availability()
                except Exception as exc:
                    logger.warning("Agent '{}' probe failed ({})", entry.type, type(exc).__name__)
                    observations[entry.type] = {"status": "unavailable", "reason": "probe_failed"}

            if self._db is not None and observations:
                try:
                    with self._db.health_check_batch():
                        statuses, rows = self._evaluate(observations, now, periodic, self._db)
                        self._db.record_health_checks(rows)
                except Exception as exc:
                    logger.warning("Failed to persist agent health checks ({})", type(exc).__name__)
                    statuses, _ = self._evaluate(observations, now, periodic)
            else:
                statuses, _ = self._evaluate(observations, now, periodic)

            with self._lock:
                self._statuses.update(statuses)
                return self._statuses

    def _evaluate(
        self,
        observations: dict[str, dict[str, Any]],
        now: str,
        periodic: bool,
        db: Any = None,
    ) -> tuple[dict[str, AgentHealthStatus], list[tuple[str, str, int, str, str]]]:
        """Count failures across workers and preserve transitions inside one interval."""
        statuses: dict[str, AgentHealthStatus] = {}
        rows: list[tuple[str, str, int, str, str]] = []
        for name, details in observations.items():
            previous = self._statuses.get(name)
            last_healthy = previous.last_healthy if previous else None
            failures = previous.consecutive_failures if previous else 0
            available = details.get("status") == "available"
            history = db.get_health_history(name, limit=1) if db is not None else []
            if history:
                latest = history[0]
                failures = latest["consecutive_failures"]
                healthy = latest["health"] == "healthy"
                if healthy:
                    last_healthy = latest["checked_at"]
                age = (datetime.fromisoformat(now) - datetime.fromisoformat(latest["checked_at"])).total_seconds()
                if periodic and age < 0:
                    # A slower pass finished after a newer sample was committed.
                    statuses[name] = AgentHealthStatus(
                        name,
                        latest["health"],
                        failures,
                        latest["checked_at"],
                        last_healthy,
                        json.loads(latest["details"]),
                    )
                    continue
                if periodic and age < self._check_interval and healthy == available:
                    # Report the local probe without counting the interval twice.
                    statuses[name] = AgentHealthStatus(
                        name,
                        latest["health"],
                        failures,
                        now,
                        now if healthy else last_healthy,
                        details,
                    )
                    continue

            if available:
                if failures:
                    logger.info("Agent '{}' recovered after {} failures", name, failures)
                health, failures, last_healthy = "healthy", 0, now
            else:
                failures += 1
                health = "unavailable" if failures >= self._failure_threshold else "degraded"

            statuses[name] = AgentHealthStatus(name, health, failures, now, last_healthy, details)
            if db is not None:
                rows.append((name, health, failures, json.dumps(details), now))
        return statuses, rows

    def get_status(self, agent_type: str) -> AgentHealthStatus | None:
        """Get health status for a specific agent (returns a copy)."""
        with self._lock:
            status = self._statuses.get(agent_type)
            return copy.deepcopy(status) if status else None

    def get_all_statuses(self) -> list[AgentHealthStatus]:
        """Get health statuses for all monitored agents (returns copies)."""
        with self._lock:
            return [copy.deepcopy(s) for s in self._statuses.values()]

    async def start(self) -> None:
        """Start the background health check loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._check_loop())
        logger.info(
            "Agent health monitor started (interval={}s, threshold={})",
            self._check_interval,
            self._failure_threshold,
        )

    async def stop(self) -> None:
        """Stop the background health check loop."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("Agent health monitor stopped")

    async def _check_loop(self) -> None:
        """Background loop that periodically checks all agents."""
        while self._running:
            try:
                await asyncio.to_thread(self.check_all, periodic=True)
            except Exception as exc:
                logger.error("Health check failed: {}", exc)
            await asyncio.sleep(self._check_interval)


def _utcnow_iso() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


# Module-level singleton
_monitor: AgentHealthMonitor | None = None


def get_health_monitor() -> AgentHealthMonitor:
    """Return the module-level health monitor singleton."""
    global _monitor
    if _monitor is None:
        _monitor = AgentHealthMonitor()
    return _monitor


def configure_health_monitor(registry: Any = None, db: Any = None) -> AgentHealthMonitor:
    """Configure the singleton health monitor with registry and DB.

    Call this once at application startup after dependencies are available.
    """
    global _monitor
    _monitor = AgentHealthMonitor(registry=registry, db=db)
    return _monitor
