"""Admin uptime history service — record and query dependency health probes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.DB_Management import admin_uptime_history as store


@dataclass
class HealthProbeRecord:
    id: int
    service_name: str
    status: str
    latency_ms: int | None
    error_message: str | None
    checked_at: str


def _cutoff(days: int) -> datetime:
    """Reject negative retention and avoid overflowing the earliest representable UTC date."""
    if days < 0:
        raise ValueError("History windows must be non-negative")
    now = datetime.now(timezone.utc)
    if days >= now.toordinal():
        return datetime.min.replace(tzinfo=timezone.utc)
    return now - timedelta(days=days)


class AdminUptimeHistoryService:
    """Records health probe results and serves uptime history."""

    def __init__(self, db_pool: DatabasePool | None = None):
        self._pool = db_pool

    async def _get_pool(self) -> DatabasePool:
        if self._pool is not None:
            return self._pool
        return await get_db_pool()

    async def record_probe(
        self,
        *,
        service_name: str,
        status: str,
        latency_ms: int | None = None,
        error_message: str | None = None,
        checked_at: datetime | None = None,
    ) -> None:
        """Write a health probe result to the time-series table."""
        await store.insert_probe(
            await self._get_pool(),
            service_name=service_name,
            status=status,
            latency_ms=latency_ms,
            error_message=error_message,
            checked_at=checked_at or datetime.now(timezone.utc),
        )

    async def _history(
        self, service_name: str | None, range_days: int, bucket_hours: int
    ) -> dict[str, list[dict[str, Any]]]:
        """Collect the ordered aggregate rows by service, retaining the public bucket shape."""
        if bucket_hours <= 0:
            raise ValueError("Uptime bucket hours must be positive")
        rows = await store.probe_buckets(
            await self._get_pool(),
            service_name=service_name,
            cutoff=_cutoff(range_days),
            bucket_hours=bucket_hours,
        )
        services: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            bucket = row["bucket"]
            if not isinstance(bucket, str):
                # PostgreSQL returns a timestamptz. Match SQLite's UTC text format.
                bucket = bucket.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            services.setdefault(row["service_name"], []).append(
                {
                    "bucket": bucket,
                    "uptime_pct": round(row["healthy_count"] / row["probes"] * 100, 2),
                    "probes": row["probes"],
                }
            )
        return services

    async def get_uptime_history(
        self,
        service_name: str,
        *,
        range_days: int = 30,
        bucket_hours: int = 24,
    ) -> list[dict[str, Any]]:
        """Return uptime percentage per bucket for a service.

        Each entry carries the UTC bucket start, uptime percentage, and probe count.
        Entries are ordered oldest-first.
        """
        services = await self._history(service_name, range_days, bucket_hours)
        return services.get(service_name, [])

    async def get_all_services_uptime(
        self,
        *,
        range_days: int = 30,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return daily uptime history for all tracked services."""
        return await self._history(None, range_days, 24)

    async def cleanup_old_probes(self, *, keep_days: int = 90) -> int:
        """Delete probes older than *keep_days*. Returns count deleted."""
        cutoff = _cutoff(keep_days)
        count = await store.delete_old_probes(await self._get_pool(), cutoff)
        if count:
            logger.info("Cleaned up {} old health probe records", count)
        return count


# Module-level singleton
_service: AdminUptimeHistoryService | None = None


def get_admin_uptime_history_service() -> AdminUptimeHistoryService:
    global _service
    if _service is None:
        _service = AdminUptimeHistoryService()
    return _service


async def record_health_report(report: dict[str, Any]) -> None:
    """Save each completed probe independently, without retaining raw error details."""
    for dependency in report["dependencies"]:
        try:
            await get_admin_uptime_history_service().record_probe(
                service_name=dependency["name"],
                status=dependency["status"],
                latency_ms=dependency.get("latency_ms"),
                checked_at=datetime.fromisoformat(report["checked_at"]),
            )
        except Exception as exc:  # noqa: BLE001 - isolate each best-effort post-response write
            logger.warning(
                "Could not record dependency history for {} ({})",
                dependency["name"],
                type(exc).__name__,
            )
