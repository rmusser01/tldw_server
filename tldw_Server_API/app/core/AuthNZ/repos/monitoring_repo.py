"""AuthNZ monitoring repository over audit_logs, sessions, and api_keys."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import AuthnzMonitoringError
from tldw_Server_API.app.core.AuthNZ.repos.datetime_utils import _strip_tzinfo


@dataclass
class AuthnzMonitoringRepo:
    """
    Repository for AuthNZ monitoring-related queries.

    This repo centralizes reads/writes against ``audit_logs``, ``sessions``,
    and ``api_keys`` used by the monitoring subsystem so that backend-specific
    SQL handling is not embedded directly in business logic.
    """

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        """Return True when the underlying DatabasePool is using PostgreSQL."""
        return bool(getattr(self.db_pool, "pool", None))

    async def api_key_minute_peaks(
        self, *, start: datetime, end: datetime, use_request_log: bool
    ) -> list[dict[str, Any]]:
        """Return ten highest relative peaks with totals over all observed active keys.

        The middleware and optional audit stream can cover the same request.
        Read exactly one source. Audit lifecycle events never count as usage.
        """
        start, end = _strip_tzinfo(start), _strip_tzinfo(end)
        source = (
            "SELECT key_id, ts FROM usage_log WHERE ts >= ? AND ts < ?"
            if use_request_log else
            "SELECT api_key_id, created_at FROM api_key_audit_log "
            "WHERE action = 'used' AND created_at >= ? AND created_at < ?"
        )
        query = """
            WITH observations(key_id, stamp) AS ({source}),
            minutes AS (
                SELECT key_id, {minute} AS minute_start, COUNT(*) AS hits
                FROM observations
                WHERE key_id IS NOT NULL {bounds}
                GROUP BY key_id, minute_start
            ), peaks AS (
                SELECT k.id, k.rate_limit, MAX(m.hits) AS peak, SUM(m.hits) AS observations
                FROM minutes m JOIN api_keys k ON k.id = m.key_id
                WHERE k.status = 'active'
                GROUP BY k.id, k.rate_limit
            )
            SELECT id, rate_limit, peak, COUNT(*) OVER () AS key_count,
                   CAST(SUM(observations) OVER () AS BIGINT) AS total,
                   SUM(CASE WHEN rate_limit > 0 AND peak * 5 > CAST(rate_limit AS BIGINT) * 4 THEN 1 ELSE 0 END)
                       OVER () AS alert_count
            FROM peaks
            ORDER BY CASE WHEN rate_limit > 0 THEN 1.0 * peak / rate_limit ELSE 0 END DESC, id
            LIMIT 10
        """
        try:
            if self._is_postgres_backend():
                sql = query.format(source=source, minute="date_trunc('minute', stamp)", bounds="")
                rows = await self.db_pool.fetchall(sql, (start, end))
            else:
                # Index the calendar-date range first, allowing for offsets. The
                # exact UTC predicate accepts both space and T separators and
                # preserves fractions immediately before a minute boundary.
                sql = query.format(
                    source=source,
                    minute="substr(tldw_utc_iso(stamp), 1, 16)",
                    bounds="AND tldw_utc_iso(stamp) >= ? AND tldw_utc_iso(stamp) < ?",
                )
                async with self.db_pool.acquire() as conn:
                    await conn.enable_utc_timestamp_comparison()
                    cursor = await conn.execute(sql, (
                        (start.date() - timedelta(days=1)).isoformat(),
                        (end.date() + timedelta(days=2)).isoformat(),
                        start.replace(tzinfo=timezone.utc).isoformat(timespec="microseconds"),
                        end.replace(tzinfo=timezone.utc).isoformat(timespec="microseconds"),
                    ))
                    rows = await cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            raise AuthnzMonitoringError("api_key_minute_peaks", detail=type(exc).__name__) from exc

    async def insert_metric_audit_log(self, action: str, details_json: str, created_at: datetime) -> None:
        """
        Insert a metric record into ``audit_logs``.

        Mirrors the existing monitoring behavior which stores metrics as
        audit_log entries with ``action`` = ``metric_*``.
        """
        try:
            normalized = _strip_tzinfo(created_at)
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    await conn.execute(
                        """
                        INSERT INTO audit_logs (action, details, created_at)
                        VALUES ($1, $2, $3)
                        """,
                        action,
                        details_json,
                        normalized,
                    )
                else:
                    await conn.execute(
                        """
                        INSERT INTO audit_logs (action, details, created_at)
                        VALUES (?, ?, ?)
                        """,
                        (action, details_json, normalized.isoformat()),
                    )
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.insert_metric_audit_log failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "insert_metric_audit_log", detail=str(exc)
            ) from exc

    async def delete_audit_logs_before(self, cutoff: datetime) -> int:
        """
        Delete audit_log rows older than the provided cutoff.

        Returns a best-effort count of rows deleted.
        """
        try:
            async with self.db_pool.transaction() as conn:
                deleted = 0
                if self._is_postgres_backend():
                    cutoff_param = _strip_tzinfo(cutoff)
                    result = await conn.execute(
                        "DELETE FROM audit_logs WHERE created_at < $1",
                        cutoff_param,
                    )
                    if isinstance(result, str):
                        try:
                            deleted = int(result.split()[-1])
                        except (ValueError, IndexError):
                            deleted = 0
                else:
                    cutoff_param = _strip_tzinfo(cutoff).isoformat()
                    cursor = await conn.execute(
                        "DELETE FROM audit_logs WHERE created_at < ?",
                        (cutoff_param,),
                    )
                    deleted = getattr(cursor, "rowcount", 0) or 0
                return int(deleted or 0)
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.delete_audit_logs_before failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "delete_audit_logs_before", detail=str(exc)
            ) from exc

    async def get_metrics_window_summary(self, cutoff: datetime) -> dict[str, int]:
        """
        Return aggregate authentication and rate-limit metrics for a time window.

        The result mirrors the row consumed by ``AuthNZMonitor.get_metrics_summary``.
        """
        try:
            if self._is_postgres_backend():
                cutoff_param = _strip_tzinfo(cutoff)
                query = """
                SELECT
                    COUNT(CASE WHEN action = 'metric_auth_success' THEN 1 END) as successful_auths,
                    COUNT(CASE WHEN action = 'metric_auth_failure' THEN 1 END) as failed_auths,
                    COUNT(CASE WHEN action = 'metric_rate_limit_hit' THEN 1 END) as rate_limit_hits
                FROM audit_logs
                WHERE created_at > $1
                  AND action LIKE 'metric_%'
                """
            else:
                cutoff_param = _strip_tzinfo(cutoff).isoformat()
                query = """
                SELECT
                    COUNT(CASE WHEN action = 'metric_auth_success' THEN 1 END) as successful_auths,
                    COUNT(CASE WHEN action = 'metric_auth_failure' THEN 1 END) as failed_auths,
                    COUNT(CASE WHEN action = 'metric_rate_limit_hit' THEN 1 END) as rate_limit_hits
                FROM audit_logs
                WHERE created_at > ?
                  AND action LIKE 'metric_%'
                """

            row = await self.db_pool.fetchone(query, cutoff_param)
            if not row:
                return {
                    "successful_auths": 0,
                    "failed_auths": 0,
                    "rate_limit_hits": 0,
                }

            # Normalize to a plain mapping of int counts for callers.
            if isinstance(row, dict):
                data: dict[str, Any] = row
            else:
                # Fallback for sequence-like rows
                keys = ("successful_auths", "failed_auths", "rate_limit_hits")
                data = {k: (row[idx] if idx < len(row) else 0) for idx, k in enumerate(keys)}  # type: ignore[index]

            result: dict[str, int] = {}
            for key in ("successful_auths", "failed_auths", "rate_limit_hits"):
                raw_value = data.get(key, 0) or 0
                try:
                    value = int(raw_value)
                except (TypeError, ValueError):
                    value = 0
                result[key] = value
            return result
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.get_metrics_window_summary failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "get_metrics_window_summary", detail=str(exc)
            ) from exc

    async def get_active_sessions_count(self, now: datetime) -> int:
        """
        Return the count of active sessions at the given timestamp.
        """
        try:
            if self._is_postgres_backend():
                expires_param = _strip_tzinfo(now)
                query = """
                SELECT COUNT(*) as active_sessions
                FROM sessions
                WHERE expires_at > $1
                  AND (is_revoked = $2 OR is_revoked IS NULL)
                """
            else:
                expires_param = _strip_tzinfo(now).isoformat()
                query = """
                SELECT COUNT(*) as active_sessions
                FROM sessions
                WHERE expires_at > ?
                  AND (is_revoked = ? OR is_revoked IS NULL)
                """
            revoked_inactive_value = False

            row = await self.db_pool.fetchone(query, expires_param, revoked_inactive_value)
            if not row:
                return 0
            value = row.get("active_sessions") if isinstance(row, dict) else row[0]
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.get_active_sessions_count failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "get_active_sessions_count", detail=str(exc)
            ) from exc

    async def get_active_api_keys_count(self) -> int:
        """
        Return the count of active API keys.
        """
        try:
            row = await self.db_pool.fetchone(
                """
                SELECT COUNT(*) as active_keys
                FROM api_keys
                WHERE status = 'active'
                """
            )
            if not row:
                return 0
            value = row.get("active_keys") if isinstance(row, dict) else row[0]
            try:
                return int(value or 0)
            except (TypeError, ValueError):
                return 0
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.get_active_api_keys_count failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "get_active_api_keys_count", detail=str(exc)
            ) from exc

    async def get_recent_security_alerts(self, limit: int = 10) -> list[dict[str, Any]]:
        """
        Return recent security-alert metric audit_log rows.

        Each item includes ``action``, ``details``, and ``created_at``.
        """
        try:
            if self._is_postgres_backend():
                query = """
                SELECT action, details, created_at
                FROM audit_logs
                WHERE action = 'metric_security_alert'
                ORDER BY created_at DESC
                LIMIT $1
                """
            else:
                query = """
                SELECT action, details, created_at
                FROM audit_logs
                WHERE action = 'metric_security_alert'
                ORDER BY created_at DESC
                LIMIT ?
                """

            rows = await self.db_pool.fetchall(query, int(limit))
            # Normalize to a list of plain dicts for all backends
            return [dict(r) for r in (rows or [])]
        except Exception as exc:  # pragma: no cover - surfaced through callers
            logger.error(
                "AuthnzMonitoringRepo.get_recent_security_alerts failed: {}", exc
            )
            raise AuthnzMonitoringError(
                "get_recent_security_alerts", detail=str(exc)
            ) from exc
