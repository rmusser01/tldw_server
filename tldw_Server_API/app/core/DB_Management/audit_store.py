"""Shared database location and scoped security summaries for SQLite audit stores."""

from __future__ import annotations

from pathlib import Path

import aiosqlite


def shared_database_path() -> Path:
    """Resolve storage lazily so per-user audit stores need no shared configuration."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    return DatabasePaths.get_shared_audit_db_path()


async def read_security_summary(
    db: aiosqlite.Connection,
    *,
    start_iso: str,
    category: str,
    high_risk_score: int,
    shared_mode: bool,
    tenant_user_id: str | None,
    allow_cross_tenant: bool,
) -> dict[str, int | list[str]]:
    """Count security events and rank failing sources in the same scope.

    Per-user stores have no tenant column. Shared stores require a normalized
    tenant ID unless the caller explicitly allows a cross-tenant read.
    """
    scope = "timestamp >= ? AND category = ?"
    params = [start_iso, category]
    if shared_mode:
        if tenant_user_id:
            scope += " AND tenant_user_id = ?"
            params.append(tenant_user_id)
        elif not allow_cross_tenant:
            scope += " AND 1=0"
    user_field = "tenant_user_id" if shared_mode else "context_user_id"
    failed = "LOWER(COALESCE(result, '')) IN ('failure', 'error')"

    # Interpolate only fixed SQL fragments. All caller values are bound.
    totals_sql = f"""
        SELECT COUNT(*),
               COUNT(CASE WHEN risk_score >= ? THEN 1 END),
               COUNT(CASE WHEN {failed} THEN 1 END),
               COUNT(DISTINCT NULLIF({user_field}, ''))
        FROM audit_events
        WHERE {scope}
    """  # nosec B608
    async with db.execute(totals_sql, [high_risk_score, *params]) as cur:
        total, high_risk, failures, users = await cur.fetchone() or (0, 0, 0, 0)

    top_ips_sql = f"""
        SELECT context_ip_address, COUNT(*) AS cnt
        FROM audit_events
        WHERE {scope} AND {failed}
          AND context_ip_address IS NOT NULL
          AND context_ip_address != ''
        GROUP BY context_ip_address
        ORDER BY cnt DESC
        LIMIT 5
    """  # nosec B608
    async with db.execute(top_ips_sql, params) as cur:
        rows = await cur.fetchall()

    return {
        "high_risk_events": int(high_risk),
        "failure_events": int(failures),
        "unique_security_users": int(users),
        "top_failing_ips": [str(row[0]) for row in rows],
        "total_events": int(total),
    }
