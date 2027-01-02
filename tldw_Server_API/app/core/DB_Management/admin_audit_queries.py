"""Read-only aggregation of administrator-visible AuthNZ audit events."""

import json
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import fetch_all


async def error_action_counts(
    db: Any, *, postgres: bool, org_ids: list[int] | None, hours: int
) -> list[dict[str, Any]]:
    """Count each event once, including actions outside the displayed top fifty."""
    if org_ids == []:
        return []

    args: list[Any] = [hours]
    since = (
        "a.created_at > CURRENT_TIMESTAMP - CAST(? AS INTEGER) * INTERVAL '1 hour'"
        if postgres
        else "datetime(a.created_at) > datetime('now', '-' || ? || ' hours')"
    )
    scope = ""
    if org_ids is not None:
        # One bound array avoids both duplicate events and SQLite's parameter limit.
        if postgres:
            scope = "AND EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = a.user_id AND om.org_id = ANY(?))"
            args.append(org_ids)
        else:
            scope = """
                AND EXISTS (
                    SELECT 1 FROM org_members om
                    WHERE om.user_id = a.user_id AND om.org_id IN (SELECT value FROM json_each(?))
                )
            """
            args.append(json.dumps(org_ids))

    template = """
        SELECT a.action, COUNT(*) AS cnt, MAX(a.created_at) AS last_at,
               SUM(COUNT(*)) OVER () AS total_errors
        FROM audit_logs a
        WHERE {since} {scope}
          AND (LOWER(a.action) LIKE '%error%'
               OR LOWER(a.action) LIKE '%fail%'
               OR LOWER(a.action) LIKE '%denied%'
               OR LOWER(a.action) LIKE '%reject%'
               OR LOWER(a.action) LIKE '%unauthorized%'
               OR LOWER(a.action) = 'rate_limit_exceeded')
        GROUP BY a.action
        ORDER BY cnt DESC, a.action
        LIMIT 50
    """
    return await fetch_all(
        db, postgres, template.format(since=since, scope=scope), args, ("action", "cnt", "last_at", "total_errors")
    )
