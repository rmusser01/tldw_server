"""Bounded metadata reads for the admin API-key directory."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import fetch_all, fetch_one, fetch_value

_COLUMNS = ("id", "key_prefix", "status", "created_at", "expires_at", "last_used_at",
            "owner_user_id", "owner_username", "owner_email")
_SUMMARY = ("active", "needs_rotation", "expiring_soon", "expiring_week", "inactive", "examined", "age_known")
_HYGIENE = {"needs-rotation": "needs_rotation", "expiring-soon": "expiring_soon", "inactive": "inactive"}


async def inventory_page(conn: Any, *, is_postgres: bool, org_ids: list[int] | None, owner_id: int | None,
                         status: str | None, search: str | None, created_before: date | None,
                         hygiene: str | None, page: int, limit: int) -> dict[str, Any]:
    """Count and page the allowed owners' keys. Never select key hashes or key material."""
    if org_ids == []:
        return {"items": [], "total": 0, "summary": dict.fromkeys(_SUMMARY, 0)}
    scope = ""
    scope_args: list[Any] = []
    if org_ids:
        if is_postgres:
            comparison = "= ANY(?)"
            scope_args.append(org_ids)
        else:
            comparison = f"IN ({','.join('?' * len(org_ids))})"
            scope_args.extend(org_ids)
        scope = (f" WHERE EXISTS (SELECT 1 FROM org_members m WHERE m.user_id = u.id "  # nosec B608
                 f"AND m.status = 'active' AND m.org_id {comparison})")

    def days(column: str) -> str:
        return f"EXTRACT(EPOCH FROM {column}) / 86400.0" if is_postgres else f"(julianday({column}) - 2440587.5)"

    now = datetime.now(timezone.utc).timestamp() / 86400
    base = f"""
        WITH scoped AS (
            SELECT k.id, k.key_prefix, k.created_at, k.expires_at, k.last_used_at, u.id AS owner_user_id,
                   u.username AS owner_username, u.email AS owner_email,
                   {days("k.created_at")} AS created_day, {days("k.expires_at")} AS expiry_day,
                   {days("k.last_used_at")} AS used_day,
                   CASE WHEN LOWER(k.status) IN ('revoked','inactive','disabled') THEN 'revoked'
                        WHEN LOWER(k.status) = 'rotated' THEN 'rotated'
                        WHEN k.suspended_at IS NOT NULL OR LOWER(k.status) = 'suspended' THEN 'suspended'
                        WHEN LOWER(k.status) = 'expired' OR {days("k.expires_at")} < ? THEN 'expired'
                        WHEN LOWER(k.status) = 'active' THEN 'active' ELSE 'unknown' END AS status
            FROM api_keys k JOIN users u ON u.id = k.user_id{scope}
        ), inventory AS (
            SELECT scoped.*, 1 AS examined,
                   CASE WHEN status='unknown' OR (status='active' AND created_day IS NULL)
                        THEN 0 ELSE 1 END AS age_known,
                   CASE WHEN status='active' THEN 1 ELSE 0 END AS active,
                   CASE WHEN status='active' AND created_day <= ? THEN 1 ELSE 0 END AS needs_rotation,
                   CASE WHEN status='active' AND expiry_day <= ? THEN 1 ELSE 0 END AS expiring_soon,
                   CASE WHEN status='active' AND expiry_day <= ? THEN 1 ELSE 0 END AS expiring_week,
                   CASE WHEN status='active' AND used_day <= ? THEN 1 ELSE 0 END AS inactive
            FROM scoped
        )
    """  # nosec B608
    args = [now, *scope_args, now - 181, now + 29, now + 7, now - 31]
    clauses: list[str] = []
    filters: list[Any] = []
    if owner_id is not None:
        clauses.append("owner_user_id = ?")
        filters.append(owner_id)
    if status:
        clauses.append("status = ?")
        filters.append(status)
    if search:
        # Literal substring matching preserves prefixes that contain SQL wildcard characters.
        pattern = "%" + search.strip().lower().replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        clauses.append("(LOWER(key_prefix) LIKE ? ESCAPE '!' OR LOWER(owner_username) LIKE ? ESCAPE '!' "
                       "OR CAST(id AS TEXT) LIKE ? ESCAPE '!')")
        filters.extend([pattern] * 3)
    if created_before:
        cutoff = datetime.combine(created_before, time.min, tzinfo=timezone.utc).timestamp() / 86400 + 1
        clauses.append("created_day < ?")
        filters.append(cutoff)
    if hygiene:
        clauses.append(f"{_HYGIENE[hygiene]} = 1")
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    summary_columns = ", ".join(f"COALESCE(SUM({name}),0) AS {name}" for name in _SUMMARY)
    summary = await fetch_one(conn, is_postgres, base + f"SELECT {summary_columns} FROM inventory", args, _SUMMARY)  # nosec B608
    total = await fetch_value(conn, is_postgres, base + f"SELECT COUNT(*) FROM inventory{where}", [*args, *filters])  # nosec B608
    items = await fetch_all(
        conn, is_postgres,
        base + f"SELECT {', '.join(_COLUMNS)} FROM inventory{where} ORDER BY created_day DESC NULLS LAST, id DESC LIMIT ? OFFSET ?",  # nosec B608
        [*args, *filters, limit, (page - 1) * limit], _COLUMNS,
    )
    return {"items": items, "total": total, "summary": summary}
