"""Bounded metadata reads for the admin API-key directory."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date, datetime, time, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import fetch_all, fetch_one, fetch_value

_COLUMNS = ("id", "key_prefix", "status", "created_at", "expires_at", "last_used_at",
            "owner_user_id", "owner_username", "owner_email")
_SUMMARY = ("active", "needs_rotation", "expiring_soon", "expiring_week", "inactive", "examined", "age_known")
_HYGIENE = {"needs-rotation": "needs_rotation", "expiring-soon": "expiring_soon", "inactive": "inactive"}


async def page_usage(conn: Any, *, is_postgres: bool, key_ids: list[int]) -> list[dict[str, Any]]:
    """Match retained LLM usage to the registered keys and owners on one inventory page."""
    if not key_ids:
        return []
    placeholders = ", ".join("?" for _ in key_ids)
    # A failed optional read must not invalidate the inventory transaction on PostgreSQL.
    async with conn.transaction() if is_postgres else nullcontext():
        return await fetch_all(
            conn, is_postgres, f"""
            SELECT l.key_id, SUM(COALESCE(l.total_tokens, 0)) AS total_tokens,
                   SUM(COALESCE(l.total_cost_usd, 0)) AS estimated_cost_usd
            FROM llm_usage_log l
            JOIN api_keys k ON k.id = l.key_id AND k.user_id = l.user_id
            WHERE l.key_id IN ({placeholders})
            GROUP BY l.key_id
            """,  # nosec B608 - only bind placeholders are generated
            key_ids, ("key_id", "total_tokens", "estimated_cost_usd"),
        )


async def resolve_key_usage_owner(
    conn: Any, *, is_postgres: bool, key_id: str, actor_user_id: int | None, platform_admin: bool,
) -> tuple[int, int] | None:
    """Resolve a registered identifier and its active owner scope in one metadata-only read."""
    if "\x00" in key_id:
        return None
    # Keep both indexed lookup paths. Embedded identifiers can also contain only digits.
    row_id = None
    if len(key_id) <= 19 and key_id.isascii() and key_id.isdecimal():
        number = int(key_id)
        if number <= 2**63 - 1 and str(number) == key_id:
            row_id = number
    rows = await fetch_all(
        conn, is_postgres, """
        SELECT k.id, k.user_id, (? OR EXISTS (
            SELECT 1 FROM org_members actor
            JOIN org_members target ON target.org_id = actor.org_id
            WHERE actor.user_id = ? AND actor.status = 'active'
              AND target.user_id = k.user_id AND target.status = 'active'
        )) AS visible
        FROM api_keys k JOIN users u ON u.id = k.user_id
        WHERE k.id = CAST(? AS BIGINT) OR k.key_id = ?
        LIMIT 2
        """,
        [platform_admin, actor_user_id, row_id, key_id], ("id", "user_id", "visible"),
    )
    # A legacy embedded identifier that aliases another row's numeric ID has no unique owner.
    if len(rows) != 1 or not rows[0]["visible"]:
        return None
    return rows[0]["id"], rows[0]["user_id"]


def _utc_timestamp(stamp: datetime | str) -> str:
    """The usage writers persist UTC, including on timestamp-without-time-zone columns."""
    parsed = datetime.fromisoformat(stamp) if isinstance(stamp, str) else stamp
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


async def top_key_usage(conn: Any, *, is_postgres: bool, limit: int) -> list[dict[str, Any]]:
    """Rank retained usage, counting HTTP requests independently of provider calls."""
    rows = await fetch_all(
        conn, is_postgres, """
        WITH totals AS (
            SELECT key_id, user_id, COUNT(*) AS requests, 0 AS tokens,
                   0 AS cost, MAX(ts) AS last_used
            FROM usage_log WHERE key_id IS NOT NULL
            GROUP BY key_id, user_id
            UNION ALL
            SELECT key_id, user_id, 0, SUM(COALESCE(total_tokens, 0)),
                   CASE WHEN COUNT(total_cost_usd) = COUNT(*) THEN SUM(total_cost_usd) END, MAX(ts)
            FROM llm_usage_log WHERE key_id IS NOT NULL
            GROUP BY key_id, user_id
        )
        SELECT k.id AS key_id, SUM(t.requests) AS request_count, SUM(t.tokens) AS total_tokens,
               CASE WHEN COUNT(t.cost) = COUNT(*) THEN SUM(t.cost) END AS estimated_cost_usd,
               MAX(t.last_used) AS last_used_at
        FROM totals t
        JOIN api_keys k ON k.id = t.key_id AND k.user_id = t.user_id
        JOIN users u ON u.id = k.user_id
        GROUP BY k.id ORDER BY total_tokens DESC, k.id LIMIT ?
        """,
        [limit], ("key_id", "request_count", "total_tokens", "estimated_cost_usd", "last_used_at"),
    )
    for row in rows:
        row["key_id"] = str(row["key_id"])
        row["last_used_at"] = _utc_timestamp(row["last_used_at"])
    return rows


async def key_usage(conn: Any, *, is_postgres: bool, key_id: int, owner_id: int) -> dict[str, Any]:
    """Compute retained totals before limiting snapshots to the latest 90 active UTC dates."""
    rows = await fetch_all(
        conn, is_postgres, """
        WITH events AS (
            SELECT ts, 1 AS requests, 0 AS prompt, 0 AS completion, 0 AS tokens, 0 AS cost
            FROM usage_log WHERE key_id = ? AND user_id = ?
            UNION ALL
            SELECT ts, 0, COALESCE(prompt_tokens, 0), COALESCE(completion_tokens, 0),
                   COALESCE(total_tokens, 0), total_cost_usd
            FROM llm_usage_log WHERE key_id = ? AND user_id = ?
        ), daily AS (
            SELECT DATE(ts) AS day, SUM(requests) AS requests, SUM(prompt) AS prompt,
                   SUM(completion) AS completion, SUM(tokens) AS tokens, MAX(ts) AS last_used,
                   CASE WHEN COUNT(cost) = COUNT(*) THEN SUM(cost) END AS cost
            FROM events GROUP BY DATE(ts)
        )
        SELECT day, requests, tokens, cost, last_used,
               SUM(requests) OVER () AS request_count, SUM(tokens) OVER () AS total_tokens,
               SUM(prompt) OVER () AS prompt_tokens, SUM(completion) OVER () AS completion_tokens,
               CASE WHEN COUNT(cost) OVER () = COUNT(*) OVER () THEN SUM(cost) OVER () END AS estimated_cost_usd
        FROM daily ORDER BY day DESC LIMIT 90
        """,
        [key_id, owner_id, key_id, owner_id],
        ("day", "requests", "tokens", "cost", "last_used", "request_count", "total_tokens",
         "prompt_tokens", "completion_tokens", "estimated_cost_usd"),
    )
    if not rows:
        return {}
    latest = rows[0]
    return {
        "request_count": latest["request_count"],
        "total_tokens": latest["total_tokens"],
        "prompt_tokens": latest["prompt_tokens"],
        "completion_tokens": latest["completion_tokens"],
        "estimated_cost_usd": latest["estimated_cost_usd"],
        "last_used_at": _utc_timestamp(latest["last_used"]),
        "daily_snapshots": [
            {"date": str(row["day"]), "requests": row["requests"], "tokens": row["tokens"], "cost_usd": row["cost"]}
            for row in reversed(rows)
        ],
    }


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
