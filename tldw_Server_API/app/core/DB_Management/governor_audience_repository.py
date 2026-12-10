"""Bounded membership reads for the administrator's requested Governor audiences."""

import json
from typing import Any


async def _rows(db, postgres: bool, sql: str, values: list[Any] | None = None):
    """Bind one array on PostgreSQL or one JSON array on SQLite."""
    if postgres:
        return await db.fetch(sql, *([values] if values is not None else []))
    params = (json.dumps(values),) if values is not None else ()
    cursor = await db.execute(sql.replace("{values}", "SELECT value FROM json_each(?)"), params)
    return await cursor.fetchall()


async def visible_users(db, postgres: bool, org_ids: list[int] | None):
    """Return one user ID and primary role within the authorized organization union."""
    if org_ids is None:
        return await _rows(db, postgres, "SELECT id, LOWER(role) FROM users")
    query = """SELECT u.id, LOWER(u.role) FROM users u WHERE EXISTS
        (SELECT 1 FROM org_members m WHERE m.user_id=u.id AND m.status='active' AND m.org_id IN ({values}))"""
    if postgres:
        query = query.replace("IN ({values})", "= ANY($1::bigint[])")
    return await _rows(db, postgres, query, org_ids)


async def organization_members(db, postgres: bool, requested: list[int]):
    """Fetch all memberships for the requested admitted organization IDs at once."""
    query = "SELECT user_id, org_id FROM org_members WHERE status='active' AND org_id IN ({values})"
    if postgres:
        query = query.replace("IN ({values})", "= ANY($1::bigint[])")
    return await _rows(db, postgres, query, requested)


async def assigned_roles(db, postgres: bool, requested: list[str]):
    """Fetch current role assignments for the requested audience names."""
    query = """SELECT ur.user_id, LOWER(r.name) FROM user_roles ur JOIN roles r ON r.id = ur.role_id
        WHERE LOWER(r.name) IN ({values}) AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP)"""
    if postgres:
        query = query.replace("IN ({values})", "= ANY($1::text[])")
    return await _rows(db, postgres, query, requested)
