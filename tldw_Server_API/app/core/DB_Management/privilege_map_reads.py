"""Scoped AuthNZ reads for privilege reporting on SQLite and PostgreSQL."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def _by_keys(pool: DatabasePool, query: str, keys: Sequence[str | int]) -> list[Any]:
    """Keep each bind list below SQLite's legacy variable ceiling."""
    rows = []
    for offset in range(0, len(keys), 500):
        batch = keys[offset : offset + 500]
        sql = query.replace("{keys}", ", ".join("?" for _ in batch))
        rows.extend(await pool.fetchall(sql, *batch))
    return rows


def _account_ids(pool: DatabasePool, values: set[str]) -> list[int]:
    """Match the public string representation of integer AuthNZ identifiers."""
    # AuthNZ uses SERIAL in PostgreSQL and INTEGER PRIMARY KEY in SQLite.
    ceiling = 2**31 if pool.pool is not None else 2**63
    ids = []
    for value in values:
        if len(value) <= 19 and value.isdecimal():
            number = int(value)
            if str(number) == value and number < ceiling:
                ids.append(number)
    return sorted(ids)


async def accounts(pool: DatabasePool, ids: set[str] | None) -> list[Any]:
    """Return requested accounts in database ID order, or the global reporting set."""
    query = "SELECT id, username, role, is_active FROM users"
    if ids is None:
        return await pool.fetchall(query + " ORDER BY id")
    return await _by_keys(pool, query + " WHERE id IN ({keys}) ORDER BY id", _account_ids(pool, ids))


async def org_members(pool: DatabasePool, org_id: str) -> list[Any]:
    """Read membership and parent status for only the requested organization."""
    return await _by_keys(
        pool,
        """SELECT om.org_id, om.user_id, om.status AS membership_status, o.is_active AS org_is_active
           FROM org_members om JOIN organizations o ON o.id = om.org_id
           WHERE om.org_id IN ({keys})""",
        _account_ids(pool, {org_id}),
    )


async def team_members(
    pool: DatabasePool, *, team_id: str | None = None, org_id: str | None = None
) -> list[Any]:
    """Read a team or an organization's teams, preserving global team reports."""
    query = """SELECT tm.team_id, tm.user_id, tm.status AS membership_status,
                      t.name AS team_name, t.org_id, t.is_active AS team_is_active
               FROM team_members tm JOIN teams t ON tm.team_id = t.id"""
    if team_id is not None:
        return await _by_keys(
            pool,
            query + " WHERE tm.team_id IN ({keys}) ORDER BY tm.team_id, tm.user_id",
            _account_ids(pool, {team_id}),
        )
    if org_id is not None:
        return await _by_keys(
            pool,
            query + " WHERE t.org_id IN ({keys}) ORDER BY tm.team_id, tm.user_id",
            _account_ids(pool, {org_id}),
        )
    return await pool.fetchall(query + " ORDER BY tm.team_id, tm.user_id")


async def assignments(pool: DatabasePool, ids: Sequence[int]) -> list[Any]:
    return await _by_keys(
        pool,
        """SELECT ur.user_id, r.name AS role_name, ur.expires_at
           FROM user_roles ur JOIN roles r ON ur.role_id = r.id
           WHERE ur.user_id IN ({keys})""",
        ids,
    )


async def role_permissions(pool: DatabasePool, names: Sequence[str]) -> list[Any]:
    return await _by_keys(
        pool,
        """SELECT r.name AS role_name, p.name AS permission_name
           FROM role_permissions rp JOIN roles r ON rp.role_id = r.id
           JOIN permissions p ON rp.permission_id = p.id
           WHERE r.name IN ({keys})""",
        names,
    )


async def direct_permissions(pool: DatabasePool, ids: Sequence[int]) -> list[Any]:
    return await _by_keys(
        pool,
        """SELECT up.user_id, p.name AS permission_name, up.granted, up.expires_at
           FROM user_permissions up JOIN permissions p ON up.permission_id = p.id
           WHERE up.user_id IN ({keys})""",
        ids,
    )
