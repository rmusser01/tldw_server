"""Bounded federation reads and caller-transaction writes on the AuthNZ connection."""

from __future__ import annotations

import json
from typing import Any

from tldw_Server_API.app.core.DB_Management.transaction_queries import (
    affected_rows,
    dollar,
    fetch_all,
    fetch_one,
)


async def ownership_table_exists(pool: Any) -> bool:
    """Avoid PostgreSQL bootstrap DDL and its schema locks during concurrent logins."""
    return bool(await pool.fetchval("SELECT to_regclass('public.federated_managed_grants') IS NOT NULL"))


async def lock_user(conn: Any, postgres: bool, user_id: int) -> None:
    """Serialize callbacks across providers before reading ownership and assignments."""
    # DatabasePool begins SQLite writes with BEGIN IMMEDIATE.
    if postgres:
        await conn.fetchval("SELECT id FROM public.users WHERE id = $1 FOR UPDATE", user_id)


async def lock_organizations(conn: Any, org_ids: set[int]) -> None:
    """Lock all changing parents in ADR-085 order before any child writer can run."""
    if org_ids:
        await conn.fetch(
            "SELECT id FROM public.organizations WHERE id = ANY($1::bigint[]) ORDER BY id FOR UPDATE",
            sorted(org_ids),
        )


async def team_parents(conn: Any, postgres: bool, team_ids: list[int]) -> dict[int, int]:
    """Return active mapped teams in a single batch, without one SQLite variable per ID."""
    if not team_ids:
        return {}
    if postgres:
        rows = await conn.fetch(
            "SELECT id, org_id FROM public.teams WHERE is_active AND id = ANY($1::bigint[])", team_ids
        )
    else:
        cursor = await conn.execute(
            "SELECT id, org_id FROM main.teams WHERE is_active AND id IN (SELECT value FROM json_each(?))",
            (json.dumps(team_ids),),
        )
        rows = await cursor.fetchall()
    return {int(row["id"]): int(row["org_id"]) for row in rows}


async def membership_rows(conn: Any, postgres: bool, user_id: int) -> list[dict[str, Any]]:
    """Read all direct scopes and team parents once for the reconciling user."""
    return await fetch_all(
        conn,
        postgres,
        """
        SELECT org_id, NULL AS team_id, NULL AS team_name, role FROM org_members WHERE user_id = ?
        UNION ALL
        SELECT t.org_id, tm.team_id, t.name AS team_name, tm.role
        FROM team_members tm JOIN teams t ON t.id = tm.team_id WHERE tm.user_id = ?
        """,
        (user_id, user_id),
        ("org_id", "team_id", "team_name", "role"),
    )


async def active_roles(conn: Any, postgres: bool, user_id: int) -> set[str]:
    """Keep the normal active-assignment predicate, including expiry."""
    rows = await fetch_all(
        conn,
        postgres,
        """
        SELECT r.name FROM user_roles ur JOIN roles r ON r.id = ur.role_id
        WHERE ur.user_id = ? AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP)
        """,
        (user_id,),
        ("name",),
    )
    return {row["name"] for row in rows}


async def ownership_rows(conn: Any, postgres: bool, user_id: int) -> list[dict[str, Any]]:
    """Read provenance across providers so one provider cannot revoke another's grant."""
    return await fetch_all(
        conn,
        postgres,
        """
        SELECT identity_provider_id, grant_kind, target_ref FROM federated_managed_grants
        WHERE user_id = ? ORDER BY grant_kind, target_ref
        """,
        (user_id,),
        ("identity_provider_id", "grant_kind", "target_ref"),
    )


async def _changed(conn: Any, postgres: bool, sql: str, args: tuple) -> bool:
    """Distinguish the winner of a conditional mutation from an existing assignment."""
    result = await conn.execute(dollar(sql), *args) if postgres else await conn.execute(sql, args)
    return affected_rows(result) > 0


async def assign_role(conn: Any, postgres: bool, user_id: int, name: str) -> bool:
    """Only a newly inserted assignment may acquire a first provider owner."""
    return await _changed(
        conn,
        postgres,
        """
        INSERT INTO user_roles (user_id, role_id)
        SELECT ?, id FROM roles WHERE name = ? ON CONFLICT DO NOTHING
        """,
        (user_id, name),
    )


async def remove_role(conn: Any, postgres: bool, user_id: int, name: str) -> bool:
    """Recheck the name and expiry at deletion time."""
    return await _changed(
        conn,
        postgres,
        """
        DELETE FROM user_roles WHERE user_id = ? AND role_id = (SELECT id FROM roles WHERE name = ?)
          AND (expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP)
        """,
        (user_id, name),
    )


async def record_owner(
    conn: Any,
    postgres: bool,
    provider_id: int,
    user_id: int,
    kind: str,
    ref: str,
) -> dict[str, Any]:
    """Return evidence of ownership from the same statement that records it."""
    row = await fetch_one(
        conn,
        postgres,
        """
        INSERT INTO federated_managed_grants (identity_provider_id, user_id, grant_kind, target_ref)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (identity_provider_id, user_id, grant_kind, target_ref)
        DO UPDATE SET updated_at = CURRENT_TIMESTAMP
        RETURNING id, identity_provider_id, user_id, grant_kind, target_ref, created_at, updated_at
        """,
        (provider_id, user_id, kind, ref),
        ("id", "identity_provider_id", "user_id", "grant_kind", "target_ref", "created_at", "updated_at"),
    )
    if not row:
        raise RuntimeError("Grant ownership was not recorded")
    return row


async def release_owner(
    conn: Any,
    postgres: bool,
    provider_id: int,
    user_id: int,
    kind: str,
    ref: str,
) -> bool:
    """Release only this provider's interest in this target."""
    return await _changed(
        conn,
        postgres,
        """
        DELETE FROM federated_managed_grants
        WHERE identity_provider_id = ? AND user_id = ? AND grant_kind = ? AND target_ref = ?
        """,
        (provider_id, user_id, kind, ref),
    )
