"""AuthNZ account, grant and membership reads for privilege reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def fetch_team_memberships(pool: DatabasePool, *, org_id: str | None) -> list[Any]:
    """Limit memberships to active accounts and the requested organization's teams."""
    query = """
        SELECT tm.team_id, tm.user_id, tm.role AS membership_role,
               tm.status AS membership_status, t.name AS team_name,
               t.org_id, t.is_active AS team_is_active
        FROM team_members tm
        JOIN teams t ON tm.team_id = t.id
        JOIN users u ON tm.user_id = u.id
        WHERE u.is_active IS TRUE AND t.is_active IS TRUE
    """
    if org_id is None:
        return await pool.fetchall(query)
    return await pool.fetchall(query + " AND CAST(t.org_id AS TEXT) = ?", str(org_id))


async def fetch_accounts(pool: DatabasePool) -> list[Any]:
    """Read account and activity details."""
    return await pool.fetchall("SELECT id, username, role, is_active FROM users ORDER BY id")


async def fetch_org_memberships(pool: DatabasePool) -> list[Any]:
    """Read memberships with their organization activity flags."""
    return await pool.fetchall(
        """
        SELECT om.org_id, om.user_id, om.role AS membership_role,
               om.status AS membership_status,
               o.is_active AS org_is_active
        FROM org_members om
        JOIN organizations o ON om.org_id = o.id
        """
    )


async def fetch_role_assignments(pool: DatabasePool) -> list[Any]:
    """Read role assignments including expiration."""
    return await pool.fetchall(
        """
        SELECT ur.user_id, r.name AS role_name, ur.expires_at
        FROM user_roles ur
        JOIN roles r ON ur.role_id = r.id
        """
    )


async def fetch_role_permissions(pool: DatabasePool) -> list[Any]:
    """Read permissions inherited through roles."""
    return await pool.fetchall(
        """
        SELECT r.name AS role_name, p.name AS permission_name
        FROM role_permissions rp
        JOIN roles r ON rp.role_id = r.id
        JOIN permissions p ON rp.permission_id = p.id
        """
    )


async def fetch_user_permissions(pool: DatabasePool) -> list[Any]:
    """Read direct user grants and denials."""
    return await pool.fetchall(
        """
        SELECT up.user_id, p.name AS permission_name, up.granted, up.expires_at
        FROM user_permissions up
        JOIN permissions p ON up.permission_id = p.id
        """
    )
