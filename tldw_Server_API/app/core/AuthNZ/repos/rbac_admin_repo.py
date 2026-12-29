"""RBAC administration queries: roles, permissions, grants, user roles and overrides.

Moved out of the admin RBAC endpoints (TASK-13362). Every function runs on the caller's
request-transaction connection (see ``_dual_backend``); the caller passes
``is_postgres`` because the endpoints' backend detection is what tests patch.
"""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute, fetch_all, fetch_one, fetch_value

_PERMISSION_COLUMNS = ("id", "name", "description", "category")


# --- permissions ------------------------------------------------------------------------


async def get_permission(conn: Any, *, is_postgres: bool, name: str) -> dict[str, Any] | None:
    return await fetch_one(
        conn, is_postgres, "SELECT id, name, description, category FROM permissions WHERE name = ?", (name,),
        _PERMISSION_COLUMNS,
    )


async def ensure_permission(
    conn: Any, *, is_postgres: bool, name: str, description: str, category: str
) -> dict[str, Any] | None:
    """The permission row, created first if missing."""
    if is_postgres:
        await execute(
            conn, True,
            "INSERT INTO permissions (name, description, category) VALUES (?, ?, ?) ON CONFLICT (name) DO NOTHING",
            (name, description, category),
        )
    elif await get_permission(conn, is_postgres=False, name=name) is None:
        await execute(
            conn, False, "INSERT INTO permissions (name, description, category) VALUES (?, ?, ?)",
            (name, description, category),
        )
    return await get_permission(conn, is_postgres=is_postgres, name=name)


def _permission_filter(is_postgres: bool, category: str | None, search: str | None) -> tuple[str, list[Any]]:
    """WHERE clause over ``permissions`` (usable unqualified or joined as ``p``) and its args."""
    clauses: list[str] = []
    args: list[Any] = []
    if category:
        clauses.append("category = ?")
        args.append(category)
    if search:
        like = "ILIKE" if is_postgres else "LIKE"
        clauses.append(f"(name {like} ? OR description {like} ?)")
        args.extend([f"%{search}%"] * 2)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", args


async def list_permissions(
    conn: Any, *, is_postgres: bool, category: str | None = None, search: str | None = None
) -> list[dict[str, Any]]:
    where, args = _permission_filter(is_postgres, category, search)
    return await fetch_all(
        conn, is_postgres,
        f"SELECT id, name, description, category FROM permissions{where} ORDER BY name",  # nosec B608
        args, _PERMISSION_COLUMNS,
    )


async def permission_categories(conn: Any, *, is_postgres: bool) -> list[str]:
    rows = await fetch_all(
        conn, is_postgres,
        "SELECT DISTINCT category FROM permissions WHERE category IS NOT NULL ORDER BY category", (), ("category",),
    )
    return [row["category"] for row in rows]


async def create_permission(
    conn: Any, *, is_postgres: bool, name: str, description: str | None, category: str | None
) -> dict[str, Any] | None:
    """The new permission, or None if one with that name exists (case-insensitively)."""
    exists = await fetch_one(conn, is_postgres, "SELECT 1 AS one FROM permissions WHERE LOWER(name) = LOWER(?)", (name,), ("one",))
    if exists:
        return None
    await execute(
        conn, is_postgres, "INSERT INTO permissions (name, description, category) VALUES (?, ?, ?)",
        (name, description, category),
    )
    return await get_permission(conn, is_postgres=is_postgres, name=name)


async def permission_id_by_name(conn: Any, *, is_postgres: bool, name: str) -> int | None:
    row = await get_permission(conn, is_postgres=is_postgres, name=name)
    return int(row["id"]) if row else None


# --- role grants ------------------------------------------------------------------------


async def grant_permission(conn: Any, *, is_postgres: bool, role_id: int, permission_id: int) -> None:
    await execute(
        conn, is_postgres,
        "INSERT INTO role_permissions (role_id, permission_id) VALUES (?, ?) ON CONFLICT DO NOTHING"
        if is_postgres
        else "INSERT OR IGNORE INTO role_permissions (role_id, permission_id) VALUES (?, ?)",
        (role_id, permission_id),
    )


async def revoke_permission(conn: Any, *, is_postgres: bool, role_id: int, permission_id: int) -> None:
    await execute(
        conn, is_postgres, "DELETE FROM role_permissions WHERE role_id = ? AND permission_id = ?", (role_id, permission_id)
    )


async def list_role_tool_permissions(conn: Any, *, is_postgres: bool, role_id: int) -> list[dict[str, Any]]:
    return await fetch_all(
        conn, is_postgres,
        "SELECT p.name, p.description, p.category FROM permissions p"
        " JOIN role_permissions rp ON rp.permission_id = p.id"
        " WHERE rp.role_id = ? AND p.name LIKE 'tools.execute:%' ORDER BY p.name",
        (role_id,), ("name", "description", "category"),
    )


# Leave headroom below SQLite's legacy 999-bind limit for multi-row inserts.
_TOOL_BATCH_SIZE = 300


async def _apply_tool_grants(
    conn: Any, *, is_postgres: bool, role_id: int, rows: list[dict[str, Any]], revoke: bool
) -> list[dict[str, Any]]:
    """Retain grant order and report only the edges actually removed on revoke."""
    result: list[dict[str, Any]] = []
    for start in range(0, len(rows), _TOOL_BATCH_SIZE):
        batch = rows[start:start + _TOOL_BATCH_SIZE]
        ids = [int(row["id"]) for row in batch]
        if revoke:
            placeholders = ", ".join("?" for _ in ids)
            removed = await fetch_all(
                conn, is_postgres,
                "DELETE FROM role_permissions WHERE role_id = ? "  # nosec B608
                f"AND permission_id IN ({placeholders}) RETURNING permission_id",
                (role_id, *ids), ("permission_id",),
            )
            deleted = {int(row["permission_id"]) for row in removed}
            result.extend(row for row in batch if int(row["id"]) in deleted)
        else:
            values = ", ".join("(?, ?)" for _ in ids)
            await execute(
                conn, is_postgres,
                "INSERT INTO role_permissions (role_id, permission_id) "  # nosec B608
                f"VALUES {values} ON CONFLICT (role_id, permission_id) DO NOTHING",
                [value for pid in ids for value in (role_id, pid)],
            )
            result.extend(batch)
    return result


async def _tool_rows(conn: Any, is_postgres: bool, names: list[str]) -> list[dict[str, Any]]:
    """Read a single bounded batch of catalog records in request order."""
    placeholders = ", ".join("?" for _ in names)
    rows = await fetch_all(
        conn, is_postgres,
        f"SELECT id, name, description, category FROM permissions WHERE name IN ({placeholders})",  # nosec B608
        names, _PERMISSION_COLUMNS,
    )
    by_name = {row["name"]: row for row in rows}
    return [by_name[name] for name in names if name in by_name]


async def grant_tool_permissions(
    conn: Any, *, is_postgres: bool, role_id: int, permissions: list[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Create missing tools and grant each name once in the request transaction."""
    descriptions: dict[str, str] = {}
    for name, description in permissions:
        descriptions.setdefault(name, description)
    names = list(descriptions)
    granted: list[dict[str, Any]] = []
    for start in range(0, len(names), _TOOL_BATCH_SIZE):
        batch = names[start:start + _TOOL_BATCH_SIZE]
        values = ", ".join("(?, ?, 'tools')" for _ in batch)
        await execute(
            conn, is_postgres,
            "INSERT INTO permissions (name, description, category) "  # nosec B608
            f"VALUES {values} ON CONFLICT (name) DO NOTHING",
            [value for name in batch for value in (name, descriptions[name])],
        )
        rows = await _tool_rows(conn, is_postgres, batch)
        if len(rows) != len(batch):
            raise RuntimeError("Tool catalog changed during grant")
        granted.extend(await _apply_tool_grants(conn, is_postgres=is_postgres, role_id=role_id, rows=rows, revoke=False))
    return granted


async def revoke_tool_permissions(conn: Any, *, is_postgres: bool, role_id: int, names: list[str]) -> list[str]:
    """Revoke assigned tools only, preserving the first occurrence of each name."""
    unique = list(dict.fromkeys(names))
    revoked: list[str] = []
    for start in range(0, len(unique), _TOOL_BATCH_SIZE):
        rows = await _tool_rows(conn, is_postgres, unique[start:start + _TOOL_BATCH_SIZE])
        removed = await _apply_tool_grants(conn, is_postgres=is_postgres, role_id=role_id, rows=rows, revoke=True)
        revoked.extend(row["name"] for row in removed)
    return revoked


async def change_tool_permissions_by_prefix(
    conn: Any, *, is_postgres: bool, role_id: int, prefix: str, revoke: bool
) -> list[dict[str, Any]]:
    """Apply a prefix to the existing catalog without creating new permissions."""
    rows = await permissions_with_prefix(conn, is_postgres=is_postgres, prefix=prefix)
    return await _apply_tool_grants(conn, is_postgres=is_postgres, role_id=role_id, rows=rows, revoke=revoke)


async def permissions_with_prefix(conn: Any, *, is_postgres: bool, prefix: str) -> list[dict[str, Any]]:
    return await fetch_all(
        conn, is_postgres, "SELECT id, name, description, category FROM permissions WHERE name LIKE ?",
        (prefix + "%",), _PERMISSION_COLUMNS,
    )


# --- roles / matrix -----------------------------------------------------------------------


async def get_role(conn: Any, *, is_postgres: bool, role_id: int) -> dict[str, Any] | None:
    # Keep a checked role present until its request transaction commits.
    sql = (
        "SELECT id, name FROM roles WHERE id = ? FOR KEY SHARE"
        if is_postgres
        else "SELECT id, name FROM roles WHERE id = ?"
    )
    return await fetch_one(conn, is_postgres, sql, (int(role_id),), ("id", "name"))


async def role_detail(conn: Any, *, is_postgres: bool, role_id: int) -> dict[str, Any] | None:
    """Read the role metadata shown in the admin catalog."""
    return await fetch_one(
        conn, is_postgres, "SELECT id, name, description, is_system FROM roles WHERE id = ?", (role_id,),
        ("id", "name", "description", "is_system"),
    )


async def update_custom_role_description(conn: Any, *, is_postgres: bool, role_id: int, description: str | None) -> None:
    """Guard the mutation in SQL as well as in the admin endpoint."""
    await execute(
        conn, is_postgres, "UPDATE roles SET description = ? WHERE id = ? AND NOT COALESCE(is_system, FALSE)",
        (description, role_id),
    )


async def assigned_role_users(conn: Any, *, is_postgres: bool, role_id: int, limit: int, offset: int) -> tuple[int, list[dict[str, Any]]]:
    """Page current RBAC assignments, independent of the account's legacy role label."""
    query = (
        " FROM user_roles ur JOIN users u ON u.id = ur.user_id WHERE ur.role_id = ?"
        " AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP)"
    )
    total = await fetch_value(conn, is_postgres, "SELECT COUNT(*)" + query, (role_id,))  # nosec B608
    rows = await fetch_all(
        conn, is_postgres, "SELECT u.id, u.username, u.email" + query + " ORDER BY u.username, u.id LIMIT ? OFFSET ?",  # nosec B608
        (role_id, limit, offset), ("id", "username", "email"),
    )
    return int(total or 0), rows


async def roles_page(
    conn: Any,
    *,
    is_postgres: bool,
    role_search: str | None,
    role_names: list[str] | None,
    limit: int | None,
    offset: int | None,
) -> tuple[int, list[dict[str, Any]]]:
    """(total matching roles, the requested page of them) ordered by name."""
    clauses: list[str] = []
    args: list[Any] = []
    if role_search:
        clauses.append("name ILIKE ?" if is_postgres else "name LIKE ?")
        args.append(f"%{role_search}%")
    if role_names:
        if is_postgres:
            clauses.append("name = ANY(?)")
            args.append(list(role_names))
        else:
            clauses.append(f"name IN ({','.join('?' * len(role_names))})")
            args.extend(role_names)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    total = await fetch_value(conn, is_postgres, f"SELECT COUNT(*) FROM roles{where}", args)  # nosec B608
    rows = await fetch_all(
        conn, is_postgres,
        f"SELECT id, name, description, COALESCE(is_system, {'FALSE' if is_postgres else '0'}) AS is_system"  # nosec B608
        f" FROM roles{where} ORDER BY name LIMIT ? OFFSET ?",
        [*args, limit, offset], ("id", "name", "description", "is_system"),
    )
    return int(total or 0), rows


async def role_permission_grants(
    conn: Any,
    *,
    is_postgres: bool,
    category: str | None = None,
    search: str | None = None,
    role_ids: list[int] | None = None,
) -> list[tuple[int, int]]:
    """(role_id, permission_id) grants over the filtered permissions, optionally for some roles."""
    if role_ids == []:
        return []
    where, args = _permission_filter(is_postgres, category, search)
    sql = (
        "SELECT rp.role_id, rp.permission_id FROM role_permissions rp"  # nosec B608
        f" JOIN permissions p ON p.id = rp.permission_id{where}"
    )
    if role_ids:
        if is_postgres:
            sql += " AND rp.role_id = ANY(?)"
            args.append(list(role_ids))
        else:
            sql += f" AND rp.role_id IN ({','.join('?' * len(role_ids))})"
            args.extend(role_ids)
    rows = await fetch_all(conn, is_postgres, sql, args, ("role_id", "permission_id"))
    return [(int(row["role_id"]), int(row["permission_id"])) for row in rows]


# --- users ----------------------------------------------------------------------------------


async def get_subject_role_names(conn: Any, *, is_postgres: bool, user_id: int) -> list[str] | None:
    """Return current role names, preserving the distinction between no grants and no user."""
    rows = await fetch_all(
        conn, is_postgres,
        "SELECT r.name FROM users u LEFT JOIN user_roles ur ON ur.user_id = u.id "
        "AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP) "
        "LEFT JOIN roles r ON r.id = ur.role_id WHERE u.id = ? ORDER BY r.name",
        (user_id,), ("name",),
    )
    return [row["name"] for row in rows if row["name"]] if rows else None


async def add_user_role(conn: Any, *, is_postgres: bool, user_id: int, role_id: int) -> None:
    await execute(
        conn, is_postgres,
        "INSERT INTO user_roles (user_id, role_id) VALUES (?, ?) ON CONFLICT (user_id, role_id) DO NOTHING"
        if is_postgres
        else "INSERT OR IGNORE INTO user_roles (user_id, role_id) VALUES (?, ?)",
        (user_id, role_id),
    )


async def remove_user_role(conn: Any, *, is_postgres: bool, user_id: int, role_id: int) -> None:
    await execute(conn, is_postgres, "DELETE FROM user_roles WHERE user_id = ? AND role_id = ?", (user_id, role_id))


async def upsert_user_override(
    conn: Any, *, is_postgres: bool, user_id: int, permission_id: int, granted: bool, expires_at: Any
) -> None:
    await execute(
        conn, is_postgres,
        "INSERT INTO user_permissions (user_id, permission_id, granted, expires_at) VALUES (?, ?, ?, ?)"
        " ON CONFLICT (user_id, permission_id) DO UPDATE SET granted = EXCLUDED.granted, expires_at = EXCLUDED.expires_at"
        if is_postgres
        else "INSERT OR REPLACE INTO user_permissions (user_id, permission_id, granted, expires_at) VALUES (?, ?, ?, ?)",
        (user_id, permission_id, granted, expires_at),
    )


async def delete_user_override(conn: Any, *, is_postgres: bool, user_id: int, permission_id: int) -> None:
    await execute(
        conn, is_postgres, "DELETE FROM user_permissions WHERE user_id = ? AND permission_id = ?", (user_id, permission_id)
    )
