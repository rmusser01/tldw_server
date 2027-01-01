from __future__ import annotations

import contextlib
import json
import sqlite3
import uuid as uuid_module
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import startup_integrity
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows
from tldw_Server_API.app.core.AuthNZ.settings import _database_url_is_postgres, get_profile, get_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import DatabaseError, UserNotFoundError, UsersDB

# Locked or deactivated accounts, whose background work is paused (TASK-15851). The same text on both backends
# (SQLite accepts FALSE since 3.23); a NULL is_active counts as inactive, as sign-in refuses a falsy is_active.
_BLOCKED_USER_IDS_SQL = "SELECT id FROM users WHERE security_locked_at IS NOT NULL OR NOT COALESCE(is_active, FALSE)"

# find_locked_user_by_previous_email's statement per backend, a constant so a test can read its plan
# (idx_users_previous_email_lower serves it, TASK-15685).
LOCKED_USER_BY_PREVIOUS_EMAIL_SQL: dict[str, str] = {
    "postgres": "SELECT * FROM users WHERE security_locked_at IS NOT NULL AND LOWER(previous_email) = LOWER(?) "
    "AND email_changed_at > ? LIMIT 2",
    "sqlite": "SELECT * FROM users WHERE security_locked_at IS NOT NULL AND LOWER(previous_email) = LOWER(?) "
    "AND datetime(email_changed_at) > datetime(?) LIMIT 2",
}

# These templates take repository-owned SQL fragments only. Membership predicates
# select IDs to avoid repeating users with several matching memberships.
_PROFILE_ORG_SCOPE_SQL = """
    u.id IN (
        SELECT om.user_id FROM org_members om
        WHERE om.status = 'active' AND om.org_id {org_ids}
    )
"""
_PROFILE_TEAM_SCOPE_SQL = """
    u.id IN (
        SELECT tm.user_id FROM team_members tm
        JOIN teams t ON t.id = tm.team_id
        JOIN org_members om ON om.org_id = t.org_id AND om.user_id = tm.user_id
        WHERE om.status = 'active' AND LOWER(COALESCE(tm.status, 'active')) = 'active'
          AND tm.team_id {team_ids}
    )
"""
_PROFILE_PAGE_SQL = """
    WITH matching AS ({matching}),
    page AS (SELECT id FROM matching ORDER BY id LIMIT ? OFFSET ?)
    SELECT totals.target_count, u.id, u.uuid, u.username, u.email, u.role,
           u.is_active, u.is_verified, u.created_at, u.updated_at, u.last_login, u.storage_used_mb
    FROM (SELECT COUNT(*) AS target_count FROM matching) totals
    LEFT JOIN page ON TRUE
    LEFT JOIN users u ON u.id = page.id
    ORDER BY page.id
"""


@dataclass
class AuthnzUsersRepo:
    """
    Repository for AuthNZ user records.

    This thin wrapper centralizes read access to the ``users`` table so that
    AuthNZ code paths can depend on a small, well-defined surface rather than
    calling ad-hoc helpers. It builds on the existing ``UsersDB`` abstraction
    and shares the same ``DatabasePool`` instance.
    """

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        """
        Return True when the underlying DatabasePool is using PostgreSQL.

        Backend routing should rely on DatabasePool state rather than probing
        connection method availability.
        """
        return bool(getattr(self.db_pool, "pool", None))

    @classmethod
    async def from_pool(cls) -> AuthnzUsersRepo:
        """Construct a repository bound to the global AuthNZ DatabasePool."""
        pool = await get_db_pool()
        return cls(db_pool=pool)

    async def _users_db(self) -> UsersDB:
        db = UsersDB(self.db_pool)
        await db.initialize(ensure_schema=False)
        return db

    @staticmethod
    def _normalize_user_record(row: Any) -> dict[str, Any]:
        """
        Normalize backend-specific row types to a consistent dict with
        JSON-friendly UUID strings and primitive types.
        """
        try:
            base = dict(row) if hasattr(row, "keys") or isinstance(row, dict) else dict(row or {})
        except (TypeError, ValueError):
            base = {}
        user_dict: dict[str, Any] = dict(base)
        if "id" in user_dict:
            with contextlib.suppress(TypeError, ValueError):
                user_dict["id"] = int(user_dict["id"])
        if "uuid" in user_dict and user_dict["uuid"] is not None:
            with contextlib.suppress(TypeError, ValueError):
                user_dict["uuid"] = str(user_dict["uuid"])
        for field in ("is_active", "is_verified", "is_superuser"):
            if field in user_dict:
                with contextlib.suppress(TypeError, ValueError):
                    user_dict[field] = bool(user_dict[field])
        if "storage_quota_mb" in user_dict and user_dict["storage_quota_mb"] is not None:
            with contextlib.suppress(TypeError, ValueError):
                user_dict["storage_quota_mb"] = int(user_dict["storage_quota_mb"])
        if "storage_used_mb" in user_dict and user_dict["storage_used_mb"] is not None:
            with contextlib.suppress(TypeError, ValueError):
                user_dict["storage_used_mb"] = float(user_dict["storage_used_mb"])
        return user_dict

    async def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        """
        Fetch a user row by integer id.

        Returns ``None`` when the user does not exist. All other errors are
        surfaced to callers so they can apply appropriate HTTP semantics.
        """
        db = await self._users_db()
        try:
            row = await db.get_user_by_id(user_id)
            if row is None:
                return None
            return self._normalize_user_record(row)
        except UserNotFoundError:
            return None
        except DatabaseError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"AuthnzUsersRepo.get_user_by_id failed: {exc}")
            raise

    async def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        """Fetch a user row by username."""
        db = await self._users_db()
        try:
            row = await db.get_user_by_username(username)
            if row is None:
                return None
            return self._normalize_user_record(row)
        except DatabaseError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"AuthnzUsersRepo.get_user_by_username failed: {exc}")
            raise

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Fetch a user row by email address."""
        db = await self._users_db()
        try:
            row = await db.get_user_by_email(email)
            if row is None:
                return None
            return self._normalize_user_record(row)
        except DatabaseError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"AuthnzUsersRepo.get_user_by_email failed: {exc}")
            raise

    async def create_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        role: str | None = None,
        is_active: bool = True,
        is_verified: bool = False,
        user_uuid: str | None = None,
    ) -> int:
        """
        Create a new user row, enforcing profile-based invariants.

        In the local-single-user profile, creating additional users beyond the
        bootstrapped admin (SINGLE_USER_FIXED_ID) is forbidden as a hard
        constraint. This helper raises DatabaseError in that profile for any
        attempt to create users.
        """
        settings = get_settings()
        profile = get_profile()
        if isinstance(profile, str) and profile.strip().lower() in {"local-single-user", "single_user"}:
            msg = "User creation is forbidden in local-single-user profile"
            logger.warning(msg)
            raise DatabaseError(msg)

        db = await self._users_db()
        try:
            user = await db.create_user(
                username=username,
                email=email,
                password_hash=password_hash,
                role=role or settings.DEFAULT_USER_ROLE,
                is_active=is_active,
                is_verified=is_verified,
                uuid_value=user_uuid,
            )
            return int(user["id"])
        except Exception as exc:
            logger.error(f"AuthnzUsersRepo.create_user failed: {exc}")
            raise

    async def get_user_by_uuid(self, user_uuid: str) -> dict[str, Any] | None:
        """Fetch a user row by UUID string."""
        db = await self._users_db()
        try:
            row = await db.get_user_by_uuid(user_uuid)
            if row is None:
                return None
            return self._normalize_user_record(row)
        except DatabaseError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"AuthnzUsersRepo.get_user_by_uuid failed: {exc}")
            raise

    # --- account security lock (TASK-15679). The two lock columns are raw-write safe. ---------

    def _bind_time(self, value: datetime) -> Any:
        """PostgreSQL binds the aware datetime; SQLite stores ISO-8601 text."""
        return value if self._is_postgres_backend() else value.isoformat()

    async def set_security_lock(self, user_id: int, *, now: datetime) -> bool:
        """Lock the account unless it is already locked; True when this call locked it."""
        result = await self.db_pool.execute(
            "UPDATE users SET security_locked_at = ? WHERE id = ? AND security_locked_at IS NULL",
            self._bind_time(now),
            int(user_id),
        )
        return affected_rows(result) == 1

    async def clear_security_lock(self, user_id: int, *, locked_at: Any, valid_after: datetime) -> bool:
        """Clear the lock only if it still holds ``locked_at``, bound exactly as it was read (compare-and-set)."""
        result = await self.db_pool.execute(
            "UPDATE users SET security_locked_at = NULL, credentials_valid_after = ? "
            "WHERE id = ? AND security_locked_at = ?",
            self._bind_time(valid_after),
            int(user_id),
            locked_at,
        )
        return affected_rows(result) == 1

    async def force_security_lock(self, user_id: int, *, now: datetime) -> None:
        """Write a fresh lock whatever the current state (take-back only)."""
        await self.db_pool.execute(
            "UPDATE users SET security_locked_at = ? WHERE id = ?", self._bind_time(now), int(user_id)
        )

    async def find_locked_user_by_previous_email(self, email: str, *, since: datetime) -> dict[str, Any] | None:
        """The one locked user whose previous address is ``email``, changed after ``since``; None when not exactly one."""
        query = LOCKED_USER_BY_PREVIOUS_EMAIL_SQL["postgres" if self._is_postgres_backend() else "sqlite"]
        rows = await self.db_pool.fetchall(query, email.strip(), self._bind_time(since))
        return self._normalize_user_record(rows[0]) if len(rows) == 1 else None

    async def profile_email_owner(self, normalized_email: str) -> int | None:
        """Find the owner using the same column equality as a users.email unique write."""
        query = (
            "SELECT id FROM public.users WHERE email = ?"
            if self._is_postgres_backend()
            else "SELECT id FROM main.users WHERE email = ?"
        )
        row = await self.db_pool.fetchone(query, normalized_email)
        return int(row["id"]) if row is not None else None

    async def email_in_use_by_another_user(self, email: str, *, user_id: int) -> bool:
        """Whether a user other than ``user_id`` has ``email`` as their address (any letter case)."""
        found = await self.db_pool.fetchval(
            "SELECT 1 FROM users WHERE LOWER(email) = LOWER(?) AND id <> ? LIMIT 1", email.strip(), int(user_id)
        )
        return found is not None

    async def profile_targets(
        self,
        *,
        org_ids: set[int] | None,
        team_ids: set[int],
        user_ids: list[int] | None,
        role: str | None,
        is_active: bool | None,
        search: str | None,
        offset: int,
        limit: int | None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Fetch one profile page with its total, or just matching IDs for a bulk operation.

        None for org_ids means platform scope. Otherwise membership in a managed
        organization OR a managed team qualifies, once per user. All values are
        bound, including ID arrays that could exceed SQLite's placeholder limit.
        """
        postgres = self._is_postgres_backend()
        params: list[Any] = []
        conditions: list[str] = []

        def id_filter(ids: list[int]) -> str:
            """Bind each selection as one parameter on either backend."""
            params.append(ids if postgres else json.dumps(ids))
            return "= ANY(?::bigint[])" if postgres else "IN (SELECT value FROM json_each(?))"

        if user_ids is not None:
            valid_ids = [uid for uid in user_ids if -(1 << 63) <= uid < (1 << 63)]
            if not valid_ids:
                return [], 0
            conditions.append("u.id " + id_filter(valid_ids))
        if org_ids is not None:
            scopes = []
            if org_ids:
                scopes.append(_PROFILE_ORG_SCOPE_SQL.format(org_ids=id_filter(sorted(org_ids))))
            if team_ids:
                scopes.append(_PROFILE_TEAM_SCOPE_SQL.format(team_ids=id_filter(sorted(team_ids))))
            if not scopes:
                return [], 0
            conditions.append("(" + " OR ".join(scopes) + ")")
        if role:
            conditions.append("u.role = ?")
            params.append(role)
        if is_active is not None:
            conditions.append("u.is_active = ?")
            params.append(is_active)
        if search:
            operator = "ILIKE" if postgres else "LIKE"
            conditions.append(f"(u.username {operator} ? OR u.email {operator} ?)")
            params.extend([f"%{search}%"] * 2)

        matching = "SELECT u.id FROM users u"
        if conditions:
            matching += " WHERE " + " AND ".join(conditions)
        if limit is None:
            # One statement freezes the finite set before any mutation changes membership.
            rows = await self.db_pool.fetchall(matching + " ORDER BY u.id", params)
            return [dict(row) for row in rows], len(rows)

        # Keep totals on out-of-range pages and read the count and page from
        # the same snapshot. Hydrate only the page, never all matching users.
        query = _PROFILE_PAGE_SQL.format(matching=matching)
        rows = await self.db_pool.fetchall(query, [*params, limit, min(offset, (1 << 63) - 1)])
        users = [self._normalize_user_record(row) for row in rows if row["id"] is not None]
        return users, int(rows[0]["target_count"])

    async def list_users(
        self,
        *,
        offset: int,
        limit: int,
        role: str | None = None,
        admin_capable: bool = False,
        is_active: bool | None = None,
        is_verified: bool | None = None,
        mfa_enabled: bool | None = None,
        search: str | None = None,
        org_ids: list[int] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Return a window of users and the total count matching the filters.

        This mirrors the admin list endpoint semantics (role, is_active,
        username/email search) while encapsulating backend-specific SQL.
        """
        db = await self._users_db()
        # Reuse the underlying DatabasePool directly for count + projection
        is_pg = db._using_postgres_backend()

        conditions: list[str] = []
        params: list[Any] = []
        param_count = 0
        join_clause = ""

        if org_ids is not None:
            if len(org_ids) == 0:
                return [], 0
            join_clause = " JOIN org_members om ON om.user_id = users.id"
            if is_pg:
                param_count += 1
                conditions.append(f"om.org_id = ANY(${param_count})")
                params.append(org_ids)
                conditions.append("om.status = 'active'")
            else:
                placeholders = ", ".join(["?"] * len(org_ids))
                conditions.append(f"om.org_id IN ({placeholders})")
                params.extend(org_ids)
                conditions.append("om.status = 'active'")

        if role:
            param_count += 1
            conditions.append(f"users.role = ${param_count}" if is_pg else "users.role = ?")
            params.append(role)

        if admin_capable:
            if is_pg:
                role_pos = param_count + 1
                rbac_pos = param_count + 2
                admin_capable_condition = """(
                        users.role = ${role_pos}
                        OR COALESCE(users.is_superuser, FALSE) = TRUE
                        OR EXISTS (
                            SELECT 1
                            FROM user_roles ur
                            JOIN roles r ON r.id = ur.role_id
                            WHERE ur.user_id = users.id
                              AND r.name = ANY(${rbac_pos})
                        )
                    )"""
                conditions.append(admin_capable_condition.format_map(locals()))  # nosec B608
                params.append("admin")
                params.append(["admin", "owner", "super_admin"])
                param_count += 2
            else:
                placeholders = ", ".join(["?"] * 3)
                admin_capable_condition = """(
                        users.role = ?
                        OR COALESCE(users.is_superuser, 0) = 1
                        OR EXISTS (
                            SELECT 1
                            FROM user_roles ur
                            JOIN roles r ON r.id = ur.role_id
                            WHERE ur.user_id = users.id
                              AND r.name IN ({placeholders})
                        )
                    )"""
                conditions.append(admin_capable_condition.format_map(locals()))  # nosec B608
                params.extend(["admin", "admin", "owner", "super_admin"])

        if is_active is not None:
            param_count += 1
            conditions.append(f"is_active = ${param_count}" if is_pg else "is_active = ?")
            params.append(is_active)

        if is_verified is not None:
            param_count += 1
            conditions.append(f"users.is_verified = ${param_count}" if is_pg else "users.is_verified = ?")
            params.append(is_verified)

        if search:
            param_count += 1
            search_pattern = f"%{search}%"
            if is_pg:
                conditions.append(f"(username ILIKE ${param_count} OR email ILIKE ${param_count})")
                params.append(search_pattern)
            else:
                conditions.append("(username LIKE ? OR email LIKE ?)")
                params.append(search_pattern)
                params.append(search_pattern)

        if mfa_enabled is not None:
            if is_pg:
                if mfa_enabled:
                    conditions.append("COALESCE(users.two_factor_enabled, FALSE) = TRUE")
                else:
                    conditions.append("COALESCE(users.two_factor_enabled, FALSE) = FALSE")
            else:
                if mfa_enabled:
                    conditions.append("COALESCE(users.two_factor_enabled, 0) = 1")
                else:
                    conditions.append("COALESCE(users.two_factor_enabled, 0) = 0")

        where_clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""

        try:
            # Total count
            count_query_template = "SELECT COUNT(DISTINCT users.id) FROM users{join_clause}{where_clause}"
            count_query = count_query_template.format_map(locals())  # nosec B608
            total = await db.db_pool.fetchval(count_query, params)

            # Page of users
            if is_pg:
                limit_pos = param_count + 1
                offset_pos = param_count + 2
                query_template = """
                    SELECT DISTINCT users.id, users.uuid, users.username, users.email, users.role, users.is_active, users.is_verified,
                           users.two_factor_enabled, created_at, last_login, storage_quota_mb, storage_used_mb,
                           users.security_locked_at
                    FROM users{join_clause}{where_clause}
                    ORDER BY users.created_at DESC, users.id DESC
                    LIMIT ${limit_pos} OFFSET ${offset_pos}
                """
                query = query_template.format_map(locals())  # nosec B608
                q_params = [*params, limit, offset]
                rows = await db.db_pool.fetch(query, *q_params)
            else:
                query_template = """
                    SELECT DISTINCT users.id, users.uuid, users.username, users.email, users.role, users.is_active, users.is_verified,
                           users.two_factor_enabled, created_at, last_login, storage_quota_mb, storage_used_mb,
                           users.security_locked_at
                    FROM users{join_clause}{where_clause}
                    ORDER BY users.created_at DESC, users.id DESC
                    LIMIT ? OFFSET ?
                """
                query = query_template.format_map(locals())  # nosec B608
                q_params = [*params, limit, offset]
                rows = await db.db_pool.fetchall(query, *q_params)

            users: list[dict[str, Any]] = []
            for row in rows:
                if hasattr(row, "keys") or isinstance(row, dict):
                    r = dict(row)
                    user_dict = {
                        "id": int(r.get("id")),
                        "uuid": str(r.get("uuid")) if r.get("uuid") is not None else None,
                        "username": r.get("username"),
                        "email": r.get("email"),
                        "role": r.get("role"),
                        "is_active": bool(r.get("is_active")),
                        "is_verified": bool(r.get("is_verified")),
                        "mfa_enabled": bool(r.get("two_factor_enabled")),
                        "created_at": r.get("created_at"),
                        "last_login": r.get("last_login"),
                        "storage_quota_mb": int(r.get("storage_quota_mb") or 0),
                        "storage_used_mb": float(r.get("storage_used_mb") or 0.0),
                        "security_locked_at": r.get("security_locked_at"),
                    }
                else:
                    user_dict = {
                        "id": int(row[0]),
                        "uuid": str(row[1]) if row[1] is not None else None,
                        "username": row[2],
                        "email": row[3],
                        "role": row[4],
                        "is_active": bool(row[5]),
                        "is_verified": bool(row[6]),
                        "mfa_enabled": bool(row[7]),
                        "created_at": row[8],
                        "last_login": row[9],
                        "storage_quota_mb": int(row[10] or 0),
                        "storage_used_mb": float(row[11] or 0.0),
                        "security_locked_at": row[12],
                    }
                users.append(user_dict)

            return users, int(total or 0)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"AuthnzUsersRepo.list_users failed: {exc}")
            raise

    async def list_users_for_semantic_health_sweep(
        self,
        *,
        after_id: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """List one stable keyset page for the private semantic health sweep."""
        return await self.list_owner_ids_page(after_id=after_id, limit=limit)

    async def list_owner_ids_page(
        self,
        *,
        after_id: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Return one descending page of owner IDs for background maintenance."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("owner page limit must be between 1 and 100")
        if after_id is not None and (type(after_id) is not int or after_id <= 0):
            raise ValueError("owner id must be positive")
        db = await self._users_db()
        params: list[object] = []
        where_clause = ""
        if after_id is not None:
            where_clause = " WHERE id < ?"
            params.append(after_id)
        rows = await db.db_pool.fetchall(
            f"SELECT id FROM users{where_clause} ORDER BY id DESC LIMIT ?",  # nosec B608
            *params,
            limit,
        )
        return [{"id": int(dict(row)["id"])} for row in rows]

    async def ensure_single_user_admin_user(
        self,
        *,
        user_id: int,
        username: str = "single_user",
        email: str = "single_user@example.local",
        password_hash: str = "",
    ) -> None:
        """
        Ensure the bootstrapped single-user admin row exists and is active.

        This helper centralizes backend-specific upsert/update SQL used by
        initialization and single-user seed paths.
        """
        try:
            async with self.db_pool.transaction() as conn:
                gateway = VersionedUserWriteGateway(
                    "postgres" if self._is_postgres_backend() else "sqlite"
                )
                if self._is_postgres_backend():
                    await gateway.insert_user(
                        conn,
                        values={
                            "id": int(user_id),
                            "username": str(username),
                            "email": str(email),
                            "password_hash": str(password_hash),
                            "is_active": True,
                            "is_verified": True,
                            "role": "admin",
                        },
                        ignore_conflict=True,
                    )
                    await gateway.execute_update(
                        conn,
                        user_id=int(user_id),
                        profile_visible_fields=("role", "is_active", "is_verified"),
                        statement=(
                            "UPDATE users SET role = 'admin', is_active = TRUE, "
                            "is_verified = TRUE WHERE id = $1"
                        ),
                        parameters=(int(user_id),),
                    )
                else:
                    # SQLite has no column default for users.uuid (unlike Postgres),
                    # so the bootstrap row must supply one; UserSummary responses
                    # expect it. Existing rows with NULL uuid are backfilled below.
                    fallback_uuid = str(uuid_module.uuid4())
                    await gateway.insert_user(
                        conn,
                        values={
                            "id": int(user_id),
                            "uuid": fallback_uuid,
                            "username": str(username),
                            "email": str(email),
                            "password_hash": str(password_hash),
                            "is_active": 1,
                            "is_verified": 1,
                            "role": "admin",
                        },
                        ignore_conflict=True,
                    )
                    await gateway.execute_update(
                        conn,
                        user_id=int(user_id),
                        profile_visible_fields=("role", "is_active", "is_verified", "uuid"),
                        statement=(
                            "UPDATE users SET role = 'admin', is_active = 1, "
                            "is_verified = 1, uuid = COALESCE(uuid, ?) WHERE id = ?"
                        ),
                        parameters=(fallback_uuid, int(user_id)),
                    )
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error(f"AuthnzUsersRepo.ensure_single_user_admin_user failed: {exc}")
            raise

    async def assign_role_if_missing(
        self,
        *,
        user_id: int,
        role_name: str,
    ) -> bool:
        """Return true only if this call inserted the assignment."""
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    role_id = await conn.fetchval(
                        "SELECT id FROM roles WHERE name = $1",
                        str(role_name),
                    )
                    if role_id is None:
                        return False
                    inserted = await conn.execute(
                        "INSERT INTO user_roles (user_id, role_id) VALUES ($1, $2) ON CONFLICT DO NOTHING",
                        int(user_id),
                        int(role_id),
                    )
                    return affected_rows(inserted) == 1

                cursor = await conn.execute(
                    "SELECT id FROM roles WHERE name = ?",
                    (str(role_name),),
                )
                row = await cursor.fetchone()
                if not row:
                    return False
                role_id = int(row[0])
                inserted = await conn.execute(
                    "INSERT OR IGNORE INTO user_roles (user_id, role_id) VALUES (?, ?)",
                    (int(user_id), role_id),
                )
                return affected_rows(inserted) == 1
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error(f"AuthnzUsersRepo.assign_role_if_missing failed: {exc}")
            raise

    async def has_role_assignment(
        self,
        *,
        user_id: int,
        role_name: str,
    ) -> bool:
        """Return True when the user currently has the named role assignment."""
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    exists = await conn.fetchval(
                        """
                        SELECT 1
                        FROM user_roles ur
                        JOIN roles r ON r.id = ur.role_id
                        WHERE ur.user_id = $1
                          AND r.name = $2
                          AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP)
                        LIMIT 1
                        """,
                        int(user_id),
                        str(role_name),
                    )
                    return bool(exists)

                cursor = await conn.execute(
                    """
                    SELECT 1
                    FROM user_roles ur
                    JOIN roles r ON r.id = ur.role_id
                    WHERE ur.user_id = ?
                      AND r.name = ?
                      AND (ur.expires_at IS NULL OR ur.expires_at > CURRENT_TIMESTAMP)
                    LIMIT 1
                    """,
                    (int(user_id), str(role_name)),
                )
                return await cursor.fetchone() is not None
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error(f"AuthnzUsersRepo.has_role_assignment failed: {exc}")
            raise

    async def remove_role_if_present(
        self,
        *,
        user_id: int,
        role_name: str,
    ) -> bool:
        """Remove the named user role assignment when present."""
        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    locked_user = await conn.fetchrow(
                        "SELECT id FROM public.users WHERE id = $1 FOR UPDATE",
                        int(user_id),
                    )
                    if locked_user is None:
                        return False
                    row = await conn.fetchrow(
                        "DELETE FROM public.user_roles ur "
                        "USING public.roles r "
                        "WHERE ur.role_id = r.id "
                        "AND ur.user_id = $1 "
                        "AND r.name = $2 "
                        "RETURNING ur.user_id",
                        int(user_id),
                        str(role_name),
                    )
                    return row is not None

                cursor = await conn.execute(
                    "SELECT id FROM roles WHERE name = ?",
                    (str(role_name),),
                )
                row = await cursor.fetchone()
                if not row:
                    return False
                role_id = int(row[0])
                delete_cursor = await conn.execute(
                    """
                    DELETE FROM user_roles
                    WHERE user_id = ? AND role_id = ?
                    """,
                    (int(user_id), role_id),
                )
                try:
                    return bool((delete_cursor.rowcount or 0) > 0)
                except AttributeError:
                    cursor = await conn.execute(
                        """
                        SELECT 1
                        FROM user_roles
                        WHERE user_id = ? AND role_id = ?
                        LIMIT 1
                        """,
                        (int(user_id), role_id),
                    )
                    return await cursor.fetchone() is None
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error(f"AuthnzUsersRepo.remove_role_if_present failed: {exc}")
            raise


def read_blocked_user_ids_sync(database_url: str, *, auth_mode: str, timeout_seconds: float) -> frozenset[int]:
    """The ids of locked or deactivated users, read synchronously on the calling thread (TASK-15851).

    Raises when the read fails, a missing SQLite file included; ``blocked_owners`` turns that into its fail-open
    warning. Never call it on an event-loop thread.
    """
    if _database_url_is_postgres(database_url):
        import psycopg

        # The timeout is set in the read's own transaction, not as a startup option, which a pooler may refuse.
        with psycopg.connect(database_url, connect_timeout=int(timeout_seconds)) as conn:
            conn.execute(f"SET LOCAL statement_timeout = {int(timeout_seconds * 1000)}")
            rows = conn.execute(_BLOCKED_USER_IDS_SQL).fetchall()
    else:
        path = startup_integrity._resolve_authnz_sqlite_path(database_url=database_url, auth_mode=auth_mode)
        if path is None or not path.exists():
            raise FileNotFoundError(f"AuthNZ SQLite database not found: {path}")
        uri = startup_integrity._sqlite_ro_uri(path)
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=timeout_seconds)) as conn:
            rows = conn.execute(_BLOCKED_USER_IDS_SQL).fetchall()
    return frozenset(int(row[0]) for row in rows)
