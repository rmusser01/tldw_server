from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute, fetch_one, fetch_value, load_json, row_dict

_VALID_SHARE_SCOPE_TYPES = {"team", "org"}
_VALID_ACCESS_LEVELS = {"view_chat", "view_chat_add", "full_edit"}


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y"}


def _iso_timestamp(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def share_token_expiry(value: str | datetime | None) -> datetime | None:
    """Read current and historical ISO expiries as UTC instants."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _normalize_share_scope_type(scope_type: str | None) -> str:
    value = (scope_type or "").strip().lower()
    if value in {"organization", "orgs"}:
        return "org"
    if value in {"teams"}:
        return "team"
    if value in _VALID_SHARE_SCOPE_TYPES:
        return value
    raise ValueError(f"Invalid share_scope_type: {scope_type}")


def _normalize_access_level(access_level: str | None) -> str:
    value = (access_level or "").strip().lower()
    if value not in _VALID_ACCESS_LEVELS:
        raise ValueError(f"Invalid access_level: {access_level}")
    return value


@dataclass
class SharedWorkspaceRepo:
    """Data access for workspace sharing and share tokens in the AuthNZ DB."""

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        return bool(getattr(self.db_pool, "pool", None))

    def _ts(self) -> datetime | str:
        """Return a timestamp suitable for the current backend (native datetime for PG, ISO string for SQLite)."""
        now = datetime.now(timezone.utc)
        return now if self._is_postgres_backend() else now.isoformat()

    def _bool(self, val: bool) -> bool | int:
        """Return a boolean suitable for the current backend (native bool for PG, int for SQLite)."""
        return val if self._is_postgres_backend() else int(val)

    def _live_token(self) -> str:
        """Compare expiry as an instant on both backends, including legacy ISO offsets."""
        if self._is_postgres_backend():
            # Sharing keeps ISO timestamps as text on PostgreSQL as well. An
            # invalid legacy value is unavailable; it must not break the library.
            future = """CASE WHEN st.expires_at ~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}'
                AND pg_input_is_valid(st.expires_at, 'timestamp with time zone') THEN
                CASE WHEN substring(st.expires_at FROM 11) ~ '[Zz+-]'
                    THEN st.expires_at::timestamptz ELSE st.expires_at::timestamp AT TIME ZONE 'UTC' END
                > clock_timestamp() ELSE FALSE END"""
        else:
            future = "julianday(st.expires_at) > julianday('now')"
        return f"st.revoked_at IS NULL AND (st.expires_at IS NULL OR {future})"

    async def redeem_library_token(self, token_id: int, recipient_user_id: int) -> str | None:
        """Create one receipt per recipient and token, consuming one use in the same transaction."""
        pg = self._is_postgres_backend()
        recipient = (recipient_user_id, token_id)
        async with self.db_pool.transaction() as conn:
            # SQLite starts this context with BEGIN IMMEDIATE. PostgreSQL locks the
            # authoritative token before capacity checks or a concurrent revoke.
            if pg:
                await fetch_value(conn, pg, "SELECT id FROM share_tokens WHERE id = ? FOR UPDATE", (token_id,))
            token = await fetch_one(
                conn,
                pg,
                """
                SELECT resource_type, max_uses, use_count, expires_at FROM share_tokens
                WHERE id = ? AND resource_type IN ('workspace', 'chatbook') AND revoked_at IS NULL
                """,
                (token_id,),
                ("resource_type", "max_uses", "use_count", "expires_at"),
            )
            if token is None:
                return None
            try:
                expiry = share_token_expiry(token["expires_at"])
            except ValueError:
                return None
            if expiry is not None and expiry <= datetime.now(timezone.utc):
                return None
            if await fetch_value(
                conn,
                pg,
                """
                SELECT 1 FROM share_token_recipients WHERE recipient_user_id = ? AND token_id = ?
                """,
                recipient,
            ):
                return "existing"
            if token["max_uses"] is not None and token["use_count"] >= token["max_uses"]:
                return None
            if token["resource_type"] == "workspace":
                created_at = self._ts()
                await execute(
                    conn,
                    pg,
                    """
                    INSERT INTO shared_workspaces
                        (workspace_id, owner_user_id, share_scope_type, share_scope_id, access_level, allow_clone,
                         created_by, created_at, updated_at)
                    SELECT resource_id, owner_user_id, 'token', id, access_level, allow_clone, owner_user_id, ?, ?
                    FROM share_tokens WHERE id = ?
                    ON CONFLICT(workspace_id, owner_user_id, share_scope_type, share_scope_id)
                    WHERE revoked_at IS NULL OR share_scope_type = 'token' DO NOTHING
                    """,
                    (created_at, created_at, token_id),
                )
            await execute(
                conn, pg, "INSERT INTO share_token_recipients(recipient_user_id, token_id) VALUES (?, ?)", recipient
            )
            await execute(
                conn,
                pg,
                "UPDATE share_tokens SET use_count = use_count + 1, expires_at = ? WHERE id = ?",
                (expiry.isoformat() if expiry else None, token_id),
            )
            return "created"

    async def has_library_receipt(self, token_id: int, recipient_user_id: int) -> bool:
        """Distinguish a recipient replay from a new admission on an exhausted token."""
        return bool(
            await self.db_pool.fetchone(
                "SELECT 1 FROM share_token_recipients WHERE recipient_user_id = ? AND token_id = ?",
                (recipient_user_id, token_id),
            )
        )

    def _recipient_chatbooks_query(self) -> str:
        """Use the backend's fixed expiry expression. Recipient and link IDs stay bound."""
        return f"""
            SELECT st.id AS link_id, st.resource_id, st.owner_user_id
            FROM share_token_recipients r JOIN share_tokens st ON st.id = r.token_id
            WHERE r.recipient_user_id = ? AND st.resource_type = 'chatbook' AND {self._live_token()}
            """  # nosec B608

    async def list_library_chatbooks(self, recipient_user_id: int) -> list[dict[str, Any]]:
        """List this recipient's active links to Chatbooks, independent of remaining use capacity."""
        rows = await self.db_pool.fetchall(
            self._recipient_chatbooks_query() + " ORDER BY r.created_at DESC, st.id DESC", (recipient_user_id,)
        )
        return [self._row_to_dict(row) for row in rows]

    async def get_library_chatbook(self, link_id: int, recipient_user_id: int) -> dict[str, Any] | None:
        """Authorize a single source before opening any owner's storage."""
        row = await self.db_pool.fetchone(
            self._recipient_chatbooks_query() + " AND r.token_id = ?", (recipient_user_id, link_id)
        )
        return self._row_to_dict(row) if row else None

    async def ensure_tables(self) -> None:
        """Check only this backend's sharing objects and their runtime contract."""
        if not self._is_postgres_backend():
            from tldw_Server_API.app.core.AuthNZ.share_library_schema import (
                SHARING_CATALOG_SQL,
                validate_sqlite_sharing_schema,
            )

            rows = await self.db_pool.fetchall(SHARING_CATALOG_SQL, ())
            validate_sqlite_sharing_schema({row["name"]: row["sql"] for row in rows})
            return

        from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import sharing_schema_issues_pg

        required = {"shared_workspaces", "share_tokens", "share_token_recipients", "share_audit_log", "sharing_config"}
        rows = await self.db_pool.fetchall(
            """
            SELECT table_name AS name
            FROM information_schema.tables
            WHERE table_schema = current_schema()
              AND table_name IN (
                  'shared_workspaces', 'share_tokens', 'share_token_recipients',
                  'share_audit_log', 'sharing_config'
              )
            """,
            (),
        )
        missing = required - {row["name"] for row in rows}
        if missing:
            raise RuntimeError(
                "Sharing tables are missing. Run AuthNZ migrations. "
                f"Missing: {sorted(missing)}"
            )
        issues = await sharing_schema_issues_pg(self.db_pool)
        if issues:
            raise RuntimeError(
                "Sharing schema contract mismatch. Run AuthNZ migrations. "
                f"Issues: {issues}"
            )

    _row_to_dict = staticmethod(row_dict)

    @staticmethod
    def _normalize_share_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["allow_clone"] = _to_bool(out.get("allow_clone"))
        out["is_revoked"] = out.get("revoked_at") is not None
        for field in ("created_at", "updated_at", "revoked_at"):
            out[field] = _iso_timestamp(out.get(field))
        return out

    @staticmethod
    def _normalize_token_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["allow_clone"] = _to_bool(out.get("allow_clone"))
        out["use_count"] = int(out.get("use_count") or 0)
        out["is_password_protected"] = bool(out.get("password_hash"))
        out["is_revoked"] = out.get("revoked_at") is not None
        for field in ("expires_at", "created_at", "revoked_at"):
            out[field] = _iso_timestamp(out.get(field))
        return out

    # ── shared_workspaces CRUD ──

    async def create_share(
        self,
        *,
        workspace_id: str,
        owner_user_id: int,
        share_scope_type: str,
        share_scope_id: int,
        access_level: str = "view_chat",
        allow_clone: bool = True,
        created_by: int,
    ) -> dict[str, Any]:
        scope_type = _normalize_share_scope_type(share_scope_type)
        level = _normalize_access_level(access_level)
        ts = self._ts()
        clone_val = self._bool(allow_clone)

        # A separate lookup by scope could return a replacement grant after a concurrent revoke.
        async with self.db_pool.acquire_statement_autocommit() as conn:
            row = await fetch_one(
                conn,
                self._is_postgres_backend(),
                """
                INSERT INTO shared_workspaces (
                    workspace_id, owner_user_id, share_scope_type, share_scope_id,
                    access_level, allow_clone, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                          access_level, allow_clone, created_by, created_at, updated_at, revoked_at
                """,
                (workspace_id, owner_user_id, scope_type, share_scope_id, level, clone_val, created_by, ts, ts),
                ("id", "workspace_id", "owner_user_id", "share_scope_type", "share_scope_id",
                 "access_level", "allow_clone", "created_by", "created_at", "updated_at", "revoked_at"),
            )
        return self._normalize_share_row(row) or {}

    async def get_share(self, share_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                   access_level, allow_clone, created_by, created_at, updated_at, revoked_at
            FROM shared_workspaces
            WHERE id = ?
            """,
            (int(share_id),),
        )
        return self._normalize_share_row(self._row_to_dict(row) if row else None)

    def _recipient_workspaces_query(self) -> str:
        """Authorize owner/member reads for explicit shares and receipt reads for linked shares."""
        # Only the fixed backend expiry expression varies. All identifiers from requests stay bound.
        return f"""
            WITH recipient(id) AS (SELECT CAST(? AS BIGINT))
            SELECT sw.id, sw.workspace_id, sw.owner_user_id, sw.share_scope_type, sw.share_scope_id,
                   COALESCE(st.access_level, sw.access_level) AS access_level,
                   COALESCE(st.allow_clone, sw.allow_clone) AS allow_clone,
                   sw.created_by, sw.created_at, sw.updated_at, sw.revoked_at
            FROM shared_workspaces sw CROSS JOIN recipient
            LEFT JOIN share_tokens st ON sw.share_scope_type = 'token' AND st.id = sw.share_scope_id
                AND st.resource_type = 'workspace' AND st.owner_user_id = sw.owner_user_id
                AND st.resource_id = sw.workspace_id
            WHERE sw.revoked_at IS NULL AND (
                (sw.share_scope_type = 'team' AND EXISTS (
                    SELECT 1 FROM teams t JOIN organizations o ON o.id = t.org_id
                    WHERE t.id = sw.share_scope_id AND t.is_active = TRUE AND o.is_active = TRUE
                      AND (sw.owner_user_id = recipient.id OR EXISTS (
                          SELECT 1 FROM team_members tm
                          WHERE tm.team_id = t.id AND tm.user_id = recipient.id AND tm.status = 'active'
                      ))
                )) OR (sw.share_scope_type = 'org' AND EXISTS (
                    SELECT 1 FROM organizations o
                    WHERE o.id = sw.share_scope_id AND o.is_active = TRUE
                      AND (sw.owner_user_id = recipient.id OR EXISTS (
                          SELECT 1 FROM org_members om
                          WHERE om.org_id = o.id AND om.user_id = recipient.id AND om.status = 'active'
                      ))
                )) OR (sw.share_scope_type = 'token' AND st.id IS NOT NULL AND {self._live_token()}
                    AND EXISTS (
                        SELECT 1 FROM share_token_recipients r
                        WHERE r.recipient_user_id = recipient.id AND r.token_id = st.id
                    )
                )
            )
        """  # nosec B608

    async def get_active_share_for_user(self, share_id: int, user_id: int) -> dict[str, Any] | None:
        """Authorize a workspace handle against the recipient's current access."""
        row = await self.db_pool.fetchone(
            self._recipient_workspaces_query() + " AND sw.id = ?", (int(user_id), int(share_id)),
        )
        return self._normalize_share_row(self._row_to_dict(row) if row else None)

    async def list_active_shares_for_user(self, user_id: int) -> list[dict[str, Any]]:
        """List current workspace grants and links in stable order, excluding owned resources."""
        rows = await self.db_pool.fetchall(
            self._recipient_workspaces_query() + " AND sw.owner_user_id <> recipient.id ORDER BY sw.created_at DESC, sw.id DESC",
            (int(user_id),),
        )
        return [self._normalize_share_row(self._row_to_dict(row)) or {} for row in rows]

    async def list_shares_for_workspace(
        self,
        workspace_id: str,
        owner_user_id: int,
        *,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        if include_revoked:
            rows = await self.db_pool.fetchall(
                """
                SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                       access_level, allow_clone, created_by, created_at, updated_at, revoked_at
                FROM shared_workspaces
                WHERE workspace_id = ? AND owner_user_id = ? AND share_scope_type <> 'token'
                ORDER BY created_at DESC
                """,
                (workspace_id, owner_user_id),
            )
        else:
            rows = await self.db_pool.fetchall(
                """
                SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                       access_level, allow_clone, created_by, created_at, updated_at, revoked_at
                FROM shared_workspaces
                WHERE workspace_id = ? AND owner_user_id = ? AND share_scope_type <> 'token' AND revoked_at IS NULL
                ORDER BY created_at DESC
                """,
                (workspace_id, owner_user_id),
            )
        return [self._normalize_share_row(self._row_to_dict(r)) or {} for r in rows]

    async def list_active_shares_for_owner(self, owner_user_id: int) -> list[dict[str, Any]]:
        """Every unrevoked share of the user's workspaces to a team or an organisation, whatever the workspace.

        A row of scope "token" is a recipient's attachment of a share link, not a share the owner made: the link's
        own revocation decides it, and a revoked row is never created again for any recipient of that link.
        """
        rows = await self.db_pool.fetchall(
            """
            SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                   access_level, allow_clone, created_by, created_at, updated_at, revoked_at
            FROM shared_workspaces
            WHERE owner_user_id = ? AND share_scope_type <> 'token' AND revoked_at IS NULL
            ORDER BY created_at DESC
            """,
            (int(owner_user_id),),
        )
        return [self._normalize_share_row(self._row_to_dict(r)) or {} for r in rows]

    async def list_shares_for_scope(
        self,
        share_scope_type: str,
        share_scope_id: int,
    ) -> list[dict[str, Any]]:
        scope_type = _normalize_share_scope_type(share_scope_type)
        rows = await self.db_pool.fetchall(
            """
            SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                   access_level, allow_clone, created_by, created_at, updated_at, revoked_at
            FROM shared_workspaces
            WHERE share_scope_type = ? AND share_scope_id = ? AND revoked_at IS NULL
            ORDER BY created_at DESC
            """,
            (scope_type, share_scope_id),
        )
        return [self._normalize_share_row(self._row_to_dict(r)) or {} for r in rows]

    async def update_share(
        self,
        share_id: int,
        *,
        access_level: str | None = None,
        allow_clone: bool | None = None,
    ) -> dict[str, Any] | None:
        level = None
        clone_val = None
        if access_level is not None:
            level = _normalize_access_level(access_level)
        if allow_clone is not None:
            clone_val = self._bool(allow_clone)
        if level is None and clone_val is None:
            return await self.get_share(share_id)

        await self.db_pool.execute(
            """
            UPDATE shared_workspaces
            SET access_level = COALESCE(?, access_level),
                allow_clone = COALESCE(?, allow_clone),
                updated_at = ?
            WHERE id = ?
            """,
            (level, clone_val, self._ts(), share_id),
        )
        return await self.get_share(share_id)

    async def revoke_share(self, share_id: int) -> bool:
        ts = self._ts()
        await self.db_pool.execute(
            "UPDATE shared_workspaces SET revoked_at = ?, updated_at = ? WHERE id = ? AND revoked_at IS NULL",
            (ts, ts, share_id),
        )
        row = await self.db_pool.fetchone(
            "SELECT revoked_at FROM shared_workspaces WHERE id = ?",
            (share_id,),
        )
        return self._row_to_dict(row).get("revoked_at") is not None if row else False

    async def revoke_shares_for_workspace(self, workspace_id: str, owner_user_id: int) -> int:
        ts = self._ts()
        await self.db_pool.execute(
            """
            UPDATE shared_workspaces
            SET revoked_at = ?, updated_at = ?
            WHERE workspace_id = ? AND owner_user_id = ? AND revoked_at IS NULL
            """,
            (ts, ts, workspace_id, owner_user_id),
        )
        remaining = await self.db_pool.fetchone(
            "SELECT COUNT(*) AS cnt FROM shared_workspaces WHERE workspace_id = ? AND owner_user_id = ? AND revoked_at IS NOT NULL",
            (workspace_id, owner_user_id),
        )
        return int(self._row_to_dict(remaining).get("cnt", 0)) if remaining else 0

    # ── share_tokens CRUD ──

    async def create_token(
        self,
        *,
        token_hash: str,
        token_prefix: str,
        resource_type: str,
        resource_id: str,
        owner_user_id: int,
        access_level: str = "view_chat",
        allow_clone: bool = True,
        password_hash: str | None = None,
        max_uses: int | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        level = _normalize_access_level(access_level)
        ts = self._ts()
        clone_val = self._bool(allow_clone)

        await self.db_pool.execute(
            """
            INSERT INTO share_tokens (
                token_hash, token_prefix, resource_type, resource_id, owner_user_id,
                access_level, allow_clone, password_hash, max_uses, expires_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                token_hash, token_prefix, resource_type, resource_id, owner_user_id,
                level, clone_val, password_hash, max_uses, expires_at, ts,
            ),
        )
        row = await self.db_pool.fetchone(
            "SELECT id FROM share_tokens WHERE token_hash = ?",
            (token_hash,),
        )
        if not row:
            return {}
        created = await self.get_token(int(row["id"]))
        return created or {}

    async def get_token(self, token_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, token_hash, token_prefix, resource_type, resource_id, owner_user_id,
                   access_level, allow_clone, password_hash, max_uses, use_count,
                   expires_at, created_at, revoked_at
            FROM share_tokens
            WHERE id = ?
            """,
            (int(token_id),),
        )
        return self._normalize_token_row(self._row_to_dict(row) if row else None)

    async def find_tokens_by_prefix(self, prefix: str) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT id, token_hash, token_prefix, resource_type, resource_id, owner_user_id,
                   access_level, allow_clone, password_hash, max_uses, use_count,
                   expires_at, created_at, revoked_at
            FROM share_tokens
            WHERE token_prefix = ? AND revoked_at IS NULL
            """,
            (prefix,),
        )
        return [self._normalize_token_row(self._row_to_dict(r)) or {} for r in rows]

    async def list_tokens_for_user(self, owner_user_id: int) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT id, token_hash, token_prefix, resource_type, resource_id, owner_user_id,
                   access_level, allow_clone, password_hash, max_uses, use_count,
                   expires_at, created_at, revoked_at
            FROM share_tokens
            WHERE owner_user_id = ?
            ORDER BY created_at DESC
            """,
            (owner_user_id,),
        )
        return [self._normalize_token_row(self._row_to_dict(r)) or {} for r in rows]

    async def increment_token_use_count(self, token_id: int) -> None:
        await self.db_pool.execute(
            "UPDATE share_tokens SET use_count = use_count + 1 WHERE id = ?",
            (token_id,),
        )

    async def claim_token_use(self, token_id: int) -> bool:
        if not hasattr(self.db_pool, "transaction"):
            await self.db_pool.execute(
                """
                UPDATE share_tokens
                SET use_count = use_count + 1
                WHERE id = ?
                  AND revoked_at IS NULL
                  AND (max_uses IS NULL OR use_count < max_uses)
                """,
                (token_id,),
            )
            row = await self.db_pool.fetchone("SELECT changes() AS change_count", ())
            return int(self._row_to_dict(row).get("change_count", 0)) > 0 if row else False

        async with self.db_pool.transaction() as conn:
            if self._is_postgres_backend():
                row = await conn.fetchrow(
                    """
                    UPDATE share_tokens
                    SET use_count = use_count + 1
                    WHERE id = $1
                      AND revoked_at IS NULL
                      AND (max_uses IS NULL OR use_count < max_uses)
                    RETURNING id
                    """,
                    token_id,
                )
                return row is not None

            await conn.execute(
                """
                UPDATE share_tokens
                SET use_count = use_count + 1
                WHERE id = ?
                  AND revoked_at IS NULL
                  AND (max_uses IS NULL OR use_count < max_uses)
                """,
                (token_id,),
            )
            cursor = await conn.execute("SELECT changes() AS change_count")
            row = await cursor.fetchone()
            return int(self._row_to_dict(row).get("change_count", 0)) > 0 if row else False

    async def release_token_use(self, token_id: int) -> None:
        await self.db_pool.execute(
            """
            UPDATE share_tokens
            SET use_count = CASE
                WHEN use_count > 0 THEN use_count - 1
                ELSE 0
            END
            WHERE id = ?
            """,
            (token_id,),
        )

    async def revoke_token(self, token_id: int) -> bool:
        ts = self._ts()
        await self.db_pool.execute(
            "UPDATE share_tokens SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
            (ts, token_id),
        )
        row = await self.db_pool.fetchone(
            "SELECT revoked_at FROM share_tokens WHERE id = ?",
            (token_id,),
        )
        return self._row_to_dict(row).get("revoked_at") is not None if row else False

    async def revoke_tokens_for_resource(self, resource_type: str, resource_id: str, owner_user_id: int) -> int:
        ts = self._ts()
        await self.db_pool.execute(
            """
            UPDATE share_tokens SET revoked_at = ?
            WHERE resource_type = ? AND resource_id = ? AND owner_user_id = ? AND revoked_at IS NULL
            """,
            (ts, resource_type, resource_id, owner_user_id),
        )
        return 0  # count not critical

    # ── share_audit_log ──

    async def log_audit_event(
        self,
        *,
        event_type: str,
        resource_type: str,
        resource_id: str,
        owner_user_id: int,
        actor_user_id: int | None = None,
        share_id: int | None = None,
        token_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        ip_address: str | None = None,
        user_agent: str | None = None,
    ) -> None:
        ts = self._ts()
        meta_json = json.dumps(metadata or {})
        await self.db_pool.execute(
            """
            INSERT INTO share_audit_log (
                event_type, actor_user_id, resource_type, resource_id, owner_user_id,
                share_id, token_id, metadata_json, ip_address, user_agent, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type, actor_user_id, resource_type, resource_id, owner_user_id,
                share_id, token_id, meta_json, ip_address, user_agent, ts,
            ),
        )

    async def list_audit_events(
        self,
        *,
        owner_user_id: int | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT id, event_type, actor_user_id, resource_type, resource_id,
                   owner_user_id, share_id, token_id, metadata_json,
                   ip_address, user_agent, created_at
            FROM share_audit_log
            WHERE (CAST(? AS BIGINT) IS NULL OR owner_user_id = ?)
              AND (CAST(? AS TEXT) IS NULL OR resource_type = ?)
              AND (CAST(? AS TEXT) IS NULL OR resource_id = ?)
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (
                owner_user_id,
                owner_user_id,
                resource_type,
                resource_type,
                resource_id,
                resource_id,
                limit,
                offset,
            ),
        )
        result = []
        for r in rows:
            d = self._row_to_dict(r)
            d["metadata"] = load_json(d.get("metadata_json"), dict)
            d["created_at"] = _iso_timestamp(d.get("created_at"))
            result.append(d)
        return result

    async def count_audit_events(
        self,
        *,
        owner_user_id: int | None = None,
        resource_type: str | None = None,
        resource_id: str | None = None,
    ) -> int:
        row = await self.db_pool.fetchone(
            """
            SELECT COUNT(*) AS cnt
            FROM share_audit_log
            WHERE (CAST(? AS BIGINT) IS NULL OR owner_user_id = ?)
              AND (CAST(? AS TEXT) IS NULL OR resource_type = ?)
              AND (CAST(? AS TEXT) IS NULL OR resource_id = ?)
            """,
            (
                owner_user_id,
                owner_user_id,
                resource_type,
                resource_type,
                resource_id,
                resource_id,
            ),
        )
        return int(self._row_to_dict(row).get("cnt", 0)) if row else 0

    async def list_legacy_audit_events_for_migration(
        self,
        *,
        after_id: int = 0,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT id, event_type, actor_user_id, resource_type, resource_id,
                   owner_user_id, share_id, token_id, metadata_json,
                   ip_address, user_agent, created_at
            FROM share_audit_log
            WHERE id > ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (int(after_id), int(limit)),
        )
        result = []
        for row in rows:
            data = self._row_to_dict(row)
            data["metadata"] = load_json(data.get("metadata_json"), dict)
            data["created_at"] = _iso_timestamp(data.get("created_at"))
            result.append(data)
        return result

    # ── sharing_config ──

    async def get_config(
        self,
        scope_type: str = "global",
        scope_id: int | None = None,
    ) -> dict[str, str]:
        rows = await self.db_pool.fetchall(
            """
            SELECT config_key, config_value
            FROM sharing_config
            WHERE scope_type = ? AND (
                (scope_id IS NULL AND CAST(? AS INTEGER) IS NULL) OR scope_id = ?
            )
            """,
            (scope_type, scope_id, scope_id),
        )
        return {self._row_to_dict(r)["config_key"]: self._row_to_dict(r)["config_value"] for r in rows}

    async def set_config(
        self,
        config_key: str,
        config_value: str,
        *,
        scope_type: str = "global",
        scope_id: int | None = None,
        updated_by: int | None = None,
    ) -> None:
        ts = self._ts()
        if scope_id is None:
            await self.db_pool.execute(
                """
                INSERT INTO sharing_config (
                    scope_type, scope_id, config_key, config_value, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (scope_type, config_key) WHERE scope_id IS NULL
                DO UPDATE SET
                    config_value = excluded.config_value,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (scope_type, scope_id, config_key, config_value, updated_by, ts),
            )
            return

        await self.db_pool.execute(
            """
            INSERT INTO sharing_config (scope_type, scope_id, config_key, config_value, updated_by, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(scope_type, scope_id, config_key)
            DO UPDATE SET config_value = excluded.config_value, updated_by = excluded.updated_by, updated_at = excluded.updated_at
            """,
            (scope_type, scope_id, config_key, config_value, updated_by, ts),
        )

    # ── Admin queries ──

    async def list_all_shares(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        if include_revoked:
            rows = await self.db_pool.fetchall(
                """
                SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                       access_level, allow_clone, created_by, created_at, updated_at, revoked_at
                FROM shared_workspaces
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
        else:
            rows = await self.db_pool.fetchall(
                """
                SELECT id, workspace_id, owner_user_id, share_scope_type, share_scope_id,
                       access_level, allow_clone, created_by, created_at, updated_at, revoked_at
                FROM shared_workspaces
                WHERE revoked_at IS NULL
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
        return [self._normalize_share_row(self._row_to_dict(r)) or {} for r in rows]

    async def count_all_shares(self, *, include_revoked: bool = False) -> int:
        if include_revoked:
            row = await self.db_pool.fetchone(
                "SELECT COUNT(*) AS cnt FROM shared_workspaces",
                (),
            )
        else:
            row = await self.db_pool.fetchone(
                "SELECT COUNT(*) AS cnt FROM shared_workspaces WHERE revoked_at IS NULL",
                (),
            )
        return int(self._row_to_dict(row).get("cnt", 0)) if row else 0
