from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import aiosqlite
import asyncpg

from tldw_Server_API.app.core.AuthNZ.database import (
    DatabasePool,
    _convert_question_mark_to_dollar,
    _flatten_params,
    _GuardedSQLiteConnection,
    _normalize_sqlite_sql,
)
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import load_json, row_dict
from tldw_Server_API.app.core.DB_Management.sqlite_policy import _sqlite_readonly_uri

MCP_HUB_REQUIRED_TABLES = frozenset(
    {
        "mcp_acp_profiles",
        "mcp_approval_decisions",
        "mcp_approval_policies",
        "mcp_capability_adapter_mappings",
        "mcp_credential_bindings",
        "mcp_external_servers",
        "mcp_external_server_credential_slots",
        "mcp_external_server_secrets",
        "mcp_external_server_slot_secrets",
        "mcp_governance_pack_objects",
        "mcp_governance_packs",
        "mcp_governance_pack_source_candidates",
        "mcp_governance_pack_trust_policy",
        "mcp_governance_pack_upgrades",
        "mcp_path_scope_objects",
        "mcp_permission_profiles",
        "mcp_policy_assignments",
        "mcp_policy_audit_history",
        "mcp_policy_assignment_workspaces",
        "mcp_shared_workspaces",
        "mcp_workspace_set_object_members",
        "mcp_workspace_set_objects",
        "mcp_policy_overrides",
    }
)

_VALID_SCOPE_TYPES = {"global", "org", "team", "user"}
_VALID_CAPABILITY_ADAPTER_SCOPE_TYPES = {"global", "org", "team"}
_VALID_TARGET_TYPES = {"default", "group", "persona"}
_VALID_PROFILE_MODES = {"preset", "custom"}
_VALID_APPROVAL_MODES = {
    "allow_silently",
    "ask_every_time",
    "ask_outside_profile",
    "ask_on_sensitive_actions",
    "temporary_elevation_allowed",
}
_VALID_CREDENTIAL_SLOT_PRIVILEGE_CLASSES = {"read", "write", "admin"}
_VALID_CREDENTIAL_BINDING_TARGET_TYPES = {"profile", "assignment"}
_VALID_CREDENTIAL_BINDING_MODES = {"grant", "disable"}
_MANAGED_SECRET_REF_PREFIX = "".join(("managed_", "secret_", "ref", ":"))
# Leave room for scope types and the three targets under SQLite's 999-variable limit.
_ASSIGNMENT_SCOPE_BATCH_SIZE = 900
_POLICY_ASSIGNMENT_SELECT = """
    SELECT a.id, a.target_type, a.target_id, a.owner_scope_type, a.owner_scope_id, a.profile_id,
           a.path_scope_object_id, a.workspace_source_mode, a.workspace_set_object_id,
           a.inline_policy_document_json, a.approval_policy_id, a.is_active, a.is_immutable,
           a.created_by, a.updated_by, a.created_at, a.updated_at,
           o.id AS override_id,
           CASE WHEN o.id IS NULL THEN 0 ELSE 1 END AS has_override,
           COALESCE(o.is_active, FALSE) AS override_active,
           o.updated_at AS override_updated_at
    FROM mcp_policy_assignments AS a
    LEFT JOIN mcp_policy_overrides AS o ON o.assignment_id = a.id
"""
_UNSET = object()
_WORKSPACE_PROFILE_EPOCH = re.compile(r"[0-9a-f]{32}")
_WORKSPACE_HUB_READ_TIMEOUT_SECONDS = 5
_WORKSPACE_HUB_POLICY_COLUMNS = (
    "inline_policy_document_json",
    "policy_document_json",
    "path_scope_document_json",
    "override_document_json",
    "resolved_policy_document_json",
    "rules_json",
)
_WORKSPACE_HUB_POLICY_LISTS = {
    "allowed_tools", "denied_tools", "tool_names", "tool_patterns", "capabilities", "tool_modules", "module_ids",
    "allow_capabilities", "allowed_capabilities", "denied_capabilities",
    "path_allowlist_prefixes", "path_denylist_prefixes",
}


def _unique_workspace_policy_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    document = dict(pairs)
    if len(document) != len(pairs):
        raise ValueError("Duplicate stored policy field")
    return document


def _parse_workspace_policy_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Non-finite stored policy number")
    return value


def _decode_workspace_policy_json(raw: object) -> Any:
    if not isinstance(raw, str):
        return None
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_workspace_policy_fields,
            parse_constant=_parse_workspace_policy_float,
            parse_float=_parse_workspace_policy_float,
        )
    except (ValueError, RecursionError):
        return None


def _parse_workspace_tool_profile_document(raw: object) -> dict[str, object] | None:
    document = _decode_workspace_policy_json(raw)
    return document if isinstance(document, dict) else None


def _is_workspace_policy_string_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) and item and item == item.strip() for item in value
    )


def _valid_workspace_profile_id(value: object) -> bool:
    return type(value) is int and 1 <= value <= 2**31 - 1


def _valid_workspace_profile_tokens(epoch: object, review: object) -> bool:
    return (
        type(epoch) is str
        and _WORKSPACE_PROFILE_EPOCH.fullmatch(epoch) is not None
        and type(review) is int
        and 1 <= review <= 2**63 - 1
    )


def _workspace_profile_readonly_sqlite_uri(pool: DatabasePool) -> str | None:
    path = pool._sqlite_fs_path
    if not path or path == ":memory:":
        return None
    if pool._sqlite_uri:
        # A named in-memory DB or a custom VFS need not refer to the OS file at this path.
        if pool.db_path is None:
            return None
        options = parse_qs(urlsplit(pool.db_path).query, keep_blank_values=True)
        if "memory" in options.get("mode", []) or "vfs" in options:
            return None
    return _sqlite_readonly_uri(Path(path))


def _normalize_scope_type(scope_type: str | None) -> str:
    value = (scope_type or "").strip().lower()
    if value in {"organization", "orgs"}:
        return "org"
    if value in {"teams"}:
        return "team"
    if value in _VALID_SCOPE_TYPES:
        return value
    raise ValueError(f"Invalid owner_scope_type: {scope_type}")


def _normalize_capability_adapter_scope_type(scope_type: str | None) -> str:
    value = _normalize_scope_type(scope_type)
    if value not in _VALID_CAPABILITY_ADAPTER_SCOPE_TYPES:
        raise ValueError(f"Invalid capability adapter owner_scope_type: {scope_type}")
    return value


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y"}


def _normalize_target_type(target_type: str | None) -> str:
    value = str(target_type or "").strip().lower()
    if value not in _VALID_TARGET_TYPES:
        raise ValueError(f"Invalid target_type: {target_type}")
    return value


def _normalize_profile_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    if value not in _VALID_PROFILE_MODES:
        raise ValueError(f"Invalid profile mode: {mode}")
    return value


def _normalize_approval_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    if value not in _VALID_APPROVAL_MODES:
        raise ValueError(f"Invalid approval mode: {mode}")
    return value


def _normalize_credential_binding_target_type(target_type: str | None) -> str:
    value = str(target_type or "").strip().lower()
    if value not in _VALID_CREDENTIAL_BINDING_TARGET_TYPES:
        raise ValueError(f"Invalid credential binding target type: {target_type}")
    return value


def _normalize_credential_binding_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    if value not in _VALID_CREDENTIAL_BINDING_MODES:
        raise ValueError(f"Invalid credential binding mode: {mode}")
    return value


def _normalize_slot_name(slot_name: str | None, *, allow_blank: bool = False) -> str:
    value = str(slot_name or "").strip().lower()
    if not value:
        if allow_blank:
            return ""
        raise ValueError("slot_name is required")
    return value


def _implicit_credential_ref(slot_name: str | None) -> str:
    return "slot" if str(slot_name or "").strip() else "server"


def _normalize_credential_ref(
    credential_ref: Any,
    *,
    default_ref: str | None = None,
    slot_name: str | None = None,
) -> str:
    value = str(credential_ref or "").strip().lower()
    if not value:
        value = default_ref or _implicit_credential_ref(slot_name)
    if value in {"server", "slot"}:
        return value
    managed_secret_ref_id = parse_managed_secret_ref_id(value)
    if managed_secret_ref_id is not None:
        return encode_managed_secret_credential_ref(managed_secret_ref_id)
    raise ValueError(f"Invalid credential_ref: {credential_ref}")


def _normalize_credential_slot_privilege_class(privilege_class: str | None) -> str:
    value = str(privilege_class or "").strip().lower()
    if value not in _VALID_CREDENTIAL_SLOT_PRIVILEGE_CLASSES:
        raise ValueError(f"Invalid credential slot privilege_class: {privilege_class}")
    return value


def select_external_server_default_slot(
    slots: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the implicit legacy slot from one already loaded server inventory."""
    if len(slots) != 1:
        return None
    slot = dict(slots[0])
    if str(slot.get("slot_name") or "") not in {"bearer_token", "api_key"}:
        return None
    return slot


def parse_managed_secret_ref_id(credential_ref: Any) -> int | None:
    value = str(credential_ref or "").strip().lower()
    if not value.startswith(_MANAGED_SECRET_REF_PREFIX):
        return None
    raw_ref_id = value[len(_MANAGED_SECRET_REF_PREFIX) :].strip()
    if not raw_ref_id.isdigit():
        raise ValueError(f"Invalid managed secret credential_ref: {credential_ref}")
    return int(raw_ref_id)


def encode_managed_secret_credential_ref(secret_ref_id: int) -> str:
    if int(secret_ref_id) <= 0:
        raise ValueError("managed_secret_ref_id must be positive")
    return f"{_MANAGED_SECRET_REF_PREFIX}{int(secret_ref_id)}"


def _dump_canonical_json_dict(value: dict[str, Any] | None) -> str:
    return json.dumps(value or {}, sort_keys=True, separators=(",", ":"))


def _normalize_string_list(values: Any) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple, set)):
        raise ValueError("supported_environment_requirements must be a list")
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        normalized.append(text)
        seen.add(text)
    return normalized


@dataclass(frozen=True, slots=True)
class WorkspaceToolProfileRevision:
    """Internal Hub evidence, not proof of ownership or authority to invoke a tool."""

    profile_id: int
    owner_user_id: int
    eligibility_epoch: str
    review_revision: int


@dataclass(frozen=True, slots=True)
class WorkspaceToolProfileSnapshot:
    """An eligible personal profile's policy and revisions from the same Hub read."""

    revision: WorkspaceToolProfileRevision
    policy_document: dict[str, object]


class WorkspaceHubPolicyReadError(RuntimeError):
    """A stored Hub policy input cannot safely be used for preview."""


def _validate_workspace_hub_policy_row(row: dict[str, Any] | None) -> None:
    if not row or not _to_bool(row.get("is_active")):
        return
    for column in _WORKSPACE_HUB_POLICY_COLUMNS:
        if column not in row:
            continue
        document = _parse_workspace_tool_profile_document(row[column])
        if document is None:
            raise WorkspaceHubPolicyReadError()
        pack = document.get("governance_pack")
        if pack is not None and (
            not isinstance(pack, dict)
            or any(
                not isinstance(part, str) or not part or part != part.strip()
                for part in (pack.get("pack_id"), pack.get("pack_version"))
            )
        ):
            raise WorkspaceHubPolicyReadError()
        if column == "rules_json":
            continue
        if any(
            value is not None and (
                (key in _WORKSPACE_HUB_POLICY_LISTS and not _is_workspace_policy_string_list(value))
                or (key in {"conditions", "tool_tier_overrides"} and not isinstance(value, dict))
            )
            for key, value in document.items()
        ):
            if column in {"inline_policy_document_json", "policy_document_json"}:
                # The resolver may skip this document after checking its governance pack.
                row["_workspace_preview_invalid_policy_fields"] = True
            else:
                raise WorkspaceHubPolicyReadError()
    requirements = "supported_environment_requirements_json"
    if requirements in row and not _is_workspace_policy_string_list(_decode_workspace_policy_json(row[requirements])):
        raise WorkspaceHubPolicyReadError()


@dataclass(frozen=True, slots=True)
class _WorkspaceHubReadPool:
    """Only the Hub read operations, pinned to one guarded connection."""

    repo: McpHubRepo
    conn: Any
    _initialized = True

    @property
    def pool(self) -> asyncpg.Pool | None:
        return self.repo.db_pool.pool

    async def fetchone(self, query: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
        row = await self.repo._conn_fetchone(self.conn, query, params)
        _validate_workspace_hub_policy_row(row)
        return row

    async def fetchall(self, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        rows = await self.repo._conn_fetchall(self.conn, query, params)
        for row in rows:
            _validate_workspace_hub_policy_row(row)
        return rows


# SQLite datetime() drops fractions. Compare instants at full precision and
# keep timezone-less approval expiries ineligible, as in the original lookup.
_SQLITE_APPROVAL_UNEXPIRED = """
    (substr(expires_at, 11) GLOB '*[+Z-]*' AND tldw_utc_iso(expires_at) > ?)
"""


@dataclass
class McpHubRepo:
    """Data access for MCP Hub ACP profiles and external server configuration."""

    db_pool: DatabasePool

    async def workspace_preview_claims_are_active(
        self, *, owner_user_id: int, org_ids: list[int], team_ids: list[int],
    ) -> bool:
        """Validate only the carried scopes, using the preview's guarded snapshot."""
        if not isinstance(self.db_pool, _WorkspaceHubReadPool):
            return False
        for org_id in org_ids:
            row = await self.db_pool.fetchone(
                """
                SELECT 1
                FROM org_members om
                JOIN organizations o ON o.id = om.org_id
                WHERE om.user_id = ? AND om.org_id = ?
                  AND COALESCE(om.status, 'active') = 'active' AND o.is_active = TRUE
                """,
                (owner_user_id, org_id),
            )
            if row is None:
                return False
        for team_id in team_ids:
            row = await self.db_pool.fetchone(
                """
                SELECT 1
                FROM team_members tm
                JOIN teams t ON t.id = tm.team_id
                JOIN organizations o ON o.id = t.org_id
                JOIN org_members om ON om.org_id = t.org_id AND om.user_id = tm.user_id
                WHERE tm.user_id = ? AND tm.team_id = ?
                  AND COALESCE(tm.status, 'active') = 'active'
                  AND COALESCE(om.status, 'active') = 'active'
                  AND t.is_active = TRUE AND o.is_active = TRUE
                """,
                (owner_user_id, team_id),
            )
            if row is None:
                return False
        return True

    @asynccontextmanager
    async def workspace_hub_read_snapshot(self) -> AsyncIterator[McpHubRepo | None]:
        """Bind Hub reads to a bounded snapshot of the already initialized store."""
        if not self.db_pool._initialized:
            yield None
            return

        async with asyncio.timeout(_WORKSPACE_HUB_READ_TIMEOUT_SECONDS):
            pg_pool = self.db_pool.pool
            if pg_pool is not None:
                async with pg_pool.acquire(timeout=_WORKSPACE_HUB_READ_TIMEOUT_SECONDS) as conn:
                    async with conn.transaction(isolation="repeatable_read", readonly=True):
                        # Refuse schema shadowing instead of silently changing which Hub the runtime reads.
                        schemas = await conn.fetchval("SELECT pg_catalog.current_schemas(true)")
                        if schemas != ["pg_catalog", "public"]:
                            yield None
                            return
                        yield McpHubRepo(cast(DatabasePool, _WorkspaceHubReadPool(self, conn)))
                return

            uri = _workspace_profile_readonly_sqlite_uri(self.db_pool)
            if uri is None:
                yield None
                return
            async with aiosqlite.connect(uri, uri=True) as conn:
                conn.row_factory = aiosqlite.Row
                guarded = _GuardedSQLiteConnection(conn)
                async with await guarded.execute("BEGIN"):
                    pass
                yield McpHubRepo(cast(DatabasePool, _WorkspaceHubReadPool(self, guarded)))

    async def workspace_preview_storage_ready(self, *, require_candidate: bool) -> bool:
        """Check the essential Hub and AuthNZ read surface, independently of any resource ID."""
        try:
            async with self.workspace_hub_read_snapshot() as reader:
                if reader is None or await reader.db_pool.fetchone(
                    """
                    SELECT 1 WHERE NOT EXISTS (SELECT id, is_active FROM users WHERE FALSE)
                        AND NOT EXISTS (SELECT id, name FROM permissions WHERE FALSE)
                        AND NOT EXISTS (SELECT id, name FROM roles WHERE FALSE)
                        AND NOT EXISTS (SELECT user_id, role_id FROM user_roles WHERE FALSE)
                        AND NOT EXISTS (SELECT role_id, permission_id FROM role_permissions WHERE FALSE)
                        AND NOT EXISTS (SELECT user_id, permission_id, granted, expires_at FROM user_permissions WHERE FALSE)
                        AND NOT EXISTS (SELECT policy_document_json FROM mcp_permission_profiles WHERE FALSE)
                        AND NOT EXISTS (SELECT profile_id FROM mcp_policy_assignments WHERE FALSE)
                    """,
                    (),
                ) is None:
                    return False
                if not require_candidate:
                    return True
                if reader.db_pool.pool is not None:
                    query = """
                        SELECT 1 WHERE NOT EXISTS (
                            SELECT eligibility_epoch, review_revision FROM public.mcp_permission_profiles WHERE FALSE
                        ) AND EXISTS (
                            SELECT 1 FROM pg_catalog.pg_trigger
                            WHERE tgrelid = 'public.mcp_permission_profiles'::pg_catalog.regclass
                              AND tgname = 'mcp_permission_profiles_revision_guard'
                              AND NOT tgisinternal AND tgenabled IN ('O', 'A')
                        )
                    """
                else:
                    query = """
                        SELECT 1 WHERE NOT EXISTS (
                            SELECT eligibility_epoch, review_revision FROM mcp_permission_profiles WHERE FALSE
                        ) AND 2 = (
                            SELECT count(*) FROM sqlite_master WHERE type = 'trigger'
                              AND tbl_name = 'mcp_permission_profiles'
                              AND name IN ('mcp_permission_profiles_revision_insert', 'mcp_permission_profiles_revision_update')
                        )
                    """
                return await reader.db_pool.fetchone(query, ()) is not None
        except (asyncpg.PostgresError, asyncpg.InterfaceError, sqlite3.Error, OSError, RuntimeError, ValueError):
            return False

    async def ensure_ready(self) -> None:
        """Share successful startup readiness across all Hub service factories."""
        await self.ensure_tables(use_cache=True)

    async def ensure_tables(self, *, use_cache: bool = False) -> None:
        """Recheck the schema explicitly unless using the live pool's startup result."""
        pool = self.db_pool
        if not pool._initialized:
            await pool.initialize()
        target = (pool.pool, pool.db_path)
        if use_cache and pool.mcp_hub_ready_for == target:
            return
        async with pool.mcp_hub_schema_lock:
            if use_cache and pool.mcp_hub_ready_for == target:
                return
            pool.mcp_hub_ready_for = None
            await self._prepare_tables()
            pool.mcp_hub_ready_for = target

    async def _prepare_tables(self) -> None:
        if self.db_pool.pool is not None:
            from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_hub_tables_pg

            if not await ensure_mcp_hub_tables_pg(self.db_pool):
                raise RuntimeError("PostgreSQL MCP Hub schema ensure failed")
            return

        rows = await self.db_pool.fetchall("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'mcp_%'")
        missing = MCP_HUB_REQUIRED_TABLES.difference(str(row["name"]) for row in rows)
        if missing:
            raise RuntimeError(
                f"SQLite MCP Hub tables are missing. Run AuthNZ migrations/bootstrap. Missing: {sorted(missing)}"
            )

    _row_to_dict = staticmethod(row_dict)

    @staticmethod
    def _normalize_acp_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        return out

    @staticmethod
    def _normalize_external_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["enabled"] = _to_bool(out.get("enabled"))
        out["secret_configured"] = _to_bool(out.get("secret_configured"))
        out["server_source"] = str(out.get("server_source") or "managed")
        out["legacy_source_ref"] = out.get("legacy_source_ref")
        out["superseded_by_server_id"] = out.get("superseded_by_server_id")
        out["binding_count"] = int(out.get("binding_count") or 0)
        out["runtime_executable"] = bool(
            out.get("runtime_executable")
            if out.get("runtime_executable") is not None
            else (out["server_source"] == "managed" and out["enabled"])
        )
        out["config"] = load_json(out.get("config_json"), dict)
        return out

    @staticmethod
    def _normalize_external_slot_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["slot_name"] = _normalize_slot_name(out.get("slot_name"))
        out["display_name"] = str(out.get("display_name") or out["slot_name"])
        out["secret_kind"] = str(out.get("secret_kind") or "secret")
        out["privilege_class"] = str(out.get("privilege_class") or "default")
        out["is_required"] = _to_bool(out.get("is_required"))
        out["secret_configured"] = _to_bool(out.get("secret_configured"))
        return out

    @staticmethod
    def _normalize_permission_profile_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["is_immutable"] = _to_bool(out.get("is_immutable"))
        out["policy_document"] = load_json(out.pop("policy_document_json", None), dict)
        return out

    @staticmethod
    def _normalize_path_scope_object_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["path_scope_document"] = load_json(out.pop("path_scope_document_json", None), dict)
        return out

    @staticmethod
    def _normalize_policy_assignment_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["is_immutable"] = _to_bool(out.get("is_immutable"))
        out["workspace_source_mode"] = str(out.get("workspace_source_mode") or "").strip().lower() or None
        out["inline_policy_document"] = load_json(out.pop("inline_policy_document_json", None), dict)
        out["has_override"] = _to_bool(out.get("has_override"))
        out["override_active"] = _to_bool(out.get("override_active"))
        if out.get("override_id") is None:
            out["override_active"] = False
        return out

    @staticmethod
    def _normalize_policy_assignment_workspace_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return dict(row)

    @staticmethod
    def _normalize_workspace_set_object_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        return out

    @staticmethod
    def _normalize_workspace_set_member_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return dict(row)

    @staticmethod
    def _normalize_shared_workspace_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["workspace_id"] = str(out.get("workspace_id") or "").strip()
        out["display_name"] = str(out.get("display_name") or "").strip()
        out["absolute_root"] = str(out.get("absolute_root") or "").strip()
        out["owner_scope_type"] = _normalize_scope_type(out.get("owner_scope_type"))
        return out

    @staticmethod
    def _normalize_policy_override_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["broadens_access"] = _to_bool(out.get("broadens_access"))
        out["override_policy_document"] = load_json(out.pop("override_document_json", None), dict)
        out["grant_authority_snapshot"] = load_json(out.pop("grant_authority_snapshot_json", None), dict)
        return out

    @staticmethod
    def _normalize_approval_policy_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["is_immutable"] = _to_bool(out.get("is_immutable"))
        out["rules"] = load_json(out.pop("rules_json", None), dict)
        return out

    @staticmethod
    def _normalize_capability_adapter_mapping_row(
        row: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active"] = _to_bool(out.get("is_active"))
        out["owner_scope_type"] = _normalize_capability_adapter_scope_type(out.get("owner_scope_type"))
        out["mapping_id"] = str(out.get("mapping_id") or "").strip()
        out["title"] = str(out.get("title") or out["mapping_id"]).strip()
        out["capability_name"] = str(out.get("capability_name") or "").strip()
        out["resolved_policy_document"] = load_json(out.pop("resolved_policy_document_json", None), dict)
        out["supported_environment_requirements"] = _normalize_string_list(
            load_json(out.pop("supported_environment_requirements_json", None), list)
        )
        return out

    @staticmethod
    def _normalize_governance_pack_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["is_active_install"] = _to_bool(out.get("is_active_install"))
        source_verified = out.get("source_verified")
        out["source_verified"] = None if source_verified is None else _to_bool(source_verified)
        out["superseded_by_governance_pack_id"] = out.get("superseded_by_governance_pack_id")
        out["installed_from_upgrade_id"] = out.get("installed_from_upgrade_id")
        out["signer_fingerprint"] = str(out.get("signer_fingerprint") or "").strip() or None
        out["signer_identity"] = str(out.get("signer_identity") or "").strip() or None
        out["verified_object_type"] = str(out.get("verified_object_type") or "").strip() or None
        out["verification_result_code"] = str(out.get("verification_result_code") or "").strip() or None
        out["verification_warning_code"] = str(out.get("verification_warning_code") or "").strip() or None
        out["manifest"] = load_json(out.pop("manifest_json", None), dict)
        out["normalized_ir"] = load_json(out.pop("normalized_ir_json", None), dict)
        return out

    @staticmethod
    def _normalize_governance_pack_source_candidate_row(
        row: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        source_verified = out.get("source_verified")
        out["source_verified"] = None if source_verified is None else _to_bool(source_verified)
        out["signer_fingerprint"] = str(out.get("signer_fingerprint") or "").strip() or None
        out["signer_identity"] = str(out.get("signer_identity") or "").strip() or None
        out["verified_object_type"] = str(out.get("verified_object_type") or "").strip() or None
        out["verification_result_code"] = str(out.get("verification_result_code") or "").strip() or None
        out["verification_warning_code"] = str(out.get("verification_warning_code") or "").strip() or None
        out["pack_document"] = load_json(out.pop("pack_document_json", None), dict)
        return out

    @staticmethod
    def _normalize_governance_pack_trust_policy_row(
        row: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["policy_document_json_raw"] = str(out.get("policy_document_json") or "").strip() or "{}"
        out["policy_document"] = load_json(out.pop("policy_document_json", None), dict)
        return out

    @staticmethod
    def _normalize_governance_pack_object_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["object_type"] = str(out.get("object_type") or "").strip().lower()
        out["object_id"] = str(out.get("object_id") or "").strip()
        out["source_object_id"] = str(out.get("source_object_id") or "").strip()
        return out

    @staticmethod
    def _normalize_governance_pack_upgrade_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["plan_summary"] = load_json(out.pop("plan_summary_json", None), dict)
        out["accepted_resolutions"] = load_json(out.pop("accepted_resolutions_json", None), dict)
        return out

    @staticmethod
    def _normalize_approval_decision_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        out["consume_on_match"] = _to_bool(out.get("consume_on_match"))
        return out

    @staticmethod
    def _normalize_credential_binding_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        out = dict(row)
        usage_rules = load_json(out.pop("usage_rules_json", None), dict)
        out["usage_rules"] = usage_rules
        out["slot_name"] = _normalize_slot_name(out.get("slot_name"), allow_blank=True) or None
        out["credential_ref"] = _normalize_credential_ref(
            out.get("credential_ref"),
            default_ref="slot" if out["slot_name"] else "server",
        )
        out["managed_secret_ref_id"] = parse_managed_secret_ref_id(out.get("credential_ref"))
        out["binding_mode"] = str(
            out.get("binding_mode") or usage_rules.get("binding_mode") or "grant"
        )
        return out

    @staticmethod
    def _command_touched_rows(result: Any) -> bool:
        if result is None:
            return False
        if isinstance(result, str):
            match = re.fullmatch(r"(?:(?:UPDATE|DELETE) |INSERT [0-9]+ )([0-9]+)", result.upper())
            return bool(match and int(match[1]) > 0)
        rowcount = getattr(result, "rowcount", None)
        if isinstance(rowcount, int):
            return rowcount > 0
        return False

    async def _conn_execute(self, conn: Any, query: str, params: tuple[Any, ...]) -> Any:
        if getattr(self.db_pool, "pool", None) is not None:
            flat_params = _flatten_params((params,))
            pg_query = _convert_question_mark_to_dollar(query, flat_params)
            return await conn.execute(pg_query, *flat_params)
        normalized_query = _normalize_sqlite_sql(query)
        return await conn.execute(normalized_query, params)

    async def _conn_fetchone(self, conn: Any, query: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
        if getattr(self.db_pool, "pool", None) is not None:
            flat_params = _flatten_params((params,))
            pg_query = _convert_question_mark_to_dollar(query, flat_params)
            row = await conn.fetchrow(pg_query, *flat_params)
            return self._row_to_dict(row) if row else None
        normalized_query = _normalize_sqlite_sql(query)
        cursor = await conn.execute(normalized_query, params)
        row = await cursor.fetchone()
        return self._row_to_dict(row) if row else None

    async def _conn_fetchall(self, conn: Any, query: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        if getattr(self.db_pool, "pool", None) is not None:
            flat_params = _flatten_params((params,))
            pg_query = _convert_question_mark_to_dollar(query, flat_params)
            rows = await conn.fetch(pg_query, *flat_params)
            return [self._row_to_dict(row) for row in rows]
        normalized_query = _normalize_sqlite_sql(query)
        cursor = await conn.execute(normalized_query, params)
        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def _insert_id(self, query: str, params: tuple[Any, ...], *, conn: Any | None = None) -> int | None:
        """Read the primary key from this INSERT, respecting a caller-owned transaction."""
        if getattr(self.db_pool, "pool", None) is not None:
            returning = f"{query} RETURNING id"
            row = (
                await self.db_pool.fetchone(returning, params)
                if conn is None
                else await self._conn_fetchone(conn, returning, params)
            )
            return int(row["id"]) if row else None

        cursor = (
            await self.db_pool.execute(query, params) if conn is None else await self._conn_execute(conn, query, params)
        )
        row_id: int | None = cursor.lastrowid
        return row_id

    async def create_governance_pack(
        self,
        *,
        pack_id: str,
        pack_version: str,
        pack_schema_version: int,
        capability_taxonomy_version: int,
        adapter_contract_version: int,
        title: str,
        description: str | None,
        owner_scope_type: str,
        owner_scope_id: int | None,
        bundle_digest: str,
        manifest: dict[str, Any],
        normalized_ir: dict[str, Any],
        actor_id: int | None,
        is_active_install: bool = True,
        source_type: str | None = None,
        source_location: str | None = None,
        source_ref_requested: str | None = None,
        source_ref_kind: str | None = None,
        source_subpath: str | None = None,
        source_commit_resolved: str | None = None,
        pack_content_digest: str | None = None,
        source_verified: bool | None = None,
        source_verification_mode: str | None = None,
        signer_fingerprint: str | None = None,
        signer_identity: str | None = None,
        verified_object_type: str | None = None,
        verification_result_code: str | None = None,
        verification_warning_code: str | None = None,
        source_fetched_at: datetime | str | None = None,
        fetched_by: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        source_fetched_ts = source_fetched_at
        if getattr(self.db_pool, "pool", None) is None and isinstance(source_fetched_at, datetime):
            source_fetched_ts = source_fetched_at.isoformat()
        active_install_value: bool | int = (
            is_active_install if getattr(self.db_pool, "pool", None) is not None else int(is_active_install)
        )
        source_verified_value: bool | int | None
        if source_verified is None:
            source_verified_value = None
        elif getattr(self.db_pool, "pool", None) is not None:
            source_verified_value = source_verified
        else:
            source_verified_value = int(source_verified)
        params = (
            str(pack_id or "").strip(),
            str(pack_version or "").strip(),
            int(pack_schema_version),
            int(capability_taxonomy_version),
            int(adapter_contract_version),
            str(title or "").strip(),
            description,
            scope_type,
            owner_scope_id,
            str(bundle_digest or "").strip(),
            str(source_type or "").strip().lower() or None,
            str(source_location or "").strip() or None,
            str(source_ref_requested or "").strip() or None,
            str(source_ref_kind or "").strip().lower() or None,
            str(source_subpath or "").strip() or None,
            str(source_commit_resolved or "").strip() or None,
            str(pack_content_digest or "").strip() or None,
            source_verified_value,
            str(source_verification_mode or "").strip() or None,
            str(signer_fingerprint or "").strip() or None,
            str(signer_identity or "").strip() or None,
            str(verified_object_type or "").strip() or None,
            str(verification_result_code or "").strip() or None,
            str(verification_warning_code or "").strip() or None,
            source_fetched_ts,
            fetched_by,
            json.dumps(manifest or {}),
            json.dumps(normalized_ir or {}),
            active_install_value,
            actor_id,
            actor_id,
            ts,
            ts,
        )
        query = """
            INSERT INTO mcp_governance_packs (
                pack_id, pack_version, pack_schema_version, capability_taxonomy_version,
                adapter_contract_version, title, description, owner_scope_type, owner_scope_id,
                bundle_digest, source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                source_commit_resolved, pack_content_digest, source_verified,
                source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                verification_result_code, verification_warning_code, source_fetched_at, fetched_by, manifest_json,
                normalized_ir_json, is_active_install, created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_governance_pack(inserted_id, conn=conn) or {}

    async def get_governance_pack(self, governance_pack_id: int, *, conn: Any | None = None) -> dict[str, Any] | None:
        query = """
            SELECT id, pack_id, pack_version, pack_schema_version, capability_taxonomy_version,
                   adapter_contract_version, title, description, owner_scope_type, owner_scope_id,
                   bundle_digest, source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                   source_commit_resolved, pack_content_digest, source_verified,
                   source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                   verification_result_code, verification_warning_code, source_fetched_at, fetched_by, manifest_json,
                   normalized_ir_json, is_active_install, superseded_by_governance_pack_id,
                   installed_from_upgrade_id, created_by, updated_by, created_at, updated_at
            FROM mcp_governance_packs
            WHERE id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(governance_pack_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(governance_pack_id),))
        )
        return self._normalize_governance_pack_row(self._row_to_dict(row) if row else None)

    async def update_governance_pack_install_state(
        self,
        governance_pack_id: int,
        *,
        is_active_install: bool | object = _UNSET,
        superseded_by_governance_pack_id: int | None | object = _UNSET,
        installed_from_upgrade_id: int | None | object = _UNSET,
        actor_id: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_governance_pack(governance_pack_id, conn=conn)
        if not existing:
            return None

        next_is_active = (
            _to_bool(existing.get("is_active_install"))
            if is_active_install is _UNSET
            else _to_bool(is_active_install)
        )
        next_superseded_by = (
            existing.get("superseded_by_governance_pack_id")
            if superseded_by_governance_pack_id is _UNSET
            else superseded_by_governance_pack_id
        )
        next_installed_from_upgrade_id = (
            existing.get("installed_from_upgrade_id")
            if installed_from_upgrade_id is _UNSET
            else installed_from_upgrade_id
        )
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = (
            next_is_active if getattr(self.db_pool, "pool", None) is not None else int(next_is_active)
        )
        params = (
            active_value,
            next_superseded_by,
            next_installed_from_upgrade_id,
            actor_id,
            ts,
            int(governance_pack_id),
        )
        query = """
            UPDATE mcp_governance_packs
            SET is_active_install = ?,
                superseded_by_governance_pack_id = ?,
                installed_from_upgrade_id = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_governance_pack(governance_pack_id, conn=conn)

    async def get_governance_pack_by_identity(
        self,
        *,
        pack_id: str,
        pack_version: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        scope_type = _normalize_scope_type(owner_scope_type)
        query = """
            SELECT id
            FROM mcp_governance_packs
            WHERE pack_id = ?
              AND pack_version = ?
              AND owner_scope_type = ?
              AND (
                (owner_scope_id IS NULL AND CAST(? AS INTEGER) IS NULL)
                OR owner_scope_id = ?
              )
            ORDER BY id DESC
            LIMIT 1
            """
        row = (
            await self.db_pool.fetchone(
                query,
                (
                    str(pack_id or "").strip(),
                    str(pack_version or "").strip(),
                    scope_type,
                    owner_scope_id,
                    owner_scope_id,
                ),
            )
            if conn is None
            else await self._conn_fetchone(
                conn,
                query,
                (
                    str(pack_id or "").strip(),
                    str(pack_version or "").strip(),
                    scope_type,
                    owner_scope_id,
                    owner_scope_id,
                ),
            )
        )
        if not row:
            return None
        return await self.get_governance_pack(int(row["id"]), conn=conn)

    async def list_governance_packs(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, pack_id, pack_version, pack_schema_version, capability_taxonomy_version,
                   adapter_contract_version, title, description, owner_scope_type, owner_scope_id,
                   bundle_digest, source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                   source_commit_resolved, pack_content_digest, source_verified,
                   source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                   verification_result_code, verification_warning_code, source_fetched_at, fetched_by, manifest_json,
                   normalized_ir_json, is_active_install, superseded_by_governance_pack_id,
                   installed_from_upgrade_id, created_by, updated_by, created_at, updated_at
            FROM mcp_governance_packs
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY pack_id, pack_version, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_governance_pack_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def delete_governance_pack(self, governance_pack_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_governance_packs WHERE id = ?",
            (int(governance_pack_id),),
        )
        return self._command_touched_rows(cursor)

    async def create_governance_pack_source_candidate(
        self,
        *,
        source_type: str,
        source_location: str,
        source_ref_requested: str | None = None,
        source_ref_kind: str | None = None,
        source_subpath: str | None = None,
        source_commit_resolved: str | None = None,
        pack_content_digest: str,
        pack_document: dict[str, Any] | None = None,
        source_verified: bool | None = None,
        source_verification_mode: str | None = None,
        signer_fingerprint: str | None = None,
        signer_identity: str | None = None,
        verified_object_type: str | None = None,
        verification_result_code: str | None = None,
        verification_warning_code: str | None = None,
        source_fetched_at: datetime | str | None = None,
        fetched_by: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Persist a prepared governance-pack source candidate for later import or upgrade."""
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        source_fetched_ts = source_fetched_at or now
        if getattr(self.db_pool, "pool", None) is None and isinstance(source_fetched_ts, datetime):
            source_fetched_ts = source_fetched_ts.isoformat()
        source_verified_value: bool | int | None
        if source_verified is None:
            source_verified_value = None
        elif getattr(self.db_pool, "pool", None) is not None:
            source_verified_value = source_verified
        else:
            source_verified_value = int(source_verified)
        params = (
            str(source_type or "").strip().lower(),
            str(source_location or "").strip(),
            str(source_ref_requested or "").strip() or None,
            str(source_ref_kind or "").strip().lower() or None,
            str(source_subpath or "").strip() or None,
            str(source_commit_resolved or "").strip() or None,
            str(pack_content_digest or "").strip(),
            json.dumps(pack_document or {}),
            source_verified_value,
            str(source_verification_mode or "").strip() or None,
            str(signer_fingerprint or "").strip() or None,
            str(signer_identity or "").strip() or None,
            str(verified_object_type or "").strip() or None,
            str(verification_result_code or "").strip() or None,
            str(verification_warning_code or "").strip() or None,
            source_fetched_ts,
            fetched_by,
            ts,
        )
        query = """
            INSERT INTO mcp_governance_pack_source_candidates (
                source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                source_commit_resolved, pack_content_digest, pack_document_json, source_verified,
                source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                verification_result_code, verification_warning_code, source_fetched_at, fetched_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_governance_pack_source_candidate(inserted_id, conn=conn) or {}

    async def get_governance_pack_source_candidate(
        self,
        candidate_id: int,
        *,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        """Load a prepared governance-pack source candidate by id."""
        query = """
            SELECT id, source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                   source_commit_resolved, pack_content_digest, pack_document_json, source_verified,
                   source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                   verification_result_code, verification_warning_code, source_fetched_at, fetched_by, created_at
            FROM mcp_governance_pack_source_candidates
            WHERE id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(candidate_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(candidate_id),))
        )
        return self._normalize_governance_pack_source_candidate_row(self._row_to_dict(row) if row else None)

    async def list_governance_pack_source_candidates(self) -> list[dict[str, Any]]:
        """List prepared governance-pack source candidates in creation order."""
        rows = await self.db_pool.fetchall(
            """
            SELECT id, source_type, source_location, source_ref_requested, source_ref_kind, source_subpath,
                   source_commit_resolved, pack_content_digest, pack_document_json, source_verified,
                   source_verification_mode, signer_fingerprint, signer_identity, verified_object_type,
                   verification_result_code, verification_warning_code, source_fetched_at, fetched_by, created_at
            FROM mcp_governance_pack_source_candidates
            ORDER BY id
            """
        )
        return [
            self._normalize_governance_pack_source_candidate_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def get_governance_pack_trust_policy(self) -> dict[str, Any]:
        """Return the deployment-wide governance-pack trust policy row."""
        row = await self.db_pool.fetchone(
            """
            SELECT id, policy_document_json, updated_by, updated_at
            FROM mcp_governance_pack_trust_policy
            WHERE id = 1
            """
        )
        if not row:
            return {
                "id": 1,
                "policy_document": {},
                "policy_document_json_raw": "{}",
                "updated_by": None,
                "updated_at": None,
            }
        return self._normalize_governance_pack_trust_policy_row(self._row_to_dict(row)) or {}

    async def upsert_governance_pack_trust_policy(
        self,
        *,
        policy_document: dict[str, Any],
        actor_id: int | None,
        expected_policy_document_json: str | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        """Insert or replace the deployment-wide governance-pack trust policy."""
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        policy_json = _dump_canonical_json_dict(policy_document)
        if expected_policy_document_json is None:
            query = """
                INSERT INTO mcp_governance_pack_trust_policy (
                    id, policy_document_json, updated_by, updated_at
                ) VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    policy_document_json = excluded.policy_document_json,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """
            params = (
                policy_json,
                actor_id,
                ts,
            )
        else:
            query = """
                INSERT INTO mcp_governance_pack_trust_policy (
                    id, policy_document_json, updated_by, updated_at
                ) VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    policy_document_json = excluded.policy_document_json,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                WHERE mcp_governance_pack_trust_policy.policy_document_json = ?
                """
            params = (
                policy_json,
                actor_id,
                ts,
                str(expected_policy_document_json),
            )
        if conn is None:
            result = await self.db_pool.execute(query, params)
        else:
            result = await self._conn_execute(conn, query, params)
        if expected_policy_document_json is not None and not self._command_touched_rows(result):
            return None
        return await self.get_governance_pack_trust_policy()

    async def create_governance_pack_upgrade(
        self,
        *,
        pack_id: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        from_governance_pack_id: int,
        to_governance_pack_id: int,
        from_pack_version: str,
        to_pack_version: str,
        status: str,
        planned_by: int | None = None,
        executed_by: int | None = None,
        planner_inputs_fingerprint: str | None = None,
        adapter_state_fingerprint: str | None = None,
        plan_summary: dict[str, Any] | None = None,
        accepted_resolutions: dict[str, Any] | None = None,
        failure_summary: str | None = None,
        executed_at: datetime | str | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        planned_ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        executed_ts = executed_at
        if getattr(self.db_pool, "pool", None) is None and isinstance(executed_at, datetime):
            executed_ts = executed_at.isoformat()
        params = (
            str(pack_id or "").strip(),
            scope_type,
            owner_scope_id,
            int(from_governance_pack_id),
            int(to_governance_pack_id),
            str(from_pack_version or "").strip(),
            str(to_pack_version or "").strip(),
            str(status or "").strip(),
            planned_by,
            executed_by,
            str(planner_inputs_fingerprint).strip() if planner_inputs_fingerprint else None,
            str(adapter_state_fingerprint).strip() if adapter_state_fingerprint else None,
            json.dumps(plan_summary or {}),
            json.dumps(accepted_resolutions or {}),
            failure_summary,
            planned_ts,
            executed_ts,
        )
        query = """
            INSERT INTO mcp_governance_pack_upgrades (
                pack_id, owner_scope_type, owner_scope_id, from_governance_pack_id, to_governance_pack_id,
                from_pack_version, to_pack_version, status, planned_by, executed_by,
                planner_inputs_fingerprint, adapter_state_fingerprint, plan_summary_json,
                accepted_resolutions_json, failure_summary, planned_at, executed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_governance_pack_upgrade(inserted_id, conn=conn) or {}

    async def get_governance_pack_upgrade(
        self,
        governance_pack_upgrade_id: int,
        *,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        query = """
            SELECT id, pack_id, owner_scope_type, owner_scope_id, from_governance_pack_id,
                   to_governance_pack_id, from_pack_version, to_pack_version, status,
                   planned_by, executed_by, planner_inputs_fingerprint, adapter_state_fingerprint,
                   plan_summary_json, accepted_resolutions_json, failure_summary,
                   planned_at, executed_at
            FROM mcp_governance_pack_upgrades
            WHERE id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(governance_pack_upgrade_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(governance_pack_upgrade_id),))
        )
        return self._normalize_governance_pack_upgrade_row(self._row_to_dict(row) if row else None)

    async def list_governance_pack_upgrades(
        self,
        *,
        pack_id: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
    ) -> list[dict[str, Any]]:
        scope_type = _normalize_scope_type(owner_scope_type)
        rows = await self.db_pool.fetchall(
            """
            SELECT id, pack_id, owner_scope_type, owner_scope_id, from_governance_pack_id,
                   to_governance_pack_id, from_pack_version, to_pack_version, status,
                   planned_by, executed_by, planner_inputs_fingerprint, adapter_state_fingerprint,
                   plan_summary_json, accepted_resolutions_json, failure_summary,
                   planned_at, executed_at
            FROM mcp_governance_pack_upgrades
            WHERE pack_id = ?
              AND owner_scope_type = ?
              AND (
                (owner_scope_id IS NULL AND CAST(? AS INTEGER) IS NULL)
                OR owner_scope_id = ?
              )
            ORDER BY id
            """,
            (
                str(pack_id or "").strip(),
                scope_type,
                owner_scope_id,
                owner_scope_id,
            ),
        )
        return [
            self._normalize_governance_pack_upgrade_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def create_governance_pack_object(
        self,
        *,
        governance_pack_id: int,
        object_type: str,
        object_id: int | str,
        source_object_id: str,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        normalized_object_type = str(object_type or "").strip().lower()
        normalized_object_id = str(object_id).strip()
        normalized_source_object_id = str(source_object_id or "").strip()
        params = (
            int(governance_pack_id),
            normalized_object_type,
            normalized_object_id,
            normalized_source_object_id,
            ts,
        )
        query = """
            INSERT INTO mcp_governance_pack_objects (
                governance_pack_id, object_type, object_id, source_object_id, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return (
            await self.get_governance_pack_object(
                object_type=normalized_object_type,
                object_id=normalized_object_id,
                conn=conn,
            )
            or {}
        )

    async def get_governance_pack_object(
        self,
        *,
        object_type: str,
        object_id: int | str,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        query = """
            SELECT id, governance_pack_id, object_type, object_id, source_object_id, created_at
            FROM mcp_governance_pack_objects
            WHERE object_type = ?
              AND object_id = ?
            """
        row = (
            await self.db_pool.fetchone(
                query,
                (str(object_type or "").strip().lower(), str(object_id).strip()),
            )
            if conn is None
            else await self._conn_fetchone(
                conn,
                query,
                (str(object_type or "").strip().lower(), str(object_id).strip()),
            )
        )
        return self._normalize_governance_pack_object_row(self._row_to_dict(row) if row else None)

    async def list_governance_pack_objects(self, governance_pack_id: int) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT id, governance_pack_id, object_type, object_id, source_object_id, created_at
            FROM mcp_governance_pack_objects
            WHERE governance_pack_id = ?
            ORDER BY object_type, source_object_id, id
            """,
            (int(governance_pack_id),),
        )
        return [
            self._normalize_governance_pack_object_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def list_governance_pack_dependency_assignments(
        self,
        governance_pack_id: int,
        *,
        owner_scope_type: str,
        owner_scope_id: int | None,
    ) -> list[dict[str, Any]]:
        """Read imported assignments and mutable references in planner order.

        Match the stored text identities in SQL so pack size does not consume bind
        slots. Only imported assignments contribute overrides and workspace links.
        """
        rows = await self.db_pool.fetchall(
            """
            WITH imported AS (
                SELECT object_type, object_id
                FROM mcp_governance_pack_objects
                WHERE governance_pack_id = ?
            ), scoped AS (
                SELECT id, target_type, target_id, profile_id, approval_policy_id, is_immutable,
                       CAST(id AS TEXT) IN (
                           SELECT object_id FROM imported WHERE object_type = 'policy_assignment'
                       ) AS is_imported
                FROM mcp_policy_assignments
                WHERE owner_scope_type = ?
                  AND (owner_scope_id = ? OR (owner_scope_id IS NULL AND CAST(? AS INTEGER) IS NULL))
            )
            SELECT a.id, a.target_type, a.target_id, a.profile_id, a.approval_policy_id, a.is_immutable,
                   o.id AS active_override_id, w.workspace_id
            FROM scoped AS a
            LEFT JOIN mcp_policy_overrides AS o
              ON a.is_imported AND o.assignment_id = a.id AND o.is_active
            LEFT JOIN mcp_policy_assignment_workspaces AS w
              ON a.is_imported AND w.assignment_id = a.id
            WHERE a.is_imported OR (
                NOT a.is_immutable AND (
                    CAST(a.profile_id AS TEXT) IN (
                        SELECT object_id FROM imported WHERE object_type = 'permission_profile'
                    )
                    OR CAST(a.approval_policy_id AS TEXT) IN (
                        SELECT object_id FROM imported WHERE object_type = 'approval_policy'
                    )
                )
            )
            ORDER BY a.target_type, a.target_id, a.id, w.workspace_id
            """,
            (int(governance_pack_id), _normalize_scope_type(owner_scope_type), owner_scope_id, owner_scope_id),
        )
        assignments: dict[int, dict[str, Any]] = {}
        for row in rows:
            assignment_id = int(row["id"])
            if assignment_id not in assignments:
                assignment = self._row_to_dict(row)
                assignment.pop("workspace_id")
                assignment["is_immutable"] = _to_bool(assignment["is_immutable"])
                assignment["workspace_ids"] = []
                assignments[assignment_id] = assignment
            if row["workspace_id"] is not None:
                assignments[assignment_id]["workspace_ids"].append(row["workspace_id"])
        return list(assignments.values())

    async def create_capability_adapter_mapping(
        self,
        *,
        mapping_id: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        capability_name: str,
        adapter_contract_version: int,
        resolved_policy_document: dict[str, Any],
        supported_environment_requirements: list[str],
        actor_id: int | None,
        title: str | None = None,
        description: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        scope_type = _normalize_capability_adapter_scope_type(owner_scope_type)
        normalized_scope_id = None if scope_type == "global" else (
            int(owner_scope_id) if owner_scope_id is not None else None
        )
        if scope_type != "global" and normalized_scope_id is None:
            raise ValueError("owner_scope_id is required for org and team capability mappings")
        normalized_mapping_id = str(mapping_id or "").strip()
        if not normalized_mapping_id:
            raise ValueError("mapping_id is required")
        normalized_title = str(title or normalized_mapping_id).strip()
        normalized_capability_name = str(capability_name or "").strip()
        if not normalized_capability_name:
            raise ValueError("capability_name is required")
        normalized_requirements = _normalize_string_list(supported_environment_requirements)
        normalized_is_active = _to_bool(is_active)
        if normalized_is_active:
            existing = await self.find_active_capability_mapping(
                owner_scope_type=scope_type,
                owner_scope_id=normalized_scope_id,
                capability_name=normalized_capability_name,
            )
            if existing is not None:
                raise ValueError("active capability adapter mapping already exists for scope/capability")

        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = (
            normalized_is_active if getattr(self.db_pool, "pool", None) is not None else int(normalized_is_active)
        )
        await self.db_pool.execute(
            """
            INSERT INTO mcp_capability_adapter_mappings (
                mapping_id, title, description, owner_scope_type, owner_scope_id,
                capability_name, adapter_contract_version, resolved_policy_document_json,
                supported_environment_requirements_json, is_active, created_by, updated_by,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                normalized_mapping_id,
                normalized_title,
                description,
                scope_type,
                normalized_scope_id,
                normalized_capability_name,
                int(adapter_contract_version),
                json.dumps(dict(resolved_policy_document or {})),
                json.dumps(normalized_requirements),
                active_value,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        row = await self.db_pool.fetchone(
            """
            SELECT id
            FROM mcp_capability_adapter_mappings
            WHERE mapping_id = ?
            """,
            (normalized_mapping_id,),
        )
        if not row:
            return {}
        created = await self.get_capability_adapter_mapping(int(row["id"]))
        return created or {}

    async def get_capability_adapter_mapping(
        self,
        capability_adapter_mapping_id: int,
    ) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, mapping_id, title, description, owner_scope_type, owner_scope_id,
                   capability_name, adapter_contract_version, resolved_policy_document_json,
                   supported_environment_requirements_json, is_active, created_by, updated_by,
                   created_at, updated_at
            FROM mcp_capability_adapter_mappings
            WHERE id = ?
            """,
            (int(capability_adapter_mapping_id),),
        )
        return self._normalize_capability_adapter_mapping_row(self._row_to_dict(row) if row else None)

    async def list_capability_adapter_mappings(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
        capability_name: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_capability_adapter_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        normalized_capability_name = (
            str(capability_name or "").strip() if capability_name is not None else None
        )
        rows = await self.db_pool.fetchall(
            """
            SELECT id, mapping_id, title, description, owner_scope_type, owner_scope_id,
                   capability_name, adapter_contract_version, resolved_policy_document_json,
                   supported_environment_requirements_json, is_active, created_by, updated_by,
                   created_at, updated_at
            FROM mcp_capability_adapter_mappings
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
              AND (CAST(? AS TEXT) IS NULL OR capability_name = ?)
            ORDER BY capability_name, mapping_id, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
                normalized_capability_name,
                normalized_capability_name,
            ),
        )
        return [
            self._normalize_capability_adapter_mapping_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_capability_adapter_mapping(
        self,
        capability_adapter_mapping_id: int,
        *,
        mapping_id: str | object = _UNSET,
        title: str | None | object = _UNSET,
        description: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        capability_name: str | object = _UNSET,
        adapter_contract_version: int | object = _UNSET,
        resolved_policy_document: dict[str, Any] | None | object = _UNSET,
        supported_environment_requirements: list[str] | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_capability_adapter_mapping(capability_adapter_mapping_id)
        if not existing:
            return None

        next_scope = (
            _normalize_capability_adapter_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        if owner_scope_id is _UNSET:
            next_scope_id = existing.get("owner_scope_id")
        elif next_scope == "global":
            next_scope_id = None
        elif owner_scope_id is None:
            raise ValueError("owner_scope_id is required for org and team capability mappings")
        else:
            next_scope_id = int(owner_scope_id)
        next_mapping_id = (
            str(existing["mapping_id"])
            if mapping_id is _UNSET
            else str(mapping_id or "").strip()
        )
        if not next_mapping_id:
            raise ValueError("mapping_id is required")
        next_title = (
            str(existing.get("title") or existing["mapping_id"]).strip()
            if title is _UNSET
            else str(title or next_mapping_id).strip()
        )
        next_description = existing.get("description") if description is _UNSET else description
        next_capability_name = (
            str(existing["capability_name"])
            if capability_name is _UNSET
            else str(capability_name or "").strip()
        )
        if not next_capability_name:
            raise ValueError("capability_name is required")
        next_adapter_contract_version = (
            int(existing["adapter_contract_version"])
            if adapter_contract_version is _UNSET
            else int(adapter_contract_version)
        )
        next_resolved_policy_document = (
            dict(existing.get("resolved_policy_document") or {})
            if resolved_policy_document is _UNSET
            else dict(resolved_policy_document or {})
        )
        next_supported_environment_requirements = (
            list(existing.get("supported_environment_requirements") or [])
            if supported_environment_requirements is _UNSET
            else _normalize_string_list(supported_environment_requirements)
        )
        next_is_active = (
            _to_bool(existing.get("is_active"))
            if is_active is _UNSET
            else _to_bool(is_active)
        )
        if next_scope == "global":
            next_scope_id = None
        elif next_scope_id is None:
            raise ValueError("owner_scope_id is required for org and team capability mappings")
        if next_is_active:
            current_active = await self.find_active_capability_mapping(
                owner_scope_type=next_scope,
                owner_scope_id=next_scope_id,
                capability_name=next_capability_name,
            )
            if current_active is not None and int(current_active["id"]) != int(capability_adapter_mapping_id):
                raise ValueError("active capability adapter mapping already exists for scope/capability")

        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_is_active if getattr(self.db_pool, "pool", None) is not None else int(next_is_active)
        await self.db_pool.execute(
            """
            UPDATE mcp_capability_adapter_mappings
            SET mapping_id = ?,
                title = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                capability_name = ?,
                adapter_contract_version = ?,
                resolved_policy_document_json = ?,
                supported_environment_requirements_json = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                next_mapping_id,
                next_title,
                next_description,
                next_scope,
                next_scope_id,
                next_capability_name,
                next_adapter_contract_version,
                json.dumps(next_resolved_policy_document),
                json.dumps(next_supported_environment_requirements),
                active_value,
                actor_id,
                ts,
                int(capability_adapter_mapping_id),
            ),
        )
        return await self.get_capability_adapter_mapping(capability_adapter_mapping_id)

    async def delete_capability_adapter_mapping(self, capability_adapter_mapping_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_capability_adapter_mappings WHERE id = ?",
            (int(capability_adapter_mapping_id),),
        )
        return self._command_touched_rows(cursor)

    async def find_active_capability_mappings(
        self,
        *,
        capability_names: list[str],
        scopes: list[tuple[str, int | None]],
    ) -> dict[str, dict[str, Any]]:
        """Return at most one active row per name, using the supplied scope precedence.

        Arrays on PostgreSQL and JSON tables on SQLite keep the number of
        bind parameters fixed. Rank IDs before loading the selected documents.
        """
        if not capability_names or not scopes:
            return {}
        params: tuple[Any, ...]
        if getattr(self.db_pool, "pool", None) is not None:
            requested = """
                WITH requested_scopes(scope_type, scope_id, precedence) AS (
                    SELECT * FROM unnest(CAST(? AS TEXT[]), CAST(? AS BIGINT[])) WITH ORDINALITY
                ), requested_names(name) AS (SELECT unnest(CAST(? AS TEXT[]))),
            """
            params = ([kind for kind, _ in scopes], [owner for _, owner in scopes], capability_names, True)
        else:
            requested = """
                WITH requested_scopes(scope_type, scope_id, precedence) AS (
                    SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]'), key FROM json_each(?)
                ), requested_names(name) AS (SELECT value FROM json_each(?)),
            """
            params = (json.dumps(scopes), json.dumps(capability_names), 1)
        winners = """
            ranked AS (
                SELECT m.id, ROW_NUMBER() OVER (
                    PARTITION BY m.capability_name ORDER BY s.precedence, m.id DESC
                ) AS position
                FROM mcp_capability_adapter_mappings AS m
                JOIN requested_scopes AS s ON m.owner_scope_type = s.scope_type
                  AND (m.owner_scope_id = s.scope_id OR (m.owner_scope_id IS NULL AND s.scope_id IS NULL))
                WHERE m.capability_name IN (SELECT name FROM requested_names) AND m.is_active = ?
            )
            SELECT m.* FROM mcp_capability_adapter_mappings AS m
            JOIN ranked AS r ON m.id = r.id AND r.position = 1
        """
        rows = await self.db_pool.fetchall(requested + winners, params)
        mappings = {}
        for row in rows:
            mapping = self._normalize_capability_adapter_mapping_row(self._row_to_dict(row))
            if mapping is not None:
                mappings[mapping["capability_name"]] = mapping
        return mappings

    async def find_active_capability_mapping(
        self,
        *,
        owner_scope_type: str,
        owner_scope_id: int | None,
        capability_name: str,
    ) -> dict[str, Any] | None:
        scope_type = _normalize_capability_adapter_scope_type(owner_scope_type)
        normalized_scope_id = None if scope_type == "global" else (
            int(owner_scope_id) if owner_scope_id is not None else None
        )
        if scope_type != "global" and normalized_scope_id is None:
            raise ValueError("owner_scope_id is required for org and team capability mappings")
        normalized_capability_name = str(capability_name or "").strip()
        if not normalized_capability_name:
            raise ValueError("capability_name is required")
        row = await self.db_pool.fetchone(
            """
            SELECT id, mapping_id, title, description, owner_scope_type, owner_scope_id,
                   capability_name, adapter_contract_version, resolved_policy_document_json,
                   supported_environment_requirements_json, is_active, created_by, updated_by,
                   created_at, updated_at
            FROM mcp_capability_adapter_mappings
            WHERE owner_scope_type = ?
              AND (
                (owner_scope_id IS NULL AND CAST(? AS INTEGER) IS NULL)
                OR owner_scope_id = ?
              )
              AND capability_name = ?
              AND is_active = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (
                scope_type,
                normalized_scope_id,
                normalized_scope_id,
                normalized_capability_name,
                True if getattr(self.db_pool, "pool", None) is not None else 1,
            ),
        )
        return self._normalize_capability_adapter_mapping_row(self._row_to_dict(row) if row else None)

    async def create_acp_profile(
        self,
        *,
        name: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        profile_json: str,
        actor_id: int | None,
        description: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        inserted_id = await self._insert_id(
            """
            INSERT INTO mcp_acp_profiles (
                name, description, owner_scope_type, owner_scope_id, profile_json, is_active,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name.strip(),
                description,
                scope_type,
                owner_scope_id,
                profile_json,
                active_value,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        if inserted_id is None:
            return {}
        return await self.get_acp_profile(inserted_id) or {}

    async def get_acp_profile(self, profile_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, profile_json, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_acp_profiles
            WHERE id = ?
            """,
            (int(profile_id),),
        )
        return self._normalize_acp_row(self._row_to_dict(row) if row else None)

    async def list_acp_profiles(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = (
            int(owner_scope_id) if owner_scope_id is not None else None
        )
        rows = await self.db_pool.fetchall(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, profile_json, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_acp_profiles
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY name, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_acp_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_acp_profile(
        self,
        profile_id: int,
        *,
        name: str | None = None,
        description: str | None = None,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
        profile_json: str | None = None,
        is_active: bool | None = None,
        actor_id: int | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_acp_profile(profile_id)
        if not existing:
            return None

        next_name = name.strip() if name is not None else str(existing["name"])
        next_description = description if description is not None else existing.get("description")
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else str(existing["owner_scope_type"])
        )
        next_scope_id = owner_scope_id if owner_scope_id is not None else existing.get("owner_scope_id")
        next_profile_json = profile_json if profile_json is not None else str(existing["profile_json"])
        next_active = _to_bool(is_active) if is_active is not None else _to_bool(existing.get("is_active"))
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        await self.db_pool.execute(
            """
            UPDATE mcp_acp_profiles
            SET name = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                profile_json = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                next_name,
                next_description,
                next_scope,
                next_scope_id,
                next_profile_json,
                active_value,
                actor_id,
                ts,
                int(profile_id),
            ),
        )
        return await self.get_acp_profile(profile_id)

    async def delete_acp_profile(self, profile_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_acp_profiles WHERE id = ?",
            (int(profile_id),),
        )
        return self._command_touched_rows(cursor)

    async def create_permission_profile(
        self,
        *,
        name: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        mode: str,
        path_scope_object_id: int | None = None,
        policy_document: dict[str, Any],
        actor_id: int | None,
        description: str | None = None,
        is_active: bool = True,
        is_immutable: bool = False,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        profile_mode = _normalize_profile_mode(mode)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        immutable_value: bool | int = (
            is_immutable if getattr(self.db_pool, "pool", None) is not None else int(is_immutable)
        )
        params = (
            name.strip(),
            description,
            scope_type,
            owner_scope_id,
            profile_mode,
            path_scope_object_id,
            json.dumps(policy_document or {}),
            active_value,
            immutable_value,
            actor_id,
            actor_id,
            ts,
            ts,
        )
        query = """
            INSERT INTO mcp_permission_profiles (
                name, description, owner_scope_type, owner_scope_id, mode, path_scope_object_id,
                policy_document_json, is_active, is_immutable, created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_permission_profile(inserted_id, conn=conn) or {}

    async def get_permission_profile(self, profile_id: int, *, conn: Any | None = None) -> dict[str, Any] | None:
        query = """
            SELECT id, name, description, owner_scope_type, owner_scope_id, mode, path_scope_object_id,
                   policy_document_json, is_active, is_immutable,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_permission_profiles
            WHERE id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(profile_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(profile_id),))
        )
        return self._normalize_permission_profile_row(self._row_to_dict(row) if row else None)

    async def get_workspace_tool_profile_document(
        self,
        profile_id: int,
        *,
        owner_user_id: int,
    ) -> dict[str, object] | None:
        """Read current personal profile data for a caller with verified owner scope.

        This lookup grants no authority and supplies no binding revision. The
        Workspace evaluator validates the supported policy fields separately.
        """
        if not (_valid_workspace_profile_id(profile_id) and _valid_workspace_profile_id(owner_user_id)):
            return None
        row = await self.db_pool.fetchone(
            """
            SELECT policy_document_json
            FROM mcp_permission_profiles
            WHERE id = ? AND owner_scope_type = 'user' AND owner_scope_id = ?
              AND is_active = TRUE AND path_scope_object_id IS NULL
            """,
            (profile_id, owner_user_id),
        )
        return _parse_workspace_tool_profile_document(row["policy_document_json"]) if row else None

    async def get_workspace_tool_profile_snapshot(
        self,
        profile_id: int,
        *,
        owner_user_id: int,
    ) -> WorkspaceToolProfileSnapshot | None:
        """Read policy and revision evidence for a caller with verified owner scope."""
        # fetchone() can bootstrap the database if the caller has not initialized the pool.
        if not getattr(self.db_pool, "_initialized", False):
            return None
        if not (_valid_workspace_profile_id(profile_id) and _valid_workspace_profile_id(owner_user_id)):
            return None
        is_postgres = getattr(self.db_pool, "pool", None) is not None
        if is_postgres:
            query = """
            SELECT policy_document_json, eligibility_epoch, review_revision
            FROM public.mcp_permission_profiles
            WHERE id = ? AND owner_scope_type = 'user' AND owner_scope_id = ?
              AND is_active = TRUE AND path_scope_object_id IS NULL
              AND pg_catalog.to_regclass('mcp_permission_profiles')::pg_catalog.oid
                  OPERATOR(pg_catalog.=) pg_catalog.to_regclass('public.mcp_permission_profiles')::pg_catalog.oid
              AND EXISTS (
                  SELECT 1 FROM pg_catalog.pg_trigger
                  WHERE tgrelid = 'public.mcp_permission_profiles'::pg_catalog.regclass
                    AND tgname = 'mcp_permission_profiles_revision_guard'
                    AND tgenabled IN ('O', 'A')
              )
            """
        else:
            query = """
            SELECT policy_document_json, eligibility_epoch, review_revision
            FROM mcp_permission_profiles
            WHERE id = ? AND owner_scope_type = 'user' AND owner_scope_id = ?
              AND is_active = TRUE AND path_scope_object_id IS NULL
              AND 2 = (
                  SELECT count(*) FROM sqlite_master
                  WHERE type = 'trigger' AND tbl_name = 'mcp_permission_profiles'
                    AND name IN ('mcp_permission_profiles_revision_insert', 'mcp_permission_profiles_revision_update')
              )
            """
        try:
            params = (profile_id, owner_user_id)
            row: dict[str, Any] | sqlite3.Row | None
            if is_postgres or isinstance(self.db_pool, _WorkspaceHubReadPool):
                row = await self.db_pool.fetchone(query, params)
            else:
                uri = _workspace_profile_readonly_sqlite_uri(self.db_pool)
                if uri is None:
                    return None
                async with aiosqlite.connect(uri, uri=True) as conn:
                    conn.row_factory = aiosqlite.Row
                    async with conn.execute(query, params) as cursor:
                        row = await cursor.fetchone()
        except (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError):
            return None
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_CANTOPEN or str(exc).startswith(
                ("no such table:", "no such column:")
            ):
                return None
            raise
        if row is None or not _valid_workspace_profile_tokens(row["eligibility_epoch"], row["review_revision"]):
            return None
        document = _parse_workspace_tool_profile_document(row["policy_document_json"])
        if document is None:
            return None
        return WorkspaceToolProfileSnapshot(
            revision=WorkspaceToolProfileRevision(
                profile_id=profile_id,
                owner_user_id=owner_user_id,
                eligibility_epoch=row["eligibility_epoch"],
                review_revision=row["review_revision"],
            ),
            policy_document=document,
        )

    async def is_workspace_tool_profile_revision_current(
        self,
        revision: WorkspaceToolProfileRevision | None,
        *,
        owner_user_id: int,
    ) -> bool:
        """Compare both tokens against a fresh strict read, without granting authority."""
        if (
            not isinstance(revision, WorkspaceToolProfileRevision)
            or not _valid_workspace_profile_id(owner_user_id)
            or not _valid_workspace_profile_id(revision.owner_user_id)
            or revision.owner_user_id != owner_user_id
            or not _valid_workspace_profile_tokens(revision.eligibility_epoch, revision.review_revision)
        ):
            return False
        current = await self.get_workspace_tool_profile_snapshot(revision.profile_id, owner_user_id=owner_user_id)
        return current is not None and current.revision == revision

    async def list_permission_profiles(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, mode, path_scope_object_id,
                   policy_document_json, is_active, is_immutable,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_permission_profiles
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY name, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_permission_profile_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_permission_profile(
        self,
        profile_id: int,
        *,
        name: str | object = _UNSET,
        description: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        mode: str | object = _UNSET,
        path_scope_object_id: int | None | object = _UNSET,
        policy_document: dict[str, Any] | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_permission_profile(profile_id, conn=conn)
        if not existing:
            return None

        next_name = str(existing["name"]) if name is _UNSET else str(name).strip()
        next_description = existing.get("description") if description is _UNSET else description
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_mode = _normalize_profile_mode(mode) if mode is not _UNSET else str(existing["mode"])
        next_path_scope_object_id = (
            existing.get("path_scope_object_id")
            if path_scope_object_id is _UNSET
            else path_scope_object_id
        )
        next_policy_document = (
            dict(existing.get("policy_document") or {})
            if policy_document is _UNSET
            else dict(policy_document or {})
        )
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        params = (
            next_name,
            next_description,
            next_scope,
            next_scope_id,
            next_mode,
            next_path_scope_object_id,
            json.dumps(next_policy_document or {}),
            active_value,
            actor_id,
            ts,
            int(profile_id),
        )
        query = """
            UPDATE mcp_permission_profiles
            SET name = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                mode = ?,
                path_scope_object_id = ?,
                policy_document_json = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_permission_profile(profile_id, conn=conn)

    async def delete_permission_profile(self, profile_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_permission_profiles WHERE id = ?",
            (int(profile_id),),
        )
        return self._command_touched_rows(cursor)

    async def create_path_scope_object(
        self,
        *,
        name: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        path_scope_document: dict[str, Any],
        actor_id: int | None,
        description: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        inserted_id = await self._insert_id(
            """
            INSERT INTO mcp_path_scope_objects (
                name, description, owner_scope_type, owner_scope_id, path_scope_document_json, is_active,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name.strip(),
                description,
                scope_type,
                owner_scope_id,
                json.dumps(path_scope_document or {}),
                active_value,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        if inserted_id is None:
            return {}
        return await self.get_path_scope_object(inserted_id) or {}

    async def get_path_scope_object(self, path_scope_object_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, path_scope_document_json, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_path_scope_objects
            WHERE id = ?
            """,
            (int(path_scope_object_id),),
        )
        return self._normalize_path_scope_object_row(self._row_to_dict(row) if row else None)

    async def list_path_scope_objects(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, path_scope_document_json, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_path_scope_objects
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY name, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_path_scope_object_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_path_scope_object(
        self,
        path_scope_object_id: int,
        *,
        name: str | object = _UNSET,
        description: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        path_scope_document: dict[str, Any] | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_path_scope_object(path_scope_object_id)
        if not existing:
            return None

        next_name = str(existing["name"]) if name is _UNSET else str(name).strip()
        next_description = existing.get("description") if description is _UNSET else description
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_path_scope_document = (
            dict(existing.get("path_scope_document") or {})
            if path_scope_document is _UNSET
            else dict(path_scope_document or {})
        )
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        await self.db_pool.execute(
            """
            UPDATE mcp_path_scope_objects
            SET name = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                path_scope_document_json = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                next_name,
                next_description,
                next_scope,
                next_scope_id,
                json.dumps(next_path_scope_document or {}),
                active_value,
                actor_id,
                ts,
                int(path_scope_object_id),
            ),
        )
        return await self.get_path_scope_object(path_scope_object_id)

    async def delete_path_scope_object(self, path_scope_object_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_path_scope_objects WHERE id = ?",
            (int(path_scope_object_id),),
        )
        return self._command_touched_rows(cursor)

    async def create_workspace_set_object(
        self,
        *,
        name: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        actor_id: int | None,
        description: str | None = None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        is_postgres = getattr(self.db_pool, "pool", None) is not None
        ts = now if is_postgres else now.isoformat()
        params = (
            name.strip(), description, scope_type, owner_scope_id,
            is_active if is_postgres else int(is_active), actor_id, actor_id, ts, ts,
        )
        query = """
            INSERT INTO mcp_workspace_set_objects (
                name, description, owner_scope_type, owner_scope_id, is_active,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        inserted_id = await self._insert_id(query, params)
        if inserted_id is None:
            return {}
        return await self.get_workspace_set_object(inserted_id) or {}

    async def get_workspace_set_object(self, workspace_set_object_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_workspace_set_objects
            WHERE id = ?
            """,
            (int(workspace_set_object_id),),
        )
        return self._normalize_workspace_set_object_row(self._row_to_dict(row) if row else None)

    async def list_workspace_set_objects(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_workspace_set_objects
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY name, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_workspace_set_object_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_workspace_set_object(
        self,
        workspace_set_object_id: int,
        *,
        name: str | object = _UNSET,
        description: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_workspace_set_object(workspace_set_object_id)
        if not existing:
            return None

        next_name = str(existing["name"]) if name is _UNSET else str(name).strip()
        next_description = existing.get("description") if description is _UNSET else description
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        await self.db_pool.execute(
            """
            UPDATE mcp_workspace_set_objects
            SET name = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                next_name,
                next_description,
                next_scope,
                next_scope_id,
                active_value,
                actor_id,
                ts,
                int(workspace_set_object_id),
            ),
        )
        return await self.get_workspace_set_object(workspace_set_object_id)

    async def delete_workspace_set_object(self, workspace_set_object_id: int) -> bool:
        result = await self.db_pool.execute(
            "DELETE FROM mcp_workspace_set_objects WHERE id = ?",
            (int(workspace_set_object_id),),
        )
        return self._command_touched_rows(result)

    async def create_shared_workspace_entry(
        self,
        *,
        workspace_id: str,
        display_name: str,
        absolute_root: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        actor_id: int | None,
        is_active: bool = True,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        workspace_value = str(workspace_id or "").strip()
        display_value = str(display_name or "").strip()
        root_value = str(absolute_root or "").strip()
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        inserted_id = await self._insert_id(
            """
            INSERT INTO mcp_shared_workspaces (
                workspace_id, display_name, absolute_root, owner_scope_type, owner_scope_id, is_active,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                workspace_value,
                display_value,
                root_value,
                scope_type,
                owner_scope_id,
                active_value,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        if inserted_id is None:
            return {}
        return await self.get_shared_workspace_entry(inserted_id) or {}

    async def get_shared_workspace_entry(self, shared_workspace_id: int) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT id, workspace_id, display_name, absolute_root, owner_scope_type, owner_scope_id, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_shared_workspaces
            WHERE id = ?
            """,
            (int(shared_workspace_id),),
        )
        return self._normalize_shared_workspace_row(self._row_to_dict(row) if row else None)

    async def list_shared_workspace_entries(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
        workspace_id: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        normalized_workspace_id = str(workspace_id or "").strip() or None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, workspace_id, display_name, absolute_root, owner_scope_type, owner_scope_id, is_active,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_shared_workspaces
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
              AND (CAST(? AS TEXT) IS NULL OR workspace_id = ?)
            ORDER BY owner_scope_type, owner_scope_id, workspace_id, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
                normalized_workspace_id,
                normalized_workspace_id,
            ),
        )
        return [
            self._normalize_shared_workspace_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_shared_workspace_entry(
        self,
        shared_workspace_id: int,
        *,
        workspace_id: str | object = _UNSET,
        display_name: str | object = _UNSET,
        absolute_root: str | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_shared_workspace_entry(shared_workspace_id)
        if not existing:
            return None

        next_workspace_id = (
            str(existing.get("workspace_id") or "")
            if workspace_id is _UNSET
            else str(workspace_id or "").strip()
        )
        next_display_name = (
            str(existing.get("display_name") or "")
            if display_name is _UNSET
            else str(display_name or "").strip()
        )
        next_absolute_root = (
            str(existing.get("absolute_root") or "")
            if absolute_root is _UNSET
            else str(absolute_root or "").strip()
        )
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing.get("owner_scope_type") or "global")
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        await self.db_pool.execute(
            """
            UPDATE mcp_shared_workspaces
            SET workspace_id = ?,
                display_name = ?,
                absolute_root = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                next_workspace_id,
                next_display_name,
                next_absolute_root,
                next_scope,
                next_scope_id,
                active_value,
                actor_id,
                ts,
                int(shared_workspace_id),
            ),
        )
        return await self.get_shared_workspace_entry(shared_workspace_id)

    async def delete_shared_workspace_entry(self, shared_workspace_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_shared_workspaces WHERE id = ?",
            (int(shared_workspace_id),),
        )
        return self._command_touched_rows(cursor)

    async def list_workspace_set_member_ids_by_scope(
        self, *, owner_scope_type: str | None, owner_scope_id: int | None,
    ) -> dict[int, list[str]]:
        """Read ordered member IDs for the same scope as the visible set catalog."""
        scope_type = _normalize_scope_type(owner_scope_type) if owner_scope_type is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT m.workspace_set_object_id, m.workspace_id
            FROM mcp_workspace_set_object_members m
            JOIN mcp_workspace_set_objects s ON s.id = m.workspace_set_object_id
            WHERE (CAST(? AS TEXT) IS NULL OR s.owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR s.owner_scope_id = ?)
            ORDER BY m.workspace_set_object_id, m.workspace_id
            """,
            (scope_type, scope_type, owner_scope_id, owner_scope_id),
        )
        members: dict[int, list[str]] = {}
        for row in rows:
            members.setdefault(int(row["workspace_set_object_id"]), []).append(str(row["workspace_id"]))
        return members

    async def list_workspace_set_members(self, workspace_set_object_id: int) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT workspace_set_object_id, workspace_id, created_by, created_at
            FROM mcp_workspace_set_object_members
            WHERE workspace_set_object_id = ?
            ORDER BY workspace_id
            """,
            (int(workspace_set_object_id),),
        )
        return [
            self._normalize_workspace_set_member_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def add_workspace_set_member(
        self,
        workspace_set_object_id: int,
        *,
        workspace_id: str,
        actor_id: int | None,
    ) -> dict[str, Any]:
        workspace_value = str(workspace_id or "").strip()
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        await self.db_pool.execute(
            """
            INSERT INTO mcp_workspace_set_object_members (
                workspace_set_object_id, workspace_id, created_by, created_at
            ) VALUES (?, ?, ?, ?)
            """,
            (int(workspace_set_object_id), workspace_value, actor_id, ts),
        )
        row = await self.db_pool.fetchone(
            """
            SELECT workspace_set_object_id, workspace_id, created_by, created_at
            FROM mcp_workspace_set_object_members
            WHERE workspace_set_object_id = ?
              AND workspace_id = ?
            """,
            (int(workspace_set_object_id), workspace_value),
        )
        return self._normalize_workspace_set_member_row(self._row_to_dict(row) if row else None) or {}

    async def delete_workspace_set_member(self, workspace_set_object_id: int, workspace_id: str) -> bool:
        result = await self.db_pool.execute(
            """
            DELETE FROM mcp_workspace_set_object_members
            WHERE workspace_set_object_id = ?
              AND workspace_id = ?
            """,
            (int(workspace_set_object_id), str(workspace_id or "").strip()),
        )
        return self._command_touched_rows(result)

    async def create_policy_assignment(
        self,
        *,
        target_type: str,
        target_id: str | None,
        owner_scope_type: str,
        owner_scope_id: int | None,
        profile_id: int | None,
        path_scope_object_id: int | None = None,
        workspace_source_mode: str | None = None,
        workspace_set_object_id: int | None = None,
        inline_policy_document: dict[str, Any],
        approval_policy_id: int | None,
        actor_id: int | None,
        is_active: bool = True,
        is_immutable: bool = False,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        normalized_target_type = _normalize_target_type(target_type)
        normalized_target_id = str(target_id).strip() if target_id is not None else None
        scope_type = _normalize_scope_type(owner_scope_type)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        immutable_value: bool | int = (
            is_immutable if getattr(self.db_pool, "pool", None) is not None else int(is_immutable)
        )
        params = (
            normalized_target_type,
            normalized_target_id,
            scope_type,
            owner_scope_id,
            profile_id,
            path_scope_object_id,
            str(workspace_source_mode or "").strip().lower() or None,
            workspace_set_object_id,
            json.dumps(inline_policy_document or {}),
            approval_policy_id,
            active_value,
            immutable_value,
            actor_id,
            actor_id,
            ts,
            ts,
        )
        query = """
            INSERT INTO mcp_policy_assignments (
                target_type, target_id, owner_scope_type, owner_scope_id, profile_id,
                path_scope_object_id, workspace_source_mode, workspace_set_object_id,
                inline_policy_document_json, approval_policy_id, is_active, is_immutable,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_policy_assignment(inserted_id, conn=conn) or {}

    async def get_policy_assignment(self, assignment_id: int, *, conn: Any | None = None) -> dict[str, Any] | None:
        query = _POLICY_ASSIGNMENT_SELECT + " WHERE a.id = ?"
        row = (
            await self.db_pool.fetchone(query, (int(assignment_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(assignment_id),))
        )
        return self._normalize_policy_assignment_row(self._row_to_dict(row) if row else None)

    async def list_policy_assignments(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
        target_type: str | None = None,
        target_id: str | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        normalized_target_type = (
            _normalize_target_type(target_type)
            if target_type is not None
            else None
        )
        normalized_target_id = str(target_id).strip() if target_id is not None else None
        rows = await self.db_pool.fetchall(
            _POLICY_ASSIGNMENT_SELECT
            + """
            WHERE (CAST(? AS TEXT) IS NULL OR a.owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR a.owner_scope_id = ?)
              AND (CAST(? AS TEXT) IS NULL OR a.target_type = ?)
              AND (CAST(? AS TEXT) IS NULL OR a.target_id = ?)
            ORDER BY a.target_type, a.target_id, a.id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
                normalized_target_type,
                normalized_target_type,
                normalized_target_id,
                normalized_target_id,
            ),
        )
        return [
            self._normalize_policy_assignment_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def list_applicable_policy_assignments(
        self,
        *,
        owner_scopes: list[tuple[str, int | None]],
        targets: list[tuple[str, str | None]],
    ) -> list[dict[str, Any]]:
        """Read active runtime assignments. The resolver orders the combined batches."""
        if not targets:
            return []

        # The resolver supplies at most one target of each type. As in the management
        # list, a missing default ID or global owner ID leaves that ID unconstrained.
        target_filters = []
        target_params: list[str | None] = []
        for target_type, target_id in targets:
            if target_type == "default" and target_id is None:
                target_filters.append("a.target_type = 'default'")
            else:
                target_filters.append("(a.target_type = ? AND a.target_id = ?)")
                target_params.extend((target_type, target_id))

        target_clause = " OR ".join(target_filters)
        assignments = []
        for batch in batched(dict.fromkeys(owner_scopes), _ASSIGNMENT_SCOPE_BATCH_SIZE):
            scope_filters = []
            ids_by_type: dict[str, list[int]] = {}
            for scope_type, scope_id in batch:
                if scope_type == "global" and scope_id is None:
                    scope_filters.append("a.owner_scope_type = 'global'")
                elif scope_id is not None:
                    ids_by_type.setdefault(scope_type, []).append(scope_id)

            params: list[str | int | None] = [*target_params]
            for scope_type, ids in ids_by_type.items():
                placeholders = ", ".join("?" for _ in ids)
                scope_filters.append(f"(a.owner_scope_type = ? AND a.owner_scope_id IN ({placeholders}))")
                params.extend((scope_type, *ids))
            if not scope_filters:
                continue
            scope_clause = " OR ".join(scope_filters)
            # Compare against FALSE instead of testing truthiness. SQLite coerces
            # text like "yes" to zero in a boolean expression. Let _to_bool decide.
            rows = await self.db_pool.fetchall(
                _POLICY_ASSIGNMENT_SELECT + f" WHERE a.is_active <> FALSE AND ({target_clause}) AND ({scope_clause})",
                tuple(params),
            )
            for row in rows:
                assignment = self._normalize_policy_assignment_row(self._row_to_dict(row))
                if assignment and assignment["is_active"]:
                    assignments.append(assignment)
        return assignments

    async def update_policy_assignment(
        self,
        assignment_id: int,
        *,
        target_type: str | object = _UNSET,
        target_id: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        profile_id: int | None | object = _UNSET,
        path_scope_object_id: int | None | object = _UNSET,
        workspace_source_mode: str | None | object = _UNSET,
        workspace_set_object_id: int | None | object = _UNSET,
        inline_policy_document: dict[str, Any] | None | object = _UNSET,
        approval_policy_id: int | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_policy_assignment(assignment_id, conn=conn)
        if not existing:
            return None

        next_target_type = (
            _normalize_target_type(target_type)
            if target_type is not _UNSET
            else str(existing["target_type"])
        )
        if target_id is _UNSET:
            next_target_id = existing.get("target_id")
        elif target_id is None:
            next_target_id = None
        else:
            next_target_id = str(target_id).strip()
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_profile_id = existing.get("profile_id") if profile_id is _UNSET else profile_id
        next_path_scope_object_id = (
            existing.get("path_scope_object_id")
            if path_scope_object_id is _UNSET
            else path_scope_object_id
        )
        next_workspace_source_mode = (
            existing.get("workspace_source_mode")
            if workspace_source_mode is _UNSET
            else (str(workspace_source_mode or "").strip().lower() or None)
        )
        next_workspace_set_object_id = (
            existing.get("workspace_set_object_id")
            if workspace_set_object_id is _UNSET
            else workspace_set_object_id
        )
        next_inline_policy_document = (
            dict(existing.get("inline_policy_document") or {})
            if inline_policy_document is _UNSET
            else dict(inline_policy_document or {})
        )
        next_approval_policy_id = (
            existing.get("approval_policy_id")
            if approval_policy_id is _UNSET
            else approval_policy_id
        )
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        params = (
            next_target_type,
            next_target_id,
            next_scope,
            next_scope_id,
            next_profile_id,
            next_path_scope_object_id,
            next_workspace_source_mode,
            next_workspace_set_object_id,
            json.dumps(next_inline_policy_document or {}),
            next_approval_policy_id,
            active_value,
            actor_id,
            ts,
            int(assignment_id),
        )
        query = """
            UPDATE mcp_policy_assignments
            SET target_type = ?,
                target_id = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                profile_id = ?,
                path_scope_object_id = ?,
                workspace_source_mode = ?,
                workspace_set_object_id = ?,
                inline_policy_document_json = ?,
                approval_policy_id = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_policy_assignment(assignment_id, conn=conn)

    async def delete_policy_assignment(self, assignment_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_policy_assignments WHERE id = ?",
            (int(assignment_id),),
        )
        return self._command_touched_rows(cursor)

    async def list_policy_assignment_workspaces(self, assignment_id: int) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT assignment_id, workspace_id, created_by, created_at
            FROM mcp_policy_assignment_workspaces
            WHERE assignment_id = ?
            ORDER BY workspace_id
            """,
            (int(assignment_id),),
        )
        return [
            self._normalize_policy_assignment_workspace_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def add_policy_assignment_workspace(
        self,
        assignment_id: int,
        *,
        workspace_id: str,
        actor_id: int | None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        workspace_value = str(workspace_id or "").strip()
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        params = (int(assignment_id), workspace_value, actor_id, ts)
        query = """
            INSERT INTO mcp_policy_assignment_workspaces (
                assignment_id, workspace_id, created_by, created_at
            ) VALUES (?, ?, ?, ?)
            """
        if conn is None:
            await self.db_pool.execute(query, params)
            row = await self.db_pool.fetchone(
                """
                SELECT assignment_id, workspace_id, created_by, created_at
                FROM mcp_policy_assignment_workspaces
                WHERE assignment_id = ?
                  AND workspace_id = ?
                """,
                (int(assignment_id), workspace_value),
            )
        else:
            await self._conn_execute(conn, query, params)
            row = await self._conn_fetchone(
                conn,
                """
                SELECT assignment_id, workspace_id, created_by, created_at
                FROM mcp_policy_assignment_workspaces
                WHERE assignment_id = ?
                  AND workspace_id = ?
                """,
                (int(assignment_id), workspace_value),
            )
        return self._normalize_policy_assignment_workspace_row(self._row_to_dict(row) if row else None) or {}

    async def delete_policy_assignment_workspace(self, assignment_id: int, workspace_id: str) -> bool:
        cursor = await self.db_pool.execute(
            """
            DELETE FROM mcp_policy_assignment_workspaces
            WHERE assignment_id = ?
              AND workspace_id = ?
            """,
            (int(assignment_id), str(workspace_id or "").strip()),
        )
        return self._command_touched_rows(cursor)

    async def get_policy_override_by_assignment(
        self,
        assignment_id: int,
        *,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        query = """
            SELECT id, assignment_id, override_document_json, is_active, broadens_access,
                   grant_authority_snapshot_json, created_by, updated_by, created_at, updated_at
            FROM mcp_policy_overrides
            WHERE assignment_id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(assignment_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(assignment_id),))
        )
        return self._normalize_policy_override_row(self._row_to_dict(row) if row else None)

    async def upsert_policy_override(
        self,
        assignment_id: int,
        *,
        override_policy_document: dict[str, Any],
        broadens_access: bool,
        grant_authority_snapshot: dict[str, Any],
        actor_id: int | None,
        is_active: bool = True,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        assignment = await self.get_policy_assignment(int(assignment_id), conn=conn)
        if assignment is None:
            return None

        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        broadens_value: bool | int = (
            broadens_access if getattr(self.db_pool, "pool", None) is not None else int(broadens_access)
        )

        params = (
            int(assignment_id),
            json.dumps(override_policy_document or {}),
            active_value,
            broadens_value,
            json.dumps(grant_authority_snapshot or {}),
            actor_id,
            actor_id,
            ts,
            ts,
        )
        query = """
            INSERT INTO mcp_policy_overrides (
                assignment_id, override_document_json, is_active, broadens_access,
                grant_authority_snapshot_json, created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(assignment_id) DO UPDATE SET
                override_document_json = excluded.override_document_json,
                is_active = excluded.is_active,
                broadens_access = excluded.broadens_access,
                grant_authority_snapshot_json = excluded.grant_authority_snapshot_json,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_policy_override_by_assignment(int(assignment_id), conn=conn)

    async def rebind_policy_override_assignment(
        self,
        *,
        old_assignment_id: int,
        new_assignment_id: int,
        actor_id: int | None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_policy_override_by_assignment(old_assignment_id, conn=conn)
        if existing is None:
            return None
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        params = (int(new_assignment_id), actor_id, ts, int(old_assignment_id))
        query = """
            UPDATE mcp_policy_overrides
            SET assignment_id = ?,
                updated_by = ?,
                updated_at = ?
            WHERE assignment_id = ?
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_policy_override_by_assignment(int(new_assignment_id), conn=conn)

    async def rebind_policy_assignment_workspaces(
        self,
        *,
        old_assignment_id: int,
        new_assignment_id: int,
        conn: Any | None = None,
    ) -> bool:
        params = (int(new_assignment_id), int(old_assignment_id))
        query = """
            UPDATE mcp_policy_assignment_workspaces
            SET assignment_id = ?
            WHERE assignment_id = ?
            """
        result = (
            await self.db_pool.execute(query, params)
            if conn is None
            else await self._conn_execute(conn, query, params)
        )
        return self._command_touched_rows(result)

    async def delete_policy_override_by_assignment(self, assignment_id: int) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_policy_overrides WHERE assignment_id = ?",
            (int(assignment_id),),
        )
        return self._command_touched_rows(cursor)

    async def create_approval_policy(
        self,
        *,
        name: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        mode: str,
        rules: dict[str, Any],
        actor_id: int | None,
        description: str | None = None,
        is_active: bool = True,
        is_immutable: bool = False,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        approval_mode = _normalize_approval_mode(mode)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = is_active if getattr(self.db_pool, "pool", None) is not None else int(is_active)
        immutable_value: bool | int = (
            is_immutable if getattr(self.db_pool, "pool", None) is not None else int(is_immutable)
        )
        params = (
            name.strip(),
            description,
            scope_type,
            owner_scope_id,
            approval_mode,
            json.dumps(rules or {}),
            active_value,
            immutable_value,
            actor_id,
            actor_id,
            ts,
            ts,
        )
        query = """
            INSERT INTO mcp_approval_policies (
                name, description, owner_scope_type, owner_scope_id, mode, rules_json, is_active,
                is_immutable, created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        inserted_id = await self._insert_id(query, params, conn=conn)
        if inserted_id is None:
            return {}
        return await self.get_approval_policy(inserted_id, conn=conn) or {}

    async def get_approval_policy(self, approval_policy_id: int, *, conn: Any | None = None) -> dict[str, Any] | None:
        query = """
            SELECT id, name, description, owner_scope_type, owner_scope_id, mode, rules_json, is_active,
                   is_immutable,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_approval_policies
            WHERE id = ?
            """
        row = (
            await self.db_pool.fetchone(query, (int(approval_policy_id),))
            if conn is None
            else await self._conn_fetchone(conn, query, (int(approval_policy_id),))
        )
        return self._normalize_approval_policy_row(self._row_to_dict(row) if row else None)

    async def list_approval_policies(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = int(owner_scope_id) if owner_scope_id is not None else None
        rows = await self.db_pool.fetchall(
            """
            SELECT id, name, description, owner_scope_type, owner_scope_id, mode, rules_json, is_active,
                   is_immutable,
                   created_by, updated_by, created_at, updated_at
            FROM mcp_approval_policies
            WHERE (CAST(? AS TEXT) IS NULL OR owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR owner_scope_id = ?)
            ORDER BY name, id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_approval_policy_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_approval_policy(
        self,
        approval_policy_id: int,
        *,
        name: str | object = _UNSET,
        description: str | None | object = _UNSET,
        owner_scope_type: str | object = _UNSET,
        owner_scope_id: int | None | object = _UNSET,
        mode: str | object = _UNSET,
        rules: dict[str, Any] | None | object = _UNSET,
        is_active: bool | object = _UNSET,
        actor_id: int | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_approval_policy(approval_policy_id, conn=conn)
        if not existing:
            return None

        next_name = str(existing["name"]) if name is _UNSET else str(name).strip()
        next_description = existing.get("description") if description is _UNSET else description
        next_scope = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not _UNSET
            else str(existing["owner_scope_type"])
        )
        next_scope_id = existing.get("owner_scope_id") if owner_scope_id is _UNSET else owner_scope_id
        next_mode = (
            _normalize_approval_mode(mode)
            if mode is not _UNSET
            else str(existing["mode"])
        )
        next_rules = (
            dict(existing.get("rules") or {})
            if rules is _UNSET
            else dict(rules or {})
        )
        next_active = _to_bool(existing.get("is_active")) if is_active is _UNSET else _to_bool(is_active)
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        active_value: bool | int = next_active if getattr(self.db_pool, "pool", None) is not None else int(next_active)

        params = (
            next_name,
            next_description,
            next_scope,
            next_scope_id,
            next_mode,
            json.dumps(next_rules or {}),
            active_value,
            actor_id,
            ts,
            int(approval_policy_id),
        )
        query = """
            UPDATE mcp_approval_policies
            SET name = ?,
                description = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                mode = ?,
                rules_json = ?,
                is_active = ?,
                updated_by = ?,
                updated_at = ?
            WHERE id = ?
            """
        if conn is None:
            await self.db_pool.execute(query, params)
        else:
            await self._conn_execute(conn, query, params)
        return await self.get_approval_policy(approval_policy_id, conn=conn)

    async def delete_approval_policy(self, approval_policy_id: int) -> bool:
        """Expire grants before ON DELETE SET NULL erases their policy identity."""
        params = (int(approval_policy_id),)
        now = datetime.now(timezone.utc)
        async with self.db_pool.transaction() as conn:
            if getattr(self.db_pool, "pool", None) is not None:
                # Block concurrent FK inserts until the policy has been removed.
                await self._conn_fetchone(
                    conn, "SELECT id FROM mcp_approval_policies WHERE id = ? FOR UPDATE", params,
                )
                expiry: datetime | str = now
                unexpired = "expires_at > ?"
            else:
                await conn.enable_utc_timestamp_comparison()
                expiry = now.isoformat(timespec="microseconds")
                unexpired = _SQLITE_APPROVAL_UNEXPIRED
            await self._conn_execute(
                conn,
                """
                UPDATE mcp_approval_decisions SET expires_at = ?
                WHERE approval_policy_id = ? AND consumed_at IS NULL
                  AND (expires_at IS NULL OR {unexpired})
                """.replace("{unexpired}", unexpired),
                (expiry, *params, expiry),
            )
            deleted = await self._conn_execute(conn, "DELETE FROM mcp_approval_policies WHERE id = ?", params)
            return self._command_touched_rows(deleted)

    async def create_approval_decision(
        self,
        *,
        approval_policy_id: int | None,
        context_key: str,
        conversation_id: str | None,
        tool_name: str,
        scope_key: str,
        decision: str,
        consume_on_match: bool = False,
        expires_at: datetime | str | None = None,
        actor_id: int | None = None,
    ) -> dict[str, Any]:
        normalized_decision = str(decision or "").strip().lower()
        if normalized_decision not in {"approved", "denied"}:
            raise ValueError(f"Invalid approval decision: {decision}")
        normalized_expires_at = expires_at
        if isinstance(expires_at, datetime) and getattr(self.db_pool, "pool", None) is None:
            normalized_expires_at = expires_at.isoformat()
        consume_value: bool | int = (
            bool(consume_on_match)
            if getattr(self.db_pool, "pool", None) is not None
            else int(bool(consume_on_match))
        )
        now = datetime.now(timezone.utc)
        created_at = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        params = (
            approval_policy_id,
            str(context_key).strip(),
            str(conversation_id).strip() if conversation_id is not None else None,
            str(tool_name).strip(),
            str(scope_key).strip(),
            normalized_decision,
            consume_value,
            normalized_expires_at,
            None,
            actor_id,
            created_at,
        )
        query = """
            INSERT INTO mcp_approval_decisions (
                approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                decision, consume_on_match, expires_at, consumed_at, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        if getattr(self.db_pool, "pool", None) is not None:
            row = await self.db_pool.fetchone(
                f"""{query}
                RETURNING id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                          decision, consume_on_match, expires_at, consumed_at, created_by, created_at
                """,
                params,
            )
        else:
            # SQLite versions without RETURNING still expose this INSERT's primary key.
            async with self.db_pool.transaction() as conn:
                inserted_id = await self._insert_id(query, params, conn=conn)
                row = await self._conn_fetchone(
                    conn,
                    """
                    SELECT id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                           decision, consume_on_match, expires_at, consumed_at, created_by, created_at
                    FROM mcp_approval_decisions
                    WHERE id = ?
                    """,
                    (inserted_id,),
                )
        return self._normalize_approval_decision_row(row) or {}

    async def find_active_approval_decision(
        self,
        *,
        approval_policy_id: int | None,
        context_key: str,
        conversation_id: str | None,
        tool_name: str,
        scope_key: str,
        decision: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Read the latest eligible decision without claiming a one-shot approval."""
        current = now or datetime.now(timezone.utc)
        conversation = str(conversation_id).strip() if conversation_id is not None else None
        outcome = str(decision).strip().lower() if decision is not None else None
        query = """
            SELECT id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                   decision, consume_on_match, expires_at, consumed_at, created_by, created_at
            FROM mcp_approval_decisions
            WHERE ((CAST(? AS INTEGER) IS NULL AND approval_policy_id IS NULL) OR approval_policy_id = ?)
              AND context_key = ?
              AND (
                (CAST(? AS TEXT) IS NULL AND conversation_id IS NULL)
                OR conversation_id = ?
              )
              AND tool_name = ?
              AND scope_key = ?
              AND (CAST(? AS TEXT) IS NULL OR decision = ?)
              AND consumed_at IS NULL
              AND (expires_at IS NULL OR {unexpired})
            ORDER BY id DESC
            LIMIT 1
        """
        cutoff: datetime | str = current
        unexpired = "expires_at > ?"
        async with self.db_pool.acquire() as conn:
            if getattr(self.db_pool, "pool", None) is None:
                await conn.enable_utc_timestamp_comparison()
                unexpired = _SQLITE_APPROVAL_UNEXPIRED
                cutoff = current.astimezone(timezone.utc).isoformat(timespec="microseconds")
            row = await self._conn_fetchone(
                conn,
                query.replace("{unexpired}", unexpired),
                (
                    approval_policy_id, approval_policy_id, str(context_key).strip(),
                    conversation, conversation, str(tool_name).strip(), str(scope_key).strip(),
                    outcome, outcome, cutoff,
                ),
            )
        return self._normalize_approval_decision_row(row)

    async def consume_active_approval_decision(
        self,
        *,
        approval_policy_id: int | None,
        context_key: str,
        conversation_id: str | None,
        tool_name: str,
        scope_key: str,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        consume_time = now or datetime.now(timezone.utc)
        conversation_value = str(conversation_id).strip() if conversation_id is not None else None
        if getattr(self.db_pool, "pool", None) is not None:
            async with self.db_pool.transaction() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                           decision, consume_on_match, expires_at, consumed_at, created_by, created_at
                    FROM mcp_approval_decisions
                    WHERE approval_policy_id IS NOT DISTINCT FROM $1::INTEGER
                      AND context_key = $2
                      AND (
                        ($3::TEXT IS NULL AND conversation_id IS NULL)
                        OR conversation_id = $3
                      )
                      AND tool_name = $4
                      AND scope_key = $5
                      AND decision = 'approved'
                      AND consume_on_match = TRUE
                      AND consumed_at IS NULL
                      AND (expires_at IS NULL OR expires_at > $6)
                    ORDER BY id DESC
                    LIMIT 1
                    FOR UPDATE
                    """,
                    approval_policy_id,
                    str(context_key).strip(),
                    conversation_value,
                    str(tool_name).strip(),
                    str(scope_key).strip(),
                    consume_time,
                )
                if not row:
                    return None

                result = await conn.execute(
                    """
                    UPDATE mcp_approval_decisions
                    SET consumed_at = $1
                    WHERE id = $2
                      AND decision = 'approved'
                      AND consume_on_match = TRUE
                      AND consumed_at IS NULL
                    """,
                    consume_time,
                    int(row["id"]),
                )
                if not self._command_touched_rows(result):
                    return None

                item = self._normalize_approval_decision_row(self._row_to_dict(row)) or {}
                item["consumed_at"] = consume_time
                return item

        async with self.db_pool.transaction() as conn:
            await conn.enable_utc_timestamp_comparison()
            query = """
                SELECT id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                       decision, consume_on_match, expires_at, consumed_at, created_by, created_at
                FROM mcp_approval_decisions
                WHERE ((CAST(? AS INTEGER) IS NULL AND approval_policy_id IS NULL) OR approval_policy_id = ?)
                  AND context_key = ?
                  AND (
                    (CAST(? AS TEXT) IS NULL AND conversation_id IS NULL)
                    OR conversation_id = ?
                  )
                  AND tool_name = ?
                  AND scope_key = ?
                  AND decision = 'approved'
                  AND consume_on_match = 1
                  AND consumed_at IS NULL
                  AND (expires_at IS NULL OR {unexpired})
                ORDER BY id DESC
                LIMIT 1
            """
            cursor = await conn.execute(
                query.replace("{unexpired}", _SQLITE_APPROVAL_UNEXPIRED),
                (
                    approval_policy_id,
                    approval_policy_id,
                    str(context_key).strip(),
                    conversation_value,
                    conversation_value,
                    str(tool_name).strip(),
                    str(scope_key).strip(),
                    consume_time.astimezone(timezone.utc).isoformat(timespec="microseconds"),
                ),
            )
            row = await cursor.fetchone()
            if not row:
                return None

            update_cursor = await conn.execute(
                """
                UPDATE mcp_approval_decisions
                SET consumed_at = ?
                WHERE id = ?
                  AND decision = 'approved'
                  AND consume_on_match = 1
                  AND consumed_at IS NULL
                """,
                (
                    consume_time.isoformat(),
                    int(row["id"]),
                ),
            )
            if not self._command_touched_rows(update_cursor):
                return None

            item = self._normalize_approval_decision_row(self._row_to_dict(row)) or {}
            item["consumed_at"] = consume_time.isoformat()
            return item

    async def expire_approval_decision(
        self,
        approval_decision_id: int,
        *,
        expires_at: datetime | str,
    ) -> dict[str, Any] | None:
        normalized_expires_at = expires_at
        if isinstance(expires_at, datetime) and getattr(self.db_pool, "pool", None) is None:
            normalized_expires_at = expires_at.isoformat()
        await self.db_pool.execute(
            """
            UPDATE mcp_approval_decisions
            SET expires_at = ?
            WHERE id = ?
            """,
            (
                normalized_expires_at,
                int(approval_decision_id),
            ),
        )
        row = await self.db_pool.fetchone(
            """
            SELECT id, approval_policy_id, context_key, conversation_id, tool_name, scope_key,
                   decision, consume_on_match, expires_at, consumed_at, created_by, created_at
            FROM mcp_approval_decisions
            WHERE id = ?
            """,
            (int(approval_decision_id),),
        )
        return self._normalize_approval_decision_row(self._row_to_dict(row) if row else None)

    async def upsert_external_server(
        self,
        *,
        server_id: str,
        name: str,
        transport: str,
        config_json: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        enabled: bool,
        server_source: str = "managed",
        legacy_source_ref: str | None = None,
        superseded_by_server_id: str | None = None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        scope_type = _normalize_scope_type(owner_scope_type)
        source_value = str(server_source or "managed").strip().lower() or "managed"
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        enabled_value: bool | int = enabled if getattr(self.db_pool, "pool", None) is not None else int(enabled)
        await self.db_pool.execute(
            """
            INSERT INTO mcp_external_servers (
                id, name, enabled, owner_scope_type, owner_scope_id, transport, config_json,
                server_source, legacy_source_ref, superseded_by_server_id,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                enabled = excluded.enabled,
                owner_scope_type = excluded.owner_scope_type,
                owner_scope_id = excluded.owner_scope_id,
                transport = excluded.transport,
                config_json = excluded.config_json,
                server_source = excluded.server_source,
                legacy_source_ref = excluded.legacy_source_ref,
                superseded_by_server_id = excluded.superseded_by_server_id,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at,
                last_error_category = CASE WHEN
                    COALESCE(mcp_external_servers.enabled, FALSE) <> excluded.enabled OR
                    mcp_external_servers.transport <> excluded.transport OR
                    mcp_external_servers.config_json <> excluded.config_json OR
                    mcp_external_servers.server_source <> excluded.server_source OR
                    COALESCE(mcp_external_servers.superseded_by_server_id, '') <>
                        COALESCE(excluded.superseded_by_server_id, '')
                    THEN 'config_changed' ELSE mcp_external_servers.last_error_category END
            """,
            (
                server_id.strip(),
                name.strip(),
                enabled_value,
                scope_type,
                owner_scope_id,
                transport.strip(),
                config_json,
                source_value,
                str(legacy_source_ref).strip() if legacy_source_ref is not None else None,
                str(superseded_by_server_id).strip() if superseded_by_server_id is not None else None,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        row = await self.get_external_server(server_id)
        return row or {}

    async def update_external_server(
        self,
        server_id: str,
        *,
        name: str,
        transport: str,
        config_json: str,
        owner_scope_type: str,
        owner_scope_id: int | None,
        enabled: bool,
        server_source: str | object = _UNSET,
        legacy_source_ref: str | None | object = _UNSET,
        superseded_by_server_id: str | None | object = _UNSET,
        actor_id: int | None,
    ) -> dict[str, Any] | None:
        """Update an existing external server row and return the normalized record."""
        scope_type = _normalize_scope_type(owner_scope_type)
        next_source = (
            str(server_source or "managed").strip().lower() or "managed"
            if server_source is not _UNSET
            else None
        )
        next_legacy_source_ref = (
            str(legacy_source_ref).strip() if legacy_source_ref is not _UNSET and legacy_source_ref is not None else None
        )
        next_superseded_by = (
            str(superseded_by_server_id).strip()
            if superseded_by_server_id is not _UNSET and superseded_by_server_id is not None
            else None
        )
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        enabled_value: bool | int = enabled if getattr(self.db_pool, "pool", None) is not None else int(enabled)
        cursor = await self.db_pool.execute(
            """
            UPDATE mcp_external_servers
            SET name = ?,
                enabled = ?,
                owner_scope_type = ?,
                owner_scope_id = ?,
                transport = ?,
                config_json = ?,
                server_source = COALESCE(?, server_source),
                legacy_source_ref = COALESCE(?, legacy_source_ref),
                superseded_by_server_id = COALESCE(?, superseded_by_server_id),
                updated_by = ?,
                updated_at = ?,
                last_error_category = CASE WHEN
                    COALESCE(enabled, FALSE) <> ? OR transport <> ? OR config_json <> ? OR
                    server_source <> COALESCE(?, server_source) OR
                    COALESCE(superseded_by_server_id, '') <> COALESCE(?, superseded_by_server_id, '')
                    THEN 'config_changed' ELSE last_error_category END
            WHERE id = ?
            """,
            (
                name.strip(),
                enabled_value,
                scope_type,
                owner_scope_id,
                transport.strip(),
                config_json,
                next_source,
                next_legacy_source_ref,
                next_superseded_by,
                actor_id,
                ts,
                enabled_value,
                transport.strip(),
                config_json,
                next_source,
                next_superseded_by,
                server_id.strip(),
            ),
        )
        if not self._command_touched_rows(cursor):
            return None
        return await self.get_external_server(server_id)

    async def record_external_server_discovery(
        self, server_id: str, *, expected_updated_at: datetime | str, failed: bool
    ) -> bool:
        """Publish an outcome only for the configuration that was actually refreshed."""
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        result = await self.db_pool.execute(
            """
            UPDATE mcp_external_servers
            SET last_discovery_at = ?,
                last_successful_discovery_at = CASE WHEN ? THEN last_successful_discovery_at ELSE ? END,
                last_error_category = ?
            WHERE id = ? AND updated_at = ?
            """,
            (ts, failed, ts, "discovery_failed" if failed else None, server_id, expected_updated_at),
        )
        if isinstance(result, str):
            return result == "UPDATE 1"
        return getattr(result, "rowcount", 0) == 1

    async def get_external_server(self, server_id: str) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT s.id,
                   s.name,
                   s.enabled,
                   s.owner_scope_type,
                   s.owner_scope_id,
                   s.transport,
                   s.server_source,
                   s.legacy_source_ref,
                   s.superseded_by_server_id,
                   s.config_json,
                   s.created_by,
                   s.updated_by,
                   s.created_at,
                   s.updated_at,
                   s.last_discovery_at,
                   s.last_successful_discovery_at,
                   s.last_error_category,
                   CASE
                     WHEN EXISTS (
                       SELECT 1 FROM mcp_external_server_secrets sec WHERE sec.server_id = s.id
                     ) THEN 1
                     WHEN EXISTS (
                       SELECT 1
                       FROM mcp_external_server_slot_secrets slot_sec
                       JOIN mcp_external_server_credential_slots slot ON slot.id = slot_sec.slot_id
                       WHERE slot.server_id = s.id
                     ) THEN 1
                     ELSE 0
                   END AS secret_configured,
                   (
                       SELECT COUNT(*)
                       FROM mcp_credential_bindings b
                       WHERE b.external_server_id = s.id
                   ) AS binding_count,
                   COALESCE(
                       (
                           SELECT sec.key_hint
                           FROM mcp_external_server_secrets sec
                           WHERE sec.server_id = s.id
                           LIMIT 1
                       ),
                       (
                           SELECT slot_sec.key_hint
                           FROM mcp_external_server_slot_secrets slot_sec
                           JOIN mcp_external_server_credential_slots slot ON slot.id = slot_sec.slot_id
                           WHERE slot.server_id = s.id
                           LIMIT 1
                       )
                   ) AS key_hint
            FROM mcp_external_servers s
            WHERE s.id = ?
            """,
            (server_id.strip(),),
        )
        return self._normalize_external_row(self._row_to_dict(row) if row else None)

    async def list_external_servers(
        self,
        *,
        owner_scope_type: str | None = None,
        owner_scope_id: int | None = None,
    ) -> list[dict[str, Any]]:
        normalized_scope_type = (
            _normalize_scope_type(owner_scope_type)
            if owner_scope_type is not None
            else None
        )
        normalized_scope_id = (
            int(owner_scope_id) if owner_scope_id is not None else None
        )
        rows = await self.db_pool.fetchall(
            """
            SELECT s.id,
                   s.name,
                   s.enabled,
                   s.owner_scope_type,
                   s.owner_scope_id,
                   s.transport,
                   s.server_source,
                   s.legacy_source_ref,
                   s.superseded_by_server_id,
                   s.config_json,
                   s.created_by,
                   s.updated_by,
                   s.created_at,
                   s.updated_at,
                   s.last_discovery_at,
                   s.last_successful_discovery_at,
                   s.last_error_category,
                   CASE
                     WHEN EXISTS (
                       SELECT 1 FROM mcp_external_server_secrets sec WHERE sec.server_id = s.id
                     ) THEN 1
                     WHEN EXISTS (
                       SELECT 1
                       FROM mcp_external_server_slot_secrets slot_sec
                       JOIN mcp_external_server_credential_slots slot ON slot.id = slot_sec.slot_id
                       WHERE slot.server_id = s.id
                     ) THEN 1
                     ELSE 0
                   END AS secret_configured,
                   (
                       SELECT COUNT(*)
                       FROM mcp_credential_bindings b
                       WHERE b.external_server_id = s.id
                   ) AS binding_count,
                   COALESCE(
                       (
                           SELECT sec.key_hint
                           FROM mcp_external_server_secrets sec
                           WHERE sec.server_id = s.id
                           LIMIT 1
                       ),
                       (
                           SELECT slot_sec.key_hint
                           FROM mcp_external_server_slot_secrets slot_sec
                           JOIN mcp_external_server_credential_slots slot ON slot.id = slot_sec.slot_id
                           WHERE slot.server_id = s.id
                           LIMIT 1
                       )
                   ) AS key_hint
            FROM mcp_external_servers s
            WHERE (CAST(? AS TEXT) IS NULL OR s.owner_scope_type = ?)
              AND (CAST(? AS INTEGER) IS NULL OR s.owner_scope_id = ?)
            ORDER BY s.name, s.id
            """,
            (
                normalized_scope_type,
                normalized_scope_type,
                normalized_scope_id,
                normalized_scope_id,
            ),
        )
        return [
            self._normalize_external_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def delete_external_server(self, server_id: str) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_external_servers WHERE id = ?",
            (server_id.strip(),),
        )
        return self._command_touched_rows(cursor)

    async def upsert_external_secret(
        self,
        server_id: str,
        *,
        encrypted_blob: str,
        key_hint: str | None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        await self.db_pool.execute(
            """
            INSERT INTO mcp_external_server_secrets (
                server_id, encrypted_blob, key_hint, updated_by, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(server_id) DO UPDATE SET
                encrypted_blob = excluded.encrypted_blob,
                key_hint = excluded.key_hint,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (
                server_id.strip(),
                encrypted_blob,
                key_hint,
                actor_id,
                ts,
            ),
        )
        row = await self.get_external_secret(server_id)
        return row or {}

    async def get_external_secret(self, server_id: str) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT server_id, encrypted_blob, key_hint, updated_by, updated_at
            FROM mcp_external_server_secrets
            WHERE server_id = ?
            """,
            (server_id.strip(),),
        )
        return self._row_to_dict(row) if row else None

    async def clear_external_secret(self, server_id: str) -> bool:
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_external_server_secrets WHERE server_id = ?",
            (server_id.strip(),),
        )
        return self._command_touched_rows(cursor)

    async def create_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
        display_name: str,
        secret_kind: str,
        privilege_class: str,
        is_required: bool,
        actor_id: int | None,
    ) -> dict[str, Any]:
        server = await self.get_external_server(server_id)
        if not server:
            raise ValueError(f"Unknown external server: {server_id}")
        normalized_slot_name = _normalize_slot_name(slot_name)
        existing = await self.get_external_server_credential_slot(
            server_id=server_id,
            slot_name=normalized_slot_name,
        )
        if existing is not None:
            raise ValueError(f"External server slot already exists: {server_id}/{normalized_slot_name}")
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        required_value: bool | int = is_required if getattr(self.db_pool, "pool", None) is not None else int(is_required)
        await self.db_pool.execute(
            """
            INSERT INTO mcp_external_server_credential_slots (
                server_id, slot_name, display_name, secret_kind, privilege_class, is_required,
                created_by, updated_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                server_id.strip(),
                normalized_slot_name,
                str(display_name or normalized_slot_name).strip(),
                str(secret_kind or "secret").strip().lower(),
                _normalize_credential_slot_privilege_class(privilege_class),
                required_value,
                actor_id,
                actor_id,
                ts,
                ts,
            ),
        )
        row = await self.get_external_server_credential_slot(
            server_id=server_id,
            slot_name=normalized_slot_name,
        )
        return row or {}

    async def get_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
    ) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT slot.id,
                   slot.server_id,
                   slot.slot_name,
                   slot.display_name,
                   slot.secret_kind,
                   slot.privilege_class,
                   slot.is_required,
                   slot.created_by,
                   slot.updated_by,
                   slot.created_at,
                   slot.updated_at,
                   CASE WHEN slot_sec.slot_id IS NULL THEN 0 ELSE 1 END AS secret_configured,
                   slot_sec.key_hint
            FROM mcp_external_server_credential_slots slot
            LEFT JOIN mcp_external_server_slot_secrets slot_sec ON slot_sec.slot_id = slot.id
            WHERE slot.server_id = ?
              AND slot.slot_name = ?
            """,
            (server_id.strip(), _normalize_slot_name(slot_name)),
        )
        return self._normalize_external_slot_row(self._row_to_dict(row) if row else None)

    async def list_external_server_credential_slots(
        self,
        *,
        server_id: str,
    ) -> list[dict[str, Any]]:
        rows = await self.db_pool.fetchall(
            """
            SELECT slot.id,
                   slot.server_id,
                   slot.slot_name,
                   slot.display_name,
                   slot.secret_kind,
                   slot.privilege_class,
                   slot.is_required,
                   slot.created_by,
                   slot.updated_by,
                   slot.created_at,
                   slot.updated_at,
                   CASE WHEN slot_sec.slot_id IS NULL THEN 0 ELSE 1 END AS secret_configured,
                   slot_sec.key_hint
            FROM mcp_external_server_credential_slots slot
            LEFT JOIN mcp_external_server_slot_secrets slot_sec ON slot_sec.slot_id = slot.id
            WHERE slot.server_id = ?
            ORDER BY slot.slot_name, slot.id
            """,
            (server_id.strip(),),
        )
        return [
            self._normalize_external_slot_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def update_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
        display_name: str | object = _UNSET,
        secret_kind: str | object = _UNSET,
        privilege_class: str | object = _UNSET,
        is_required: bool | object = _UNSET,
        actor_id: int | None,
    ) -> dict[str, Any] | None:
        existing = await self.get_external_server_credential_slot(server_id=server_id, slot_name=slot_name)
        if not existing:
            return None
        next_display_name = (
            str(existing.get("display_name") or existing.get("slot_name"))
            if display_name is _UNSET
            else str(display_name or existing.get("slot_name") or "").strip()
        )
        next_secret_kind = (
            str(existing.get("secret_kind") or "secret")
            if secret_kind is _UNSET
            else str(secret_kind or "secret").strip().lower()
        )
        next_privilege_class = (
            str(existing.get("privilege_class") or "read").strip().lower()
            if privilege_class is _UNSET
            else _normalize_credential_slot_privilege_class(privilege_class)
        )
        next_required = (
            _to_bool(existing.get("is_required"))
            if is_required is _UNSET
            else _to_bool(is_required)
        )
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        required_value: bool | int = next_required if getattr(self.db_pool, "pool", None) is not None else int(next_required)
        cursor = await self.db_pool.execute(
            """
            UPDATE mcp_external_server_credential_slots
            SET display_name = ?,
                secret_kind = ?,
                privilege_class = ?,
                is_required = ?,
                updated_by = ?,
                updated_at = ?
            WHERE server_id = ?
              AND slot_name = ?
            """,
            (
                next_display_name,
                next_secret_kind,
                next_privilege_class,
                required_value,
                actor_id,
                ts,
                server_id.strip(),
                _normalize_slot_name(slot_name),
            ),
        )
        if not self._command_touched_rows(cursor):
            return None
        return await self.get_external_server_credential_slot(server_id=server_id, slot_name=slot_name)

    async def delete_external_server_credential_slot(
        self,
        *,
        server_id: str,
        slot_name: str,
    ) -> bool:
        cursor = await self.db_pool.execute(
            """
            DELETE FROM mcp_external_server_credential_slots
            WHERE server_id = ?
              AND slot_name = ?
            """,
            (server_id.strip(), _normalize_slot_name(slot_name)),
        )
        return self._command_touched_rows(cursor)

    async def get_external_server_default_slot(
        self,
        *,
        server_id: str,
    ) -> dict[str, Any] | None:
        slots = await self.list_external_server_credential_slots(server_id=server_id)
        return select_external_server_default_slot(slots)

    async def upsert_external_server_slot_secret(
        self,
        *,
        server_id: str,
        slot_name: str,
        encrypted_blob: str,
        key_hint: str | None,
        actor_id: int | None,
    ) -> dict[str, Any]:
        slot = await self.get_external_server_credential_slot(server_id=server_id, slot_name=slot_name)
        if not slot:
            raise ValueError(f"Unknown external server slot: {server_id}/{slot_name}")
        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        await self.db_pool.execute(
            """
            INSERT INTO mcp_external_server_slot_secrets (
                slot_id, encrypted_blob, key_hint, updated_by, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(slot_id) DO UPDATE SET
                encrypted_blob = excluded.encrypted_blob,
                key_hint = excluded.key_hint,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (
                int(slot["id"]),
                encrypted_blob,
                key_hint,
                actor_id,
                ts,
            ),
        )
        row = await self.get_external_server_slot_secret(server_id=server_id, slot_name=slot_name)
        return row or {}

    async def get_external_server_slot_secret(
        self,
        *,
        server_id: str,
        slot_name: str,
    ) -> dict[str, Any] | None:
        row = await self.db_pool.fetchone(
            """
            SELECT slot.server_id,
                   slot.slot_name,
                   slot_sec.slot_id,
                   slot_sec.encrypted_blob,
                   slot_sec.key_hint,
                   slot_sec.updated_by,
                   slot_sec.updated_at
            FROM mcp_external_server_credential_slots slot
            JOIN mcp_external_server_slot_secrets slot_sec ON slot_sec.slot_id = slot.id
            WHERE slot.server_id = ?
              AND slot.slot_name = ?
            """,
            (server_id.strip(), _normalize_slot_name(slot_name)),
        )
        out = self._row_to_dict(row) if row else None
        if out is None:
            return None
        out["slot_name"] = _normalize_slot_name(out.get("slot_name"))
        return out

    async def clear_external_server_slot_secret(
        self,
        *,
        server_id: str,
        slot_name: str,
    ) -> bool:
        slot = await self.get_external_server_credential_slot(server_id=server_id, slot_name=slot_name)
        if not slot:
            return False
        cursor = await self.db_pool.execute(
            "DELETE FROM mcp_external_server_slot_secrets WHERE slot_id = ?",
            (int(slot["id"]),),
        )
        return self._command_touched_rows(cursor)

    async def upsert_credential_binding(
        self,
        *,
        binding_target_type: str,
        binding_target_id: str,
        external_server_id: str,
        slot_name: str | None = None,
        credential_ref: str,
        binding_mode: str,
        usage_rules: dict[str, Any],
        actor_id: int | None,
    ) -> dict[str, Any]:
        """Create or update one binding while preserving its original creator."""
        return await self._write_credential_binding(
            binding_target_type=binding_target_type,
            binding_target_id=binding_target_id,
            external_server_id=external_server_id,
            slot_name=slot_name,
            credential_ref=credential_ref,
            binding_mode=binding_mode,
            usage_rules=usage_rules,
            actor_id=actor_id,
            create_only=False,
        )

    async def create_credential_binding(
        self,
        *,
        binding_target_type: str,
        binding_target_id: str,
        external_server_id: str,
        slot_name: str | None = None,
        credential_ref: str,
        binding_mode: str,
        usage_rules: dict[str, Any],
        actor_id: int | None,
    ) -> dict[str, Any]:
        """Create a binding without replacing an existing slot."""
        return await self._write_credential_binding(
            binding_target_type=binding_target_type,
            binding_target_id=binding_target_id,
            external_server_id=external_server_id,
            slot_name=slot_name,
            credential_ref=credential_ref,
            binding_mode=binding_mode,
            usage_rules=usage_rules,
            actor_id=actor_id,
            create_only=True,
        )

    async def _write_credential_binding(
        self,
        *,
        binding_target_type: str,
        binding_target_id: str,
        external_server_id: str,
        slot_name: str | None = None,
        credential_ref: str,
        binding_mode: str,
        usage_rules: dict[str, Any],
        actor_id: int | None,
        create_only: bool,
    ) -> dict[str, Any]:
        """Use the composite key as the arbiter for concurrent creates and replacements."""
        normalized_target_type = _normalize_credential_binding_target_type(binding_target_type)
        normalized_binding_mode = _normalize_credential_binding_mode(binding_mode)
        target_id = str(binding_target_id or "").strip()
        if not target_id:
            raise ValueError("binding_target_id is required")
        if normalized_target_type == "profile" and normalized_binding_mode == "disable":
            raise ValueError("profile bindings may not use disable mode")

        server = await self.get_external_server(external_server_id)
        if not server:
            raise ValueError(f"Unknown external server: {external_server_id}")
        if str(server.get("server_source") or "managed") != "managed":
            raise ValueError("credential bindings require a managed external server")
        if server.get("superseded_by_server_id"):
            raise ValueError("credential bindings cannot target superseded external servers")
        normalized_slot_name = _normalize_slot_name(slot_name, allow_blank=True)
        implicit_credential_ref = _implicit_credential_ref(normalized_slot_name)
        raw_credential_ref = str(credential_ref or "").strip().lower()
        if (
            normalized_binding_mode == "disable"
            and raw_credential_ref not in {"", implicit_credential_ref}
        ):
            raise ValueError("disable bindings may not store explicit credential refs")
        if normalized_slot_name:
            slot = await self.get_external_server_credential_slot(
                server_id=external_server_id,
                slot_name=normalized_slot_name,
            )
            if not slot:
                raise ValueError(f"Unknown external server slot: {external_server_id}/{normalized_slot_name}")

        now = datetime.now(timezone.utc)
        ts = now if getattr(self.db_pool, "pool", None) is not None else now.isoformat()
        usage = dict(usage_rules or {})
        normalized_credential_ref = _normalize_credential_ref(
            credential_ref,
            slot_name=normalized_slot_name,
        )

        query = """
            INSERT INTO mcp_credential_bindings (
                binding_target_type,
                binding_target_id,
                external_server_id,
                slot_name,
                credential_ref,
                binding_mode,
                usage_rules_json,
                created_by,
                updated_by,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(binding_target_type, binding_target_id, external_server_id, slot_name)
        """
        if create_only:
            query += " DO NOTHING"
        else:
            query += """
                DO UPDATE SET
                    credential_ref = excluded.credential_ref,
                    binding_mode = excluded.binding_mode,
                    usage_rules_json = excluded.usage_rules_json,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
            """
        params = (
            normalized_target_type,
            target_id,
            external_server_id.strip(),
            normalized_slot_name,
            normalized_credential_ref,
            normalized_binding_mode,
            json.dumps(usage),
            actor_id,
            actor_id,
            ts,
            ts,
        )
        # Read our own write before releasing the row lock, including on SQLite without RETURNING.
        async with self.db_pool.transaction() as conn:
            result = await self._conn_execute(conn, query, params)
            if self._command_touched_rows(result):
                row = await self._conn_fetchone(
                    conn,
                    """
                    SELECT id,
                           binding_target_type,
                           binding_target_id,
                           external_server_id,
                           slot_name,
                           credential_ref,
                           binding_mode,
                           usage_rules_json,
                           created_by,
                           updated_by,
                           created_at,
                           updated_at
                    FROM mcp_credential_bindings
                    WHERE binding_target_type = ?
                      AND binding_target_id = ?
                      AND external_server_id = ?
                      AND slot_name = ?
                    """,
                    (normalized_target_type, target_id, external_server_id.strip(), normalized_slot_name),
                )
                if not row:
                    raise RuntimeError("Credential binding missing after write")
                return self._normalize_credential_binding_row(row) or {}

        if create_only:
            raise ValueError("credential binding already exists for target, server, and slot")
        raise RuntimeError("Credential binding was not updated")

    async def list_credential_bindings(
        self,
        *,
        binding_target_type: str,
        binding_target_id: str,
    ) -> list[dict[str, Any]]:
        normalized_target_type = _normalize_credential_binding_target_type(binding_target_type)
        target_id = str(binding_target_id or "").strip()
        rows = await self.db_pool.fetchall(
            """
            SELECT id,
                   binding_target_type,
                   binding_target_id,
                   external_server_id,
                   slot_name,
                   credential_ref,
                   binding_mode,
                   usage_rules_json,
                   created_by,
                   updated_by,
                   created_at,
                   updated_at
            FROM mcp_credential_bindings
            WHERE binding_target_type = ?
              AND binding_target_id = ?
            ORDER BY external_server_id, slot_name, id
            """,
            (normalized_target_type, target_id),
        )
        return [
            self._normalize_credential_binding_row(self._row_to_dict(row)) or {}
            for row in rows
        ]

    async def delete_credential_binding(
        self,
        *,
        binding_target_type: str,
        binding_target_id: str,
        external_server_id: str,
        slot_name: str | None = None,
    ) -> bool:
        cursor = await self.db_pool.execute(
            """
            DELETE FROM mcp_credential_bindings
            WHERE binding_target_type = ?
              AND binding_target_id = ?
              AND external_server_id = ?
              AND slot_name = ?
            """,
            (
                _normalize_credential_binding_target_type(binding_target_type),
                str(binding_target_id or "").strip(),
                external_server_id.strip(),
                _normalize_slot_name(slot_name, allow_blank=True),
            ),
        )
        return self._command_touched_rows(cursor)
