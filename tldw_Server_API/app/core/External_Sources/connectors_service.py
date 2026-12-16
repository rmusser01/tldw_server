from __future__ import annotations

import asyncio
import contextlib
import json
import os
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.datetime_utils import _strip_tzinfo
from tldw_Server_API.app.core.DB_Management.Connectors_DB import ensure_connectors_tables
from tldw_Server_API.app.core.DB_Management.Connectors_DB import fetch_owner_source_health
from tldw_Server_API.app.core.External_Sources.gmail import GmailConnector
from tldw_Server_API.app.core.External_Sources.google_drive import GoogleDriveConnector
from tldw_Server_API.app.core.External_Sources.notion import NotionConnector
from tldw_Server_API.app.core.External_Sources.onedrive import OneDriveConnector
from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncAdapter
from tldw_Server_API.app.core.External_Sources.zotero import ZoteroConnector
from tldw_Server_API.app.core.config_sections.auth import load_auth_config
from tldw_Server_API.app.core.exceptions import (
    ConnectorJobConflict,
    ConnectorJobQuotaExceeded,
    ConnectorServiceError,
    ConnectorSourceNotFound,
    TransactionPassthroughError,
)
from tldw_Server_API.app.core.testing import is_production_like_env

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager

_CONNECTORS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    EOFError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)

FILE_SYNC_PROVIDERS = frozenset({"drive", "onedrive"})
REFERENCE_MANAGER_PROVIDERS = frozenset({"zotero"})
_SYNC_STATE_FIELDS = (
    "sync_mode",
    "cursor",
    "cursor_kind",
    "bootstrap_cursor",
    "last_bootstrap_at",
    "last_sync_started_at",
    "last_sync_succeeded_at",
    "last_sync_failed_at",
    "last_error",
    "retry_backoff_count",
    "webhook_status",
    "webhook_subscription_id",
    "webhook_expires_at",
    "webhook_metadata",
    "needs_full_rescan",
    "active_job_id",
    "active_job_started_at",
)
_REFERENCE_ITEM_BINDING_FIELDS = (
    "provider_library_id",
    "collection_key",
    "collection_name",
    "provider_version",
    "provider_updated_at",
    "media_id",
    "dedupe_match_reason",
    "raw_reference_metadata",
)
_EXTERNAL_ITEM_BINDING_FIELDS = (
    "name",
    "mime",
    "size",
    "modified_at",
    "version",
    "hash",
    "media_id",
    "sync_status",
    "current_version_number",
    "remote_parent_id",
    "remote_path",
    "last_seen_at",
    "last_content_sync_at",
    "last_metadata_sync_at",
    "remote_deleted_at",
    "access_revoked_at",
    "provider_metadata",
)
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})


def _utc_now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _naive_utc_timestamp(value: str | datetime | None) -> datetime | None:
    """Parse a connector instant as UTC without tzinfo for native timestamp storage and comparison."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        value = datetime.fromisoformat(value)
    return _strip_tzinfo(value)


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return False


def _row_to_dict(row: Any) -> dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    keys = getattr(row, "keys", None)
    if callable(keys):
        return {key: row[key] for key in row.keys()}
    return dict(row)


def _json_loads(value: Any, default: Any) -> Any:
    """Decode JSON-like connector values, returning default on empty or invalid input."""
    if value in (None, ""):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        return default


def _json_parameter(document: dict[str, Any] | None) -> str | None:
    """Bind JSON text for SQLite and native asyncpg, preserving SQL NULL for optional writes."""
    return json.dumps(document) if document is not None else None


def _json_object(value: Any) -> dict[str, Any]:
    """Read an object-valued column, including legacy NULLs and already-decoded rows."""
    document = _json_loads(value, {})
    return document if isinstance(document, dict) else {}


def _source_row(row: Any) -> dict[str, Any]:
    """Normalize source options on owner, worker and public reads, including positional SQLite rows."""
    if hasattr(row, "keys"):
        source = dict(row)
    else:
        fields = (
            "id",
            "account_id",
            "provider",
            "remote_id",
            "type",
            "path",
            "options",
            "enabled",
            "last_synced_at",
            "user_id",
            "email",
        )
        source = dict(zip(fields, row, strict=False))
    source["options"] = _json_object(source.get("options"))
    source["enabled"] = bool(source["enabled"])
    return source


def _env_truthy(name: str) -> bool:
    """Return whether an environment variable is set to a truthy value."""
    return str(os.getenv(name, "")).strip().lower() in _TRUTHY_ENV_VALUES


def _connector_secret_encryption_required() -> bool:
    """Return whether connector secrets must be encrypted before persistence."""
    auth_mode = str(load_auth_config().mode).strip().lower()
    return (
        _env_truthy("CONNECTORS_REQUIRE_TOKEN_ENCRYPTION")
        or auth_mode == "multi_user"
        or is_production_like_env()
    )


def _raise_required_connector_secret_encryption() -> None:
    """Raise the fail-closed connector encryption error without leaking secrets."""
    logger.warning("Connector secret encryption is required but unavailable")
    raise ConnectorServiceError("Connector secret encryption is required but unavailable")


def _encrypt_connector_secret_payload(payload: dict[str, Any], *, failure_log: str) -> dict[str, Any] | None:
    """Encrypt connector secret payloads or fail closed when policy requires it."""
    try:
        from tldw_Server_API.app.core.Security.crypto import encrypt_json_blob

        envelope = encrypt_json_blob(dict(payload or {}))
        if envelope:
            return envelope
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        if _connector_secret_encryption_required():
            _raise_required_connector_secret_encryption()
        logger.debug(failure_log)
        return None
    if _connector_secret_encryption_required():
        _raise_required_connector_secret_encryption()
    return None


def _provider_metadata_from_tokens(tokens: dict[str, Any] | None) -> dict[str, Any]:
    """Extract non-secret provider metadata fields from an OAuth token payload."""
    metadata: dict[str, Any] = {}
    for key, value in dict(tokens or {}).items():
        if value in (None, ""):
            continue
        if key in {"access_token", "refresh_token", "token_type", "expires_in", "expires_at", "scope", "email"}:
            continue
        metadata[str(key)] = value
    return metadata


def _merge_provider_metadata(target: dict[str, Any], provider_metadata: Any) -> dict[str, Any]:
    metadata = _json_object(provider_metadata)
    target["provider_metadata"] = metadata
    for key, value in metadata.items():
        target.setdefault(str(key), value)
    return target


def _normalize_sync_state_row(row: Any) -> dict[str, Any] | None:
    if not row:
        return None
    data = _row_to_dict(row)
    data["needs_full_rescan"] = _normalize_bool(data.get("needs_full_rescan"))
    data["webhook_metadata"] = _json_object(data.get("webhook_metadata"))
    return data


def _normalize_external_item_row(row: Any) -> dict[str, Any] | None:
    if not row:
        return None
    data = _row_to_dict(row)
    if "provider_metadata" in data:
        data["provider_metadata"] = _json_object(data.get("provider_metadata"))
    if "sync_status" not in data or data.get("sync_status") is None:
        data["sync_status"] = "active"
    return data


def _normalize_reference_item_row(row: Any) -> dict[str, Any] | None:
    if not row:
        return None
    data = _row_to_dict(row)
    if "raw_reference_metadata" in data:
        data["raw_reference_metadata"] = _json_object(data.get("raw_reference_metadata"))
    return data


def _protect_oauth_state_metadata(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metadata:
        return None
    envelope = _encrypt_connector_secret_payload(
        dict(metadata),
        failure_log="Failed to encrypt oauth state metadata",
    )
    if envelope:
        return envelope
    return dict(metadata)


def _unprotect_oauth_state_metadata(metadata: Any) -> dict[str, Any]:
    parsed_metadata = _json_object(metadata)
    if parsed_metadata.get("_enc") != "aesgcm:v1":
        return parsed_metadata
    try:
        from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob

        decrypted = decrypt_json_blob(parsed_metadata)
        if isinstance(decrypted, dict):
            return decrypted
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        logger.debug("Failed to decrypt oauth state metadata")
    return {}


def _normalize_oauth_state_row(row: Any) -> dict[str, Any] | None:
    if not row:
        return None
    data = _row_to_dict(row)
    data["metadata"] = _unprotect_oauth_state_metadata(data.get("metadata"))
    _merge_provider_metadata(data, data.get("metadata"))
    return data


def _job_is_active(job: dict[str, Any] | None) -> bool:
    if not job:
        return False
    return str(job.get("status") or "").strip().lower() in {"queued", "processing"}


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        return int(default)


def connector_job_result(job: dict[str, Any]) -> dict[str, Any] | None:
    """Read counts saved atomically with a successful or failed Jobs transition."""
    result = job.get("result")
    if job.get("status") == "failed" and job.get("error_code") == "gmail_sync_failed":
        result = _json_loads(job.get("error_stack"), None)
    return result if isinstance(result, dict) else None


def connector_job_counts(job: dict[str, Any]) -> dict[str, int]:
    result = connector_job_result(job) or {}
    return {key: _coerce_int(result.get(key), 0) for key in ("processed", "skipped", "failed")}


def _format_connectors_job(job: dict[str, Any], *, source_id: int, default_type: str) -> dict[str, Any]:
    return {
        "id": str(job["id"]),
        "source_id": source_id,
        "type": str(job.get("job_type") or default_type),
        "status": {
            "processing": "running",
            "completed": "succeeded",
            "quarantined": "failed",
            "cancelled": "canceled",
        }.get(job["status"], job["status"]),
        "progress_pct": _coerce_int(job.get("progress_percent") or job.get("progress_pct") or 0),
        "counts": connector_job_counts(job),
    }


async def _sqlite_column_names(db, table_name: str) -> set[str]:
    cur = await db.execute(f"PRAGMA table_info({table_name})")
    rows = await cur.fetchall()
    names: set[str] = set()
    for row in rows:
        if hasattr(row, "keys"):
            names.add(str(row["name"]))
        else:
            names.add(str(row[1]))
    return names


async def _ensure_sqlite_column(db, table_name: str, column_name: str, column_sql: str) -> None:
    if column_name in await _sqlite_column_names(db, table_name):
        return
    await db.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_sql}")


async def _mark_sources_needing_rescan(db, *, is_pg: bool) -> None:
    if is_pg:
        await db.execute(
            """
            INSERT INTO external_source_sync_state (
                source_id,
                sync_mode,
                needs_full_rescan
            )
            SELECT DISTINCT source_id, 'manual', TRUE
            FROM external_items
            WHERE media_id IS NULL
            ON CONFLICT (source_id) DO UPDATE SET
                needs_full_rescan = TRUE
            """
        )
        return
    await db.execute(
        """
        INSERT OR IGNORE INTO external_source_sync_state (
            source_id,
            sync_mode,
            needs_full_rescan
        )
        SELECT DISTINCT source_id, 'manual', 1
        FROM external_items
        WHERE media_id IS NULL
        """
    )
    await db.execute(
        """
        UPDATE external_source_sync_state
        SET needs_full_rescan = 1
        WHERE source_id IN (
            SELECT DISTINCT source_id
            FROM external_items
            WHERE media_id IS NULL
        )
        """
    )


def _is_db_pool_object(db: Any) -> bool:
    return isinstance(db, DatabasePool)


def _is_postgres_connection(db: Any) -> bool:
    """Resolve backend mode from connection/adapter shape without global probes."""
    if _is_db_pool_object(db):
        return getattr(db, "pool", None) is not None

    sqlite_hint = getattr(db, "_is_sqlite", None)
    if isinstance(sqlite_hint, bool):
        return not sqlite_hint

    if getattr(db, "_c", None) is not None:
        return False

    module_name = getattr(type(db), "__module__", "")
    if isinstance(module_name, str) and module_name.startswith("asyncpg"):
        return True

    return callable(getattr(db, "fetchrow", None))


def get_connector_by_name(name: str):
    n = name.lower()
    if n == "drive":
        return GoogleDriveConnector()
    if n == "onedrive":
        return OneDriveConnector()
    if n == "notion":
        return NotionConnector()
    if n == "gmail":
        return GmailConnector()
    if n == "zotero":
        return ZoteroConnector()
    raise ValueError(f"Unknown connector provider: {name}")


def get_file_sync_connector_by_name(name: str) -> FileSyncAdapter:
    normalized = name.lower()
    if normalized not in FILE_SYNC_PROVIDERS:
        raise ValueError(f"Connector provider does not support file sync: {name}")
    connector = get_connector_by_name(normalized)
    if not isinstance(connector, FileSyncAdapter):  # pragma: no cover - defensive guard
        raise TypeError(f"Connector provider does not implement the file sync adapter contract: {name}")
    return connector


async def _ensure_tables(db) -> None:
    """Create connector tables if they don't exist in the AuthNZ DB."""
    is_pg = _is_postgres_connection(db)
    try:
        await ensure_connectors_tables(db, is_postgres=is_pg)
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to ensure connector tables")
        raise


async def upsert_policy(db, org_id: int, policy: dict[str, Any]) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    fields = [
        "enabled_providers",
        "allowed_export_formats",
        "allowed_file_types",
        "max_file_size_mb",
        "account_linking_role",
        "allowed_account_domains",
        "allowed_remote_paths",
        "denied_remote_paths",
        "allowed_notion_workspaces",
        "denied_notion_workspaces",
        "quotas_per_role",
    ]
    data = {k: policy.get(k) for k in fields}
    if is_pg:
        await db.execute(
            """
            INSERT INTO org_connector_policy (
                org_id, enabled_providers, allowed_export_formats, allowed_file_types,
                max_file_size_mb, account_linking_role, allowed_account_domains,
                allowed_remote_paths, denied_remote_paths, allowed_notion_workspaces,
                denied_notion_workspaces, quotas_per_role
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            ON CONFLICT (org_id) DO UPDATE SET
                enabled_providers = EXCLUDED.enabled_providers,
                allowed_export_formats = EXCLUDED.allowed_export_formats,
                allowed_file_types = EXCLUDED.allowed_file_types,
                max_file_size_mb = EXCLUDED.max_file_size_mb,
                account_linking_role = EXCLUDED.account_linking_role,
                allowed_account_domains = EXCLUDED.allowed_account_domains,
                allowed_remote_paths = EXCLUDED.allowed_remote_paths,
                denied_remote_paths = EXCLUDED.denied_remote_paths,
                allowed_notion_workspaces = EXCLUDED.allowed_notion_workspaces,
                denied_notion_workspaces = EXCLUDED.denied_notion_workspaces,
                quotas_per_role = EXCLUDED.quotas_per_role,
                updated_at = CURRENT_TIMESTAMP
            """,
            org_id,
            ",".join(data.get("enabled_providers") or []),
            ",".join(data.get("allowed_export_formats") or []),
            ",".join(data.get("allowed_file_types") or []),
            int(data.get("max_file_size_mb") or 0),
            data.get("account_linking_role"),
            ",".join(data.get("allowed_account_domains") or []),
            ",".join(data.get("allowed_remote_paths") or []),
            ",".join(data.get("denied_remote_paths") or []),
            ",".join(data.get("allowed_notion_workspaces") or []),
            ",".join(data.get("denied_notion_workspaces") or []),
            _json_parameter(data.get("quotas_per_role") or {}),
        )
    else:
        await db.execute(
            """
            INSERT OR REPLACE INTO org_connector_policy (
                org_id, enabled_providers, allowed_export_formats, allowed_file_types,
                max_file_size_mb, account_linking_role, allowed_account_domains,
                allowed_remote_paths, denied_remote_paths, allowed_notion_workspaces,
                denied_notion_workspaces, quotas_per_role, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (
                org_id,
                ",".join(data.get("enabled_providers") or []),
                ",".join(data.get("allowed_export_formats") or []),
                ",".join(data.get("allowed_file_types") or []),
                int(data.get("max_file_size_mb") or 0),
                data.get("account_linking_role"),
                ",".join(data.get("allowed_account_domains") or []),
                ",".join(data.get("allowed_remote_paths") or []),
                ",".join(data.get("denied_remote_paths") or []),
                ",".join(data.get("allowed_notion_workspaces") or []),
                ",".join(data.get("denied_notion_workspaces") or []),
                _json_parameter(data.get("quotas_per_role") or {}),
            ),
        )
    return await get_policy(db, org_id)


async def get_policy(db, org_id: int) -> dict[str, Any]:
    is_pg = _is_postgres_connection(db)
    if is_pg:
        if not await db.fetchval("SELECT to_regclass('public.org_connector_policy') IS NOT NULL"):
            return {}
        row = await db.fetchrow("SELECT * FROM public.org_connector_policy WHERE org_id = $1", org_id)
        if not row:
            return {}
        row = dict(row)
        row["enabled_providers"] = (row.get("enabled_providers") or "").split(",") if row.get("enabled_providers") else []
        row["allowed_export_formats"] = (row.get("allowed_export_formats") or "").split(",") if row.get("allowed_export_formats") else []
        row["allowed_file_types"] = (row.get("allowed_file_types") or "").split(",") if row.get("allowed_file_types") else []
        row["allowed_account_domains"] = (row.get("allowed_account_domains") or "").split(",") if row.get("allowed_account_domains") else []
        row["allowed_remote_paths"] = (row.get("allowed_remote_paths") or "").split(",") if row.get("allowed_remote_paths") else []
        row["denied_remote_paths"] = (row.get("denied_remote_paths") or "").split(",") if row.get("denied_remote_paths") else []
        row["allowed_notion_workspaces"] = (row.get("allowed_notion_workspaces") or "").split(",") if row.get("allowed_notion_workspaces") else []
        row["denied_notion_workspaces"] = (row.get("denied_notion_workspaces") or "").split(",") if row.get("denied_notion_workspaces") else []
        row["quotas_per_role"] = _json_object(row.get("quotas_per_role"))
        return row
    await _ensure_tables(db)
    cur = await db.execute("SELECT * FROM org_connector_policy WHERE org_id = ?", (org_id,))
    r = await cur.fetchone()
    if not r:
        return {}
    try:
        keys = [c[0] for c in getattr(cur, "description", [])]  # aiosqlite cursor
        row = {k: r[i] for i, k in enumerate(keys)}
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        # Fallback assuming sqlite Row-like access
        row = dict(r)
    row["enabled_providers"] = (row.get("enabled_providers") or "").split(",") if row.get("enabled_providers") else []
    row["allowed_export_formats"] = (row.get("allowed_export_formats") or "").split(",") if row.get("allowed_export_formats") else []
    row["allowed_file_types"] = (row.get("allowed_file_types") or "").split(",") if row.get("allowed_file_types") else []
    row["allowed_account_domains"] = (row.get("allowed_account_domains") or "").split(",") if row.get("allowed_account_domains") else []
    row["allowed_remote_paths"] = (row.get("allowed_remote_paths") or "").split(",") if row.get("allowed_remote_paths") else []
    row["denied_remote_paths"] = (row.get("denied_remote_paths") or "").split(",") if row.get("denied_remote_paths") else []
    row["allowed_notion_workspaces"] = (row.get("allowed_notion_workspaces") or "").split(",") if row.get("allowed_notion_workspaces") else []
    row["denied_notion_workspaces"] = (row.get("denied_notion_workspaces") or "").split(",") if row.get("denied_notion_workspaces") else []
    row["quotas_per_role"] = _json_object(row.get("quotas_per_role"))
    return row


def _sqlite_timestamp_parts(utc_dt: datetime) -> tuple[str, float]:
    # SQLite date functions round fractions to milliseconds. Compare the normalized
    # whole second and the original fraction separately to retain microsecond precision.
    return utc_dt.isoformat(" ", timespec="seconds"), utc_dt.microsecond / 1_000_000


async def create_oauth_state(
    db,
    user_id: int,
    provider: str,
    state: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    metadata_value = _json_parameter(_protect_oauth_state_metadata(metadata))
    if is_pg:
        await db.execute(
            """
            INSERT INTO external_oauth_state (state, user_id, provider, metadata, created_at)
            VALUES ($1, $2, $3, $4, CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
            ON CONFLICT (state, user_id) DO UPDATE SET
                provider = EXCLUDED.provider,
                metadata = EXCLUDED.metadata,
                created_at = EXCLUDED.created_at
            """,
            state, user_id, provider, metadata_value,
        )
        return
    await db.execute(
        """
        INSERT OR REPLACE INTO external_oauth_state (state, user_id, provider, metadata, created_at)
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        """,
        (state, user_id, provider, metadata_value),
    )
    await getattr(db, "commit", lambda: None)()


async def consume_oauth_state(
    db,
    *,
    user_id: int,
    provider: str,
    state: str,
    max_age_minutes: int = 10,
) -> dict[str, Any] | bool:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    cutoff_dt = _strip_tzinfo(datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes))
    row = await _consume_oauth_state_row(
        db,
        is_pg=is_pg,
        state=state,
        user_id=user_id,
        provider=provider,
        cutoff_dt=cutoff_dt,
    )
    if not row:
        return False
    return _normalize_oauth_state_row(row) or True


async def _consume_oauth_state_row(
    db,
    *,
    is_pg: bool,
    state: str,
    user_id: int,
    provider: str,
    cutoff_dt: datetime,
):
    if is_pg:
        return await db.fetchrow(
            """
            DELETE FROM external_oauth_state
            WHERE state = $1 AND user_id = $2 AND provider = $3 AND created_at >= $4
            RETURNING state, provider, metadata, created_at
            """,
            state, user_id, provider, cutoff_dt,
        )
    cur = await db.execute(
        """
        DELETE FROM external_oauth_state
        WHERE state = ? AND user_id = ? AND provider = ?
          AND (
              datetime(substr(created_at, 1, 19) || ltrim(substr(created_at, 20), '.0123456789')),
              CASE WHEN substr(created_at, 20, 1) = '.' THEN CAST(substr(created_at, 20) AS REAL) ELSE 0 END
          ) >= (?, ?)
        RETURNING state, provider, metadata, created_at
        """,
        (state, user_id, provider, *_sqlite_timestamp_parts(cutoff_dt)),
    )
    row = await cur.fetchone()
    commit_fn = getattr(db, "commit", None)
    if commit_fn is not None:
        await commit_fn()
    return row


async def create_account(db, user_id: int, provider: str, display_name: str, email: str | None, tokens: dict[str, Any]) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    provider_metadata = _json_parameter(_provider_metadata_from_tokens(tokens) or None)
    # Securely envelope tokens if crypto is configured; fallback to storing access token raw
    import json as _json
    env = _encrypt_connector_secret_payload(
        dict(tokens or {}),
        failure_log="Failed to encrypt connector account tokens",
    )
    access_token_store = _json.dumps(env) if env else str(tokens.get("access_token") or "")
    refresh_token_store = None if env else tokens.get("refresh_token")
    tokens.get("scope") or None

    if is_pg:
        row = await db.fetchrow(
            """
            INSERT INTO external_accounts (user_id, provider, display_name, email, access_token, refresh_token, token_expires_at, scopes, provider_metadata)
            VALUES ($1, $2, $3, $4, $5, $6, NULL, NULL, $7)
            RETURNING id, user_id, provider, display_name, email, created_at
            """,
            user_id, provider, display_name, email, access_token_store, refresh_token_store, provider_metadata
        )
        return dict(row)
    cur = await db.execute(
        """
        INSERT INTO external_accounts (user_id, provider, display_name, email, access_token, refresh_token, token_expires_at, scopes, provider_metadata)
        VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?)
        """,
        (user_id, provider, display_name, email, access_token_store, refresh_token_store, provider_metadata),
    )
    await getattr(db, "commit", lambda: None)()
    rid = cur.lastrowid
    cur2 = await db.execute("SELECT id, user_id, provider, display_name, email, created_at FROM external_accounts WHERE id = ?", (rid,))
    r = await cur2.fetchone()
    try:
        return {"id": r[0], "user_id": r[1], "provider": r[2], "display_name": r[3], "email": r[4], "created_at": r[5]}
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        return dict(r)


async def _get_account_with_tokens(db, user_id: int, account_id: int) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow("SELECT id, user_id, provider, display_name, email, access_token, refresh_token, provider_metadata FROM external_accounts WHERE id = $1 AND user_id = $2", account_id, user_id)
        if not row:
            return None
        d = dict(row)
    else:
        cur = await db.execute("SELECT id, user_id, provider, display_name, email, access_token, refresh_token, provider_metadata FROM external_accounts WHERE id = ? AND user_id = ?", (account_id, user_id))
        r = await cur.fetchone()
        if not r:
            return None
        try:
            d = {"id": r[0], "user_id": r[1], "provider": r[2], "display_name": r[3], "email": r[4], "access_token": r[5], "refresh_token": r[6], "provider_metadata": r[7]}
        except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
            d = dict(r)
    # Decrypt envelope if present
    tokens: dict[str, Any] = {}
    import json as _json
    at_raw = d.get("access_token")
    if at_raw and isinstance(at_raw, str) and at_raw.strip().startswith("{"):
        try:
            from tldw_Server_API.app.core.Security.crypto import decrypt_json_blob
            env = _json.loads(at_raw)
            dec = decrypt_json_blob(env) or {}
            tokens.update(dec)
        except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
            pass
    if not tokens.get("access_token") and isinstance(at_raw, str):
        tokens["access_token"] = at_raw
    if not tokens.get("refresh_token") and d.get("refresh_token"):
        tokens["refresh_token"] = d.get("refresh_token")
    _merge_provider_metadata(d, d.get("provider_metadata"))
    if isinstance(d.get("provider_metadata"), dict):
        for key, value in d["provider_metadata"].items():
            tokens.setdefault(str(key), value)
    d["tokens"] = tokens
    return d


async def get_account_tokens(db, user_id: int, account_id: int) -> dict[str, Any] | None:
    row = await _get_account_with_tokens(db, user_id, account_id)
    if not row:
        return None
    return row.get("tokens") or {}


async def get_account_email(db, user_id: int, account_id: int) -> str | None:
    row = await _get_account_with_tokens(db, user_id, account_id)
    return None if not row else (row.get("email") or None)


async def get_account_for_user(db, user_id: int, account_id: int) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            SELECT id, user_id, provider, display_name, email, created_at, provider_metadata
            FROM external_accounts
            WHERE id = $1 AND user_id = $2
            """,
            account_id, user_id,
        )
        if not row:
            return None
        data = dict(row)
        return _merge_provider_metadata(data, data.get("provider_metadata"))
    cur = await db.execute(
        """
        SELECT id, user_id, provider, display_name, email, created_at, provider_metadata
        FROM external_accounts
        WHERE id = ? AND user_id = ?
        """,
        (account_id, user_id),
    )
    r = await cur.fetchone()
    if not r:
        return None
    try:
        data = {
            "id": r[0],
            "user_id": r[1],
            "provider": r[2],
            "display_name": r[3],
            "email": r[4],
            "created_at": r[5],
            "provider_metadata": r[6],
        }
    except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
        data = dict(r)
    return _merge_provider_metadata(data, data.get("provider_metadata"))


async def update_account_tokens(db, user_id: int, account_id: int, new_tokens: dict[str, Any]) -> bool:
    """Persist refreshed tokens for an account. Uses envelope encryption when configured.

    new_tokens may include: access_token, refresh_token, expires_in/at, scope.
    """
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    import json as _json
    existing_refresh: str | None = None
    existing = await _get_account_with_tokens(db, user_id, account_id)
    if not existing:
        return False
    if not new_tokens.get("refresh_token"):
        existing_refresh = (existing.get("tokens") or {}).get("refresh_token")
    metadata_updates = _provider_metadata_from_tokens(new_tokens)
    provider_metadata_value = _json_parameter(
        ((existing.get("provider_metadata") or {}) | metadata_updates) if metadata_updates else None
    )
    refresh_token_value = new_tokens.get("refresh_token") or existing_refresh
    # Build storage values similar to create_account
    envelope_payload = dict(existing.get("tokens") or {})
    envelope_payload.update(dict(new_tokens or {}))
    envelope_payload["refresh_token"] = refresh_token_value
    env = _encrypt_connector_secret_payload(
        envelope_payload,
        failure_log="Failed to encrypt connector account tokens",
    )
    access_token_store = _json.dumps(env) if env else str(new_tokens.get("access_token") or "")
    refresh_token_store = None if env else refresh_token_value
    scopes_store = new_tokens.get("scope") or None

    if is_pg:
        # Ensure ownership
        r = await db.fetchrow("SELECT id FROM external_accounts WHERE id = $1 AND user_id = $2", account_id, user_id)
        if not r:
            return False
        await db.execute(
            """
            UPDATE external_accounts
            SET access_token = $1,
                refresh_token = COALESCE($2, refresh_token),
                updated_at = CURRENT_TIMESTAMP,
                scopes = COALESCE($3, scopes),
                provider_metadata = COALESCE($4, provider_metadata)
            WHERE id = $5
            """,
            access_token_store, refresh_token_store, scopes_store, provider_metadata_value, account_id,
        )
        return True
    # SQLite path
    cur = await db.execute("SELECT id FROM external_accounts WHERE id = ? AND user_id = ?", (account_id, user_id))
    if not await cur.fetchone():
        return False
    await db.execute(
        "UPDATE external_accounts SET access_token = ?, refresh_token = COALESCE(?, refresh_token), scopes = COALESCE(?, scopes), provider_metadata = COALESCE(?, provider_metadata), updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (access_token_store, refresh_token_store, scopes_store, provider_metadata_value, account_id),
    )
    await getattr(db, "commit", lambda: None)()
    return True


async def get_source_by_id(db, user_id: int, source_id: int) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            SELECT s.*, a.user_id, a.email FROM external_sources s
            JOIN external_accounts a ON s.account_id = a.id
            WHERE s.id = $1 AND a.user_id = $2
            """,
            source_id, user_id,
        )
        return _source_row(row) if row else None
    cur = await db.execute(
        """
        SELECT s.id, s.account_id, s.provider, s.remote_id, s.type, s.path, s.options, s.enabled, s.last_synced_at, a.user_id, a.email
        FROM external_sources s JOIN external_accounts a ON s.account_id = a.id
        WHERE s.id = ? AND a.user_id = ?
        """,
        (source_id, user_id),
    )
    r = await cur.fetchone()
    return _source_row(r) if r else None


async def get_source_sync_state(db, *, source_id: int) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            "SELECT * FROM external_source_sync_state WHERE source_id = $1",
            source_id,
        )
        return _normalize_sync_state_row(row)
    cur = await db.execute(
        "SELECT * FROM external_source_sync_state WHERE source_id = ?",
        (source_id,),
    )
    row = await cur.fetchone()
    return _normalize_sync_state_row(row)


async def upsert_source_sync_state(db, *, source_id: int, **updates: Any) -> dict[str, Any]:
    await _ensure_tables(db)
    existing = await get_source_sync_state(db, source_id=source_id) or {}
    data = {"source_id": source_id, "sync_mode": "manual", **existing}
    for field in _SYNC_STATE_FIELDS:
        if field in updates:
            data[field] = updates[field]

    is_pg = _is_postgres_connection(db)
    if is_pg:
        for field in (
            "last_bootstrap_at", "last_sync_started_at", "last_sync_succeeded_at",
            "last_sync_failed_at", "webhook_expires_at", "active_job_started_at",
        ):
            data[field] = _naive_utc_timestamp(data.get(field))
    values = [
        data.get("source_id"),
        data.get("sync_mode") or "manual",
        data.get("cursor"),
        data.get("cursor_kind"),
        data.get("last_bootstrap_at"),
        data.get("last_sync_started_at"),
        data.get("last_sync_succeeded_at"),
        data.get("last_sync_failed_at"),
        data.get("last_error"),
        int(data.get("retry_backoff_count") or 0),
        data.get("webhook_status"),
        data.get("webhook_subscription_id"),
        data.get("webhook_expires_at"),
        _json_parameter(updates.get("webhook_metadata") or {}),
        bool(data.get("needs_full_rescan")),
        data.get("active_job_id"),
        data.get("active_job_started_at"),
        data.get("bootstrap_cursor"),
    ]
    if is_pg:
        row = await db.fetchrow(
            """
            INSERT INTO external_source_sync_state (
                source_id,
                sync_mode,
                cursor,
                cursor_kind,
                last_bootstrap_at,
                last_sync_started_at,
                last_sync_succeeded_at,
                last_sync_failed_at,
                last_error,
                retry_backoff_count,
                webhook_status,
                webhook_subscription_id,
                webhook_expires_at,
                webhook_metadata,
                needs_full_rescan,
                active_job_id,
                active_job_started_at,
                bootstrap_cursor
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8,
                $9, $10, $11, $12, $13, $14, $15, $16, $17, $18
            )
            ON CONFLICT (source_id) DO UPDATE SET
                sync_mode = EXCLUDED.sync_mode,
                cursor = EXCLUDED.cursor,
                cursor_kind = EXCLUDED.cursor_kind,
                last_bootstrap_at = EXCLUDED.last_bootstrap_at,
                last_sync_started_at = EXCLUDED.last_sync_started_at,
                last_sync_succeeded_at = EXCLUDED.last_sync_succeeded_at,
                last_sync_failed_at = EXCLUDED.last_sync_failed_at,
                last_error = EXCLUDED.last_error,
                retry_backoff_count = EXCLUDED.retry_backoff_count,
                webhook_status = EXCLUDED.webhook_status,
                webhook_subscription_id = EXCLUDED.webhook_subscription_id,
                webhook_expires_at = EXCLUDED.webhook_expires_at,
                webhook_metadata = CASE WHEN $19 THEN EXCLUDED.webhook_metadata
                                        ELSE external_source_sync_state.webhook_metadata END,
                needs_full_rescan = EXCLUDED.needs_full_rescan,
                active_job_id = EXCLUDED.active_job_id,
                active_job_started_at = EXCLUDED.active_job_started_at,
                bootstrap_cursor = CASE WHEN $20 THEN EXCLUDED.bootstrap_cursor
                                        ELSE external_source_sync_state.bootstrap_cursor END
            RETURNING *
            """,
            *values,
            "webhook_metadata" in updates,
            "bootstrap_cursor" in updates,
        )
        return _normalize_sync_state_row(row) or {}

    await db.execute(
        """
        INSERT INTO external_source_sync_state (
            source_id,
            sync_mode,
            cursor,
            cursor_kind,
            last_bootstrap_at,
            last_sync_started_at,
            last_sync_succeeded_at,
            last_sync_failed_at,
            last_error,
            retry_backoff_count,
            webhook_status,
            webhook_subscription_id,
            webhook_expires_at,
            webhook_metadata,
            needs_full_rescan,
            active_job_id,
            active_job_started_at,
            bootstrap_cursor
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_id) DO UPDATE SET
            sync_mode = excluded.sync_mode,
            cursor = excluded.cursor,
            cursor_kind = excluded.cursor_kind,
            last_bootstrap_at = excluded.last_bootstrap_at,
            last_sync_started_at = excluded.last_sync_started_at,
            last_sync_succeeded_at = excluded.last_sync_succeeded_at,
            last_sync_failed_at = excluded.last_sync_failed_at,
            last_error = excluded.last_error,
            retry_backoff_count = excluded.retry_backoff_count,
            webhook_status = excluded.webhook_status,
            webhook_subscription_id = excluded.webhook_subscription_id,
            webhook_expires_at = excluded.webhook_expires_at,
            webhook_metadata = CASE WHEN ? THEN excluded.webhook_metadata
                                    ELSE external_source_sync_state.webhook_metadata END,
            needs_full_rescan = excluded.needs_full_rescan,
            active_job_id = excluded.active_job_id,
            active_job_started_at = excluded.active_job_started_at,
            bootstrap_cursor = CASE WHEN ? THEN excluded.bootstrap_cursor
                                    ELSE external_source_sync_state.bootstrap_cursor END
        """,
        (*values, "webhook_metadata" in updates, "bootstrap_cursor" in updates),
    )
    await getattr(db, "commit", lambda: None)()
    return await get_source_sync_state(db, source_id=source_id) or {}


async def get_source_by_webhook_subscription(
    db,
    *,
    provider: str,
    subscription_id: str,
) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            SELECT
                s.id,
                s.account_id,
                s.provider,
                s.remote_id,
                s.type,
                s.path,
                s.options,
                s.enabled,
                s.last_synced_at,
                st.webhook_metadata,
                a.user_id,
                a.email
            FROM external_source_sync_state st
            JOIN external_sources s ON s.id = st.source_id
            JOIN external_accounts a ON a.id = s.account_id
            WHERE s.provider = $1
              AND st.webhook_subscription_id = $2
            LIMIT 1
            """,
            provider,
            subscription_id,
        )
        if not row:
            return None
        data = dict(row)
        data["options"] = _json_object(data.get("options"))
        data["webhook_metadata"] = _json_object(data.get("webhook_metadata"))
        return data

    cur = await db.execute(
        """
        SELECT
            s.id,
            s.account_id,
            s.provider,
            s.remote_id,
            s.type,
            s.path,
            s.options,
            s.enabled,
            s.last_synced_at,
            st.webhook_metadata,
            a.user_id,
            a.email
        FROM external_source_sync_state st
        JOIN external_sources s ON s.id = st.source_id
        JOIN external_accounts a ON a.id = s.account_id
        WHERE s.provider = ?
          AND st.webhook_subscription_id = ?
        LIMIT 1
        """,
        (provider, subscription_id),
    )
    row = await cur.fetchone()
    if not row:
        return None
    data = dict(row)
    data["options"] = _json_object(data.get("options"))
    data["webhook_metadata"] = _json_object(data.get("webhook_metadata"))
    return data


async def record_webhook_receipt(
    db,
    *,
    provider: str,
    receipt_key: str,
    source_id: int | None = None,
    payload_hash: str | None = None,
) -> bool:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            INSERT INTO external_webhook_receipts (
                provider,
                receipt_key,
                source_id,
                payload_hash,
                received_at
            ) VALUES ($1, $2, $3, $4, CURRENT_TIMESTAMP AT TIME ZONE 'UTC')
            ON CONFLICT (provider, receipt_key) DO NOTHING
            RETURNING id
            """,
            provider,
            receipt_key,
            source_id,
            payload_hash,
        )
        return bool(row)

    cur = await db.execute(
        """
        INSERT OR IGNORE INTO external_webhook_receipts (
            provider,
            receipt_key,
            source_id,
            payload_hash
        ) VALUES (?, ?, ?, ?)
        """,
        (provider, receipt_key, source_id, payload_hash),
    )
    await getattr(db, "commit", lambda: None)()
    return int(getattr(cur, "rowcount", 0) or 0) > 0


async def prune_webhook_receipts(
    db,
    *,
    older_than: str | datetime,
) -> int:
    await _ensure_tables(db)
    cutoff = _naive_utc_timestamp(older_than)
    if cutoff is None:
        return 0

    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch(
            """
            DELETE FROM external_webhook_receipts
            WHERE received_at < $1
            RETURNING id
            """,
            cutoff,
        )
        return len(rows)

    cur = await db.execute(
        """
        DELETE FROM external_webhook_receipts
        WHERE (
            datetime(substr(received_at, 1, 19) || ltrim(substr(received_at, 20), '.0123456789')),
            CASE WHEN substr(received_at, 20, 1) = '.' THEN CAST(substr(received_at, 20) AS REAL) ELSE 0 END
        ) < (?, ?)
        """,
        _sqlite_timestamp_parts(cutoff),
    )
    return int(getattr(cur, "rowcount", 0) or 0)


async def reserve_source_sync_job(
    db,
    *,
    source_id: int,
    job_id: str,
) -> dict[str, Any]:
    await _ensure_tables(db)
    if not await get_source_sync_state(db, source_id=source_id):
        await upsert_source_sync_state(db, source_id=source_id)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            UPDATE external_source_sync_state
            SET active_job_id = $1,
                active_job_started_at = NULL
            WHERE source_id = $2
              AND active_job_id IS NULL
            RETURNING *
            """,
            str(job_id),
            source_id,
        )
        return _normalize_sync_state_row(row) or await get_source_sync_state(db, source_id=source_id) or {}
    await db.execute(
        """
        UPDATE external_source_sync_state
        SET active_job_id = ?,
            active_job_started_at = NULL
        WHERE source_id = ?
          AND active_job_id IS NULL
        """,
        (str(job_id), source_id),
    )
    await getattr(db, "commit", lambda: None)()
    return await get_source_sync_state(db, source_id=source_id) or {}


async def start_source_sync_job(
    db,
    *,
    source_id: int,
    job_id: str,
) -> dict[str, Any]:
    await _ensure_tables(db)
    if not await get_source_sync_state(db, source_id=source_id):
        await upsert_source_sync_state(db, source_id=source_id)
    started_at = _utc_now_text()
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            UPDATE external_source_sync_state
            SET active_job_id = $1,
                active_job_started_at = $2,
                last_sync_started_at = $2,
                last_error = NULL
            WHERE source_id = $3
              AND (active_job_id IS NULL OR active_job_id = $1)
            RETURNING *
            """,
            str(job_id),
            _naive_utc_timestamp(started_at),
            source_id,
        )
        return _normalize_sync_state_row(row) or await get_source_sync_state(db, source_id=source_id) or {}
    cur = await db.execute(
        """
        UPDATE external_source_sync_state
        SET active_job_id = ?,
            active_job_started_at = ?,
            last_sync_started_at = ?,
            last_error = NULL
        WHERE source_id = ?
          AND (active_job_id IS NULL OR active_job_id = ?)
        """,
        (str(job_id), started_at, started_at, source_id, str(job_id)),
    )
    await getattr(db, "commit", lambda: None)()
    if getattr(cur, "rowcount", 0) == 0:
        return await get_source_sync_state(db, source_id=source_id) or {}
    return await get_source_sync_state(db, source_id=source_id) or {}


class SourceSyncReservationLost(RuntimeError, TransactionPassthroughError):
    """The source no longer belongs to the job performing its final acknowledgement."""


async def finish_source_sync_job(
    db,
    *,
    source_id: int,
    job_id: str,
    outcome: str,
    error: str | None = None,
    reserved_transaction: bool = False,
    keep_reservation: bool = False,
) -> dict[str, Any]:
    """Settle source state. A reserved transaction requires the active owner and commits with its caller."""
    await _ensure_tables(db)
    completed_at = datetime.now(timezone.utc).replace(tzinfo=None) if _is_postgres_connection(db) else _utc_now_text()
    outcome_key = str(outcome or "").strip().lower()
    sql = """
        UPDATE external_source_sync_state
        SET active_job_id = CASE WHEN $6 THEN active_job_id ELSE NULL END,
            active_job_started_at = CASE WHEN $6 THEN active_job_started_at ELSE NULL END,
            last_sync_succeeded_at = CASE WHEN $1 = 'success' THEN $7 ELSE last_sync_succeeded_at END,
            last_sync_failed_at = CASE WHEN $1 = 'success' THEN NULL WHEN $1 = 'failure' THEN $7
                                       ELSE last_sync_failed_at END,
            last_error = $2,
            retry_backoff_count = CASE WHEN $1 = 'success' THEN 0 WHEN $1 = 'failure'
                                       THEN COALESCE(retry_backoff_count, 0) + 1 ELSE retry_backoff_count END,
            needs_full_rescan = CASE WHEN $1 = 'success' THEN FALSE ELSE needs_full_rescan END
        WHERE source_id = $3 AND (active_job_id = $4 OR ($5 AND active_job_id IS NULL))
        RETURNING *
    """
    params = (
        outcome_key,
        error if outcome_key in {"failure", "skipped"} else None,
        source_id,
        str(job_id),
        not reserved_transaction,
        keep_reservation,
        completed_at,
    )
    if _is_postgres_connection(db):
        row = await db.fetchrow(sql, *params)
    else:
        cur = await db.execute(sql.replace("$", "?"), params)
        row = await cur.fetchone()
        if not reserved_transaction:
            await db.commit()
    if row:
        return _normalize_sync_state_row(row) or {}
    if reserved_transaction:
        raise SourceSyncReservationLost()
    return await get_source_sync_state(db, source_id=source_id) or {}


async def release_source_sync_reservation(
    db, *, source_id: int, job_id: str, previous: dict[str, Any] | None = None,
) -> None:
    """Release only this source owner, optionally undoing its provisional acknowledgement."""
    if previous is None:
        sql = """UPDATE external_source_sync_state SET active_job_id=NULL, active_job_started_at=NULL
                 WHERE source_id=$1 AND active_job_id=$2 RETURNING source_id"""
        params = (source_id, job_id)
    else:
        sql = """UPDATE external_source_sync_state SET active_job_id=NULL, active_job_started_at=NULL,
                    last_sync_succeeded_at=$3, last_sync_failed_at=$4, last_error=$5,
                    retry_backoff_count=$6, needs_full_rescan=$7
                 WHERE source_id=$1 AND active_job_id=$2 RETURNING source_id"""
        params = (source_id, job_id, previous.get("last_sync_succeeded_at"), previous.get("last_sync_failed_at"),
                  previous.get("last_error"), int(previous.get("retry_backoff_count") or 0),
                  bool(previous.get("needs_full_rescan")))
    if _is_postgres_connection(db):
        row = await db.fetchrow(sql, *params)
    else:
        row = await (await db.execute(sql.replace("$", "?"), params)).fetchone()
    if row is None:
        raise SourceSyncReservationLost()


async def get_external_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    external_id: str,
) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            SELECT *
            FROM external_items
            WHERE source_id = $1 AND provider = $2 AND external_id = $3
            """,
            source_id,
            provider,
            external_id,
        )
        return _normalize_external_item_row(row)
    cur = await db.execute(
        """
        SELECT *
        FROM external_items
        WHERE source_id = ? AND provider = ? AND external_id = ?
        """,
        (source_id, provider, external_id),
    )
    row = await cur.fetchone()
    return _normalize_external_item_row(row)


async def get_reference_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    provider_item_key: str,
) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            SELECT *
            FROM external_reference_items
            WHERE source_id = $1 AND provider = $2 AND provider_item_key = $3
            """,
            source_id,
            provider,
            provider_item_key,
        )
        return _normalize_reference_item_row(row)
    cur = await db.execute(
        """
        SELECT *
        FROM external_reference_items
        WHERE source_id = ? AND provider = ? AND provider_item_key = ?
        """,
        (source_id, provider, provider_item_key),
    )
    row = await cur.fetchone()
    return _normalize_reference_item_row(row)


async def list_reference_items_for_source(db, *, source_id: int) -> list[dict[str, Any]]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch(
            "SELECT * FROM external_reference_items WHERE source_id = $1 ORDER BY id ASC",
            source_id,
        )
        return [_normalize_reference_item_row(row) or {} for row in rows]
    cur = await db.execute(
        "SELECT * FROM external_reference_items WHERE source_id = ? ORDER BY id ASC",
        (source_id,),
    )
    rows = await cur.fetchall()
    return [_normalize_reference_item_row(row) or {} for row in rows]


async def list_external_items_for_source(db, *, source_id: int) -> list[dict[str, Any]]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch(
            "SELECT * FROM external_items WHERE source_id = $1 ORDER BY id ASC",
            source_id,
        )
        return [_normalize_external_item_row(row) or {} for row in rows]
    cur = await db.execute(
        "SELECT * FROM external_items WHERE source_id = ? ORDER BY id ASC",
        (source_id,),
    )
    rows = await cur.fetchall()
    return [_normalize_external_item_row(row) or {} for row in rows]


async def get_source_binding_health(db, *, source_id: int) -> dict[str, int]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        external_items_row = await db.fetchrow(
            """
            SELECT
                COUNT(*) AS tracked_item_count,
                COALESCE(SUM(CASE WHEN COALESCE(sync_status, 'active') = 'degraded' THEN 1 ELSE 0 END), 0)
                    AS degraded_item_count
            FROM external_items
            WHERE source_id = $1
            """,
            source_id,
        )
        reference_items_row = await db.fetchrow(
            """
            SELECT
                COUNT(*) AS tracked_item_count,
                COALESCE(SUM(CASE WHEN media_id IS NOT NULL AND dedupe_match_reason IS NOT NULL THEN 1 ELSE 0 END), 0)
                    AS duplicate_count,
                COALESCE(SUM(CASE WHEN media_id IS NULL AND dedupe_match_reason IS NOT NULL THEN 1 ELSE 0 END), 0)
                    AS metadata_only_count
            FROM external_reference_items
            WHERE source_id = $1
            """,
            source_id,
        )
        data = _row_to_dict(external_items_row)
        reference_data = _row_to_dict(reference_items_row)
        return {
            "tracked_item_count": int(data.get("tracked_item_count") or 0) + int(reference_data.get("tracked_item_count") or 0),
            "degraded_item_count": int(data.get("degraded_item_count") or 0),
            "duplicate_count": int(reference_data.get("duplicate_count") or 0),
            "metadata_only_count": int(reference_data.get("metadata_only_count") or 0),
        }

    cur = await db.execute(
        """
        SELECT
            COUNT(*) AS tracked_item_count,
            COALESCE(SUM(CASE WHEN COALESCE(sync_status, 'active') = 'degraded' THEN 1 ELSE 0 END), 0)
                AS degraded_item_count
        FROM external_items
        WHERE source_id = ?
        """,
        (source_id,),
    )
    row = await cur.fetchone()
    data = _row_to_dict(row)
    cur = await db.execute(
        """
        SELECT
            COUNT(*) AS tracked_item_count,
            COALESCE(SUM(CASE WHEN media_id IS NOT NULL AND dedupe_match_reason IS NOT NULL THEN 1 ELSE 0 END), 0)
                AS duplicate_count,
            COALESCE(SUM(CASE WHEN media_id IS NULL AND dedupe_match_reason IS NOT NULL THEN 1 ELSE 0 END), 0)
                AS metadata_only_count
        FROM external_reference_items
        WHERE source_id = ?
        """,
        (source_id,),
    )
    row = await cur.fetchone()
    reference_data = _row_to_dict(row)
    return {
        "tracked_item_count": int(data.get("tracked_item_count") or 0) + int(reference_data.get("tracked_item_count") or 0),
        "degraded_item_count": int(data.get("degraded_item_count") or 0),
        "duplicate_count": int(reference_data.get("duplicate_count") or 0),
        "metadata_only_count": int(reference_data.get("metadata_only_count") or 0),
    }


async def upsert_external_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    external_id: str,
    name: str | None = None,
    mime: str | None = None,
    size: int | None = None,
    version: str | None = None,
    modified_at: str | None = None,
    content_hash: str | None = None,
    media_id: int | None = None,
    sync_status: str | None = None,
    current_version_number: int | None = None,
    remote_parent_id: str | None = None,
    remote_path: str | None = None,
    last_seen_at: str | None = None,
    last_content_sync_at: str | None = None,
    last_metadata_sync_at: str | None = None,
    remote_deleted_at: str | None = None,
    access_revoked_at: str | None = None,
    provider_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    last_seen_value = last_seen_at or _utc_now_text()
    provider_metadata_value = _json_parameter(provider_metadata or None)
    sync_status_value = sync_status or "active"

    if is_pg:
        await db.execute(
            """
            INSERT INTO external_items (
                source_id,
                provider,
                external_id,
                name,
                mime,
                size,
                modified_at,
                version,
                hash,
                last_ingested_at,
                media_id,
                sync_status,
                current_version_number,
                remote_parent_id,
                remote_path,
                last_seen_at,
                last_content_sync_at,
                last_metadata_sync_at,
                remote_deleted_at,
                access_revoked_at,
                provider_metadata
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, CURRENT_TIMESTAMP,
                $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20
            )
            ON CONFLICT (source_id, provider, external_id) DO UPDATE SET
                name = COALESCE(EXCLUDED.name, external_items.name),
                mime = COALESCE(EXCLUDED.mime, external_items.mime),
                size = COALESCE(EXCLUDED.size, external_items.size),
                modified_at = COALESCE(EXCLUDED.modified_at, external_items.modified_at),
                version = COALESCE(EXCLUDED.version, external_items.version),
                hash = COALESCE(EXCLUDED.hash, external_items.hash),
                last_ingested_at = CURRENT_TIMESTAMP,
                media_id = COALESCE(EXCLUDED.media_id, external_items.media_id),
                sync_status = COALESCE(EXCLUDED.sync_status, external_items.sync_status),
                current_version_number = COALESCE(EXCLUDED.current_version_number, external_items.current_version_number),
                remote_parent_id = COALESCE(EXCLUDED.remote_parent_id, external_items.remote_parent_id),
                remote_path = COALESCE(EXCLUDED.remote_path, external_items.remote_path),
                last_seen_at = COALESCE(EXCLUDED.last_seen_at, external_items.last_seen_at),
                last_content_sync_at = COALESCE(EXCLUDED.last_content_sync_at, external_items.last_content_sync_at),
                last_metadata_sync_at = COALESCE(EXCLUDED.last_metadata_sync_at, external_items.last_metadata_sync_at),
                remote_deleted_at = COALESCE(EXCLUDED.remote_deleted_at, external_items.remote_deleted_at),
                access_revoked_at = COALESCE(EXCLUDED.access_revoked_at, external_items.access_revoked_at),
                provider_metadata = COALESCE(EXCLUDED.provider_metadata, external_items.provider_metadata)
            """,
            source_id,
            provider,
            external_id,
            name,
            mime,
            size,
            _naive_utc_timestamp(modified_at),
            version,
            content_hash,
            media_id,
            sync_status_value,
            current_version_number,
            remote_parent_id,
            remote_path,
            _naive_utc_timestamp(last_seen_value),
            _naive_utc_timestamp(last_content_sync_at),
            _naive_utc_timestamp(last_metadata_sync_at),
            _naive_utc_timestamp(remote_deleted_at),
            _naive_utc_timestamp(access_revoked_at),
            provider_metadata_value,
        )
    else:
        await db.execute(
            """
            INSERT INTO external_items (
                source_id,
                provider,
                external_id,
                name,
                mime,
                size,
                modified_at,
                version,
                hash,
                last_ingested_at,
                media_id,
                sync_status,
                current_version_number,
                remote_parent_id,
                remote_path,
                last_seen_at,
                last_content_sync_at,
                last_metadata_sync_at,
                remote_deleted_at,
                access_revoked_at,
                provider_metadata
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(source_id, provider, external_id) DO UPDATE SET
                name = COALESCE(excluded.name, external_items.name),
                mime = COALESCE(excluded.mime, external_items.mime),
                size = COALESCE(excluded.size, external_items.size),
                modified_at = COALESCE(excluded.modified_at, external_items.modified_at),
                version = COALESCE(excluded.version, external_items.version),
                hash = COALESCE(excluded.hash, external_items.hash),
                last_ingested_at = CURRENT_TIMESTAMP,
                media_id = COALESCE(excluded.media_id, external_items.media_id),
                sync_status = COALESCE(excluded.sync_status, external_items.sync_status),
                current_version_number = COALESCE(excluded.current_version_number, external_items.current_version_number),
                remote_parent_id = COALESCE(excluded.remote_parent_id, external_items.remote_parent_id),
                remote_path = COALESCE(excluded.remote_path, external_items.remote_path),
                last_seen_at = COALESCE(excluded.last_seen_at, external_items.last_seen_at),
                last_content_sync_at = COALESCE(excluded.last_content_sync_at, external_items.last_content_sync_at),
                last_metadata_sync_at = COALESCE(excluded.last_metadata_sync_at, external_items.last_metadata_sync_at),
                remote_deleted_at = COALESCE(excluded.remote_deleted_at, external_items.remote_deleted_at),
                access_revoked_at = COALESCE(excluded.access_revoked_at, external_items.access_revoked_at),
                provider_metadata = COALESCE(excluded.provider_metadata, external_items.provider_metadata)
            """,
            (
                source_id,
                provider,
                external_id,
                name,
                mime,
                size,
                modified_at,
                version,
                content_hash,
                media_id,
                sync_status_value,
                current_version_number,
                remote_parent_id,
                remote_path,
                last_seen_value,
                last_content_sync_at,
                last_metadata_sync_at,
                remote_deleted_at,
                access_revoked_at,
                provider_metadata_value,
            ),
        )
        await getattr(db, "commit", lambda: None)()

    return await get_external_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        external_id=external_id,
    ) or {}


async def upsert_reference_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    provider_item_key: str,
    provider_library_id: str | None,
    collection_key: str | None,
    collection_name: str | None,
    provider_version: str | None,
    provider_updated_at: str | None,
    media_id: int | None,
    dedupe_match_reason: str | None,
    raw_reference_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    raw_reference_metadata_value = raw_reference_metadata or None
    collection_name_value = str(collection_name) if collection_name is not None else None
    if collection_name_value is None and isinstance(raw_reference_metadata_value, dict):
        collection_name_raw = raw_reference_metadata_value.get("collection_name")
        if collection_name_raw is not None:
            collection_name_value = str(collection_name_raw)
    metadata_parameter = _json_parameter(raw_reference_metadata_value)

    if is_pg:
        await db.execute(
            """
            INSERT INTO external_reference_items (
                source_id,
                provider,
                provider_item_key,
                provider_library_id,
                collection_key,
                collection_name,
                provider_version,
                provider_updated_at,
                media_id,
                dedupe_match_reason,
                raw_reference_metadata,
                first_imported_at,
                last_imported_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
            )
            ON CONFLICT (source_id, provider, provider_item_key) DO UPDATE SET
                provider_library_id = COALESCE(EXCLUDED.provider_library_id, external_reference_items.provider_library_id),
                collection_key = COALESCE(EXCLUDED.collection_key, external_reference_items.collection_key),
                collection_name = COALESCE(EXCLUDED.collection_name, external_reference_items.collection_name),
                provider_version = COALESCE(EXCLUDED.provider_version, external_reference_items.provider_version),
                provider_updated_at = COALESCE(EXCLUDED.provider_updated_at, external_reference_items.provider_updated_at),
                media_id = COALESCE(EXCLUDED.media_id, external_reference_items.media_id),
                dedupe_match_reason = CASE
                    WHEN EXCLUDED.media_id IS NOT NULL AND EXCLUDED.dedupe_match_reason IS NULL THEN NULL
                    ELSE COALESCE(EXCLUDED.dedupe_match_reason, external_reference_items.dedupe_match_reason)
                END,
                raw_reference_metadata = COALESCE(EXCLUDED.raw_reference_metadata, external_reference_items.raw_reference_metadata),
                last_imported_at = CURRENT_TIMESTAMP
            """,
            source_id,
            provider,
            provider_item_key,
            provider_library_id,
            collection_key,
            collection_name_value,
            provider_version,
            _naive_utc_timestamp(provider_updated_at),
            media_id,
            dedupe_match_reason,
            metadata_parameter,
        )
        row = await db.fetchrow(
            """
            SELECT *
            FROM external_reference_items
            WHERE source_id = $1 AND provider = $2 AND provider_item_key = $3
            """,
            source_id,
            provider,
            provider_item_key,
        )
        return _normalize_reference_item_row(row) or {}

    await db.execute(
        """
        INSERT INTO external_reference_items (
            source_id,
            provider,
            provider_item_key,
            provider_library_id,
            collection_key,
            collection_name,
            provider_version,
            provider_updated_at,
            media_id,
            dedupe_match_reason,
            raw_reference_metadata,
            first_imported_at,
            last_imported_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        ON CONFLICT(source_id, provider, provider_item_key) DO UPDATE SET
            provider_library_id = COALESCE(excluded.provider_library_id, external_reference_items.provider_library_id),
            collection_key = COALESCE(excluded.collection_key, external_reference_items.collection_key),
            collection_name = COALESCE(excluded.collection_name, external_reference_items.collection_name),
            provider_version = COALESCE(excluded.provider_version, external_reference_items.provider_version),
            provider_updated_at = COALESCE(excluded.provider_updated_at, external_reference_items.provider_updated_at),
            media_id = COALESCE(excluded.media_id, external_reference_items.media_id),
            dedupe_match_reason = CASE
                WHEN excluded.media_id IS NOT NULL AND excluded.dedupe_match_reason IS NULL THEN NULL
                ELSE COALESCE(excluded.dedupe_match_reason, external_reference_items.dedupe_match_reason)
            END,
            raw_reference_metadata = COALESCE(excluded.raw_reference_metadata, external_reference_items.raw_reference_metadata),
            last_imported_at = CURRENT_TIMESTAMP
        """,
        (
            source_id,
            provider,
            provider_item_key,
            provider_library_id,
            collection_key,
            collection_name_value,
            provider_version,
            provider_updated_at,
            media_id,
            dedupe_match_reason,
            metadata_parameter,
        ),
    )
    await getattr(db, "commit", lambda: None)()
    return await get_reference_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        provider_item_key=provider_item_key,
    ) or {}


async def delete_reference_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    provider_item_key: str,
) -> bool:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow(
            """
            DELETE FROM external_reference_items
            WHERE source_id = $1 AND provider = $2 AND provider_item_key = $3
            RETURNING id
            """,
            source_id,
            provider,
            provider_item_key,
        )
        return bool(row)

    cur = await db.execute(
        """
        DELETE FROM external_reference_items
        WHERE source_id = ? AND provider = ? AND provider_item_key = ?
        """,
        (source_id, provider, provider_item_key),
    )
    await getattr(db, "commit", lambda: None)()
    return int(getattr(cur, "rowcount", 0) or 0) > 0


async def record_item_event(
    db,
    *,
    external_item_id: int,
    event_type: str,
    job_id: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    payload_parameter = _json_parameter(payload or {})
    if is_pg:
        row = await db.fetchrow(
            """
            INSERT INTO external_item_events (
                external_item_id,
                event_type,
                job_id,
                payload_json
            ) VALUES ($1, $2, $3, $4)
            RETURNING *
            """,
            external_item_id,
            event_type,
            job_id,
            payload_parameter,
        )
        out = _row_to_dict(row)
        out["payload_json"] = _json_object(out.get("payload_json"))
        return out
    cur = await db.execute(
        """
        INSERT INTO external_item_events (
            external_item_id,
            event_type,
            job_id,
            payload_json
        ) VALUES (?, ?, ?, ?)
        """,
        (
            external_item_id,
            event_type,
            job_id,
            payload_parameter,
        ),
    )
    await getattr(db, "commit", lambda: None)()
    row_id = cur.lastrowid
    cur2 = await db.execute(
        "SELECT * FROM external_item_events WHERE id = ?",
        (row_id,),
    )
    row = await cur2.fetchone()
    out = _row_to_dict(row)
    out["payload_json"] = _json_object(out.get("payload_json"))
    return out


async def mark_external_item_archived(
    db,
    *,
    source_id: int,
    provider: str,
    external_id: str,
    sync_status: str = "archived_upstream_removed",
) -> dict[str, Any] | None:
    await _ensure_tables(db)
    deleted_at = _utc_now_text()
    is_pg = _is_postgres_connection(db)
    if is_pg:
        await db.execute(
            """
            UPDATE external_items
            SET sync_status = $1,
                remote_deleted_at = COALESCE(remote_deleted_at, $2),
                last_metadata_sync_at = $2
            WHERE source_id = $3 AND provider = $4 AND external_id = $5
            """,
            sync_status,
            _naive_utc_timestamp(deleted_at),
            source_id,
            provider,
            external_id,
        )
    else:
        await db.execute(
            """
            UPDATE external_items
            SET sync_status = ?,
                remote_deleted_at = COALESCE(remote_deleted_at, ?),
                last_metadata_sync_at = ?
            WHERE source_id = ? AND provider = ? AND external_id = ?
            """,
            (sync_status, deleted_at, deleted_at, source_id, provider, external_id),
        )
        await getattr(db, "commit", lambda: None)()
    return await get_external_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        external_id=external_id,
    )


async def restore_external_item_binding(
    db,
    *,
    source_id: int,
    provider: str,
    external_id: str,
    name: str | None = None,
    version: str | None = None,
    modified_at: str | None = None,
    remote_parent_id: str | None = None,
    remote_path: str | None = None,
    content_hash: str | None = None,
    current_version_number: int | None = None,
    provider_metadata: dict[str, Any] | None = None,
    sync_status: str = "active",
) -> dict[str, Any] | None:
    await _ensure_tables(db)
    restored_at = _utc_now_text()
    is_pg = _is_postgres_connection(db)
    provider_metadata_value = _json_parameter(provider_metadata or None)

    if is_pg:
        await db.execute(
            """
            UPDATE external_items
            SET sync_status = $1,
                name = COALESCE($2, name),
                version = COALESCE($3, version),
                modified_at = COALESCE($4, modified_at),
                remote_parent_id = COALESCE($5, remote_parent_id),
                remote_path = COALESCE($6, remote_path),
                hash = COALESCE($7, hash),
                current_version_number = COALESCE($8, current_version_number),
                remote_deleted_at = NULL,
                access_revoked_at = NULL,
                last_seen_at = $9,
                last_metadata_sync_at = $9,
                provider_metadata = COALESCE($10, provider_metadata)
            WHERE source_id = $11 AND provider = $12 AND external_id = $13
            """,
            sync_status,
            name,
            version,
            _naive_utc_timestamp(modified_at),
            remote_parent_id,
            remote_path,
            content_hash,
            current_version_number,
            _naive_utc_timestamp(restored_at),
            provider_metadata_value,
            source_id,
            provider,
            external_id,
        )
    else:
        await db.execute(
            """
            UPDATE external_items
            SET sync_status = ?,
                name = COALESCE(?, name),
                version = COALESCE(?, version),
                modified_at = COALESCE(?, modified_at),
                remote_parent_id = COALESCE(?, remote_parent_id),
                remote_path = COALESCE(?, remote_path),
                hash = COALESCE(?, hash),
                current_version_number = COALESCE(?, current_version_number),
                remote_deleted_at = NULL,
                access_revoked_at = NULL,
                last_seen_at = ?,
                last_metadata_sync_at = ?,
                provider_metadata = COALESCE(?, provider_metadata)
            WHERE source_id = ? AND provider = ? AND external_id = ?
            """,
            (
                sync_status,
                name,
                version,
                modified_at,
                remote_parent_id,
                remote_path,
                content_hash,
                current_version_number,
                restored_at,
                restored_at,
                provider_metadata_value,
                source_id,
                provider,
                external_id,
            ),
        )
        await getattr(db, "commit", lambda: None)()

    return await get_external_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        external_id=external_id,
    )


async def should_ingest_item(
    db, *, source_id: int, provider: str, external_id: str, version: str | None, modified_at: str | None, content_hash: str | None
) -> bool:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        row = await db.fetchrow("SELECT version, modified_at, hash FROM external_items WHERE source_id = $1 AND provider = $2 AND external_id = $3", source_id, provider, external_id)
        if not row:
            return True
        r = dict(row)
    else:
        cur = await db.execute("SELECT version, modified_at, hash FROM external_items WHERE source_id = ? AND provider = ? AND external_id = ?", (source_id, provider, external_id))
        r = await cur.fetchone()
        if not r:
            return True
        try:
            r = {"version": r[0], "modified_at": r[1], "hash": r[2]}
        except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
            r = dict(r)
    # The strongest marker present on both sides decides whether to ingest.
    if content_hash and r.get("hash"):
        return content_hash != r["hash"]
    if version and r.get("version"):
        return version != r["version"]
    if is_pg and modified_at and isinstance(r.get("modified_at"), datetime):
        try:
            return _naive_utc_timestamp(modified_at) != r["modified_at"]
        except ValueError:
            return True
    return not (modified_at and r.get("modified_at") and str(modified_at) == str(r.get("modified_at")))


async def record_ingested_item(
    db, *, source_id: int, provider: str, external_id: str, name: str | None, mime: str | None, size: int | None, version: str | None, modified_at: str | None, content_hash: str | None
) -> None:
    await upsert_external_item_binding(
        db,
        source_id=source_id,
        provider=provider,
        external_id=external_id,
        name=name,
        mime=mime,
        size=int(size or 0),
        version=version,
        modified_at=modified_at,
        content_hash=content_hash,
        sync_status="active",
        last_content_sync_at=_utc_now_text(),
    )


def _today_utc_start_str() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")


def count_connectors_jobs_today(user_id: int) -> int:
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    jm = JobManager()
    conn = jm._connect()
    try:
        if jm.backend == "postgres":
            with jm._pg_cursor(conn) as cur:  # type: ignore[attr-defined]
                cur.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE domain = %s AND owner_user_id = %s AND created_at >= %s",
                    ("connectors", str(user_id), _today_utc_start_str()),
                )
                row = cur.fetchone()
                return int(row["c"]) if row else 0
        else:
            row = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE domain = ? AND owner_user_id = ? AND created_at >= ?",
                ("connectors", str(user_id), _today_utc_start_str()),
            ).fetchone()
            return int(row[0]) if row else 0
    finally:
        with contextlib.suppress(_CONNECTORS_NONCRITICAL_EXCEPTIONS):
            conn.close()


async def list_accounts(db, user_id: int) -> list[dict[str, Any]]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch("SELECT id, provider, display_name, email, created_at FROM external_accounts WHERE user_id = $1 ORDER BY created_at DESC", user_id)
        return [dict(r) for r in rows]
    cur = await db.execute("SELECT id, provider, display_name, email, created_at FROM external_accounts WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    rows = await cur.fetchall()
    return [{"id": r[0], "provider": r[1], "display_name": r[2], "email": r[3], "created_at": r[4]} for r in rows]


async def delete_account(db, user_id: int, account_id: int) -> bool:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        await db.execute("DELETE FROM external_accounts WHERE id = $1 AND user_id = $2", account_id, user_id)
        return True
    await db.execute("DELETE FROM external_accounts WHERE id = ? AND user_id = ?", (account_id, user_id))
    await getattr(db, "commit", lambda: None)()
    return True


async def create_source(
    db,
    *,
    account_id: int,
    provider: str,
    remote_id: str,
    type_: str,
    path: str | None,
    options: dict[str, Any],
    enabled: bool = True,
) -> dict[str, Any]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    normalized_provider = str(provider or "").strip().lower()
    normalized_type = str(type_ or "").strip().lower()
    normalized_options = dict(options or {})
    if normalized_provider in REFERENCE_MANAGER_PROVIDERS:
        if normalized_type != "collection":
            raise ValueError("Reference-manager sources must use type 'collection'.")
        normalized_options["recursive"] = False
    elif normalized_type == "collection":
        raise ValueError("Source type 'collection' is only supported for reference-manager providers.")
    encoded_options = _json_parameter(normalized_options)
    if is_pg:
        row = await db.fetchrow(
            """
            INSERT INTO external_sources (account_id, provider, remote_id, type, path, options, enabled)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at
            """,
            account_id, provider, remote_id, type_, path, encoded_options, enabled,
        )
        return _source_row(row)
    cur = await db.execute(
        """
        INSERT INTO external_sources (account_id, provider, remote_id, type, path, options, enabled)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (account_id, provider, remote_id, type_, path, encoded_options, 1 if enabled else 0),
    )
    await getattr(db, "commit", lambda: None)()
    rid = cur.lastrowid
    cur2 = await db.execute("SELECT id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at FROM external_sources WHERE id = ?", (rid,))
    r = await cur2.fetchone()
    return _source_row(r)


async def list_sources(db, user_id: int) -> list[dict[str, Any]]:
    await _ensure_tables(db)
    # Join through accounts to enforce per-user scoping
    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch(
            """
            SELECT s.id, s.account_id, s.provider, s.remote_id, s.type, s.path, s.options, s.enabled, s.last_synced_at
            FROM external_sources s
            JOIN external_accounts a ON s.account_id = a.id
            WHERE a.user_id = $1
            ORDER BY s.id DESC
            """,
            user_id,
        )
        return [_source_row(r) for r in rows]
    cur = await db.execute(
        """
        SELECT s.id, s.account_id, s.provider, s.remote_id, s.type, s.path, s.options, s.enabled, s.last_synced_at
        FROM external_sources s
        JOIN external_accounts a ON s.account_id = a.id
        WHERE a.user_id = ?
        ORDER BY s.id DESC
        """,
        (user_id,),
    )
    rows = await cur.fetchall()
    return [_source_row(r) for r in rows]


async def list_sources_with_health(db: Any, user_id: int) -> list[dict[str, Any]]:
    """Return owner-scoped listing rows with the same normalized values as detail reads."""
    await _ensure_tables(db)
    rows = await fetch_owner_source_health(db, user_id, is_postgres=_is_postgres_connection(db))
    for row in rows:
        row["needs_full_rescan"] = _normalize_bool(row.get("needs_full_rescan"))
    return [_source_row(row) for row in rows]


async def list_sources_for_scheduler(db) -> list[dict[str, Any]]:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    if is_pg:
        rows = await db.fetch(
            """
            SELECT
                s.id,
                s.account_id,
                s.provider,
                s.remote_id,
                s.type,
                s.path,
                s.options,
                s.enabled,
                s.last_synced_at,
                a.user_id,
                a.email,
                st.sync_mode,
                st.cursor,
                st.cursor_kind,
                st.last_bootstrap_at,
                st.last_sync_started_at,
                st.last_sync_succeeded_at,
                st.last_sync_failed_at,
                st.last_error,
                st.retry_backoff_count,
                st.webhook_status,
                st.webhook_subscription_id,
                st.webhook_expires_at,
                st.webhook_metadata,
                st.needs_full_rescan,
                st.active_job_id,
                st.active_job_started_at
            FROM external_sources s
            JOIN external_accounts a ON s.account_id = a.id
            LEFT JOIN external_source_sync_state st ON st.source_id = s.id
            ORDER BY s.id ASC
            """
        )
        out: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data["options"] = _json_object(data.get("options"))
            data["webhook_metadata"] = _json_object(data.get("webhook_metadata"))
            out.append(data)
        return out
    cur = await db.execute(
        """
        SELECT
            s.id,
            s.account_id,
            s.provider,
            s.remote_id,
            s.type,
            s.path,
            s.options,
            s.enabled,
            s.last_synced_at,
            a.user_id,
            a.email,
            st.sync_mode,
            st.cursor,
            st.cursor_kind,
            st.last_bootstrap_at,
            st.last_sync_started_at,
            st.last_sync_succeeded_at,
            st.last_sync_failed_at,
            st.last_error,
            st.retry_backoff_count,
            st.webhook_status,
            st.webhook_subscription_id,
            st.webhook_expires_at,
            st.webhook_metadata,
            st.needs_full_rescan,
            st.active_job_id,
            st.active_job_started_at
        FROM external_sources s
        JOIN external_accounts a ON s.account_id = a.id
        LEFT JOIN external_source_sync_state st ON st.source_id = s.id
        ORDER BY s.id ASC
        """
    )
    rows = await cur.fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            out.append(
                {
                    "id": row[0],
                    "account_id": row[1],
                    "provider": row[2],
                    "remote_id": row[3],
                    "type": row[4],
                    "path": row[5],
                    "options": _json_object(row[6]),
                    "enabled": bool(row[7]),
                    "last_synced_at": row[8],
                    "user_id": row[9],
                    "email": row[10],
                    "sync_mode": row[11],
                    "cursor": row[12],
                    "cursor_kind": row[13],
                    "last_bootstrap_at": row[14],
                    "last_sync_started_at": row[15],
                    "last_sync_succeeded_at": row[16],
                    "last_sync_failed_at": row[17],
                    "last_error": row[18],
                    "retry_backoff_count": row[19],
                    "webhook_status": row[20],
                    "webhook_subscription_id": row[21],
                    "webhook_expires_at": row[22],
                    "webhook_metadata": _json_object(row[23]),
                    "needs_full_rescan": bool(row[24]) if row[24] is not None else False,
                    "active_job_id": row[25],
                    "active_job_started_at": row[26],
                }
            )
        except _CONNECTORS_NONCRITICAL_EXCEPTIONS:
            data = dict(row)
            data["options"] = _json_object(data.get("options"))
            data["webhook_metadata"] = _json_object(data.get("webhook_metadata"))
            out.append(data)
    return out


async def update_source(db, user_id: int, source_id: int, *, enabled: bool | None = None, options: dict[str, Any] | None = None) -> dict[str, Any] | None:
    await _ensure_tables(db)
    is_pg = _is_postgres_connection(db)
    # Ensure source belongs to user via join
    if is_pg:
        row = await db.fetchrow(
            "SELECT s.id, s.account_id, s.provider FROM external_sources s JOIN external_accounts a ON s.account_id = a.id WHERE s.id = $1 AND a.user_id = $2",
            source_id, user_id,
        )
        if not row:
            return None
        sets = []
        params: list[Any] = []
        if enabled is not None:
            sets.append(f"enabled = ${len(params) + 1}")
            params.append(enabled)
        if options is not None:
            normalized_options = dict(options or {})
            if str(row.get("provider") or "").strip().lower() in REFERENCE_MANAGER_PROVIDERS:
                normalized_options["recursive"] = False
            sets.append(f"options = ${len(params) + 1}")
            params.append(_json_parameter(normalized_options))
        if not sets:
            pass
        else:
            params.extend([source_id])
            set_clause = ", ".join(sets)
            source_id_param = len(params)
            update_source_sql_template = "UPDATE external_sources SET {set_clause} WHERE id = ${source_id_param}"
            update_source_sql = update_source_sql_template.format_map(locals())  # nosec B608
            await db.execute(update_source_sql, *params)
        row2 = await db.fetchrow("SELECT id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at FROM external_sources WHERE id = $1", source_id)
        return _source_row(row2)
    cur = await db.execute(
        """
        SELECT s.id, s.account_id, s.provider
        FROM external_sources s
        JOIN external_accounts a ON s.account_id = a.id
        WHERE s.id = ? AND a.user_id = ?
        """,
        (source_id, user_id),
    )
    r = await cur.fetchone()
    if not r:
        return None
    sets = []
    params: list[Any] = []
    if enabled is not None:
        sets.append("enabled = ?")
        params.append(1 if enabled else 0)
    if options is not None:
        normalized_options = dict(options or {})
        source_provider = str(r[2] or "").strip().lower()
        if source_provider in REFERENCE_MANAGER_PROVIDERS:
            normalized_options["recursive"] = False
        sets.append("options = ?")
        params.append(_json_parameter(normalized_options))
    if sets:
        params.extend([source_id])
        set_clause = ", ".join(sets)
        update_source_sql_template = "UPDATE external_sources SET {set_clause} WHERE id = ?"
        update_source_sql = update_source_sql_template.format_map(locals())  # nosec B608
        await db.execute(update_source_sql, params)
        await getattr(db, "commit", lambda: None)()
    cur2 = await db.execute("SELECT id, account_id, provider, remote_id, type, path, options, enabled, last_synced_at FROM external_sources WHERE id = ?", (source_id,))
    r2 = await cur2.fetchone()
    return _source_row(r2)


def _read_source_job(jm: JobManager, job_id: int, *, user_id: int, source_id: int) -> dict[str, Any] | None:
    """Resolve a source reservation only within its owner and source."""
    job = jm.get_job(job_id, owner_user_id=str(user_id))
    if job is None:
        return None
    payload = _json_object(job.get("payload"))
    if (
        job.get("domain") != "connectors"
        or str(job.get("owner_user_id")) != str(user_id)
        or str(payload.get("user_id")) != str(user_id)
        or str(payload.get("source_id")) != str(source_id)
    ):
        raise ConnectorJobConflict("Inconsistent source reservation")
    return job


def _admit_source_job(
    jm: JobManager,
    *,
    user_id: int,
    source_id: int,
    request_id: str | None,
    job_type: str,
    active: dict[str, Any] | None,
    replay_only: bool,
) -> dict[str, Any]:
    """Resolve a lost Jobs reply by the same scoped key used for atomic admission."""
    payload: dict[str, Any] = {"source_id": source_id, "user_id": user_id}
    key = None
    if request_id:
        payload["request_id"] = request_id
        key = f"connectors-source:{source_id}:job:{job_type}:request:{request_id}"
    scope: dict[str, Any] = {
        "domain": "connectors",
        "queue": "default",
        "job_type": job_type,
        "owner_user_id": str(user_id),
        "idempotency_key": key,
    }
    if active and key and all(active.get(field) == value for field, value in scope.items()):
        return active
    if replay_only or active:
        # A committed insert may have consumed the last quota slot or lost the
        # source to another request. Reconcile it without admitting new work.
        admitted = jm.get_job_or_archived_by_idempotency_key(**scope) if key else None
        if not admitted or admitted.get("archived"):
            if active and not replay_only:
                return active
            raise ConnectorJobQuotaExceeded("Daily import quota reached")
    else:
        try:
            admitted = jm.create_job(**scope, payload=payload, request_id=request_id, priority=5)
        except Exception:
            if not key:
                raise
            recovered = jm.get_job_or_archived_by_idempotency_key(**scope)
            if not recovered or recovered.get("archived"):
                raise
            admitted = recovered
    # No UUID-only acknowledgements. The status route reads the numeric Jobs ID.
    row = _read_source_job(jm, int(admitted["id"]), user_id=user_id, source_id=source_id)
    if not row or row.get("uuid") != admitted.get("uuid") or row.get("job_type") != job_type:
        raise ConnectorJobConflict("Job identity changed during admission")
    return row


async def _reserve_admitted_job(pool: DatabasePool, source_id: int, job_id: str) -> str:
    """Reconcile an ambiguous source commit without issuing a second Jobs insert."""
    try:
        async with pool.transaction() as db:
            state = await reserve_source_sync_job(db, source_id=source_id, job_id=job_id)
    except Exception:
        async with pool.transaction() as db:
            state = await get_source_sync_state(db, source_id=source_id)
        if not (state or {}).get("active_job_id"):
            raise
    winner = str((state or {}).get("active_job_id") or "").strip()
    if not winner:
        raise ConnectorJobConflict("Source has no active reservation")
    return winner


async def create_import_job(
    user_id: int,
    source_id: int,
    *,
    request_id: str | None = None,
    job_type: str = "import",
    replay_only: bool = False,
) -> dict[str, Any]:
    """Admit connector work or return a verified job already serving this source."""
    try:
        from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
        from tldw_Server_API.app.core.Jobs.manager import JobManager

        pool = await get_db_pool()
        jm = await asyncio.to_thread(JobManager)
        active = None
        async with pool.transaction() as db:
            if not await get_source_by_id(db, user_id, source_id):
                raise ConnectorSourceNotFound("Source not found")
            state = await get_source_sync_state(db, source_id=source_id)
            active_id = str((state or {}).get("active_job_id") or "").strip()
            if active_id:
                active = await asyncio.to_thread(
                    _read_source_job, jm, int(active_id), user_id=user_id, source_id=source_id
                )
                if not _job_is_active(active):
                    await finish_source_sync_job(db, source_id=source_id, job_id=active_id, outcome="cleared")
                    active = None

        job = await asyncio.to_thread(
            _admit_source_job,
            jm,
            user_id=user_id,
            source_id=source_id,
            request_id=request_id,
            job_type=job_type,
            active=active,
            replay_only=replay_only,
        )
        if active and (active["uuid"] == job["uuid"] or not _job_is_active(job)):
            return _format_connectors_job(active, source_id=source_id, default_type=job_type)
        # An idempotent replay can already be terminal. Never put it back in the worker's slot.
        if _job_is_active(job):
            job_id = str(job["id"])
            winner = await _reserve_admitted_job(pool, source_id, job_id)
            if winner != job_id:
                cancelled = await asyncio.to_thread(
                    jm.cancel_job,
                    int(job_id),
                    reason="superseded_by_active_source_job",
                    expected_uuid=job["uuid"],
                    expected_domain="connectors",
                    expected_job_type=job_type,
                    queued_only=True,
                )
                if not cancelled or not winner.isdecimal():
                    raise ConnectorJobConflict("Concurrent source reservation")
            # A worker can start or finish between the Jobs insert and the source commit.
            current = await asyncio.to_thread(_read_source_job, jm, int(winner), user_id=user_id, source_id=source_id)
            if not current or (winner == job_id and current["uuid"] != job["uuid"]):
                raise ConnectorJobConflict("Source reservation changed")
            if not _job_is_active(current):
                if winner != job_id:
                    raise ConnectorJobConflict("Source reservation changed")
                # A worker may already have released this slot or handed it to a successor.
                with contextlib.suppress(SourceSyncReservationLost):
                    async with pool.transaction() as db:
                        await release_source_sync_reservation(db, source_id=source_id, job_id=job_id)
            job = current
        return _format_connectors_job(job, source_id=source_id, default_type=job_type)
    except ConnectorServiceError:
        raise
    except Exception as exc:
        logger.warning("Failed to create connectors job via JobManager")
        raise ConnectorServiceError("Failed to create connectors job") from exc
