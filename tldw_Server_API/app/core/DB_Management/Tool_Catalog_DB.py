from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.tool_catalog_schema import CATALOG_KEY

_TOOL_CATALOG_LOOKUP_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _coerce_catalog_id(catalog_id: Any) -> int | None:
    """Return a numeric catalog id when the request supplied one."""
    if catalog_id is None:
        return None
    try:
        return int(catalog_id)
    except (TypeError, ValueError):
        return None


def _row_value(row: Any, key: str, index: int) -> Any:
    """Read a value from dict-like, record-like, or tuple-like DB rows."""
    if row is None:
        return None
    if isinstance(row, Mapping):
        return row.get(key)

    keys = getattr(row, "keys", None)
    if callable(keys):
        try:
            return row[key]
        except (IndexError, KeyError, TypeError):
            pass

    if isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)):
        return row[index] if len(row) > index else None

    try:
        return row[index]
    except (IndexError, KeyError, TypeError):
        return None


async def insert_tool_catalog(
    db: Any,
    *,
    name: str,
    description: str | None,
    org_id: int | None,
    team_id: int | None,
    is_active: bool,
    postgres: bool,
) -> dict[str, Any] | None:
    """Return the inserted catalog, or None only on an exact-scope name collision."""
    sql = (
        "INSERT INTO tool_catalogs (name, description, org_id, team_id, is_active) "  # nosec B608 - fixed index expression, bound values
        "VALUES ($1, $2, $3, $4, $5) ON CONFLICT "
        + CATALOG_KEY
        + " DO NOTHING RETURNING id, name, description, org_id, team_id, is_active, created_at, updated_at"
    )
    args = (name, description, org_id, team_id, is_active)
    if postgres:
        row = await db.fetchrow(sql, *args)
        return dict(row) if row else None
    cursor = await db.execute(sql.replace("$", "?"), args)
    row = await cursor.fetchone()
    if not row:
        return None
    result = dict(zip((field[0] for field in cursor.description), row, strict=True))
    result["is_active"] = bool(result["is_active"])
    return result


async def _resolve_tool_catalog_name(
    db: Any,
    *,
    name: str,
    catalog_id: Any,
    metadata: Mapping[str, Any],
    strict: bool,
) -> int | None:
    """Resolve a catalog name using team, org, then global precedence."""
    team_id = metadata.get("team_id")
    org_id = metadata.get("org_id")
    row = None
    try:
        if team_id is not None:
            row = await db.fetchone(
                "SELECT id FROM tool_catalogs WHERE name = ? AND team_id = ?",
                name,
                team_id,
            )
        if row is None and org_id is not None:
            row = await db.fetchone(
                "SELECT id FROM tool_catalogs WHERE name = ? AND org_id = ? AND team_id IS NULL",
                name,
                org_id,
            )
        if row is None:
            row = await db.fetchone(
                "SELECT id FROM tool_catalogs WHERE name = ? AND org_id IS NULL AND team_id IS NULL",
                name,
            )
        value = _row_value(row, "id", 0)
        return int(value) if value is not None else None
    except _TOOL_CATALOG_LOOKUP_EXCEPTIONS as exc:
        logger.debug(
            "MCP catalog lookup failed: error_type={} catalog_name={} catalog_id={} team_id={} org_id={} strict={}",
            exc.__class__.__name__,
            name,
            catalog_id,
            team_id,
            org_id,
            strict,
        )
        return None


async def _resolve_tool_catalog_entries(
    db: Any,
    *,
    catalog_id: int,
    catalog_name: str | None,
    metadata: Mapping[str, Any],
    strict: bool,
) -> set[str] | None:
    """Return tool names for a resolved catalog id."""
    try:
        rows = await db.fetchall(
            "SELECT tool_name FROM tool_catalog_entries WHERE catalog_id = ?",
            catalog_id,
        )
    except _TOOL_CATALOG_LOOKUP_EXCEPTIONS as exc:
        logger.debug(
            "MCP catalog entries lookup failed: error_type={} catalog_name={} catalog_id={} team_id={} org_id={} strict={}",
            exc.__class__.__name__,
            catalog_name,
            catalog_id,
            metadata.get("team_id"),
            metadata.get("org_id"),
            strict,
        )
        return set() if strict else None

    names: set[str] = set()
    for row in rows or []:
        value = _row_value(row, "tool_name", 0)
        if isinstance(value, str):
            names.add(value)
    if names:
        return names
    return set() if strict else None


async def resolve_tool_catalog_filter_names(
    db: Any,
    *,
    catalog_name: str | None,
    catalog_id: Any,
    metadata: Mapping[str, Any] | None,
    strict: bool,
) -> set[str] | None:
    """Resolve MCP catalog request parameters into a tool-name filter.

    The AuthNZ database pool normalizes SQLite and PostgreSQL placeholder
    styles behind ``fetchone``/``fetchall``. Keeping this SQL in DB_Management
    preserves the repository database boundary while allowing the MCP runtime
    adapter and admin service to remain host-service bridges instead of query
    owners.
    """
    resolved_id = _coerce_catalog_id(catalog_id)
    if resolved_id is None and isinstance(catalog_name, str) and catalog_name.strip():
        lookup_metadata = metadata or {}
        resolved_id = await _resolve_tool_catalog_name(
            db,
            name=catalog_name.strip(),
            catalog_id=catalog_id,
            metadata=lookup_metadata,
            strict=strict,
        )

    if resolved_id is None:
        return set() if strict else None

    return await _resolve_tool_catalog_entries(
        db,
        catalog_id=resolved_id,
        catalog_name=catalog_name.strip() if isinstance(catalog_name, str) else None,
        metadata=metadata or {},
        strict=strict,
    )
