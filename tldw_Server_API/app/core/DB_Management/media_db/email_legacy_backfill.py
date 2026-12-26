"""Offline SQLite admission and repair for the legacy email backfill runner."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from email.utils import getaddresses
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.runtime.defaults import (
    build_media_runtime_config,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_backfill_ops import (
    LegacyEmailTarget,
)

_WORKER = "legacy_backfill_worker"
_TENANT = re.compile(r"(user|org):[1-9][0-9]{0,18}")
_TENANT_HELP = "Supply --tenant-id user:<positive ID> or org:<positive ID> for this Media DB."


def _valid_tenant(value: str) -> bool:
    """Use canonical API namespaces within SQLite's signed integer range."""
    return bool(_TENANT.fullmatch(value)) and int(value.split(":")[1]) <= 2**63 - 1


def _file_owner(path: Path) -> str | None:
    """Trust the configured per-user Media DB layout, never an arbitrary numeric parent."""
    if (
        path.name == DatabasePaths.MEDIA_DB_NAME
        and path.parent.parent == DatabasePaths.resolve_user_db_base_dir()
        and re.fullmatch(r"[1-9][0-9]{0,18}", path.parent.name)
    ):
        return f"user:{path.parent.name}"
    return None


def _media_owners(path: Path) -> set[str | None]:
    """Read ownership before opening the writable, schema-bootstrapping Media DB."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(Media)")}
        if not {"id", "type", "client_id"} <= columns:
            raise ValueError("--db-path must name an existing SQLite Media database.")
        # Older Media schemas can lack either ownership column.
        user = "owner_user_id" if "owner_user_id" in columns else "NULL"
        org = "org_id" if "org_id" in columns else "NULL"
        where = ["lower(type) = 'email'"]
        has_email_messages = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'email_messages'"
            ).fetchone()
            is not None
        )
        params: list[Any] = []
        if "deleted" in columns:
            if has_email_messages:
                where.append(
                    "(deleted = 0 OR EXISTS (SELECT 1 FROM email_messages em "
                    "WHERE em.media_id = Media.id AND em.tenant_id = ?))"
                )
                params.append(_WORKER)
            else:
                where.append("deleted = 0")
        if "system_operation_id" in columns:
            where.append("system_operation_id IS NULL")
        # Only compile fixed column expressions and predicates, never input values.
        rows = conn.execute(
            f"SELECT DISTINCT {org}, {user} FROM Media WHERE " + " AND ".join(where),  # nosec B608
            tuple(params),
        )
        return {
            f"org:{org_id}" if org_id is not None else f"user:{user_id}" if user_id is not None else None
            for org_id, user_id in rows
        }


def resolve_legacy_email_target(path: Path, requested: str | None) -> LegacyEmailTarget:
    """Resolve one API namespace. An operator can select among known owners."""
    path = path.resolve()
    if build_media_runtime_config().postgres_content_mode:
        raise ValueError("The legacy email runner requires a SQLite content backend.")
    if not path.is_file():
        raise ValueError("--db-path must name an existing SQLite Media database.")
    if requested is not None and not _valid_tenant(requested):
        raise ValueError(_TENANT_HELP)
    owners = _media_owners(path)
    fallback = _file_owner(path)
    if fallback and any(owner and owner.startswith("user:") and owner != fallback for owner in owners):
        raise ValueError("Media owner conflicts with the configured user path. Verify --db-path.")
    if not owners or None in owners:
        owners.discard(None)
        if owners and not fallback:
            raise ValueError(
                "Mixed scoped and unscoped email rows. Verify and restore owner_user_id or org_id before running."
            )
        if not fallback:
            fallback = requested
        if fallback is None:
            raise ValueError("Cannot determine the owner of unscoped email rows. " + _TENANT_HELP)
        owners.add(fallback)
    if requested is None and len(owners) != 1:
        raise ValueError("Multiple email owners. " + _TENANT_HELP)
    tenant = requested or next(iter(owners))
    if not tenant or tenant not in owners or not _valid_tenant(tenant):
        raise ValueError("Email owner mismatch. " + _TENANT_HELP)
    return LegacyEmailTarget(tenant, fallback)


def _move_joins(conn: sqlite3.Connection, message_id: int, tenant: str, headers: list[str]) -> None:
    """Rebind shared label and participant dictionaries without changing other messages."""
    # Shared synthetic contacts may hold a different owner's address-book name.
    names = {email.lower(): name.strip() for name, email in getaddresses(headers) if name.strip()}
    participants = conn.execute(
        "SELECT DISTINCT p.id, p.tenant_id, p.email_normalized "
        "FROM email_participants p JOIN email_message_participants j ON j.participant_id = p.id "
        "WHERE j.email_message_id = ?",
        (message_id,),
    ).fetchall()
    for old_id, owner, address in participants:
        if owner != _WORKER:
            raise ValueError("Cannot repair a cross-tenant email participant.")
        conn.execute(
            "INSERT INTO email_participants (tenant_id, email_normalized, display_name) "
            "VALUES (?, ?, ?) ON CONFLICT (tenant_id, email_normalized) DO NOTHING",
            (tenant, address, names.get(address)),
        )
        conn.execute(
            "UPDATE email_message_participants SET participant_id = "
            "(SELECT id FROM email_participants WHERE tenant_id = ? AND email_normalized = ?) "
            "WHERE email_message_id = ? AND participant_id = ?",
            (tenant, address, message_id, old_id),
        )
        conn.execute("INSERT OR IGNORE INTO temp.moved_participants VALUES (?)", (old_id,))

    labels = conn.execute(
        "SELECT l.id, l.tenant_id, l.label_key, l.label_name "
        "FROM email_labels l JOIN email_message_labels j ON j.label_id = l.id "
        "WHERE j.email_message_id = ?",
        (message_id,),
    ).fetchall()
    for old_id, owner, key, name in labels:
        if owner != _WORKER:
            raise ValueError("Cannot repair a cross-tenant email label.")
        conn.execute(
            "INSERT INTO email_labels (tenant_id, label_key, label_name) VALUES (?, ?, ?) "
            "ON CONFLICT (tenant_id, label_key) DO NOTHING",
            (tenant, key, name),
        )
        conn.execute(
            "UPDATE email_message_labels SET label_id = "
            "(SELECT id FROM email_labels WHERE tenant_id = ? AND label_key = ?) "
            "WHERE email_message_id = ? AND label_id = ?",
            (tenant, key, message_id, old_id),
        )
        conn.execute(
            "DELETE FROM email_labels WHERE id = ? AND NOT EXISTS "
            "(SELECT 1 FROM email_message_labels WHERE label_id = ?)",
            (old_id, old_id),
        )


def _worker_messages(conn: sqlite3.Connection, target: LegacyEmailTarget) -> Iterator[sqlite3.Row]:
    """Snapshot each page before modifying the indexed tenant and source columns."""
    cursor = 0
    while True:
        rows = conn.execute(
            "SELECT em.id, s.id, s.tenant_id, s.provider, s.source_key, "
            "em.from_text, em.to_text, em.cc_text, em.bcc_text "
            "FROM email_messages em JOIN Media m ON m.id = em.media_id "
            "JOIN email_sources s ON s.id = em.source_id "
            "WHERE em.tenant_id = ? AND m.system_operation_id IS NULL "
            "AND lower(m.type) = 'email' AND CASE "
            "WHEN m.org_id IS NOT NULL THEN 'org:' || m.org_id "
            "WHEN m.owner_user_id IS NOT NULL THEN 'user:' || m.owner_user_id ELSE ? END = ? "
            "AND em.id > ? ORDER BY em.id LIMIT 500",
            (_WORKER, target.fallback, target.tenant_id, cursor),
        ).fetchall()
        if not rows:
            return
        yield from rows
        cursor = rows[-1][0]


def repair_legacy_worker_messages(db: Any, target: LegacyEmailTarget) -> int:
    """Reconcile only the old worker's graph even if the real checkpoint passed it."""
    tenant = target.tenant_id
    repaired = 0
    with db.transaction() as conn:
        # Participant IDs have no reverse index. Sweep moved contacts once.
        conn.execute("CREATE TEMP TABLE moved_participants (id INTEGER PRIMARY KEY)")
        for message_id, source_id, owner, provider, key, *headers in _worker_messages(conn, target):
            if owner != _WORKER:
                raise ValueError("Cannot repair a cross-tenant email source.")
            if key == f"legacy-media:{_WORKER}":
                key = f"legacy-media:{tenant}"
            conn.execute(
                "INSERT INTO email_sources (tenant_id, provider, source_key, display_name) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (tenant_id, provider, source_key) DO NOTHING",
                (tenant, provider, key, key),
            )
            conn.execute(
                "UPDATE email_messages SET tenant_id = ?, source_id = "
                "(SELECT id FROM email_sources WHERE tenant_id = ? AND provider = ? AND source_key = ?) "
                "WHERE id = ? AND tenant_id = ?",
                (tenant, tenant, provider, key, message_id, _WORKER),
            )
            _move_joins(conn, message_id, tenant, [field for field in headers if field])
            conn.execute(
                "DELETE FROM email_sources WHERE id = ? "
                "AND NOT EXISTS (SELECT 1 FROM email_messages WHERE source_id = ?) "
                "AND NOT EXISTS (SELECT 1 FROM email_sync_state WHERE source_id = ?)",
                (source_id, source_id, source_id),
            )
            repaired += 1
        if repaired:
            conn.execute(
                "DELETE FROM email_participants WHERE tenant_id = ? "
                "AND id IN (SELECT id FROM temp.moved_participants) "
                "AND id NOT IN (SELECT participant_id FROM email_message_participants)",
                (_WORKER,),
            )
        conn.execute("DROP TABLE temp.moved_participants")
    return repaired
