"""Durable Watchlists identities for resources referenced by memberships, history and undo."""

import json
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend
from tldw_Server_API.app.core.DB_Management.backends.postgres_sequences import advance_postgres_serial

# These historical references can survive both a hard delete and an expired tombstone.
_REFERENCE_TABLES = {
    "source": (
        "sources",
        "source_id",
        (
            "deleted_sources",
            "watchlist_sources",
            "source_groups",
            "source_tags",
            "source_seen_items",
            "scrape_run_items",
            "scraped_items",
            "watchlist_content_alerts",
            "feed_websub_subscriptions",
        ),
    ),
    "job": (
        "scrape_jobs",
        "job_id",
        (
            "deleted_jobs",
            "watchlist_schedule_retirements",
            "scrape_runs",
            "scraped_items",
            "watchlist_content_alerts",
            "watchlist_clusters",
            "watchlist_briefing_occurrences",
        ),
    ),
}


def _object_json(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return {}
    return value if isinstance(value, dict) else {}


def _reserve_legacy_source_selectors(backend: DatabaseBackend, conn: Any) -> None:
    """Reserve exact IDs in legacy JSON selectors, including tombstoned monitor scopes."""
    probe = (
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='watchlist_legacy_source_ids'"
        if backend.backend_type == BackendType.SQLITE
        else "SELECT to_regclass('watchlist_legacy_source_ids')"
    )
    if backend.execute(probe, connection=conn).scalar:
        return
    backend.execute("CREATE TABLE watchlist_legacy_source_ids (source_id BIGINT PRIMARY KEY)", connection=conn)
    offset = 0
    while True:
        rows = backend.execute(
            "SELECT 0 AS kind, user_id, id, scope_json AS value FROM scrape_jobs "
            "UNION ALL SELECT 1, user_id, job_id, payload_json FROM deleted_jobs "
            "UNION ALL SELECT 2, user_id, id, source_constraints_json FROM watchlist_content_alert_rules "
            "UNION ALL SELECT 3, user_id, id, filters_json FROM watchlist_item_saved_views "
            "ORDER BY kind, user_id, id LIMIT 256 OFFSET ?",
            (offset,),
            connection=conn,
        ).rows
        ids: set[int] = set()
        for row in rows:
            obj = _object_json(row["value"])
            if row["kind"] == 1:
                obj = _object_json(obj.get("scope_json"))
            for field in ("sources", "source_ids", "source_id"):
                values = obj.get(field, [])
                for value in values if isinstance(values, list) else [values]:
                    if (
                        isinstance(value, str)
                        and len(value.strip()) <= 19
                        and value.strip().isascii()
                        and value.strip().isdigit()
                    ):
                        value = int(value)
                    if type(value) is int and 0 < value <= 2**63 - 1:
                        ids.add(value)
        if ids:
            backend.execute_many(
                "INSERT INTO watchlist_legacy_source_ids(source_id) VALUES (?) ON CONFLICT(source_id) DO NOTHING",
                [(value,) for value in sorted(ids)],
                connection=conn,
            )
        if len(rows) < 256:
            return
        offset += len(rows)


def ensure_watchlist_identities(backend: DatabaseBackend) -> None:
    """Install ownership and high-water metadata without rebuilding either live resource table."""
    with backend.transaction() as conn:
        if backend.backend_type == BackendType.POSTGRESQL:
            backend.execute("SELECT pg_advisory_xact_lock(hashtext('watchlists-identity-upgrade'))", connection=conn)
        _reserve_legacy_source_selectors(backend, conn)
        backend.execute(
            "CREATE TABLE IF NOT EXISTS watchlist_defaults (user_id TEXT PRIMARY KEY, watchlist_id BIGINT)",
            connection=conn,
        )
        if backend.backend_type == BackendType.POSTGRESQL:
            for stmt in (
                "ALTER TABLE watchlist_defaults ENABLE ROW LEVEL SECURITY",
                "ALTER TABLE watchlist_defaults FORCE ROW LEVEL SECURITY",
                "DROP POLICY IF EXISTS watchlist_defaults_owner ON watchlist_defaults",
                "CREATE POLICY watchlist_defaults_owner ON watchlist_defaults "
                "USING (user_id = NULLIF(current_setting('app.current_user_id', true), '')) "
                "WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''))",
            ):
                backend.execute(stmt, connection=conn)
        backend.execute(
            "CREATE TABLE IF NOT EXISTS watchlist_undo_conflicts "
            "(resource TEXT NOT NULL, resource_id BIGINT NOT NULL, PRIMARY KEY(resource, resource_id))",
            connection=conn,
        )
        if backend.backend_type == BackendType.SQLITE:
            backend.execute(
                "CREATE TABLE IF NOT EXISTS watchlist_identity_highwater "
                "(resource TEXT PRIMARY KEY, highest_id INTEGER NOT NULL)",
                connection=conn,
            )
        for resource, (parent, column, references) in _REFERENCE_TABLES.items():
            tombstones = references[0]
            # A live occupant or two owners' tombstones makes ownership of the retained integer
            # references unknowable. Keep the original rows; an undo must never rebind them.
            backend.execute(
                f"INSERT INTO watchlist_undo_conflicts(resource, resource_id) "  # nosec B608 - fixed schema names
                f"SELECT ?, {column} FROM {tombstones} AS d GROUP BY {column} "
                f"HAVING COUNT(*) > 1 OR EXISTS (SELECT 1 FROM {parent} AS p WHERE p.id = d.{column}) "
                "ON CONFLICT(resource, resource_id) DO NOTHING",
                (resource,),
                connection=conn,
            )
            maxima = [f"SELECT MAX(id) AS value FROM {parent}"]  # nosec B608 - fixed schema names
            maxima.extend(f"SELECT MAX({column}) FROM {table}" for table in references)  # nosec B608
            floor_sql = "SELECT COALESCE(MAX(value), 0) FROM (" + " UNION ALL ".join(maxima) + ")"  # nosec B608
            if backend.backend_type == BackendType.POSTGRESQL:
                floor = int(backend.execute(floor_sql, connection=conn).scalar or 0)
                if floor:
                    seq = backend.execute(
                        "SELECT n.nspname AS schema, c.relname AS name "
                        "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
                        "WHERE c.oid=pg_get_serial_sequence(?, 'id')::regclass",
                        (parent,),
                        connection=conn,
                    ).first
                    if seq:
                        ident = backend.escape_identifier
                        qseq = f"{ident(seq['schema'])}.{ident(seq['name'])}"
                        state = backend.execute(f"SELECT last_value, is_called FROM {qseq}", connection=conn).first  # nosec B608
                        if state is None:
                            raise RuntimeError("Watchlist sequence state is unavailable")
                        if floor > state["last_value"] or (floor == state["last_value"] and not state["is_called"]):
                            advance_postgres_serial(
                                backend,
                                conn,
                                table_name=parent,
                                column_name="id",
                                sequence_schema=seq["schema"],
                                sequence_name=seq["name"],
                                minimum_id=floor,
                                table_schema=seq["schema"],
                            )
                continue
            if not backend.execute(
                "SELECT 1 FROM watchlist_identity_highwater WHERE resource=?", (resource,), connection=conn
            ).first:
                floor = backend.execute(floor_sql, connection=conn).scalar or 0
                backend.execute(
                    "INSERT INTO watchlist_identity_highwater(resource, highest_id) VALUES (?, ?)",
                    (resource, floor),
                    connection=conn,
                )
            backend.execute(
                f"CREATE TRIGGER IF NOT EXISTS watchlist_{resource}_highwater AFTER INSERT ON {parent} "  # nosec B608
                f"BEGIN UPDATE watchlist_identity_highwater SET highest_id=MAX(highest_id, NEW.id) "
                f"WHERE resource='{resource}'; END",
                connection=conn,
            )


def next_watchlist_id_sql(backend: DatabaseBackend, resource: str) -> str:
    """Use the native PostgreSQL serial, or advance SQLite's retained high-water mark at insert."""
    if resource == "job":
        return (
            "DEFAULT"
            if backend.backend_type == BackendType.POSTGRESQL
            else "(SELECT highest_id + 1 FROM watchlist_identity_highwater WHERE resource='job')"
        )
    if resource != "source":
        raise ValueError("Unknown Watchlists resource")
    if backend.backend_type == BackendType.POSTGRESQL:
        initial = "SELECT nextval(pg_get_serial_sequence('sources','id'))"
        following = "nextval(pg_get_serial_sequence('sources','id'))"
    else:
        initial = "SELECT highest_id + 1 FROM watchlist_identity_highwater WHERE resource='source'"
        following = "candidate.id + 1"
    return (
        f"(WITH RECURSIVE candidate(id) AS ({initial} UNION ALL SELECT {following} FROM candidate "  # nosec B608
        "JOIN watchlist_legacy_source_ids r ON r.source_id=candidate.id) SELECT MAX(id) FROM candidate)"
    )


def discard_watchlist_undo(
    backend: DatabaseBackend, resource: str, user_id: str, resource_id: int, snapshot: dict, conn: Any = None
) -> bool:
    """Compare and delete so a late undo or cleanup cannot consume a newer snapshot."""
    _, column, (tombstones, *_) = _REFERENCE_TABLES[resource]
    claimed = backend.execute(
        f"DELETE FROM {tombstones} WHERE user_id=? AND {column}=? AND expires_at=? AND payload_json=?",  # nosec B608
        (user_id, resource_id, snapshot["expires_at"], snapshot["payload_json"]),
        connection=conn,
    )
    return bool(claimed.rowcount)


def claim_watchlist_undo(
    backend: DatabaseBackend, conn: Any, resource: str, user_id: str, resource_id: int, snapshot: dict
) -> None:
    """Consume exactly the snapshot read by this request; caller rollback restores it on conflict."""
    parent, column, (tombstones, *_) = _REFERENCE_TABLES[resource]
    if not discard_watchlist_undo(backend, resource, user_id, resource_id, snapshot, conn):
        raise KeyError(f"{resource}_restore_not_found")
    conflict = backend.execute(
        f"SELECT 1 FROM {parent} WHERE id=? UNION ALL SELECT 1 FROM {tombstones} WHERE {column}=? "  # nosec B608
        "UNION ALL SELECT 1 FROM watchlist_undo_conflicts WHERE resource=? AND resource_id=? LIMIT 1",
        (resource_id, resource_id, resource, resource_id),
        connection=conn,
    ).first
    if conflict:
        raise ValueError(f"{resource}_restore_identity_conflict")
