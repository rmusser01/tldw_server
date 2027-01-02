from __future__ import annotations

"""
Personalization_DB

SQLite wrapper for per-user personalization data:
 - profiles
 - usage_events
 - semantic_memories
 - episodic_memories
 - topic_profiles

This module encapsulates raw SQL per project guidelines.
"""

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    require_trusted_database_parent_exists,
)
from tldw_Server_API.app.core.DB_Management.sql_utils import STRIP_CHARS, split_sql_statements
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError

_SCHEMA_REVISION = 2

_OWNER_TABLES = (
    "usage_events",
    "semantic_memories",
    "episodic_memories",
    "topic_profiles",
    "companion_activity_events",
    "companion_knowledge_cards",
    "companion_goals",
)
OWNER_TABLES = _OWNER_TABLES

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS personalization_legacy_imports (
    user_id TEXT NOT NULL,
    storage_id TEXT NOT NULL,
    PRIMARY KEY (user_id, storage_id)
);

CREATE TABLE IF NOT EXISTS profiles (
    user_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 0,
    alpha REAL NOT NULL DEFAULT 0.2,
    beta REAL NOT NULL DEFAULT 0.6,
    gamma REAL NOT NULL DEFAULT 0.2,
    recency_half_life_days INTEGER NOT NULL DEFAULT 14,
    proactive_enabled INTEGER NOT NULL DEFAULT 1,
    proactive_frequency TEXT NOT NULL DEFAULT 'normal',
    proactive_types TEXT,
    quiet_hours_start TEXT,
    quiet_hours_end TEXT,
    response_style TEXT NOT NULL DEFAULT 'balanced',
    preferred_format TEXT NOT NULL DEFAULT 'auto',
    session_continuity_enabled INTEGER NOT NULL DEFAULT 1,
    session_summaries_enabled INTEGER NOT NULL DEFAULT 1,
    companion_reflections_enabled INTEGER NOT NULL DEFAULT 1,
    companion_daily_reflections_enabled INTEGER NOT NULL DEFAULT 1,
    companion_weekly_reflections_enabled INTEGER NOT NULL DEFAULT 1,
    purged_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_events (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    resource_id TEXT,
    tags TEXT,
    metadata TEXT,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id)
);
CREATE INDEX IF NOT EXISTS idx_usage_user_ts ON usage_events(user_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS semantic_memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT,
    pinned INTEGER NOT NULL DEFAULT 0,
    hidden INTEGER NOT NULL DEFAULT 0,
    last_validated TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id)
);
CREATE INDEX IF NOT EXISTS idx_semantic_user ON semantic_memories(user_id);
CREATE INDEX IF NOT EXISTS idx_semantic_user_created_id
    ON semantic_memories(user_id, created_at DESC, id);

CREATE TABLE IF NOT EXISTS episodic_memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    summary TEXT NOT NULL,
    event_id TEXT,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id)
);
CREATE INDEX IF NOT EXISTS idx_episodic_user_ts ON episodic_memories(user_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS topic_profiles (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    label TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0,
    centroid_embedding BLOB,
    last_seen TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id)
);
CREATE INDEX IF NOT EXISTS idx_topics_user ON topic_profiles(user_id);
CREATE INDEX IF NOT EXISTS idx_topics_score ON topic_profiles(user_id, score DESC);

CREATE TABLE IF NOT EXISTS companion_activity_events (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    surface TEXT NOT NULL,
    dedupe_key TEXT NOT NULL,
    tags TEXT,
    provenance_json TEXT NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id),
    UNIQUE(user_id, dedupe_key)
);
CREATE INDEX IF NOT EXISTS idx_companion_activity_user_created
    ON companion_activity_events(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS companion_knowledge_cards (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    card_type TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id),
    UNIQUE(user_id, card_type, title)
);
CREATE INDEX IF NOT EXISTS idx_companion_knowledge_user_score
    ON companion_knowledge_cards(user_id, score DESC, updated_at DESC);

CREATE TABLE IF NOT EXISTS companion_goals (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    goal_type TEXT NOT NULL,
    config_json TEXT NOT NULL,
    progress_json TEXT NOT NULL,
    origin_kind TEXT NOT NULL DEFAULT 'manual',
    progress_mode TEXT NOT NULL DEFAULT 'manual',
    derivation_key TEXT,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES profiles(user_id)
);
CREATE INDEX IF NOT EXISTS idx_companion_goals_user_updated
    ON companion_goals(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS personal_context_profile_keys (
    profile_id TEXT PRIMARY KEY,
    key_version INTEGER NOT NULL,
    integrity_key_version INTEGER NOT NULL,
    wrapped_profile_key BLOB NOT NULL,
    wrap_nonce BLOB NOT NULL,
    wrapped_integrity_key BLOB NOT NULL,
    integrity_wrap_nonce BLOB NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_context_object_versions (
    profile_id TEXT NOT NULL,
    object_type TEXT NOT NULL,
    object_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    parent_version_id TEXT,
    schema_version INTEGER NOT NULL,
    algorithm TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    nonce BLOB NOT NULL,
    wrapped_dek BLOB NOT NULL,
    wrapped_dek_nonce BLOB NOT NULL,
    ciphertext BLOB NOT NULL,
    integrity_tag TEXT NOT NULL,
    payload_size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, object_type, object_id, version_id)
);

CREATE TABLE IF NOT EXISTS personal_context_object_heads (
    profile_id TEXT NOT NULL,
    object_type TEXT NOT NULL,
    object_id TEXT NOT NULL,
    current_version_id TEXT NOT NULL,
    PRIMARY KEY (profile_id, object_type, object_id)
);

CREATE TABLE IF NOT EXISTS personal_context_runtime_heads (
    profile_id TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    current_version_id TEXT NOT NULL,
    PRIMARY KEY (profile_id, scope_id)
);

CREATE TABLE IF NOT EXISTS personal_context_receipts (
    profile_id TEXT NOT NULL,
    receipt_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, receipt_id)
);

CREATE TABLE IF NOT EXISTS personal_context_publication_profiles (
    profile_id TEXT PRIMARY KEY,
    next_sequence INTEGER NOT NULL CHECK (next_sequence >= 1),
    activation_covered_through_sequence INTEGER NOT NULL DEFAULT 0,
    purge_generation INTEGER NOT NULL CHECK (purge_generation >= 0),
    activation_epoch TEXT,
    continuity_token TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_context_publication_relay_leases (
    profile_id TEXT PRIMARY KEY,
    owner_token TEXT NOT NULL,
    expires_at_ns INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_context_activations (
    activation_id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    baseline_digest TEXT NOT NULL,
    purge_generation INTEGER NOT NULL CHECK (purge_generation >= 0),
    publication_watermark INTEGER NOT NULL CHECK (publication_watermark >= 0),
    state TEXT NOT NULL CHECK (state IN ('prepared','installed','active','expired')),
    sync_receipt_id TEXT,
    home_server_cursor INTEGER,
    activation_epoch TEXT,
    continuity_token TEXT,
    algorithm TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    nonce BLOB NOT NULL,
    wrapped_dek BLOB NOT NULL,
    wrapped_dek_nonce BLOB NOT NULL,
    ciphertext BLOB NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_personal_context_activation_device
    ON personal_context_activations(profile_id, device_id, created_at);
CREATE TABLE IF NOT EXISTS personal_context_activation_devices (
    activation_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    baseline_digest TEXT NOT NULL,
    local_receipt_id TEXT NOT NULL,
    sync_ack_receipt_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (activation_id, device_id)
);

CREATE TABLE IF NOT EXISTS personal_context_publication_relay_attention (
    profile_id TEXT NOT NULL,
    profile_publication_sequence INTEGER NOT NULL,
    error_code TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, profile_publication_sequence)
);

CREATE TABLE IF NOT EXISTS personal_context_purge_cleanup_intents (
    intent_id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    old_generation_through INTEGER NOT NULL CHECK (old_generation_through >= 0),
    purge_generation INTEGER NOT NULL CHECK (purge_generation = old_generation_through + 1),
    origin TEXT NOT NULL CHECK (origin = 'direct_confirmed_full_profile_purge'),
    state TEXT NOT NULL CHECK (state IN ('pending','claimed','complete')),
    owner_token TEXT,
    claim_expires_at_ns INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    CHECK (
        (state = 'pending' AND owner_token IS NULL AND claim_expires_at_ns IS NULL AND completed_at IS NULL)
        OR (state = 'claimed' AND owner_token IS NOT NULL AND claim_expires_at_ns IS NOT NULL AND completed_at IS NULL)
        OR (state = 'complete' AND owner_token IS NOT NULL AND claim_expires_at_ns IS NULL AND completed_at IS NOT NULL)
    ),
    UNIQUE (profile_id, purge_generation)
);

CREATE TABLE IF NOT EXISTS personal_context_publication_batches (
    profile_id TEXT NOT NULL,
    profile_publication_sequence INTEGER NOT NULL,
    publication_batch_id TEXT NOT NULL,
    purge_generation INTEGER NOT NULL,
    batch_size INTEGER NOT NULL CHECK (batch_size >= 1),
    status TEXT NOT NULL CHECK (status IN ('pending','relaying','complete','covered_by_activation','purge_terminal')),
    activation_id TEXT,
    baseline_digest TEXT,
    sync_receipt_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, profile_publication_sequence),
    UNIQUE (profile_id, publication_batch_id)
);

CREATE TABLE IF NOT EXISTS personal_context_publication_rows (
    profile_id TEXT NOT NULL,
    profile_publication_sequence INTEGER NOT NULL,
    publication_batch_id TEXT NOT NULL,
    batch_ordinal INTEGER NOT NULL CHECK (batch_ordinal >= 0),
    batch_size INTEGER NOT NULL CHECK (batch_size >= 1),
    purge_generation INTEGER NOT NULL CHECK (purge_generation >= 0),
    role TEXT NOT NULL CHECK (role IN ('semantic','manifest','purge_barrier')),
    opaque_object_id TEXT NOT NULL,
    opaque_version_id TEXT NOT NULL,
    operation TEXT NOT NULL CHECK (operation IN ('upsert','tombstone')),
    algorithm TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    nonce BLOB NOT NULL,
    wrapped_dek BLOB NOT NULL,
    wrapped_dek_nonce BLOB NOT NULL,
    ciphertext BLOB NOT NULL,
    integrity_tag TEXT NOT NULL,
    payload_size_bytes INTEGER NOT NULL CHECK (payload_size_bytes >= 0),
    deterministic_envelope_id TEXT NOT NULL,
    sync_server_cursor INTEGER,
    row_state TEXT NOT NULL CHECK (row_state IN ('pending','staged','acknowledged','shredded')),
    PRIMARY KEY (profile_id, profile_publication_sequence, batch_ordinal),
    UNIQUE (profile_id, deterministic_envelope_id),
    FOREIGN KEY (profile_id, profile_publication_sequence)
        REFERENCES personal_context_publication_batches(profile_id, profile_publication_sequence)
);

CREATE TABLE IF NOT EXISTS personal_context_ingress_receipts (
    dataset_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    client_envelope_id TEXT NOT NULL,
    canonical_payload_digest TEXT NOT NULL,
    purge_generation INTEGER NOT NULL CHECK (purge_generation >= 0),
    wire_entity_version TEXT NOT NULL,
    resulting_object_id TEXT NOT NULL,
    resulting_version_id TEXT NOT NULL,
    resulting_manifest_revision INTEGER NOT NULL CHECK (resulting_manifest_revision >= 0),
    resulting_manifest_version_id TEXT NOT NULL,
    publication_batch_id TEXT NOT NULL,
    profile_publication_sequence INTEGER NOT NULL CHECK (profile_publication_sequence >= 1),
    receipt_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (dataset_id, device_id, client_envelope_id),
    UNIQUE (receipt_id)
);

CREATE INDEX IF NOT EXISTS idx_personal_context_heads_type
    ON personal_context_object_heads(profile_id, object_type, object_id);
CREATE INDEX IF NOT EXISTS idx_personal_context_publication_rows_state
    ON personal_context_publication_rows(profile_id, row_state, profile_publication_sequence, batch_ordinal);
CREATE INDEX IF NOT EXISTS idx_personal_context_publication_batches_status
    ON personal_context_publication_batches(profile_id, status, profile_publication_sequence);
CREATE INDEX IF NOT EXISTS idx_personal_context_purge_cleanup_state
    ON personal_context_purge_cleanup_intents(state, created_at, intent_id);
"""


_COMPANION_ACTIVITY = """
    SELECT id, event_type, source_type, source_id, surface, tags,
           provenance_json, metadata_json, created_at
    FROM companion_activity_events WHERE user_id = ?
"""
_COMPANION_CARDS = """
    SELECT id, card_type, title, summary, evidence_json, score, status, updated_at
    FROM companion_knowledge_cards WHERE user_id = ?
"""
_COMPANION_GOALS = """
    SELECT id, title, description, goal_type, config_json, progress_json,
           origin_kind, progress_mode, derivation_key, evidence_json,
           status, created_at, updated_at
    FROM companion_goals WHERE user_id = ?
"""
_EVIDENCE_IDS = " AND id IN (SELECT value FROM json_each(?))"
_EVIDENCE_BATCH_SIZE = 500


def _companion_activity(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "event_type": row["event_type"],
        "source_type": row["source_type"],
        "source_id": row["source_id"],
        "surface": row["surface"],
        "tags": json.loads(row["tags"]) if row["tags"] else [],
        "provenance": json.loads(row["provenance_json"] or "{}"),
        "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else {},
        "created_at": row["created_at"],
    }


def _companion_card(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "card_type": row["card_type"],
        "title": row["title"],
        "summary": row["summary"],
        "evidence": json.loads(row["evidence_json"] or "[]"),
        "score": float(row["score"]),
        "status": row["status"],
        "updated_at": row["updated_at"],
    }


def _companion_goal(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "description": row["description"],
        "goal_type": row["goal_type"],
        "config": json.loads(row["config_json"] or "{}"),
        "progress": json.loads(row["progress_json"] or "{}"),
        "origin_kind": row["origin_kind"],
        "progress_mode": row["progress_mode"],
        "derivation_key": row["derivation_key"],
        "evidence": json.loads(row["evidence_json"] or "[]"),
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class UsageEvent:
    user_id: str
    type: str
    resource_id: str | None = None
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    timestamp: str | None = None


@dataclass
class SemanticMemory:
    user_id: str
    content: str
    tags: list[str] | None = None
    pinned: bool = False


class PersonalizationDB:
    @classmethod
    def for_path(cls, db_path: str | Path) -> PersonalizationDB:
        return cls(Path(db_path))

    @classmethod
    def for_user(cls, user_id: str | int) -> PersonalizationDB:
        return cls.for_path(DatabasePaths.get_personalization_db_path(user_id))

    def __init__(self, db_path: str | Path) -> None:
        try:
            resolved_path = require_trusted_database_parent_exists(
                db_path,
                label="personalization database",
                missing_parent_message="PersonalizationDB parent directory must already exist",
            )
        except InvalidStoragePathError as exc:
            raise ValueError("PersonalizationDB path must stay within trusted database roots") from exc
        self.db_path = str(resolved_path)
        self._lock = threading.RLock()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            configure_sqlite_connection(conn)
        except Exception as pragma_error:
            _ = pragma_error  # proceed with defaults if pragmas fail
        try:
            secure_delete = conn.execute("PRAGMA secure_delete = ON").fetchone()
            if secure_delete is None or int(secure_delete[0]) != 1:
                logger.warning(
                    "SQLite secure_delete is unavailable for PersonalizationDB; "
                    "encrypted Personal Context values remain protected"
                )
        except (sqlite3.Error, TypeError, ValueError) as exc:
            logger.warning(
                "Could not enable SQLite secure_delete for PersonalizationDB: {}",
                exc,
            )
        return conn

    def _ensure_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                if self._schema_is_current(conn):
                    return
                conn.execute("BEGIN IMMEDIATE")
                if self._schema_is_current(conn):
                    return
                # Execute statements individually so the schema and its revision commit together.
                for statement in split_sql_statements(_SCHEMA_SQL):
                    conn.execute(statement)
                self._migrate_schema(conn)
                # Preserve a pre-upgrade purge even after opt-in clears profiles.purged_at.
                conn.execute(
                    "INSERT INTO personalization_legacy_imports (user_id, storage_id) "
                    "SELECT user_id, '*' FROM profiles WHERE purged_at IS NOT NULL ON CONFLICT DO NOTHING"
                )
                conn.execute("CREATE TABLE IF NOT EXISTS personalization_schema_migrations (revision INTEGER PRIMARY KEY)")
                conn.execute("INSERT INTO personalization_schema_migrations (revision) VALUES (?)", (_SCHEMA_REVISION,))
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _schema_is_current(conn: sqlite3.Connection) -> bool:
        """Check this file's revision without claiming SQLite's shared user_version field."""
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='personalization_schema_migrations'"
        ).fetchone()
        return table is not None and conn.execute(
            "SELECT 1 FROM personalization_schema_migrations WHERE revision = ?", (_SCHEMA_REVISION,)
        ).fetchone() is not None

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Open one parameterized transaction on this user's database."""

        with self._lock:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
                yield connection
                connection.commit()
                self._truncate_wal_if_possible(connection)
            except BaseException:
                try:
                    connection.rollback()
                except sqlite3.Error as rollback_error:
                    logger.opt(exception=rollback_error).error(
                        "PersonalizationDB rollback failed for {}",
                        self.db_path,
                    )
                raise
            finally:
                connection.close()

    @staticmethod
    def _truncate_wal_if_possible(connection: sqlite3.Connection) -> bool:
        """Release checkpointed WAL history without waiting on active readers."""

        try:
            mode = connection.execute("PRAGMA main.journal_mode").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                return True
            prior_timeout = connection.execute("PRAGMA busy_timeout").fetchone()
            connection.execute("PRAGMA busy_timeout = 0")
            try:
                checkpoint = connection.execute("PRAGMA main.wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                timeout = 5000 if prior_timeout is None else int(prior_timeout[0])
                connection.execute(f"PRAGMA busy_timeout = {timeout}")
            return checkpoint is not None and int(checkpoint[0]) == 0
        except (sqlite3.Error, TypeError, ValueError):
            return False

    def checkpoint_retention_history(self) -> bool:
        """Rewrite free pages and require an empty application-owned WAL."""

        with self._lock:
            connection = self._connect()
            try:
                if not self.retention_prerequisites_verified(connection):
                    return False
                connection.execute("VACUUM")
                freelist = connection.execute("PRAGMA freelist_count").fetchone()
                if freelist is None or int(freelist[0]) != 0:
                    return False
                prior_timeout = connection.execute("PRAGMA busy_timeout").fetchone()
                connection.execute("PRAGMA busy_timeout = 0")
                try:
                    checkpoint = connection.execute(
                        "PRAGMA wal_checkpoint(TRUNCATE)"
                    ).fetchone()
                finally:
                    timeout = 5000 if prior_timeout is None else int(prior_timeout[0])
                    connection.execute(f"PRAGMA busy_timeout = {timeout}")
                if checkpoint is None or tuple(map(int, checkpoint)) != (0, 0, 0):
                    return False
                wal_path = Path(f"{self.db_path}-wal")
                return not wal_path.exists() or wal_path.stat().st_size == 0
            except (OSError, sqlite3.Error, TypeError, ValueError):
                return False
            finally:
                connection.close()

    @staticmethod
    def retention_prerequisites_verified(connection: sqlite3.Connection) -> bool:
        """Return whether destructive retention work is safe on this connection."""

        try:
            secure_delete = connection.execute("PRAGMA secure_delete").fetchone()
            journal_mode = connection.execute("PRAGMA journal_mode").fetchone()
            return (
                secure_delete is not None
                and int(secure_delete[0]) == 1
                and journal_mode is not None
                and str(journal_mode[0]).lower() == "wal"
            )
        except (sqlite3.Error, TypeError, ValueError):
            return False

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Add columns that may be missing in databases created before schema updates."""
        migrations: list[tuple[str, str, str]] = [
            # (table, column, column_def)
            ("profiles", "proactive_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "proactive_frequency", "TEXT NOT NULL DEFAULT 'normal'"),
            ("profiles", "proactive_types", "TEXT"),
            ("profiles", "quiet_hours_start", "TEXT"),
            ("profiles", "quiet_hours_end", "TEXT"),
            ("profiles", "response_style", "TEXT NOT NULL DEFAULT 'balanced'"),
            ("profiles", "preferred_format", "TEXT NOT NULL DEFAULT 'auto'"),
            ("profiles", "session_continuity_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "session_summaries_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "companion_reflections_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "companion_daily_reflections_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "companion_weekly_reflections_enabled", "INTEGER NOT NULL DEFAULT 1"),
            ("profiles", "purged_at", "TEXT"),
            ("semantic_memories", "hidden", "INTEGER NOT NULL DEFAULT 0"),
            ("semantic_memories", "last_validated", "TEXT"),
            ("topic_profiles", "centroid_embedding", "BLOB"),
            ("companion_goals", "origin_kind", "TEXT NOT NULL DEFAULT 'manual'"),
            ("companion_goals", "progress_mode", "TEXT NOT NULL DEFAULT 'manual'"),
            ("companion_goals", "derivation_key", "TEXT"),
            ("companion_goals", "evidence_json", "TEXT NOT NULL DEFAULT '[]'"),
            (
                "personal_context_ingress_receipts",
                "wire_entity_version",
                "TEXT NOT NULL DEFAULT ''",
            ),
        ]
        existing = {
            table: {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for table in dict.fromkeys(table for table, _, _ in migrations)
        }
        for table, column, col_def in migrations:
            if column not in existing[table]:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def recover_legacy_owner(self, user_id: str, storage_id: str) -> None:
        """Import one owner's historical rows once, retaining current preferences and deletions."""
        # A migrated owner can be read without taking SQLite's writer lock.
        with closing(self._connect()) as conn:
            if conn.execute(
                "SELECT 1 FROM personalization_legacy_imports WHERE user_id = ? AND storage_id IN (?, '*')",
                (user_id, storage_id),
            ).fetchone():
                return
        source = DatabasePaths.resolve_user_base_directory(storage_id) / DatabasePaths.PERSONALIZATION_DB_NAME
        source = require_trusted_database_parent_exists(source, label="legacy personalization database")
        if source.resolve() == Path(self.db_path).resolve():
            return
        with self.transaction(immediate=True) as conn:
            claimed = conn.execute(
                "INSERT INTO personalization_legacy_imports (user_id, storage_id) VALUES (?, ?) ON CONFLICT DO NOTHING",
                (user_id, storage_id),
            )
            if not claimed.rowcount:
                return
            # Keep this receipt across purges and re-enablement. Otherwise a later
            # open would resurrect deleted rows from the read-only source.
            profile = conn.execute(
                "SELECT purged_at, updated_at FROM profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            # A concurrent purge can commit after the read-only check above.
            if (profile and profile["purged_at"]) or conn.execute(
                "SELECT 1 FROM personalization_legacy_imports WHERE user_id = ? AND storage_id = '*'",
                (user_id,),
            ).fetchone():
                return
            conn.execute("ATTACH DATABASE ? AS historical", (source.as_uri() + "?mode=ro",))
            hist_profile_cols = {row["name"] for row in conn.execute("PRAGMA historical.table_info(profiles)")}
            if not hist_profile_cols or "user_id" not in hist_profile_cols:
                return
            hist_profile = conn.execute(
                "SELECT * FROM historical.profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if hist_profile is None:
                return
            hist_purged_at = hist_profile["purged_at"] if "purged_at" in hist_profile_cols else None
            hist_updated_at = hist_profile["updated_at"] if "updated_at" in hist_profile_cols else None
            if hist_purged_at and profile is not None:
                main_updated_at = profile["updated_at"]
                if not main_updated_at or str(hist_purged_at) >= str(main_updated_at):
                    for owner_table in _OWNER_TABLES:
                        delete_sql = f"DELETE FROM main.{owner_table} WHERE user_id = ?"  # nosec B608 -- fixed _OWNER_TABLES tuple
                        conn.execute(delete_sql, (user_id,))
                    effective_updated = hist_updated_at or hist_purged_at
                    conn.execute(
                        "UPDATE main.profiles SET enabled = 0, purged_at = ?, updated_at = ? WHERE user_id = ?",
                        (hist_purged_at, effective_updated, user_id),
                    )
                    conn.execute(
                        "INSERT INTO personalization_legacy_imports (user_id, storage_id) VALUES (?, '*') "
                        "ON CONFLICT DO NOTHING",
                        (user_id,),
                    )
                    return
            # Carry the owner's receipts forward too. A legacy store may
            # already have absorbed another file before this store existed.
            for table in ("profiles", "personalization_legacy_imports", *_OWNER_TABLES):
                # Old files may lack entire tables or newer columns, and column
                # order differs between fresh schemas and ALTER TABLE upgrades.
                old = {row["name"] for row in conn.execute(f"PRAGMA historical.table_info({table})")}
                if not old or "user_id" not in old:
                    continue
                columns = ", ".join(
                    name
                    for row in conn.execute(f"PRAGMA main.table_info({table})")
                    if (name := row["name"]) in old and name.isidentifier()
                )
                if not columns:
                    continue
                # Identifiers come from the fixed table list and local schema.
                statement = (
                    "INSERT INTO main.{table} ({columns}) SELECT {columns} FROM historical.{table} "
                    "WHERE user_id = ? ON CONFLICT DO NOTHING"
                )
                conn.execute(statement.format(table=table, columns=columns), (user_id,))

            # A read-only source may predate import receipts. Preserve the purge
            # of the winning profile before a later opt-in clears purged_at.
            if hist_purged_at:
                conn.execute(
                    "INSERT INTO personalization_legacy_imports (user_id, storage_id) VALUES (?, '*') "
                    "ON CONFLICT DO NOTHING",
                    (user_id,),
                )
            else:
                conn.execute(
                    "INSERT INTO personalization_legacy_imports (user_id, storage_id) "
                    "SELECT user_id, '*' FROM profiles WHERE user_id = ? AND purged_at IS NOT NULL "
                    "ON CONFLICT DO NOTHING",
                    (user_id,),
                )

    # Profiles
    def list_profile_user_ids(self) -> list[str]:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("SELECT user_id FROM profiles ORDER BY updated_at DESC, user_id ASC")
                return [str(row["user_id"]) for row in cur.fetchall() if str(row["user_id"]).strip()]
            finally:
                conn.close()

    @staticmethod
    def _ensure_profile(conn: sqlite3.Connection, user_id: str) -> None:
        """Create the default opt-out profile inside the caller's transaction."""
        conn.execute(
            """
            INSERT INTO profiles (user_id, enabled, alpha, beta, gamma, recency_half_life_days, updated_at)
            VALUES (?, 0, 0.2, 0.6, 0.2, 14, ?)
            ON CONFLICT(user_id) DO NOTHING
            """,
            (str(user_id), _utcnow_iso()),
        )

    def get_or_create_profile(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                query = "SELECT * FROM profiles WHERE user_id = ?"
                params = (str(user_id),)
                row = conn.execute(query, params).fetchone()
                if row is None:
                    self._ensure_profile(conn, user_id)
                    row = conn.execute(query, params).fetchone()
                return dict(row)
            finally:
                conn.close()

    def update_profile(self, user_id: str, **fields) -> dict[str, Any]:
        # Ensure row exists
        self.get_or_create_profile(user_id)
        if not fields:
            return self.get_or_create_profile(user_id)
        allowed = {
            "enabled",
            "alpha",
            "beta",
            "gamma",
            "recency_half_life_days",
            "proactive_enabled",
            "proactive_frequency",
            "proactive_types",
            "quiet_hours_start",
            "quiet_hours_end",
            "response_style",
            "preferred_format",
            "session_continuity_enabled",
            "session_summaries_enabled",
            "companion_reflections_enabled",
            "companion_daily_reflections_enabled",
            "companion_weekly_reflections_enabled",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_or_create_profile(user_id)

        # Clamp weight fields to [0.0, 1.0]
        for wk in ("alpha", "beta", "gamma"):
            if wk in updates:
                updates[wk] = max(0.0, min(1.0, float(updates[wk])))
        # Normalize alpha+beta+gamma to sum <= 1.0
        weight_keys = [k for k in ("alpha", "beta", "gamma") if k in updates]
        if weight_keys:
            # Merge with existing to check total
            current = self.get_or_create_profile(user_id)
            a = float(updates.get("alpha", current.get("alpha", 0.2)))
            b = float(updates.get("beta", current.get("beta", 0.6)))
            g = float(updates.get("gamma", current.get("gamma", 0.2)))
            total = a + b + g
            if total > 1.0 and total > 0:
                a, b, g = a / total, b / total, g / total
                # When normalizing, write back all three to keep them consistent
                updates["alpha"] = a
                updates["beta"] = b
                updates["gamma"] = g
            else:
                # No normalization needed - write back only changed keys
                if "alpha" in updates:
                    updates["alpha"] = a
                if "beta" in updates:
                    updates["beta"] = b
                if "gamma" in updates:
                    updates["gamma"] = g

        # Clamp recency_half_life_days to [1, 365]
        if "recency_half_life_days" in updates:
            updates["recency_half_life_days"] = max(1, min(365, int(updates["recency_half_life_days"])))

        # Clear purged_at when re-enabling
        if updates.get("enabled") == 1:
            updates["purged_at"] = None

        updates["updated_at"] = _utcnow_iso()
        set_clause = ", ".join([f"{k} = ?" for k in updates])
        params = list(updates.values()) + [str(user_id)]
        update_profile_sql_template = "UPDATE profiles SET {set_clause} WHERE user_id = ?"
        update_profile_sql = update_profile_sql_template.format_map(locals())  # nosec B608
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(update_profile_sql, params)
                conn.commit()
            finally:
                conn.close()
        return self.get_or_create_profile(user_id)

    # Usage events
    def insert_usage_event(self, evt: UsageEvent) -> str:
        import uuid

        self.get_or_create_profile(evt.user_id)
        eid = uuid.uuid4().hex
        ts = evt.timestamp or _utcnow_iso()
        tags_json = json.dumps(evt.tags) if evt.tags else None
        meta_json = json.dumps(evt.metadata) if evt.metadata else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO usage_events (id, user_id, timestamp, type, resource_id, tags, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        str(evt.user_id),
                        ts,
                        evt.type,
                        evt.resource_id,
                        tags_json,
                        meta_json,
                    ),
                )
                conn.commit()
                return eid
            finally:
                conn.close()

    # Memories
    def add_semantic_memory(self, mem: SemanticMemory) -> str:
        import uuid

        self.get_or_create_profile(mem.user_id)
        mid = uuid.uuid4().hex
        tags_json = json.dumps(mem.tags) if mem.tags else None
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO semantic_memories (id, user_id, content, tags, pinned, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (mid, str(mem.user_id), mem.content, tags_json, int(mem.pinned or 0), _utcnow_iso()),
                )
                conn.commit()
                return mid
            finally:
                conn.close()

    def delete_memory(self, memory_id: str, user_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM semantic_memories WHERE id = ? AND user_id = ?",
                    (str(memory_id), str(user_id)),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def get_memory(self, memory_id: str, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT id, content, tags, pinned, hidden, created_at FROM semantic_memories WHERE id = ? AND user_id = ?",
                    (str(memory_id), str(user_id)),
                )
                r = cur.fetchone()
                if not r:
                    return None
                return {
                    "id": r["id"],
                    "type": "semantic",
                    "content": r["content"],
                    "pinned": bool(r["pinned"]),
                    "hidden": bool(r["hidden"]),
                    "tags": (json.loads(r["tags"]) if r["tags"] else None),
                    "timestamp": datetime.fromisoformat(r["created_at"]) if r["created_at"] else None,
                }
            finally:
                conn.close()

    def update_memory(self, memory_id: str, user_id: str, **fields) -> dict[str, Any] | None:
        allowed = {"content", "pinned", "hidden", "tags"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_memory(memory_id, user_id)
        # Serialize tags to JSON
        if "tags" in updates:
            updates["tags"] = json.dumps(updates["tags"]) if updates["tags"] is not None else None
        if "pinned" in updates:
            updates["pinned"] = int(bool(updates["pinned"]))
        if "hidden" in updates:
            updates["hidden"] = int(bool(updates["hidden"]))
        set_clause = ", ".join([f"{k} = ?" for k in updates])
        params = list(updates.values()) + [str(memory_id), str(user_id)]
        update_memory_sql_template = "UPDATE semantic_memories SET {set_clause} WHERE id = ? AND user_id = ?"
        update_memory_sql = update_memory_sql_template.format_map(locals())  # nosec B608
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    update_memory_sql,
                    params,
                )
                conn.commit()
                if cur.rowcount == 0:
                    return None
            finally:
                conn.close()
        return self.get_memory(memory_id, user_id)

    def validate_memories(self, user_id: str, memory_ids: list[str]) -> int:
        """Mark memories as validated by setting last_validated timestamp. Returns count updated."""
        if not memory_ids:
            return 0
        now = _utcnow_iso()
        placeholders = ", ".join(["?"] * len(memory_ids))
        params: list[Any] = [now, str(user_id)] + [str(mid) for mid in memory_ids]
        memory_ids_clause = f"({placeholders})"
        validate_sql_template = (
            "UPDATE semantic_memories SET last_validated = ? WHERE user_id = ? AND id IN {memory_ids_clause}"
        )
        validate_sql = validate_sql_template.format_map(locals())  # nosec B608
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    validate_sql,
                    params,
                )
                conn.commit()
                return cur.rowcount or 0
            finally:
                conn.close()

    def list_semantic_memories(
        self,
        user_id: str,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
        include_hidden: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses = ["user_id = ?"]
        params: list[Any] = [str(user_id)]
        if not include_hidden:
            clauses.append("hidden = 0")
        if q:
            clauses.append("content LIKE ?")
            params.append(f"%{q}%")
        where = " WHERE " + " AND ".join(clauses)
        select_memories_sql_template = (
            "SELECT id, content, tags, pinned, hidden, created_at "
            "FROM semantic_memories{where} ORDER BY created_at DESC, id LIMIT ? OFFSET ?"
        )
        sql = select_memories_sql_template.format_map(locals())  # nosec B608
        params_page = params + [int(limit), int(offset)]
        count_sql_template = "SELECT COUNT(*) as c FROM semantic_memories{where}"
        count_sql = count_sql_template.format_map(locals())  # nosec B608
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(sql, params_page)
                rows = cur.fetchall()
                items = [self._memory_item(row) for row in rows]
                total = int(conn.execute(count_sql, params).fetchone()[0])
                return items, total
            finally:
                conn.close()

    @staticmethod
    def _memory_item(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "type": "semantic",
            "content": row["content"],
            "pinned": bool(row["pinned"]),
            "hidden": bool(row["hidden"]),
            "tags": json.loads(row["tags"]) if row["tags"] else None,
            "timestamp": datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
        }

    def export_all_memories(self, user_id: str) -> list[dict[str, Any]]:
        """Read visible and hidden memories from a single owner-scoped SQLite snapshot."""
        items: list[dict[str, Any]] = []
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                SELECT id, content, tags, pinned, hidden, created_at
                FROM semantic_memories WHERE user_id = ? ORDER BY created_at DESC, id
                """,
                (str(user_id),),
            )
            while rows := cursor.fetchmany(256):
                items.extend(self._memory_item(row) for row in rows)
        return items

    def bulk_add_memories(self, user_id: str, memories: list[dict[str, Any]]) -> int:
        """Bulk-insert semantic memories from import data. Returns count inserted."""
        import uuid

        with self.transaction(immediate=True) as conn:
            self._ensure_profile(conn, user_id)
            for mem in memories:
                mid = uuid.uuid4().hex
                tags_json = json.dumps(mem.get("tags")) if mem.get("tags") else None
                conn.execute(
                    "INSERT INTO semantic_memories (id, user_id, content, tags, pinned, hidden, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        mid,
                        str(user_id),
                        str(mem.get("content", "")),
                        tags_json,
                        int(bool(mem.get("pinned", False))),
                        int(bool(mem.get("hidden", False))),
                        _utcnow_iso(),
                    ),
                )
        return len(memories)

    # Topics
    def upsert_topic(self, user_id: str, label: str, score: float, last_seen: str | None = None) -> None:
        with self.transaction(immediate=True) as conn:
            self.write_topic_scores(conn, user_id=user_id, scores={label: score}, last_seen=last_seen)

    @staticmethod
    def write_topic_scores(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        scores: dict[str, float],
        last_seen: str | None = None,
    ) -> None:
        """Write topic scores on the owning profile's transaction."""
        import uuid

        last = last_seen or _utcnow_iso()
        for label, score in scores.items():
            updated = conn.execute(
                "UPDATE topic_profiles SET score = ?, last_seen = ? WHERE user_id = ? AND label = ?",
                (float(score), last, str(user_id), label),
            )
            if not updated.rowcount:
                conn.execute(
                    "INSERT INTO topic_profiles (id, user_id, label, score, last_seen) VALUES (?, ?, ?, ?, ?)",
                    (uuid.uuid4().hex, str(user_id), label, float(score), last),
                )

    def profile_counts(self, user_id: str) -> dict[str, int]:
        """Count an owner's topics, all semantic memories and distinct resources in one snapshot."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM topic_profiles WHERE user_id = :owner) AS topic_count,
                    (SELECT COUNT(*) FROM semantic_memories WHERE user_id = :owner) AS memory_count,
                    (SELECT COUNT(DISTINCT resource_id) FROM usage_events
                     WHERE user_id = :owner AND resource_id IS NOT NULL) AS session_count
                """,
                {"owner": str(user_id)},
            ).fetchone()
            return dict(row)

    def topic_counts(self, user_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT COUNT(*) FROM topic_profiles WHERE user_id = ?", (str(user_id),)).fetchone()
                return int(r[0] if r else 0)
            finally:
                conn.close()

    def memory_counts(self, user_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute("SELECT COUNT(*) FROM semantic_memories WHERE user_id = ?", (str(user_id),)).fetchone()
                return int(r[0] if r else 0)
            finally:
                conn.close()

    def session_count(self, user_id: str) -> int:
        """Count distinct non-null usage event resource IDs."""
        with self._lock:
            conn = self._connect()
            try:
                r = conn.execute(
                    "SELECT COUNT(DISTINCT resource_id) FROM usage_events WHERE user_id = ? AND resource_id IS NOT NULL",
                    (str(user_id),),
                ).fetchone()
                return int(r[0] if r else 0)
            finally:
                conn.close()

    @staticmethod
    def _usage_event_row(row: sqlite3.Row) -> dict[str, Any]:
        event = dict(row)
        try:
            event["tags"] = (json.loads(row["tags"]) if row["tags"] else None) or []
        except (TypeError, ValueError, RecursionError):
            event["tags"] = []
        return event

    def list_persona_backfill_page(
        self, user_id: str, stream: Literal["semantic", "events"], *, after: tuple[str, str], limit: int
    ) -> list[dict[str, Any]]:
        """Seek by the stored timestamp and immutable ID, including hidden memories for cutover."""
        if stream == "semantic":
            sql = """SELECT id, created_at AS timestamp, content, pinned, hidden FROM semantic_memories
                     WHERE user_id = ? AND (created_at, id) > (?, ?) ORDER BY created_at, id LIMIT ?"""
        elif stream == "events":
            sql = """SELECT id, timestamp, type, resource_id, tags FROM usage_events
                     WHERE user_id = ? AND (timestamp, id) > (?, ?) ORDER BY timestamp, id LIMIT ?"""
        else:
            raise ValueError("Unknown Persona backfill stream")
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, (str(user_id), *after, int(limit))).fetchall()
        if stream == "events":
            return [self._usage_event_row(row) for row in rows]
        return [dict(row) for row in rows]

    def list_recent_events(self, user_id: str, limit: int = 500, offset: int = 0) -> list[dict[str, Any]]:
        """Return recent usage events, thread-safe."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    (
                        "SELECT id, timestamp, type, resource_id, tags "
                        "FROM usage_events WHERE user_id = ? "
                        "ORDER BY timestamp DESC LIMIT ? OFFSET ?"
                    ),
                    (str(user_id), int(limit), int(offset)),
                )
                return [self._usage_event_row(row) for row in cur]
            finally:
                conn.close()

    # Companion
    def insert_companion_activity_event(
        self,
        *,
        user_id: str,
        event_type: str,
        source_type: str,
        source_id: str,
        surface: str,
        dedupe_key: str,
        tags: list[str] | None = None,
        provenance: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        import uuid

        self.get_or_create_profile(user_id)
        event_id = uuid.uuid4().hex
        created_at = _utcnow_iso()
        tags_json = json.dumps(tags) if tags is not None else None
        provenance_json = json.dumps(provenance or {})
        metadata_json = json.dumps(metadata) if metadata is not None else None

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO companion_activity_events (
                        id, user_id, event_type, source_type, source_id, surface,
                        dedupe_key, tags, provenance_json, metadata_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        str(user_id),
                        str(event_type),
                        str(source_type),
                        str(source_id),
                        str(surface),
                        str(dedupe_key),
                        tags_json,
                        provenance_json,
                        metadata_json,
                        created_at,
                    ),
                )
                conn.commit()
                return event_id
            finally:
                conn.close()

    def insert_companion_activity_events_bulk(
        self,
        *,
        user_id: str,
        events: list[dict[str, Any]],
    ) -> list[str]:
        """Insert multiple companion activity events in a single transaction.

        Duplicate dedupe keys are skipped so one conflict does not fail the
        entire batch.
        """
        if not events:
            return []

        import uuid

        inserted: list[str] = []
        with self.transaction(immediate=True) as conn:
            self._ensure_profile(conn, user_id)
            for event in events:
                dedupe_key = str(event["dedupe_key"])
                if conn.execute(
                    "SELECT 1 FROM companion_activity_events WHERE user_id = ? AND dedupe_key = ?",
                    (str(user_id), dedupe_key),
                ).fetchone() is not None:
                    continue
                event_id = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO companion_activity_events (
                        id, user_id, event_type, source_type, source_id, surface,
                        dedupe_key, tags, provenance_json, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_id,
                        str(user_id),
                        str(event["event_type"]),
                        str(event["source_type"]),
                        str(event["source_id"]),
                        str(event["surface"]),
                        dedupe_key,
                        json.dumps(event["tags"]) if event.get("tags") is not None else None,
                        json.dumps(event.get("provenance") or {}),
                        json.dumps(event["metadata"]) if event.get("metadata") is not None else None,
                        _utcnow_iso(),
                    ),
                )
                inserted.append(event_id)
        return inserted

    def get_companion_activity_event_id_by_dedupe_key(
        self,
        *,
        user_id: str,
        dedupe_key: str,
    ) -> str | None:
        """Return the event id for a user's dedupe key, if one exists."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT id
                    FROM companion_activity_events
                    WHERE user_id = ? AND dedupe_key = ?
                    LIMIT 1
                    """,
                    (str(user_id), str(dedupe_key)),
                ).fetchone()
                if row is None:
                    return None
                return str(row["id"])
            finally:
                conn.close()

    def _companion_evidence_by_ids(
        self,
        user_id: str,
        ids: list[str],
        sql: str,
        decode: Callable[[sqlite3.Row], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Read one evidence type on one connection, in first-reference order."""
        ordered = list(dict.fromkeys(ids))
        if not ordered:
            return []
        found = {}
        with self._lock, closing(self._connect()) as conn:
            for start in range(0, len(ordered), _EVIDENCE_BATCH_SIZE):
                batch = ordered[start : start + _EVIDENCE_BATCH_SIZE]
                for row in conn.execute(sql, (str(user_id), json.dumps(batch))):
                    found[row["id"]] = decode(row)
        return [found[key] for key in ordered if key in found]

    def get_companion_activity_events_by_ids(self, user_id: str, event_ids: list[str]) -> list[dict[str, Any]]:
        """Resolve activity references visible to the owner."""
        return self._companion_evidence_by_ids(
            user_id, event_ids, _COMPANION_ACTIVITY + _EVIDENCE_IDS, _companion_activity
        )

    def get_companion_knowledge_cards_by_ids(self, user_id: str, card_ids: list[str]) -> list[dict[str, Any]]:
        """Resolve knowledge references visible to the owner."""
        return self._companion_evidence_by_ids(user_id, card_ids, _COMPANION_CARDS + _EVIDENCE_IDS, _companion_card)

    def get_companion_goals_by_ids(self, user_id: str, goal_ids: list[str]) -> list[dict[str, Any]]:
        """Resolve goal references visible to the owner."""
        return self._companion_evidence_by_ids(user_id, goal_ids, _COMPANION_GOALS + _EVIDENCE_IDS, _companion_goal)

    def list_explicit_companion_activity(self, user_id: str, *, limit: int) -> list[dict[str, Any]]:
        """Only confirmed captures qualify. Reflections may inherit explicit provenance."""
        sql = _COMPANION_ACTIVITY + """
            AND lower(trim(source_type, ?)) <> 'companion_reflection'
            AND lower(trim(event_type, ?)) <> 'companion_reflection_generated'
            AND CASE WHEN json_valid(provenance_json)
                THEN lower(trim(json_extract(provenance_json, '$.capture_mode'), ?))
            END = 'explicit'
            ORDER BY created_at DESC, rowid ASC LIMIT ?
        """
        params = (str(user_id), STRIP_CHARS, STRIP_CHARS, STRIP_CHARS, max(0, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            return [_companion_activity(row) for row in conn.execute(sql, params)]

    def list_companion_reflections(self, user_id: str, *, limit: int) -> list[dict[str, Any]]:
        """Return the latest reflections, including suppressed deliveries."""
        sql = _COMPANION_ACTIVITY + """
            AND trim(source_type, ?) = 'companion_reflection'
            ORDER BY created_at DESC, rowid ASC LIMIT ?
        """
        params = (str(user_id), STRIP_CHARS, max(0, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            return [_companion_activity(row) for row in conn.execute(sql, params)]

    def list_companion_activity_events(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Page the complete activity history with its total."""
        sql = _COMPANION_ACTIVITY + " ORDER BY created_at DESC, rowid ASC LIMIT ? OFFSET ?"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, (str(user_id), int(limit), int(offset)))
            items = [_companion_activity(row) for row in rows]
            total_row = conn.execute(
                "SELECT COUNT(*) FROM companion_activity_events WHERE user_id = ?",
                (str(user_id),),
            ).fetchone()
            return items, int(total_row[0])

    def get_companion_activity_event(self, user_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    _COMPANION_ACTIVITY + " AND id = ? LIMIT 1",
                    (str(user_id), str(event_id)),
                ).fetchone()
                if row is None:
                    return None
                return _companion_activity(row)
            finally:
                conn.close()

    @staticmethod
    def get_companion_reflection_metadata(
        conn: sqlite3.Connection, user_id: str, reflection_id: str
    ) -> dict[str, Any] | None:
        """Read the exact committed slot on the caller's delivery transaction."""
        row = conn.execute(
            """
            SELECT metadata_json FROM companion_activity_events
            WHERE user_id = ? AND id = ?
              AND (event_type = 'companion_reflection_generated' OR source_type = 'companion_reflection')
            """,
            (str(user_id), reflection_id),
        ).fetchone()
        return None if row is None else json.loads(row["metadata_json"] or "{}")

    def list_companion_reflection_activity_ids(self, user_id: str) -> list[str]:
        """Capture the owner's reflection IDs before starting cross-store cleanup."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id FROM companion_activity_events
                WHERE user_id = ?
                  AND (event_type = 'companion_reflection_generated' OR source_type = 'companion_reflection')
                """,
                (str(user_id),),
            )
            return [str(row["id"]) for row in rows]

    @staticmethod
    def delete_companion_reflection_activity_events(
        conn: sqlite3.Connection, user_id: str, reflection_ids: list[str]
    ) -> int:
        """Delete only captured owner reflections whose linked notifications were cleared."""
        cursor = conn.executemany(
            """
            DELETE FROM companion_activity_events
            WHERE user_id = ? AND id = ?
              AND (event_type = 'companion_reflection_generated' OR source_type = 'companion_reflection')
            """,
            ((str(user_id), reflection_id) for reflection_id in reflection_ids),
        )
        return cursor.rowcount

    def upsert_companion_knowledge_card(
        self,
        *,
        user_id: str,
        card_type: str,
        title: str,
        summary: str,
        evidence: list[dict[str, Any]] | None = None,
        score: float = 0.0,
        status: str = "active",
    ) -> str:
        self.get_or_create_profile(user_id)
        with self.transaction(immediate=True) as conn:
            return self._write_companion_knowledge_card(
                conn,
                user_id=user_id,
                card_type=card_type,
                title=title,
                summary=summary,
                evidence=evidence,
                score=score,
                status=status,
            )

    @staticmethod
    def _write_companion_knowledge_card(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        card_type: str,
        title: str,
        summary: str,
        evidence: list[dict[str, Any]] | None = None,
        score: float = 0.0,
        status: str = "active",
    ) -> str:
        """Insert or update a card without changing an existing identity."""
        import uuid

        identity = (str(user_id), str(card_type), str(title))
        content = (str(summary), json.dumps(evidence or []), float(score), str(status))
        existing = conn.execute(
            """
            SELECT id, summary, evidence_json, score, status FROM companion_knowledge_cards
            WHERE user_id = ? AND card_type = ? AND title = ?
            """,
            identity,
        ).fetchone()
        if existing:
            card_id = str(existing["id"])
            if tuple(existing)[1:] != content:
                conn.execute(
                    """
                    UPDATE companion_knowledge_cards
                    SET summary = ?, evidence_json = ?, score = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (*content, _utcnow_iso(), card_id),
                )
            return card_id

        card_id = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO companion_knowledge_cards
                (id, user_id, card_type, title, summary, evidence_json, score, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (card_id, *identity, *content, _utcnow_iso()),
        )
        return card_id

    @staticmethod
    def profile_is_enabled(conn: sqlite3.Connection, user_id: str) -> bool:
        """Read existing consent inside the transaction that publishes derived data."""
        row = conn.execute("SELECT enabled FROM profiles WHERE user_id = ?", (str(user_id),)).fetchone()
        return bool(row and row["enabled"])

    def reconcile_companion_knowledge_cards(
        self,
        conn: sqlite3.Connection,
        *,
        user_id: str,
        cards: list[dict[str, Any]],
    ) -> int:
        """Publish one owner's staged cards on the refresh transaction and count obsolete rows."""
        kept_ids = [self._write_companion_knowledge_card(conn, user_id=user_id, **card) for card in cards]
        deleted = conn.execute(
            """
            DELETE FROM companion_knowledge_cards
            WHERE user_id = ? AND id NOT IN (SELECT value FROM json_each(?))
            """,
            (str(user_id), json.dumps(kept_ids)),
        )
        return deleted.rowcount

    def list_companion_knowledge_cards(
        self, user_id: str, status: str | None = "active", *, limit: int | None = None
    ) -> list[dict[str, Any]]:
        sql = _COMPANION_CARDS
        params: list[Any] = [str(user_id)]
        if status is not None:
            sql += " AND status = ?"
            params.append(str(status))
        sql += " ORDER BY score DESC, updated_at DESC, rowid ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            return [_companion_card(row) for row in conn.execute(sql, params)]

    def get_companion_knowledge_card(self, user_id: str, card_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    _COMPANION_CARDS + " AND id = ? LIMIT 1",
                    (str(user_id), str(card_id)),
                ).fetchone()
                if row is None:
                    return None
                return _companion_card(row)
            finally:
                conn.close()

    def delete_companion_knowledge_cards(self, user_id: str) -> int:
        """Delete all derived companion knowledge cards for a user."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM companion_knowledge_cards WHERE user_id = ?",
                    (str(user_id),),
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def create_companion_goal(
        self,
        *,
        user_id: str,
        title: str,
        description: str | None,
        goal_type: str,
        config: dict[str, Any] | None = None,
        progress: dict[str, Any] | None = None,
        origin_kind: str = "manual",
        progress_mode: str = "manual",
        derivation_key: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        status: str = "active",
    ) -> str:
        import uuid

        self.get_or_create_profile(user_id)
        goal_id = uuid.uuid4().hex
        now = _utcnow_iso()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO companion_goals (
                        id, user_id, title, description, goal_type, config_json,
                        progress_json, origin_kind, progress_mode, derivation_key,
                        evidence_json, status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        goal_id,
                        str(user_id),
                        str(title),
                        None if description is None else str(description),
                        str(goal_type),
                        json.dumps(config or {}),
                        json.dumps(progress or {}),
                        str(origin_kind),
                        str(progress_mode),
                        None if derivation_key is None else str(derivation_key),
                        json.dumps(evidence or []),
                        str(status),
                        now,
                        now,
                    ),
                )
                conn.commit()
                return goal_id
            finally:
                conn.close()

    def update_companion_goal(self, goal_id: str, user_id: str, **updates: Any) -> dict[str, Any] | None:
        allowed_fields = {
            "title",
            "description",
            "config",
            "progress",
            "origin_kind",
            "progress_mode",
            "derivation_key",
            "evidence",
            "status",
        }
        filtered_updates = {key: value for key, value in updates.items() if key in allowed_fields}

        with self._lock:
            conn = self._connect()
            try:
                if filtered_updates:
                    cur = conn.execute(
                        """
                        UPDATE companion_goals
                        SET title = CASE WHEN ? THEN ? ELSE title END,
                            description = CASE WHEN ? THEN ? ELSE description END,
                            config_json = CASE WHEN ? THEN ? ELSE config_json END,
                            progress_json = CASE WHEN ? THEN ? ELSE progress_json END,
                            origin_kind = CASE WHEN ? THEN ? ELSE origin_kind END,
                            progress_mode = CASE WHEN ? THEN ? ELSE progress_mode END,
                            derivation_key = CASE WHEN ? THEN ? ELSE derivation_key END,
                            evidence_json = CASE WHEN ? THEN ? ELSE evidence_json END,
                            status = CASE WHEN ? THEN ? ELSE status END,
                            updated_at = ?
                        WHERE id = ? AND user_id = ?
                        """,
                        (
                            int("title" in filtered_updates),
                            filtered_updates.get("title"),
                            int("description" in filtered_updates),
                            filtered_updates.get("description"),
                            int("config" in filtered_updates),
                            json.dumps(filtered_updates.get("config") or {}),
                            int("progress" in filtered_updates),
                            json.dumps(filtered_updates.get("progress") or {}),
                            int("origin_kind" in filtered_updates),
                            filtered_updates.get("origin_kind"),
                            int("progress_mode" in filtered_updates),
                            filtered_updates.get("progress_mode"),
                            int("derivation_key" in filtered_updates),
                            filtered_updates.get("derivation_key"),
                            int("evidence" in filtered_updates),
                            json.dumps(filtered_updates.get("evidence") or []),
                            int("status" in filtered_updates),
                            filtered_updates.get("status"),
                            _utcnow_iso(),
                            str(goal_id),
                            str(user_id),
                        ),
                    )
                    if (cur.rowcount or 0) == 0:
                        return None
                    conn.commit()

                row = conn.execute(
                    """
                    SELECT id, title, description, goal_type, config_json, progress_json,
                           origin_kind, progress_mode, derivation_key, evidence_json,
                           status, created_at, updated_at
                    FROM companion_goals
                    WHERE id = ? AND user_id = ?
                    """,
                    (str(goal_id), str(user_id)),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "id": row["id"],
                    "title": row["title"],
                    "description": row["description"],
                    "goal_type": row["goal_type"],
                    "config": json.loads(row["config_json"] or "{}"),
                    "progress": json.loads(row["progress_json"] or "{}"),
                    "origin_kind": row["origin_kind"],
                    "progress_mode": row["progress_mode"],
                    "derivation_key": row["derivation_key"],
                    "evidence": json.loads(row["evidence_json"] or "[]"),
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            finally:
                conn.close()

    def list_companion_context_goals(self, user_id: str, *, limit: int) -> list[dict[str, Any]]:
        """Filter before limiting and decoding goal configurations for ranking."""
        sql = _COMPANION_GOALS + """
            AND lower(trim(status, ?)) IN ('active', 'paused')
            ORDER BY updated_at DESC, rowid ASC LIMIT ?
        """
        params = (str(user_id), STRIP_CHARS, max(0, int(limit)))
        with self._lock, closing(self._connect()) as conn:
            return [_companion_goal(row) for row in conn.execute(sql, params)]

    def list_companion_goals(self, user_id: str, status: str | None = None) -> list[dict[str, Any]]:
        sql = _COMPANION_GOALS
        params = [str(user_id)]
        if status is not None:
            sql += " AND status = ?"
            params.append(str(status))
        sql += " ORDER BY updated_at DESC, rowid ASC"
        with self._lock, closing(self._connect()) as conn:
            return [_companion_goal(row) for row in conn.execute(sql, params)]

    def get_companion_goal(self, goal_id: str, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    _COMPANION_GOALS + " AND id = ? LIMIT 1",
                    (str(user_id), str(goal_id)),
                ).fetchone()
                if row is None:
                    return None
                return _companion_goal(row)
            finally:
                conn.close()

    def delete_companion_goals_by_origin_kind(self, user_id: str, origin_kind: str) -> int:
        """Delete companion goals matching a specific origin kind."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM companion_goals WHERE user_id = ? AND origin_kind = ?",
                    (str(user_id), str(origin_kind)),
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def reset_companion_goal_progress(self, user_id: str, progress_mode: str = "computed") -> int:
        """Clear computed goal progress without deleting the underlying goal rows."""
        now = _utcnow_iso()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE companion_goals
                    SET progress_json = ?, evidence_json = ?, updated_at = ?
                    WHERE user_id = ? AND progress_mode = ?
                    """,
                    ("{}", "[]", now, str(user_id), str(progress_mode)),
                )
                conn.commit()
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def purge_user(self, user_id: str) -> dict[str, int]:
        with self.transaction(immediate=True) as conn:
            counts: dict[str, int] = {}
            for table in _OWNER_TABLES:
                delete_table_sql_template = "DELETE FROM {table} WHERE user_id = ?"
                delete_table_sql = delete_table_sql_template.format_map(locals())  # nosec B608
                cur = conn.execute(delete_table_sql, (str(user_id),))
                counts[table] = cur.rowcount or 0
            # Storage IDs are decimal. Reserve '*' for all historical stores,
            # including ones that were unavailable when the owner purged.
            conn.execute(
                "INSERT INTO personalization_legacy_imports (user_id, storage_id) VALUES (?, '*') ON CONFLICT DO NOTHING",
                (str(user_id),),
            )
            # Reset profile to disabled and stamp purged_at
            now = _utcnow_iso()
            conn.execute(
                "UPDATE profiles SET enabled = 0, purged_at = ?, updated_at = ? WHERE user_id = ?",
                (now, now, str(user_id)),
            )
            return counts
