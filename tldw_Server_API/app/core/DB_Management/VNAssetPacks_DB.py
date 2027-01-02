"""VN asset pack metadata storage for per-user ChaChaNotes databases."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, closing, contextmanager
from contextvars import copy_context
from functools import partial
from itertools import batched
from threading import Lock
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

from anyio.to_thread import current_default_thread_limiter

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.schema_once import ensure_once
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import (
    DEFAULT_VN_ASSET_PACK_ITEM_LIMIT,
    DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT,
    ERROR_ITEM_LIMIT_EXCEEDED,
    ERROR_SLOT_VARIANT_LIMIT_EXCEEDED,
)
from tldw_Server_API.app.core.DB_Management.vn_asset_contracts import VNAssetApprovalFile
from tldw_Server_API.app.core.DB_Management.vn_asset_slot_state import derive_slot_status
from tldw_Server_API.app.core.exceptions import (
    LegacyDisplayReconciliationError,
    VNAssetApprovalConflict,
    VNAssetGenerationError,
)

_P = ParamSpec("_P")
_R = TypeVar("_R")
_ReplayResult = TypeVar("_ReplayResult", bound=dict[str, Any] | None)

# Leave room for non-ID bindings even on SQLite builds limited to 999 parameters.
_ID_BATCH_SIZE = 400

LegacyActivityReader = Callable[
    [int, int, int, Mapping[int, str], set[tuple[int, int, str]], tuple[int, str] | None], tuple[bool, bool]
]

# Limit each JSON parameter and result set even for large custom matrices.
_SLOT_LOOKUP_BATCH_SIZE = 500

_VARIANT_OUTCOME_QUERY = """
    SELECT outcome_status, item_id, claim_token, claim_lease_id, deleted_item_json
    FROM vn_asset_generation_recipes
    WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
"""


def legacy_generation_controls(options_json: str, batch_id: int) -> tuple[set[int], int | None]:
    """Read the typed controls retained by historical V0 batches."""
    try:
        options = json.loads(options_json)
    except (TypeError, ValueError):
        raise VNAssetGenerationError("vn_asset_legacy_plan_invalid", batch_id=batch_id) from None
    if not isinstance(options, dict):
        raise VNAssetGenerationError("vn_asset_legacy_plan_invalid", batch_id=batch_id)
    selected = options.get("slot_ids", [])
    override = options.get("variant_count")
    if (
        not isinstance(selected, list)
        or any(type(slot_id) is not int or slot_id < 1 for slot_id in selected)
        or (override is not None and (type(override) is not int or not 1 <= override <= DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT))
    ):
        raise VNAssetGenerationError("vn_asset_legacy_plan_invalid", batch_id=batch_id)
    return set(selected), override


VN_ASSET_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS vn_asset_packs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'draft',
    content_rating TEXT NOT NULL DEFAULT 'general',
    primary_character_id INTEGER NOT NULL REFERENCES character_cards(id),
    source_world_book_ids_json TEXT NOT NULL DEFAULT '[]',
    scenario_notes TEXT,
    style_prompt TEXT,
    negative_prompt TEXT,
    default_backend TEXT,
    default_model TEXT,
    default_dimensions_json TEXT,
    style_lock_json TEXT,
    generation_budget_json TEXT,
    cast_json TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    version INTEGER NOT NULL DEFAULT 1,
    deleted BOOLEAN NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS vn_asset_slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pack_id INTEGER NOT NULL REFERENCES vn_asset_packs(id) ON DELETE CASCADE,
    asset_type TEXT NOT NULL,
    slot_key TEXT NOT NULL,
    labels_json TEXT NOT NULL DEFAULT '{}',
    prompt_template TEXT,
    negative_prompt_template TEXT,
    variant_count INTEGER NOT NULL DEFAULT 1,
    width INTEGER,
    height INTEGER,
    backend_override TEXT,
    model_override TEXT,
    seed_policy_json TEXT,
    requires_review BOOLEAN NOT NULL DEFAULT 1,
    required_for_runtime BOOLEAN NOT NULL DEFAULT 1,
    depends_on_slot_id INTEGER REFERENCES vn_asset_slots(id),
    status TEXT NOT NULL DEFAULT 'planned',
    last_error TEXT,
    last_failed_batch_id INTEGER,
    latest_generation_batch_id INTEGER,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(pack_id, slot_key)
);

CREATE TABLE IF NOT EXISTS vn_asset_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pack_id INTEGER NOT NULL REFERENCES vn_asset_packs(id) ON DELETE CASCADE,
    slot_id INTEGER NOT NULL REFERENCES vn_asset_slots(id) ON DELETE CASCADE,
    variant_index INTEGER NOT NULL DEFAULT 0,
    file_artifact_id TEXT,
    generated_file_id INTEGER,
    storage_ref TEXT,
    mime_type TEXT,
    width INTEGER,
    height INTEGER,
    bytes INTEGER,
    review_status TEXT NOT NULL DEFAULT 'draft',
    preferred BOOLEAN NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'generated',
    generation_job_id TEXT,
    source_prompt_snapshot_json TEXT,
    source_context_snapshot_json TEXT,
    backend_metadata_json TEXT,
    depth_kind TEXT,
    parent_item_id INTEGER REFERENCES vn_asset_items(id),
    has_alpha BOOLEAN,
    crop_box_json TEXT,
    anchor_json TEXT,
    scale_hint REAL,
    trim_status TEXT NOT NULL DEFAULT 'unknown',
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS vn_asset_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pack_id INTEGER NOT NULL REFERENCES vn_asset_packs(id) ON DELETE CASCADE,
    job_batch_id TEXT,
    requested_by_user_id INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned',
    total_slots INTEGER NOT NULL DEFAULT 0,
    total_variants INTEGER NOT NULL DEFAULT 0,
    planned_count INTEGER NOT NULL DEFAULT 0,
    enqueued_count INTEGER NOT NULL DEFAULT 0,
    enqueue_error TEXT,
    completed_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    cancelled_count INTEGER NOT NULL DEFAULT 0,
    recipe_version INTEGER NOT NULL DEFAULT 0,
    started_at DATETIME,
    completed_at DATETIME,
    options_json TEXT NOT NULL DEFAULT '{}',
    recipe_json TEXT,
    legacy_plan_json TEXT,
    legacy_dispatch_queue TEXT,
    legacy_reserved_count INTEGER,
    execution_recipe_json TEXT,
    source_batch_id INTEGER,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS vn_asset_generation_recipes (
    batch_id INTEGER NOT NULL REFERENCES vn_asset_batches(id) ON DELETE CASCADE,
    slot_id INTEGER NOT NULL REFERENCES vn_asset_slots(id) ON DELETE CASCADE,
    variant_index INTEGER NOT NULL,
    recipe_json TEXT NOT NULL,
    outcome_status TEXT NOT NULL DEFAULT 'planned',
    item_id INTEGER REFERENCES vn_asset_items(id),
    deleted_item_json TEXT,
    claim_lease_id TEXT,
    claim_token TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (batch_id, slot_id, variant_index)
);

CREATE TABLE IF NOT EXISTS vn_asset_legacy_variant_outcomes (
    batch_id INTEGER NOT NULL REFERENCES vn_asset_batches(id) ON DELETE CASCADE,
    slot_id INTEGER NOT NULL REFERENCES vn_asset_slots(id) ON DELETE CASCADE,
    variant_index INTEGER NOT NULL,
    outcome_status TEXT NOT NULL CHECK (outcome_status IN ('pending', 'completed', 'failed', 'cancelled')),
    item_id INTEGER UNIQUE,
    generated_file_id INTEGER,
    pending_renders_json TEXT,
    PRIMARY KEY (batch_id, slot_id, variant_index)
);

CREATE TABLE IF NOT EXISTS vn_pack_portability_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL UNIQUE,
    owner_user_id INTEGER NOT NULL,
    operation TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    pack_id INTEGER REFERENCES vn_asset_packs(id),
    preview_id INTEGER,
    import_id INTEGER,
    archive_path TEXT,
    archive_sha256 TEXT,
    canonical_payload_fingerprint TEXT,
    progress_json TEXT NOT NULL DEFAULT '{}',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error_code TEXT,
    error_message TEXT,
    download_url TEXT,
    expires_at DATETIME,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS vn_pack_import_previews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id INTEGER NOT NULL,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,
    archive_path TEXT NOT NULL,
    archive_sha256 TEXT,
    canonical_payload_fingerprint TEXT,
    schema_version TEXT,
    bundle_summary_json TEXT NOT NULL DEFAULT '{}',
    validation_warnings_json TEXT NOT NULL DEFAULT '[]',
    conflicts_json TEXT NOT NULL DEFAULT '[]',
    proposed_plan_json TEXT NOT NULL DEFAULT '{}',
    quota_estimate_json TEXT NOT NULL DEFAULT '{}',
    required_choices_json TEXT NOT NULL DEFAULT '[]',
    expires_at DATETIME,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS vn_pack_import_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id INTEGER NOT NULL,
    preview_id INTEGER NOT NULL REFERENCES vn_pack_import_previews(id),
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    trust_mode TEXT NOT NULL,
    target_mode TEXT NOT NULL,
    target_pack_id INTEGER,
    archive_path TEXT,
    archive_sha256 TEXT,
    canonical_payload_fingerprint TEXT,
    id_maps_json TEXT NOT NULL DEFAULT '{}',
    created_records_json TEXT NOT NULL DEFAULT '{}',
    cleanup_status_json TEXT NOT NULL DEFAULT '{}',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error_code TEXT,
    error_message TEXT,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at DATETIME
);

CREATE TABLE IF NOT EXISTS vn_asset_idempotency_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_user_id INTEGER NOT NULL,
    scope TEXT NOT NULL,
    resource_id TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    batch_id INTEGER REFERENCES vn_asset_batches(id),
    storage_token TEXT,
    storage_progress_json TEXT,
    response_json TEXT NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(owner_user_id, scope, resource_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_vn_asset_packs_primary_character_id
    ON vn_asset_packs(primary_character_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_packs_deleted
    ON vn_asset_packs(deleted);
CREATE INDEX IF NOT EXISTS idx_vn_asset_slots_pack_id
    ON vn_asset_slots(pack_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_slots_depends_on_slot_id
    ON vn_asset_slots(depends_on_slot_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_items_pack_id
    ON vn_asset_items(pack_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_items_slot_id
    ON vn_asset_items(slot_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_items_generated_file_id
    ON vn_asset_items(generated_file_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_items_parent_item_id
    ON vn_asset_items(parent_item_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_batches_pack_id
    ON vn_asset_batches(pack_id);
CREATE INDEX IF NOT EXISTS idx_vn_asset_batches_job_batch_id
    ON vn_asset_batches(job_batch_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_portability_jobs_owner_user_id
    ON vn_pack_portability_jobs(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_portability_jobs_status
    ON vn_pack_portability_jobs(status);
CREATE INDEX IF NOT EXISTS idx_vn_pack_portability_jobs_expires_at
    ON vn_pack_portability_jobs(expires_at);
CREATE INDEX IF NOT EXISTS idx_vn_pack_portability_jobs_fingerprint
    ON vn_pack_portability_jobs(canonical_payload_fingerprint);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_previews_owner_user_id
    ON vn_pack_import_previews(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_previews_job_id
    ON vn_pack_import_previews(job_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_previews_status
    ON vn_pack_import_previews(status);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_previews_expires_at
    ON vn_pack_import_previews(expires_at);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_previews_fingerprint
    ON vn_pack_import_previews(canonical_payload_fingerprint);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_journal_owner_user_id
    ON vn_pack_import_journal(owner_user_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_journal_job_id
    ON vn_pack_import_journal(job_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_journal_status
    ON vn_pack_import_journal(status);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_journal_target_pack_id
    ON vn_pack_import_journal(target_pack_id);
CREATE INDEX IF NOT EXISTS idx_vn_pack_import_journal_fingerprint
    ON vn_pack_import_journal(canonical_payload_fingerprint);
"""

VN_ASSET_SCHEMA_STATEMENTS = tuple(
    statement.strip()
    for statement in VN_ASSET_SCHEMA_SQL.split(";")
    if statement.strip()
)


def ensure_vn_asset_tables(db: CharactersRAGDB) -> None:
    """Create VN asset metadata tables in the provided ChaChaNotes database."""
    _require_sqlite_chacha_db(db)
    with db.transaction() as conn:
        for statement in VN_ASSET_SCHEMA_STATEMENTS:
            conn.execute(statement)
        if "cast_json" not in {row[1] for row in conn.execute("PRAGMA table_info(vn_asset_packs)")}:
            conn.execute("ALTER TABLE vn_asset_packs ADD COLUMN cast_json TEXT")
        _ensure_batch_fanout_columns(conn)
        _ensure_recipe_outcome_columns(conn)
        _ensure_slot_failure_column(conn)


@contextmanager
def pack_worker_connection(db: CharactersRAGDB) -> Iterator[None]:
    """Close just the file-backed SQLite connection opened by this worker call.

    A FastAPI dependency and its sync handler can run on different pool
    threads. Each releases only its own handle, including on exceptions.
    """
    owns_connection = (
        db.backend_type == BackendType.SQLITE
        and not db.is_memory_db
        and getattr(db._local, "conn", None) is None
    )
    try:
        yield
    finally:
        if owns_connection:
            db.close_connection()


class VNAssetPacksRepository:
    """Repository for VN asset pack metadata in a user's ChaChaNotes DB."""

    def __init__(self, db: CharactersRAGDB):
        _require_sqlite_chacha_db(db)
        self.db = db
        self._schema_initialized = False
        self.legacy_activity_reader: LegacyActivityReader | None = None
        # Inline execution display is instance-local, never queue/lease authority.
        self._inline_legacy_activity: dict[tuple[int, int], int] = {}
        self._inline_legacy_activity_lock = Lock()

    @classmethod
    def initialized(cls, db: CharactersRAGDB) -> VNAssetPacksRepository:
        repo = cls(db)
        repo.initialize_schema()
        return repo

    def initialize_schema(self) -> None:
        """Serialize schema setup per physical file and verify upgrades on warm opens."""
        ensure_once(
            "vn_asset:1",
            getattr(self.db, "db_path_str", None),
            lambda: ensure_vn_asset_tables(self.db),
            verify=self._schema_current,
        )
        self._schema_initialized = True

    def _schema_current(self) -> bool:
        """Resolve tables and migrated columns without reading rows, even after an in-place restore."""
        self.db.get_connection().execute(
            """
            SELECT b.planned_count, b.enqueued_count, b.enqueue_error, b.recipe_version, b.recipe_json,
                   b.legacy_plan_json, b.legacy_dispatch_queue, b.legacy_reserved_count,
                   b.execution_recipe_json, b.source_batch_id, i.status, i.batch_id,
                   i.storage_token, i.storage_progress_json,
                   s.last_failed_batch_id, s.latest_generation_batch_id,
                   r.outcome_status, r.item_id, r.deleted_item_json, r.claim_lease_id, r.claim_token
            FROM vn_asset_batches AS b, vn_asset_idempotency_records AS i, vn_asset_slots AS s,
                 vn_asset_generation_recipes AS r INDEXED BY idx_vn_asset_generation_recipes_item_outcome,
                 vn_asset_packs, vn_asset_items, vn_asset_legacy_variant_outcomes,
                 vn_pack_portability_jobs, vn_pack_import_previews, vn_pack_import_journal
            LIMIT 0
            """
        )
        return True

    def generation_transaction(self) -> AbstractContextManager[Any]:
        """Admit a complete generation/receipt operation on the owning database.

        Returns:
            The native transaction context, retaining nested rollback and
            connection ownership. Database admission errors propagate.
        """
        return self.db.transaction()

    def get_idempotency_record(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        """Return a previously completed idempotent VN asset API response."""
        self._ensure_schema_initialized()
        cursor = self.db.execute_query(
            """
            SELECT * FROM vn_asset_idempotency_records
            WHERE owner_user_id = ?
              AND scope = ?
              AND resource_id = ?
              AND idempotency_key = ?
            """,
            (owner_user_id, scope, resource_id, idempotency_key),
            read_only=True,
        )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def create_idempotency_record(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str,
        payload_hash: str,
        response: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a completed idempotent VN asset API response."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            existing = conn.execute(
                """
                SELECT * FROM vn_asset_idempotency_records
                WHERE owner_user_id = ?
                  AND scope = ?
                  AND resource_id = ?
                  AND idempotency_key = ?
                """,
                (owner_user_id, scope, resource_id, idempotency_key),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise ValueError("idempotency_key_conflict")
                if existing["storage_token"] is not None:
                    raise ValueError("idempotency_key_in_progress")
                conn.execute(
                    """
                    UPDATE vn_asset_idempotency_records
                    SET status = 'completed',
                        response_json = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE owner_user_id = ?
                      AND scope = ?
                      AND resource_id = ?
                      AND idempotency_key = ?
                    """,
                    (
                        _json_dump(dict(response)),
                        owner_user_id,
                        scope,
                        resource_id,
                        idempotency_key,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO vn_asset_idempotency_records (
                        owner_user_id,
                        scope,
                        resource_id,
                        idempotency_key,
                        payload_hash,
                        status,
                        response_json
                    )
                    VALUES (?, ?, ?, ?, ?, 'completed', ?)
                    """,
                    (
                        owner_user_id,
                        scope,
                        resource_id,
                        idempotency_key,
                        payload_hash,
                        _json_dump(dict(response)),
                    ),
                )
            row = conn.execute(
                """
                SELECT * FROM vn_asset_idempotency_records
                WHERE owner_user_id = ?
                  AND scope = ?
                  AND resource_id = ?
                  AND idempotency_key = ?
                """,
                (owner_user_id, scope, resource_id, idempotency_key),
            ).fetchone()
        if row is None:
            raise RuntimeError("created_idempotency_record_not_found")
        return dict(row)

    def claim_idempotency_record(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str,
        payload_hash: str,
        storage_token: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically claim an idempotency key before side effects run.

        Returns the record and True when this caller created or reclaimed
        the claim. Returns the existing record and False for replay/in-progress
        cases. Raises ValueError when the same key was used for a different
        payload.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO vn_asset_idempotency_records (
                        owner_user_id,
                        scope,
                        resource_id,
                        idempotency_key,
                        payload_hash,
                        status,
                        storage_token,
                        response_json
                    )
                    VALUES (?, ?, ?, ?, ?, 'in_progress', ?, '{}')
                    """,
                    (
                        owner_user_id,
                        scope,
                        resource_id,
                        idempotency_key,
                        payload_hash,
                        storage_token,
                    ),
                )
                claimed = True
            except sqlite3.IntegrityError:
                claimed = False
            cursor = conn.execute(
                """
                SELECT * FROM vn_asset_idempotency_records
                WHERE owner_user_id = ?
                  AND scope = ?
                  AND resource_id = ?
                  AND idempotency_key = ?
                """,
                (owner_user_id, scope, resource_id, idempotency_key),
            )
            row = cursor.fetchone()
            if row is None:
                raise RuntimeError("idempotency_record_not_found")
            record = dict(row)
            if str(record["payload_hash"]) != payload_hash:
                raise ValueError("idempotency_key_conflict")
            if (
                not claimed
                and scope in {
                    "vn_asset_generate", "vn_asset_slot_retry", "vn_asset_item_regenerate"
                }
                and record["status"] == "in_progress"
                and record["batch_id"] is None
            ):
                reclaimed = conn.execute(
                    """
                    UPDATE vn_asset_idempotency_records
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'in_progress' AND batch_id IS NULL
                      AND updated_at <= datetime('now', '-2 minutes')
                    """,
                    (record["id"],),
                )
                claimed = reclaimed.rowcount == 1
            if not claimed and storage_token and scope in {"vn_asset_cleanup", "vn_asset_item_upload"}:
                # Old uploads lack a stable item reference. Never guess which
                # of the owner's items belongs to a pre-upgrade claim.
                takeover = conn.execute(
                    """
                    UPDATE vn_asset_idempotency_records SET storage_token = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE id = ? AND status = 'in_progress' AND batch_id IS NULL
                      AND (storage_token IS NOT NULL OR scope = 'vn_asset_cleanup')
                      AND (storage_token = '' OR updated_at <= datetime('now', '-2 minutes'))
                    """,
                    (storage_token, record["id"]),
                )
                claimed = takeover.rowcount == 1
                if claimed:
                    record = dict(
                        conn.execute(
                            "SELECT * FROM vn_asset_idempotency_records WHERE id = ?", (record["id"],)
                        ).fetchone()
                    )
            return record, claimed

    @contextmanager
    def storage_transaction(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        storage_token: str,
    ) -> Iterator[dict[str, Any]]:
        """Fence a short local mutation and its recovery state with the current attempt.

        The first write serializes takeover with the local effect. Never await
        storage I/O here. An attached upload commits its replay snapshot in
        this same transaction, before returning to the HTTP layer.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            params = (owner_user_id, scope, resource_id, storage_token)
            cursor = conn.execute(
                """
                UPDATE vn_asset_idempotency_records SET updated_at = CURRENT_TIMESTAMP
                WHERE owner_user_id = ? AND scope = ? AND resource_id = ? AND storage_token = ?
                  AND status = 'in_progress'
                """,
                params,
            )
            if cursor.rowcount != 1:
                raise ValueError("idempotency_key_in_progress")
            row = conn.execute(
                """
                SELECT id, storage_progress_json FROM vn_asset_idempotency_records
                WHERE owner_user_id = ? AND scope = ? AND resource_id = ? AND storage_token = ?
                """,
                params,
            ).fetchone()
            progress = json.loads(row["storage_progress_json"] or "{}")
            yield progress
            if "uploaded" in progress:
                conn.execute(
                    """
                    UPDATE vn_asset_idempotency_records SET status = 'completed', response_json = ?,
                        storage_progress_json = NULL, updated_at = CURRENT_TIMESTAMP WHERE id = ?
                    """,
                    (_json_dump(progress["uploaded"]), row["id"]),
                )
            else:
                conn.execute(
                    "UPDATE vn_asset_idempotency_records SET storage_progress_json = ? WHERE id = ?",
                    (_json_dump(progress), row["id"]),
                )

    def complete_idempotency_record(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str,
        payload_hash: str,
        response: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Complete once for the exact scoped payload, preserving the first JSON.

        An unclaimed key retains insert-on-completion compatibility. Concurrent
        or delayed completions replay the first terminal record; a different
        payload hash raises the same conflict as claim without changing it.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO vn_asset_idempotency_records (
                    owner_user_id, scope, resource_id, idempotency_key,
                    payload_hash, status, response_json
                ) VALUES (?, ?, ?, ?, ?, 'completed', ?)
                ON CONFLICT(owner_user_id, scope, resource_id, idempotency_key)
                DO UPDATE SET status = 'completed',
                    response_json = excluded.response_json,
                    updated_at = CURRENT_TIMESTAMP
                WHERE vn_asset_idempotency_records.status = 'in_progress'
                  AND vn_asset_idempotency_records.storage_token IS NULL
                  AND vn_asset_idempotency_records.payload_hash = excluded.payload_hash
                """,
                (
                    owner_user_id,
                    scope,
                    resource_id,
                    idempotency_key,
                    payload_hash,
                    _json_dump(dict(response)),
                ),
            )
            record = self.get_idempotency_record(
                owner_user_id=owner_user_id,
                scope=scope,
                resource_id=resource_id,
                idempotency_key=idempotency_key,
            )
            if record is None:
                raise RuntimeError("completed_idempotency_record_not_found")
            if record["payload_hash"] != payload_hash:
                raise ValueError("idempotency_key_conflict")
            if record["status"] != "completed":
                raise ValueError("idempotency_key_in_progress")
            return record

    def save_cleanup_checkpoint(
        self,
        *,
        audit_id: int,
        owner_user_id: int,
        pack_id: int,
        snapshot: Mapping[str, Any],
        complete: bool = False,
        storage_token: str | None = None,
        progress: Mapping[str, Any] | None = None,
    ) -> None:
        """Persist progress for an admitted cleanup or finalize its replay result."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE vn_asset_idempotency_records
                SET response_json = ?, status = ?, storage_progress_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND owner_user_id = ? AND resource_id = ?
                  AND scope = 'vn_asset_cleanup' AND status = 'in_progress'
                  AND batch_id IS NULL AND storage_token IS ?
                """,
                (
                    _json_dump(dict(snapshot)),
                    "completed" if complete else "in_progress",
                    None if complete else _json_or_none(progress),
                    audit_id,
                    owner_user_id,
                    f"pack:{pack_id}",
                    storage_token,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("idempotency_key_in_progress")

    def list_cleanup_receipts(
        self,
        *,
        owner_user_id: int,
        pack_id: int,
        before_id: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Read a page of durable cleanup receipts without returning key material."""
        self._ensure_schema_initialized()
        cursor = self.db.execute_query(
            """
            SELECT id, status, response_json, created_at, updated_at
            FROM vn_asset_idempotency_records
            WHERE owner_user_id = ? AND scope = 'vn_asset_cleanup' AND resource_id = ?
              AND (? IS NULL OR id < ?)
            ORDER BY id DESC
            LIMIT ?
            """,
            (owner_user_id, f"pack:{pack_id}", before_id, before_id, limit),
            read_only=True,
        )
        return [dict(row) for row in cursor.fetchall()]

    def release_idempotency_claim(
        self,
        *,
        owner_user_id: int,
        scope: str,
        resource_id: str,
        idempotency_key: str,
        storage_token: str | None = None,
    ) -> None:
        """Release a failed claim while retaining bound cleanup and upload receipts."""

        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """
                DELETE FROM vn_asset_idempotency_records
                WHERE owner_user_id = ?
                  AND scope = ?
                  AND resource_id = ?
                  AND idempotency_key = ?
                  AND status = 'in_progress'
                  AND batch_id IS NULL AND storage_token IS ? AND storage_progress_json IS NULL
                  AND (scope <> 'vn_asset_cleanup' OR response_json = '{}')
                """,
                (owner_user_id, scope, resource_id, idempotency_key, storage_token),
            )

    def create_portability_job(
        self,
        *,
        owner_user_id: int,
        job_id: str,
        operation: str,
        status: str,
        stage: str,
        pack_id: int | None = None,
        preview_id: int | None = None,
        import_id: int | None = None,
        archive_path: str | None = None,
        archive_sha256: str | None = None,
        canonical_payload_fingerprint: str | None = None,
        progress: Mapping[str, Any] | None = None,
        warnings: list[Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        download_url: str | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO vn_pack_portability_jobs (
                    job_id,
                    owner_user_id,
                    operation,
                    status,
                    stage,
                    pack_id,
                    preview_id,
                    import_id,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    progress_json,
                    warnings_json,
                    error_code,
                    error_message,
                    download_url,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    owner_user_id,
                    operation,
                    status,
                    stage,
                    pack_id,
                    preview_id,
                    import_id,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    _json_dump(progress or {}),
                    _json_dump(warnings or []),
                    error_code,
                    error_message,
                    download_url,
                    expires_at,
                ),
            )
            portability_job_id = cursor.lastrowid

        job = self.get_portability_job(portability_job_id, owner_user_id=owner_user_id)
        if job is None:
            raise RuntimeError("created_portability_job_not_found")
        return job

    def get_portability_job(
        self,
        portability_job_id: int,
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        if owner_user_id is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_pack_portability_jobs WHERE id = ?",
                (portability_job_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT * FROM vn_pack_portability_jobs
                WHERE id = ? AND owner_user_id = ?
                """,
                (portability_job_id, owner_user_id),
                read_only=True,
            )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def get_portability_job_by_job_id(
        self,
        job_id: str,
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        if owner_user_id is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_pack_portability_jobs WHERE job_id = ?",
                (job_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT * FROM vn_pack_portability_jobs
                WHERE job_id = ? AND owner_user_id = ?
                """,
                (job_id, owner_user_id),
                read_only=True,
            )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def update_portability_job(
        self,
        job_id: str,
        fields: Mapping[str, Any],
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        current = self.get_portability_job_by_job_id(job_id, owner_user_id=owner_user_id)
        if current is None:
            return None

        update_values = _portability_update_values(
            fields,
            _PORTABILITY_JOB_UPDATE_COLUMNS,
            _PORTABILITY_JOB_JSON_DEFAULTS,
        )
        if not update_values:
            return current

        with self.db.transaction() as conn:
            where_clause = "job_id = ?"
            where_params: list[Any] = [job_id]
            if owner_user_id is not None:
                where_clause += " AND owner_user_id = ?"
                where_params.append(owner_user_id)
            _execute_portability_update(
                conn,
                table_name="vn_pack_portability_jobs",
                update_values=update_values,
                where_clause=where_clause,
                where_params=where_params,
            )
        return self.get_portability_job_by_job_id(job_id, owner_user_id=owner_user_id)

    def create_import_preview(
        self,
        *,
        owner_user_id: int,
        job_id: str,
        status: str,
        archive_path: str,
        archive_sha256: str | None = None,
        canonical_payload_fingerprint: str | None = None,
        schema_version: str | None = None,
        bundle_summary: Mapping[str, Any] | None = None,
        validation_warnings: list[Any] | None = None,
        conflicts: list[Any] | None = None,
        proposed_plan: Mapping[str, Any] | None = None,
        quota_estimate: Mapping[str, Any] | None = None,
        required_choices: list[Any] | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO vn_pack_import_previews (
                    owner_user_id,
                    job_id,
                    status,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    schema_version,
                    bundle_summary_json,
                    validation_warnings_json,
                    conflicts_json,
                    proposed_plan_json,
                    quota_estimate_json,
                    required_choices_json,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_user_id,
                    job_id,
                    status,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    schema_version,
                    _json_dump(bundle_summary or {}),
                    _json_dump(validation_warnings or []),
                    _json_dump(conflicts or []),
                    _json_dump(proposed_plan or {}),
                    _json_dump(quota_estimate or {}),
                    _json_dump(required_choices or []),
                    expires_at,
                ),
            )
            preview_id = cursor.lastrowid

        preview = self.get_import_preview(preview_id, owner_user_id=owner_user_id)
        if preview is None:
            raise RuntimeError("created_import_preview_not_found")
        return preview

    def get_import_preview(
        self,
        preview_id: int,
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        if owner_user_id is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_pack_import_previews WHERE id = ?",
                (preview_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT * FROM vn_pack_import_previews
                WHERE id = ? AND owner_user_id = ?
                """,
                (preview_id, owner_user_id),
                read_only=True,
            )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def update_import_preview(
        self,
        preview_id: int,
        fields: Mapping[str, Any],
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        update_values = _portability_update_values(
            fields,
            _IMPORT_PREVIEW_UPDATE_COLUMNS,
            _IMPORT_PREVIEW_JSON_DEFAULTS,
        )
        if not update_values:
            return self.get_import_preview(preview_id, owner_user_id=owner_user_id)

        with self.db.transaction() as conn:
            # Polling and workers must respect a concurrent archive removal.
            where_clause = "id = ? AND status <> 'deleted'"
            if fields.get("status") != "deleted":
                where_clause += " AND status <> 'deleting'"
            if fields.get("status") not in {"expired", "deleting", "deleted"}:
                where_clause += " AND status <> 'expired'"
            where_params: list[Any] = [preview_id]
            if owner_user_id is not None:
                where_clause += " AND owner_user_id = ?"
                where_params.append(owner_user_id)
            _execute_portability_update(
                conn,
                table_name="vn_pack_import_previews",
                update_values=update_values,
                where_clause=where_clause,
                where_params=where_params,
            )
            return self.get_import_preview(preview_id, owner_user_id=owner_user_id)

    def list_import_jobs_for_preview(self, preview_id: int, *, owner_user_id: int) -> list[dict[str, Any]]:
        """Find restore jobs that may still need the staged archive."""
        self._ensure_schema_initialized()
        rows = self.db.execute_query(
            """
            SELECT id, job_id, status FROM vn_pack_import_journal
            WHERE preview_id = ? AND owner_user_id = ? AND status <> 'completed'
            """,
            (preview_id, owner_user_id),
            read_only=True,
        ).fetchall()
        return [dict(row) for row in rows]

    def list_expired_import_previews(self, *, owner_user_id: int, limit: int = 20) -> list[dict[str, Any]]:
        """Return staged archives due for removal within the owner's database."""
        self._ensure_schema_initialized()
        rows = self.db.execute_query(
            """
            SELECT * FROM vn_pack_import_previews
            WHERE owner_user_id = ? AND archive_path <> '' AND status NOT IN ('deleting', 'deleted')
              AND COALESCE(datetime(expires_at), datetime(created_at, '+7 days')) <= CURRENT_TIMESTAMP
            ORDER BY COALESCE(datetime(expires_at), datetime(created_at, '+7 days')), id LIMIT ?
            """,
            (owner_user_id, limit),
            read_only=True,
        ).fetchall()
        return [dict(row) for row in rows]

    def import_staging_ids(self, *, pack_id: int | None = None) -> dict[str, set[int]]:
        """Read local row IDs that remain private until their import journal commits."""
        self._ensure_schema_initialized()
        return self._import_staging_ids(self.db.get_connection(), pack_id)

    @staticmethod
    def _import_staging_ids(conn: Any, pack_id: int | None) -> dict[str, set[int]]:
        """Read import checkpoints on the caller's connection, including within a review."""
        rows = conn.execute(
            """
            SELECT target_mode, created_records_json FROM vn_pack_import_journal
            WHERE completed_at IS NULL
              AND json_extract(created_records_json, '$.checkpoint_version') = 1
              AND COALESCE(json_extract(cleanup_status_json, '$.status'), '') NOT IN ('completed', 'discarded')
              AND (? IS NULL OR json_extract(created_records_json, '$.pack_id') = ?)
            """,
            (pack_id, pack_id),
        ).fetchall()
        staging: dict[str, set[int]] = {"packs": set(), "slots": set(), "items": set(), "targets": set()}
        for row in rows:
            records = json.loads(row["created_records_json"])
            target_id = int(records["pack_id"])
            staging["targets"].add(target_id)
            if row["target_mode"] == "create_new":
                staging["packs"].add(target_id)
            staging["slots"].update(records["slot_ids"])
            staging["items"].update(records["item_ids"])
        return staging

    def create_import_journal(
        self,
        *,
        owner_user_id: int,
        preview_id: int,
        job_id: str,
        status: str,
        stage: str,
        trust_mode: str,
        target_mode: str,
        target_pack_id: int | None = None,
        archive_path: str | None = None,
        archive_sha256: str | None = None,
        canonical_payload_fingerprint: str | None = None,
        id_maps: Mapping[str, Any] | None = None,
        created_records: Mapping[str, Any] | None = None,
        cleanup_status: Mapping[str, Any] | None = None,
        warnings: list[Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        completed_at: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            preview = self.get_import_preview(preview_id, owner_user_id=owner_user_id)
            if preview is None or preview["status"] in {"expired", "deleting", "deleted"}:
                raise ValueError("import_preview_unavailable")
            cursor = conn.execute(
                """
                INSERT INTO vn_pack_import_journal (
                    owner_user_id,
                    preview_id,
                    job_id,
                    status,
                    stage,
                    trust_mode,
                    target_mode,
                    target_pack_id,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    id_maps_json,
                    created_records_json,
                    cleanup_status_json,
                    warnings_json,
                    error_code,
                    error_message,
                    completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_user_id,
                    preview_id,
                    job_id,
                    status,
                    stage,
                    trust_mode,
                    target_mode,
                    target_pack_id,
                    archive_path,
                    archive_sha256,
                    canonical_payload_fingerprint,
                    _json_dump(id_maps or {}),
                    _json_dump(created_records or {}),
                    _json_dump(cleanup_status or {}),
                    _json_dump(warnings or []),
                    error_code,
                    error_message,
                    completed_at,
                ),
            )
            import_id = cursor.lastrowid

            journal = self.get_import_journal(import_id, owner_user_id=owner_user_id)
            if journal is None:
                raise RuntimeError("created_import_journal_not_found")
            return journal

    def get_import_journal(
        self,
        import_id: int,
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        if owner_user_id is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_pack_import_journal WHERE id = ?",
                (import_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT * FROM vn_pack_import_journal
                WHERE id = ? AND owner_user_id = ?
                """,
                (import_id, owner_user_id),
                read_only=True,
            )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def update_import_journal(
        self,
        import_id: int,
        fields: Mapping[str, Any],
        *,
        owner_user_id: int | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            current = self.get_import_journal(import_id, owner_user_id=owner_user_id)
            if current is None or current["status"] == "completed":
                return current
            if "created_records" in fields and json.loads(current["created_records_json"]).get("writes_started") is True:
                # Keep evidence of writes across worker attempts and stale failure reports.
                fields = {**fields, "created_records": {**(fields["created_records"] or {}), "writes_started": True}}
            update_values = _portability_update_values(
                fields,
                _IMPORT_JOURNAL_UPDATE_COLUMNS,
                _IMPORT_JOURNAL_JSON_DEFAULTS,
            )
            if not update_values:
                return current
            # A concurrent completion must survive stale status and cancel writes.
            where_clause = "id = ? AND status <> 'completed'"
            if fields.get("status") != "completed":
                where_clause += " AND completed_at IS NULL"
            where_params: list[Any] = [import_id]
            if owner_user_id is not None:
                where_clause += " AND owner_user_id = ?"
                where_params.append(owner_user_id)
            _execute_portability_update(
                conn,
                table_name="vn_pack_import_journal",
                update_values=update_values,
                where_clause=where_clause,
                where_params=where_params,
            )
            # A failed readback must roll back the same update.
            return self.get_import_journal(import_id, owner_user_id=owner_user_id)

    def create_pack(
        self,
        *,
        owner_user_id: int,
        primary_character_id: int,
        title: str,
        description: str | None = None,
        content_rating: str = "general",
        source_world_book_ids: list[int] | None = None,
        scenario_notes: str | None = None,
        style_prompt: str | None = None,
        negative_prompt: str | None = None,
        default_backend: str | None = None,
        default_model: str | None = None,
        default_dimensions: Mapping[str, Any] | None = None,
        style_lock: Mapping[str, Any] | None = None,
        generation_budget: Mapping[str, Any] | None = None,
        cast: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()

        if not self._primary_character_exists(primary_character_id):
            raise ValueError("primary_character_not_found")

        source_world_book_ids_json = json.dumps(source_world_book_ids or [])
        default_dimensions_json = _json_or_none(default_dimensions)
        style_lock_json = _json_or_none(style_lock)
        generation_budget_json = _json_or_none(generation_budget)

        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO vn_asset_packs (
                    owner_user_id,
                    title,
                    description,
                    content_rating,
                    primary_character_id,
                    source_world_book_ids_json,
                    scenario_notes,
                    style_prompt,
                    negative_prompt,
                    default_backend,
                    default_model,
                    default_dimensions_json,
                    style_lock_json,
                    generation_budget_json, cast_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_user_id,
                    title,
                    description,
                    content_rating,
                    primary_character_id,
                    source_world_book_ids_json,
                    scenario_notes,
                    style_prompt,
                    negative_prompt,
                    default_backend,
                    default_model,
                    default_dimensions_json,
                    style_lock_json,
                    generation_budget_json,
                    _json_or_none(cast),
                ),
            )
            pack_id = cursor.lastrowid

        pack = self.get_pack(pack_id)
        if pack is None:
            raise RuntimeError("created_pack_not_found")
        return pack

    def get_pack(self, pack_id: int) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query("SELECT * FROM vn_asset_packs WHERE id = ?", (pack_id,), read_only=True)
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def list_packs(self, *, owner_user_id: int | None = None) -> list[dict[str, Any]]:
        self._ensure_schema_initialized()
        if owner_user_id is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_asset_packs WHERE deleted = 0 ORDER BY id ASC",
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT * FROM vn_asset_packs
                WHERE deleted = 0 AND owner_user_id = ?
                ORDER BY id ASC
                """,
                (owner_user_id,),
                read_only=True,
            )
        staged = self.import_staging_ids()["packs"]
        return [dict(row) for row in cursor.fetchall() if row["id"] not in staged]

    def planned_output_counts(self, *, owner_user_id: int, pack_id: int | None = None) -> dict[int, int]:
        """Sum visible variants for one owned pack or all of them, defaulting absent groups to zero.

        Exclude slots from pending checkpoints in the same snapshot as the aggregate.
        Keep the checkpoint predicate in sync with import_staging_ids.
        """
        self._ensure_schema_initialized()
        rows = self.db.execute_query(
            """
            WITH private_slots AS (
                SELECT slot.value AS slot_id
                FROM vn_pack_import_journal AS journal, json_each(journal.created_records_json, '$.slot_ids') AS slot
                WHERE journal.completed_at IS NULL
                  AND json_extract(journal.created_records_json, '$.checkpoint_version') = 1
                  AND COALESCE(json_extract(journal.cleanup_status_json, '$.status'), '') NOT IN ('completed', 'discarded')
                  AND (:pack_id IS NULL OR json_extract(journal.created_records_json, '$.pack_id') = :pack_id)
                  AND slot.value IS NOT NULL
            )
            SELECT slot.pack_id, SUM(slot.variant_count) AS planned_output_count
            FROM vn_asset_slots AS slot
            WHERE slot.pack_id IN (
                -- Keep single-pack reads on the primary key instead of walking every active pack.
                SELECT id FROM vn_asset_packs
                WHERE id = :pack_id AND owner_user_id = :owner_user_id AND deleted = 0
                UNION ALL
                SELECT id FROM vn_asset_packs
                WHERE :pack_id IS NULL AND owner_user_id = :owner_user_id AND deleted = 0
            )
              AND slot.id NOT IN (SELECT slot_id FROM private_slots)
            GROUP BY slot.pack_id
            """,
            {"pack_id": pack_id, "owner_user_id": owner_user_id},
            read_only=True,
        )
        return {int(row["pack_id"]): int(row["planned_output_count"]) for row in rows.fetchall()}

    def import_candidate_ids(self, *, owner_user_id: int, title_key: str) -> tuple[int, ...]:
        """Project visible same-title pack IDs in stable order for one import validation."""
        if not title_key:
            return ()
        self._ensure_schema_initialized()
        # Match import_staging_ids()["packs"] in this same read, including only
        # unfinished create_new journals. In-place updates stay visible.
        rows = self.db.execute_query(
            """
            SELECT id FROM vn_asset_packs
            WHERE owner_user_id = ? AND deleted = 0 AND tldw_normalized_text_key(title) = ?
              AND id NOT IN (
                SELECT CAST(json_extract(created_records_json, '$.pack_id') AS INTEGER)
                FROM vn_pack_import_journal
                WHERE target_mode = 'create_new' AND completed_at IS NULL
                  AND json_extract(created_records_json, '$.checkpoint_version') = 1
                  AND json_extract(created_records_json, '$.pack_id') IS NOT NULL
                  AND COALESCE(json_extract(cleanup_status_json, '$.status'), '') NOT IN ('completed', 'discarded')
              )
            ORDER BY id
            """,
            (owner_user_id, title_key),
            log_params=False,
            read_only=True,
        )
        return tuple(int(row["id"]) for row in rows)

    def list_packs_for_setup(
        self,
        *,
        owner_user_id: int,
        query: str | None = None,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return one bounded setup page before readiness fanout."""
        self._ensure_schema_initialized()
        normalized_limit = max(1, int(limit))
        normalized_offset = max(0, int(offset))

        filters = ["deleted = 0", "owner_user_id = ?"]
        params: list[Any] = [owner_user_id]
        hidden_packs = self.import_staging_ids()["packs"]
        if hidden_packs:
            placeholders = ",".join("?" for _ in hidden_packs)
            filters.append(f"id NOT IN ({placeholders})")
            params.extend(hidden_packs)
        normalized_query = (query or "").strip().lower()
        if normalized_query:
            like_value = f"%{normalized_query}%"
            filters.append(
                "("
                "LOWER(COALESCE(title, '')) LIKE ? OR "
                "LOWER(COALESCE(description, '')) LIKE ?"
                ")"
            )
            params.extend([like_value, like_value])

        params.extend([normalized_limit + 1, normalized_offset])
        where_clause = " AND ".join(filters)
        cursor = self.db.execute_query(
            f"""
            SELECT * FROM vn_asset_packs
            WHERE {where_clause}
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params),
            read_only=True,
        )
        rows = [dict(row) for row in cursor.fetchall()]
        return rows[:normalized_limit], len(rows) > normalized_limit

    def latest_completed_import_provenance_by_pack_ids(
        self,
        *,
        owner_user_id: int,
        pack_ids: list[int],
    ) -> dict[int, dict[str, Any]]:
        """Return latest completed import journal rows for the requested packs."""
        self._ensure_schema_initialized()
        normalized_pack_ids = sorted({int(pack_id) for pack_id in pack_ids})
        if not normalized_pack_ids:
            return {}

        provenance: dict[int, dict[str, Any]] = {}
        for batch in batched(normalized_pack_ids, _ID_BATCH_SIZE):
            placeholders = ",".join("?" for _ in batch)
            cursor = self.db.execute_query(
                f"""
                WITH ranked AS (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY target_pack_id
                        ORDER BY COALESCE(completed_at, updated_at, created_at) DESC, id DESC
                    ) AS position
                    FROM vn_pack_import_journal
                    WHERE owner_user_id = ? AND status = 'completed'
                      AND target_pack_id IN ({placeholders})
                )
                SELECT journal.* FROM ranked
                JOIN vn_pack_import_journal AS journal ON journal.id = ranked.id
                WHERE ranked.position = 1
                ORDER BY journal.target_pack_id
                """,  # nosec B608
                (owner_user_id, *batch),
                read_only=True,
            )
            for row in cursor.fetchall():
                provenance[int(row["target_pack_id"])] = dict(row)
        return provenance

    def update_pack(self, pack_id: int, fields: Mapping[str, Any]) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        json_fields = {
            "source_world_book_ids",
            "default_dimensions",
            "style_lock",
            "generation_budget",
        }

        update_values = [
            (
                field_name,
                json.dumps(value) if field_name in json_fields else value,
            )
            for field_name, value in fields.items()
            if _pack_update_statement(field_name) is not None
        ]
        if not update_values:
            return self.get_pack(pack_id)

        with self.db.transaction() as conn:
            for field_name, value in update_values:
                statement = _pack_update_statement(field_name)
                if statement is None:
                    continue
                conn.execute(statement, (value, pack_id))
            conn.execute(
                """
                UPDATE vn_asset_packs
                SET updated_at = CURRENT_TIMESTAMP, version = version + 1
                WHERE id = ?
                """,
                (pack_id,),
            )
        return self.get_pack(pack_id)

    def soft_delete_pack(self, pack_id: int) -> None:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE vn_asset_packs
                SET deleted = 1, updated_at = CURRENT_TIMESTAMP, version = version + 1
                WHERE id = ?
                """,
                (pack_id,),
            )

    def create_slot(
        self,
        *,
        pack_id: int,
        asset_type: str,
        slot_key: str,
        labels: Mapping[str, Any] | None = None,
        prompt_template: str | None = None,
        negative_prompt_template: str | None = None,
        variant_count: int = 1,
        width: int | None = None,
        height: int | None = None,
        backend_override: str | None = None,
        model_override: str | None = None,
        seed_policy: Mapping[str, Any] | None = None,
        requires_review: bool = True,
        required_for_runtime: bool = True,
        depends_on_slot_id: int | None = None,
        status: str = "planned",
        last_error: str | None = None,
        item_limit: int | None = DEFAULT_VN_ASSET_PACK_ITEM_LIMIT,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            if item_limit is not None:
                _check_planned_outputs(conn, pack_id, (variant_count,), item_limit)
            slot_id = self._insert_slot_row(
                conn,
                pack_id=pack_id,
                asset_type=asset_type,
                slot_key=slot_key,
                labels=labels,
                prompt_template=prompt_template,
                negative_prompt_template=negative_prompt_template,
                variant_count=variant_count,
                width=width,
                height=height,
                backend_override=backend_override,
                model_override=model_override,
                seed_policy=seed_policy,
                requires_review=requires_review,
                required_for_runtime=required_for_runtime,
                depends_on_slot_id=depends_on_slot_id,
                status=status,
                last_error=last_error,
            )

        slot = self.get_slot(slot_id)
        if slot is None:
            raise RuntimeError("created_slot_not_found")
        return slot

    def create_slots_for_matrix(
        self,
        *,
        pack_id: int,
        slot_specs: list[Mapping[str, Any]],
        item_limit: int = DEFAULT_VN_ASSET_PACK_ITEM_LIMIT,
    ) -> list[dict[str, Any]]:
        self._ensure_schema_initialized()
        if not slot_specs:
            return []

        created_slot_ids: list[int] = []
        with self.db.savepoint_transaction() as conn:
            _check_planned_outputs(conn, pack_id, (spec.get("variant_count", 1) for spec in slot_specs), item_limit)
            slot_keys = [str(spec["slot_key"]) for spec in slot_specs]
            if len(set(slot_keys)) != len(slot_keys):
                raise ValueError("slot_already_exists")
            existing_slot_keys = self._existing_slot_keys(conn, pack_id, slot_keys)
            if existing_slot_keys:
                raise ValueError("slot_already_exists")

            slot_ids_by_key: dict[str, int] = {}
            pending_dependent_specs: list[Mapping[str, Any]] = []
            for spec in slot_specs:
                if spec.get("depends_on_slot_key"):
                    pending_dependent_specs.append(spec)
                    continue
                slot_id = self._insert_slot_row(conn, pack_id=pack_id, **_slot_insert_kwargs(spec))
                slot_ids_by_key[str(spec["slot_key"])] = slot_id
                created_slot_ids.append(slot_id)

            while pending_dependent_specs:
                unresolved_specs: list[Mapping[str, Any]] = []
                resolved_count = 0
                for spec in pending_dependent_specs:
                    parent_slot_key = str(spec["depends_on_slot_key"])
                    depends_on_slot_id = slot_ids_by_key.get(parent_slot_key)
                    if depends_on_slot_id is None:
                        unresolved_specs.append(spec)
                        continue
                    slot_kwargs = _slot_insert_kwargs(spec)
                    slot_kwargs["depends_on_slot_id"] = depends_on_slot_id
                    slot_id = self._insert_slot_row(
                        conn,
                        pack_id=pack_id,
                        **slot_kwargs,
                    )
                    slot_ids_by_key[str(spec["slot_key"])] = slot_id
                    created_slot_ids.append(slot_id)
                    resolved_count += 1

                if resolved_count == 0:
                    raise ValueError("dependent_slot_not_found")
                pending_dependent_specs = unresolved_specs

            # Read inside the transaction so a failed lookup rolls back the matrix.
            rows_by_id: dict[int, dict[str, Any]] = {}
            for ids in batched(created_slot_ids, _SLOT_LOOKUP_BATCH_SIZE):
                rows = conn.execute(
                    "SELECT * FROM vn_asset_slots WHERE pack_id = ? AND id IN (SELECT value FROM json_each(?))",
                    (pack_id, json.dumps(ids)),
                )
                rows_by_id.update((row["id"], dict(row)) for row in rows)
            if len(rows_by_id) != len(created_slot_ids):
                raise RuntimeError("created_slot_not_found")
            return [rows_by_id[slot_id] for slot_id in created_slot_ids]

    def _insert_slot_row(
        self,
        conn: Any,
        *,
        pack_id: int,
        asset_type: str,
        slot_key: str,
        labels: Mapping[str, Any] | None = None,
        prompt_template: str | None = None,
        negative_prompt_template: str | None = None,
        variant_count: int = 1,
        width: int | None = None,
        height: int | None = None,
        backend_override: str | None = None,
        model_override: str | None = None,
        seed_policy: Mapping[str, Any] | None = None,
        requires_review: bool = True,
        required_for_runtime: bool = True,
        depends_on_slot_id: int | None = None,
        status: str = "planned",
        last_error: str | None = None,
    ) -> int:
        if asset_type == "sprite" and labels and "member_key" in labels:
            # Check inside the same transaction for custom slots and starter matrices.
            dimensions = ("member_key", "emotion", "pose", "action")
            rows = conn.execute(
                """SELECT s.labels_json FROM vn_asset_slots s
                   JOIN vn_asset_packs p ON p.id = s.pack_id
                   WHERE s.pack_id = ? AND s.asset_type = 'sprite' AND p.cast_json IS NOT NULL""",
                (pack_id,),
            )
            for row in rows:
                existing = json.loads(row[0])
                if all(existing.get(key) == labels.get(key) for key in dimensions):
                    raise ValueError("duplicate_cast_sprite")
        cursor = conn.execute(
            """
            INSERT INTO vn_asset_slots (
                pack_id,
                asset_type,
                slot_key,
                labels_json,
                prompt_template,
                negative_prompt_template,
                variant_count,
                width,
                height,
                backend_override,
                model_override,
                seed_policy_json,
                requires_review,
                required_for_runtime,
                depends_on_slot_id,
                status,
                last_error
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pack_id,
                asset_type,
                slot_key,
                json.dumps(dict(labels or {})),
                prompt_template,
                negative_prompt_template,
                variant_count,
                width,
                height,
                backend_override,
                model_override,
                _json_or_none(seed_policy),
                int(requires_review),
                int(required_for_runtime),
                depends_on_slot_id,
                status,
                last_error,
            ),
        )
        return int(cursor.lastrowid)

    def get_slot(self, slot_id: int) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query("SELECT * FROM vn_asset_slots WHERE id = ?", (slot_id,), read_only=True)
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def list_slots(
        self,
        pack_id: int,
        *,
        include_import_staging: bool = False,
        slot_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Return pack slots in stable order, optionally scoped to an explicit selection."""
        self._ensure_schema_initialized()
        if slot_ids is None:
            cursor = self.db.execute_query(
                "SELECT * FROM vn_asset_slots WHERE pack_id = ? ORDER BY id ASC",
                (pack_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """SELECT * FROM vn_asset_slots
                   WHERE pack_id = ? AND id IN (SELECT value FROM json_each(?))
                   ORDER BY id ASC""",
                (pack_id, json.dumps(sorted(slot_ids))),
                read_only=True,
            )
        staged = set() if include_import_staging else self.import_staging_ids(pack_id=pack_id)["slots"]
        return [dict(row) for row in cursor.fetchall() if row["id"] not in staged]

    def pending_depth_slot_ids(self, pack_id: int, *, background_slot_id: int, parent_item_id: int) -> list[int]:
        """Find visible depth slots that still need work for this particular approved background.

        A missing or null slot selection covers the pack. An explicit array covers
        only the listed IDs, including numeric strings used by older batches.
        """
        self._ensure_schema_initialized()
        staged = self.import_staging_ids(pack_id=pack_id)
        rows = self.db.execute_query(
            """
            WITH active AS (
                SELECT COALESCE(NULLIF(options_json, ''), '{}') AS options
                FROM vn_asset_batches
                WHERE pack_id = ? AND status IN ('queued', 'enqueued', 'processing')
            )
            SELECT slot.id FROM vn_asset_slots AS slot
            WHERE slot.pack_id = ? AND slot.depends_on_slot_id = ? AND slot.asset_type = 'depth_companion'
              AND slot.id NOT IN (SELECT value FROM json_each(?))
              AND NOT EXISTS (
                  SELECT 1 FROM active WHERE COALESCE(json_type(options, '$.slot_ids'), 'null') = 'null'
              )
              AND slot.id NOT IN (
                  SELECT CAST(target.value AS INTEGER) FROM active, json_each(active.options, '$.slot_ids') AS target
                  WHERE json_type(active.options, '$.slot_ids') = 'array' AND target.value IS NOT NULL
              )
              AND NOT EXISTS (
                  SELECT 1 FROM vn_asset_items AS item
                  WHERE item.pack_id = slot.pack_id AND item.slot_id = slot.id
                    AND item.parent_item_id = ? AND item.review_status = 'approved'
                    AND item.id NOT IN (SELECT value FROM json_each(?))
                    AND NOT EXISTS (
                        SELECT 1 FROM vn_asset_generation_recipes
                        WHERE item_id = item.id AND outcome_status != 'completed'
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM vn_asset_legacy_variant_outcomes
                        WHERE item_id = item.id AND outcome_status != 'completed'
                    )
              )
            ORDER BY slot.id ASC
            """,
            (
                pack_id,
                pack_id,
                background_slot_id,
                json.dumps(sorted(staged["slots"])),
                parent_item_id,
                json.dumps(sorted(staged["items"])),
            ),
            read_only=True,
        ).fetchall()
        return [int(row["id"]) for row in rows]

    def existing_slot_keys(self, pack_id: int, slot_keys: list[str]) -> set[str]:
        self._ensure_schema_initialized()
        return self._existing_slot_keys(self.db.get_connection(), pack_id, slot_keys)

    def _existing_slot_keys(self, conn: Any, pack_id: int, slot_keys: list[str]) -> set[str]:
        existing: set[str] = set()
        for keys in batched(slot_keys, _SLOT_LOOKUP_BATCH_SIZE):
            rows = conn.execute(
                "SELECT slot_key FROM vn_asset_slots WHERE pack_id = ? "
                "AND slot_key IN (SELECT value FROM json_each(?))",
                (pack_id, json.dumps(keys)),
            )
            existing.update(str(row["slot_key"]) for row in rows)
        return existing

    def update_slot(
        self, slot_id: int, fields: Mapping[str, Any], *, item_limit: int = DEFAULT_VN_ASSET_PACK_ITEM_LIMIT
    ) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        json_fields = {"labels", "seed_policy"}
        bool_fields = {"requires_review", "required_for_runtime"}
        update_values: list[tuple[str, Any]] = []
        for field_name, raw_value in fields.items():
            if _slot_update_statement(field_name) is None:
                continue
            if field_name in json_fields:
                value = json.dumps(raw_value) if raw_value is not None else None
            elif field_name in bool_fields:
                value = int(raw_value)
            else:
                value = raw_value
            update_values.append((field_name, value))

        if not update_values:
            return self.get_slot(slot_id)

        with self.db.savepoint_transaction() as conn:
            if "variant_count" in fields:
                slot = conn.execute("SELECT pack_id FROM vn_asset_slots WHERE id = ?", (slot_id,)).fetchone()
                if slot is None:
                    return None
                _check_planned_outputs(conn, slot["pack_id"], (fields["variant_count"],), item_limit, replace_id=slot_id)
            for field_name, value in update_values:
                statement = _slot_update_statement(field_name)
                if statement is None:
                    continue
                conn.execute(statement, (value, slot_id))
            conn.execute(
                "UPDATE vn_asset_slots SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (slot_id,),
            )
        return self.get_slot(slot_id)

    def mark_slot_generation_started(self, slot_id: int, batch_id: int) -> None:
        """Show legacy progress while fencing authored diagnostic ownership.

        Latest/unowned slots retain same-batch failure display and diagnostics.
        A different owner permits only verified inline/Jobs activity to update
        derived display, never clearing that owner's error/source or overriding
        its explicit failure guard. Stale markers alone are a no-op. Return
        None. An observational Jobs-reader outage retains only independently
        verified inline activity and never blocks backend work or logs raw
        reader details. Database failures still roll back and propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            updated = conn.execute(
                """UPDATE vn_asset_slots
                   SET status = CASE WHEN last_failed_batch_id = ? THEN status ELSE 'generating' END,
                       last_error = CASE WHEN last_failed_batch_id = ? THEN last_error ELSE NULL END,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (batch_id, batch_id, slot_id, batch_id),
            )
            if not updated.rowcount:
                self._refresh_slot_generation_status(conn, slot_id, active_legacy_only=True)

    def mark_slot_generation_succeeded(self, slot_id: int, batch_id: int) -> None:
        """Clear older failures, but retain any failure from this same batch."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """UPDATE vn_asset_slots
                   SET status = CASE WHEN last_failed_batch_id = ? THEN status ELSE 'reviewing' END,
                       last_error = CASE WHEN last_failed_batch_id = ? THEN last_error ELSE NULL END,
                       last_failed_batch_id = CASE
                           WHEN last_failed_batch_id = ? THEN last_failed_batch_id ELSE NULL END,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (batch_id, batch_id, batch_id, slot_id, batch_id),
            )

    def mark_slot_generation_failed(self, slot_id: int, batch_id: int, error: str) -> None:
        """Record failure only when this batch still owns the slot's latest outcome."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """UPDATE vn_asset_slots
                   SET status = 'failed', last_error = ?, last_failed_batch_id = ?,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (error, batch_id, slot_id, batch_id),
            )

    def delete_slot(self, slot_id: int) -> None:
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            active_recipe = conn.execute(
                """
                SELECT 1 FROM vn_asset_generation_recipes AS recipe
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                WHERE recipe.slot_id = ?
                  AND batch.status IN ('planned', 'queued', 'enqueued', 'processing')
                LIMIT 1
                """,
                (slot_id,),
            ).fetchone()
            if active_recipe is not None:
                raise ValueError("slot_has_active_generation")
            conn.execute("DELETE FROM vn_asset_slots WHERE id = ?", (slot_id,))

    def retry_upload_attachment(self, *, owner_user_id: int, resource_id: str, storage_token: str) -> None:
        """Relinquish only the current attempt after a known attachment rollback."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE vn_asset_idempotency_records
                SET storage_token = '', updated_at = CURRENT_TIMESTAMP
                WHERE owner_user_id = ? AND resource_id = ? AND storage_token = ?
                  AND scope = 'vn_asset_item_upload' AND status = 'in_progress'
                  AND storage_progress_json IS NOT NULL
                """,
                (owner_user_id, resource_id, storage_token),
            )

    def reserve_upload_item(
        self, *, pack_id: int, slot_id: int, progress: dict[str, Any], direct_hash: str | None, **fields: Any,
    ) -> dict[str, Any]:
        """Reuse the fenced HTTP reservation or match an unfinished direct upload."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            item_id = progress.get("item_id")
            if direct_hash is not None:
                fields["backend_metadata"] = {"pending_upload": direct_hash}
                row = conn.execute(
                    """SELECT id FROM vn_asset_items
                       WHERE pack_id = ? AND slot_id = ? AND variant_index = ? AND source = 'uploaded'
                       AND review_status = 'hidden' AND generated_file_id IS NULL AND backend_metadata_json = ?""",
                    (pack_id, slot_id, fields["variant_index"], _json_dump(fields["backend_metadata"])),
                ).fetchone()
                item_id = row["id"] if row else None
            if item_id is not None:
                item = self.get_item(item_id)
                if (
                    item is None
                    or item["pack_id"] != pack_id
                    or item["slot_id"] != slot_id
                    or item["source"] != "uploaded"
                    or item["variant_index"] != fields["variant_index"]
                    or item["parent_item_id"] != fields.get("parent_item_id")
                ):
                    raise ValueError("vn_asset_upload_item_not_found")
                return item
            item = self.create_item(
                pack_id=pack_id, slot_id=slot_id, review_status="hidden", source="uploaded", **fields,
            )
            progress["item_id"] = item["id"]
            return item

    def create_item(
        self,
        *,
        pack_id: int,
        slot_id: int,
        variant_index: int = 0,
        capacity_limit: int | None = None,
        file_artifact_id: str | None = None,
        generated_file_id: int | None = None,
        storage_ref: str | None = None,
        mime_type: str | None = None,
        width: int | None = None,
        height: int | None = None,
        bytes: int | None = None,
        review_status: str = "draft",
        preferred: bool = False,
        source: str = "generated",
        generation_job_id: str | None = None,
        source_prompt_snapshot: Mapping[str, Any] | None = None,
        source_context_snapshot: Mapping[str, Any] | None = None,
        backend_metadata: Mapping[str, Any] | None = None,
        depth_kind: str | None = None,
        parent_item_id: int | None = None,
        has_alpha: bool | None = None,
        crop_box: Mapping[str, Any] | None = None,
        anchor: Mapping[str, float] | None = None,
        scale_hint: float | None = None,
        trim_status: str = "unknown",
        quality_flags: list[str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_schema_initialized()
        if not self._slot_belongs_to_pack(pack_id, slot_id):
            raise ValueError("slot_not_in_pack")
        if preferred and review_status != "approved":
            raise ValueError("preferred_item_must_be_approved")

        with self.db.transaction() as conn:
            if capacity_limit is not None:
                batch_id = (source_context_snapshot or {}).get("batch_id") if source == "generated" else None
                if batch_id is not None:
                    batch = conn.execute(
                        """SELECT status FROM vn_asset_batches WHERE id = ? AND pack_id = ? AND recipe_version = 0""",
                        (batch_id, pack_id),
                    ).fetchone()
                    if batch is None or batch["status"] in {"cancelled", "completed"}:
                        raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
                used = self.generation_capacity_used(pack_id, materializing_legacy_batch=batch_id)
                if used + 1 > capacity_limit:
                    raise VNAssetGenerationError(ERROR_ITEM_LIMIT_EXCEEDED, pack_id=pack_id)
            if preferred:
                conn.execute(
                    """
                    UPDATE vn_asset_items
                    SET preferred = 0, updated_at = CURRENT_TIMESTAMP
                    WHERE pack_id = ? AND slot_id = ?
                    """,
                    (pack_id, slot_id),
                )
            cursor = conn.execute(
                """
                INSERT INTO vn_asset_items (
                    pack_id,
                    slot_id,
                    variant_index,
                    file_artifact_id,
                    generated_file_id,
                    storage_ref,
                    mime_type,
                    width,
                    height,
                    bytes,
                    review_status,
                    preferred,
                    source,
                    generation_job_id,
                    source_prompt_snapshot_json,
                    source_context_snapshot_json,
                    backend_metadata_json,
                    depth_kind,
                    parent_item_id,
                    has_alpha,
                    crop_box_json,
                    anchor_json,
                    scale_hint,
                    trim_status,
                    quality_flags_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pack_id,
                    slot_id,
                    variant_index,
                    file_artifact_id,
                    generated_file_id,
                    storage_ref,
                    mime_type,
                    width,
                    height,
                    bytes,
                    review_status,
                    int(preferred),
                    source,
                    generation_job_id,
                    _json_or_none(source_prompt_snapshot),
                    _json_or_none(source_context_snapshot),
                    _json_or_none(backend_metadata),
                    depth_kind,
                    parent_item_id,
                    None if has_alpha is None else int(has_alpha),
                    _json_or_none(crop_box),
                    _json_or_none(anchor),
                    scale_hint,
                    trim_status,
                    json.dumps(quality_flags or []),
                ),
            )
            item_id = cursor.lastrowid

        item = self.get_item(item_id)
        if item is None:
            raise RuntimeError("created_item_not_found")
        return item

    def get_item(self, item_id: int) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query("SELECT * FROM vn_asset_items WHERE id = ?", (item_id,), read_only=True)
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def item_is_unpublished(self, item_id: int) -> bool:
        """Return whether item_id is awaiting generation, upload or import publication.

        Planned, failed and cancelled reservations are not reviewable, even if
        file metadata is attached. False does not establish item existence or
        approval; unlinked items and completed recipes are published. Database
        and schema initialization errors propagate.
        """
        self._ensure_schema_initialized()
        row = self.db.execute_query(
            """
            SELECT 1 FROM vn_asset_generation_recipes
            WHERE item_id = ? AND outcome_status != 'completed'
            UNION ALL
            SELECT 1 FROM vn_asset_legacy_variant_outcomes
            WHERE item_id = ? AND outcome_status != 'completed'
            UNION ALL
            SELECT 1 FROM vn_asset_items AS item
            JOIN vn_pack_import_journal AS journal ON journal.id = CASE WHEN json_valid(item.source_context_snapshot_json)
                THEN json_extract(item.source_context_snapshot_json, '$.vnpack_import.import_id') END
            WHERE item.id = ? AND journal.completed_at IS NULL
            UNION ALL
            SELECT 1 FROM vn_asset_items WHERE id = ? AND source = 'uploaded'
              AND review_status = 'hidden' AND generated_file_id IS NULL
            LIMIT 1
            """,
            (item_id, item_id, item_id, item_id),
            read_only=True,
        ).fetchone()
        return row is not None

    def delete_item(self, item_id: int) -> bool:
        """Delete an inactive item while retaining terminal recipes and depth children.

        Retain an identity-only receipt for deliberately deleted completed items,
        and clear reference links in the same transaction for NO ACTION schemas.
        Active variant reservations remain protected from deletion.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            active = conn.execute(
                """
                SELECT 1 FROM vn_asset_generation_recipes AS recipe
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                WHERE recipe.item_id = ? AND recipe.outcome_status = 'planned'
                  AND batch.status NOT IN ('completed', 'failed', 'cancelled')
                UNION ALL SELECT 1 FROM vn_asset_legacy_variant_outcomes
                WHERE item_id = ? AND outcome_status = 'pending'
                LIMIT 1
                """,
                (item_id, item_id),
            ).fetchone()
            if active is not None:
                raise VNAssetGenerationError(
                    "vn_asset_variant_in_progress", retryable=True, item_id=item_id,
                )
            with closing(conn.execute(
                """
                SELECT item.id, item.generated_file_id, item.pack_id, item.slot_id,
                       recipe.variant_index, recipe.batch_id, pack.owner_user_id
                FROM vn_asset_generation_recipes AS recipe
                JOIN vn_asset_items AS item ON item.id = recipe.item_id
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id AND batch.pack_id = item.pack_id
                JOIN vn_asset_packs AS pack ON pack.id = item.pack_id AND pack.owner_user_id = batch.requested_by_user_id
                WHERE item.id = ? AND recipe.outcome_status = 'completed' AND batch.recipe_version = 1
                  AND recipe.slot_id = item.slot_id AND recipe.variant_index = item.variant_index
                  AND item.generated_file_id > 0
                """, (item_id,),
            )) as cursor:
                deleted_variants = [dict(row) for row in cursor.fetchall()]
            for identity in deleted_variants:
                conn.execute(
                    "UPDATE vn_asset_generation_recipes SET deleted_item_json = ? "
                    "WHERE batch_id = ? AND slot_id = ? AND variant_index = ?",
                    (json.dumps(identity, sort_keys=True), identity["batch_id"], identity["slot_id"], identity["variant_index"]),
                )
            conn.execute(
                "UPDATE vn_asset_generation_recipes SET item_id = NULL WHERE item_id = ?",
                (item_id,),
            )
            conn.execute(
                "UPDATE vn_asset_items SET parent_item_id = NULL WHERE parent_item_id = ?",
                (item_id,),
            )
            cursor = conn.execute("DELETE FROM vn_asset_items WHERE id = ?", (item_id,))
            return cursor.rowcount > 0

    def attach_registered_item(self, item_id: int, **storage: Any) -> dict[str, Any]:
        """Require an actual attachment. Preserve the reservation on uncertain writes."""
        try:
            item = self.update_item_storage(item_id, **storage)
        except VNAssetGenerationError:
            raise
        except Exception as exc:  # noqa: BLE001 - a lost acknowledgement also requires replay
            raise VNAssetGenerationError(
                "vn_asset_storage_handoff_retryable",
                retryable=True,
                item_id=item_id,
            ) from exc
        if (
            not item
            or item["id"] != item_id
            or not item["generated_file_id"]
            or item["generated_file_id"] != storage["generated_file_id"]
            or item["storage_ref"] != storage["storage_ref"]
        ):
            raise VNAssetGenerationError("vn_asset_storage_handoff_retryable", retryable=True, item_id=item_id)
        return item

    def update_item_storage(
        self,
        item_id: int,
        *,
        generated_file_id: int | None,
        storage_ref: str | None,
        mime_type: str | None,
        width: int | None,
        height: int | None,
        bytes: int | None,
        backend_metadata: Mapping[str, Any] | None = None,
        batch_id: int | None = None,
        slot_id: int | None = None,
        variant_index: int | None = None,
        attempt_token: str | None = None,
        validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Attach file metadata to item_id and return the updated item, or None.

        Variant IDs and attempt_token fence a worker attachment; validate_authority
        is called after the VN write lock. Unclaimed legacy items need no token.
        Raises VNAssetGenerationError for a lost claim and propagates admission
        callback or database failures without translating their error codes.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            if attempt_token is not None:
                _lock_variant(conn, batch_id, slot_id, variant_index)
                if validate_authority is not None:
                    validate_authority()
                claim = conn.execute(
                    """
                    SELECT 1 FROM vn_asset_generation_recipes AS recipe
                    JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                    WHERE recipe.batch_id = ? AND recipe.slot_id = ?
                      AND recipe.variant_index = ? AND recipe.item_id = ?
                      AND recipe.claim_token = ? AND recipe.outcome_status = 'planned'
                      AND batch.status NOT IN ('cancelled', 'failed', 'completed')
                    """,
                    (batch_id, slot_id, variant_index, item_id, attempt_token),
                ).fetchone()
                if claim is None:
                    raise VNAssetGenerationError(
                        "vn_asset_variant_claim_lost", retryable=True,
                        batch_id=batch_id, item_id=item_id,
                    )
            else:
                conn.execute("UPDATE vn_asset_items SET id = id WHERE id = ?", (item_id,))
                claim = conn.execute(
                    """
                    SELECT 1 FROM vn_asset_generation_recipes
                    WHERE item_id = ? AND outcome_status = 'planned' AND claim_token IS NOT NULL
                    """,
                    (item_id,),
                ).fetchone()
                if claim is not None:
                    raise VNAssetGenerationError(
                        "vn_asset_variant_claim_lost", retryable=True, item_id=item_id,
                    )
            conn.execute(
                """
                UPDATE vn_asset_items
                SET generated_file_id = ?,
                    storage_ref = ?,
                    mime_type = ?,
                    width = ?,
                    height = ?,
                    bytes = ?,
                    backend_metadata_json = COALESCE(?, backend_metadata_json),
                    review_status = CASE WHEN source = 'uploaded' AND review_status = 'hidden'
                        AND generated_file_id IS NULL AND ? IS NOT NULL THEN 'draft' ELSE review_status END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    generated_file_id,
                    storage_ref,
                    mime_type,
                    width,
                    height,
                    bytes,
                    _json_or_none(backend_metadata),
                    generated_file_id,
                    item_id,
                ),
            )
        return self.get_item(item_id)

    def list_items(self, pack_id: int, *, include_import_staging: bool = False) -> list[dict[str, Any]]:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query(
            """
            SELECT * FROM vn_asset_items AS item
            WHERE item.pack_id = ?
              AND NOT (item.source = 'uploaded' AND item.review_status = 'hidden' AND item.generated_file_id IS NULL)
              AND NOT EXISTS (
                SELECT 1 FROM vn_asset_generation_recipes AS recipe
                WHERE recipe.item_id = item.id AND recipe.outcome_status != 'completed'
            ) AND NOT EXISTS (
                SELECT 1 FROM vn_asset_legacy_variant_outcomes
                WHERE item_id = item.id AND outcome_status != 'completed'
            ) ORDER BY item.id ASC
            """,
            (pack_id,),
            read_only=True,
        )
        staged = set() if include_import_staging else self.import_staging_ids(pack_id=pack_id)["items"]
        return [dict(row) for row in cursor.fetchall() if row["id"] not in staged]

    def storage_work_is_active(
        self, *, owner_user_id: int, pack_id: int | None = None, include_bound_portability: bool = True,
    ) -> bool:
        """Detect generation and the local side of pending portability admission."""
        self._ensure_schema_initialized()
        row = self.db.execute_query(
            """
            SELECT 1
            FROM vn_asset_batches AS batch
            JOIN vn_asset_packs AS pack ON pack.id = batch.pack_id
            WHERE pack.owner_user_id = ? AND (? IS NULL OR pack.id = ?)
              AND batch.status IN ('planned', 'queued', 'enqueued', 'processing')
            UNION ALL
            SELECT 1 FROM vn_pack_portability_jobs
            WHERE owner_user_id = ? AND (? IS NULL OR pack_id = ?) AND operation = 'export'
              AND status IN ('queued', 'enqueued', 'processing')
              AND (? OR (job_id GLOB '*[^0-9]*' AND datetime(updated_at) > datetime('now', '-1 day')))
            UNION ALL
            SELECT 1 FROM vn_pack_import_journal
            WHERE owner_user_id = ? AND status IN ('queued', 'enqueued', 'processing')
              AND completed_at IS NULL
              AND (? IS NULL OR target_pack_id = ? OR
                   (target_pack_id IS NULL AND target_mode = 'update_existing'))
              AND (? OR (job_id GLOB '*[^0-9]*' AND datetime(updated_at) > datetime('now', '-1 day')))
            LIMIT 1
            """,
            (
                owner_user_id, pack_id, pack_id,
                owner_user_id, pack_id, pack_id, include_bound_portability,
                owner_user_id, pack_id, pack_id, include_bound_portability,
            ),
            read_only=True,
        ).fetchone()
        return row is not None

    def list_storage_items(self, *, owner_user_id: int, offset: int, limit: int) -> list[dict[str, Any]]:
        """Page through published file pointers in the owner's packs, including retained packs."""
        self._ensure_schema_initialized()
        rows = self.db.execute_query(
            """
            SELECT item.id, item.pack_id, item.generated_file_id, item.storage_ref, item.created_at, item.updated_at
            FROM vn_asset_items AS item
            JOIN vn_asset_packs AS pack ON pack.id = item.pack_id
            WHERE pack.owner_user_id = ? AND item.generated_file_id IS NOT NULL
              AND NOT EXISTS (
                  SELECT 1 FROM vn_asset_generation_recipes AS recipe
                  WHERE recipe.item_id = item.id AND recipe.outcome_status != 'completed'
              )
            ORDER BY item.id
            LIMIT ? OFFSET ?
            """,
            (owner_user_id, limit, offset),
            read_only=True,
        ).fetchall()
        return [dict(row) for row in rows]

    def storage_reference_exists(
        self, *, owner_user_id: int, item_id: int, storage_ref: str, generated_file_id: int | None = None,
    ) -> bool:
        """Protect all pointers in this content database, including unpublished and soft-deleted packs."""
        self._ensure_schema_initialized()
        row = self.db.execute_query(
            """
            SELECT 1 FROM vn_asset_items AS item
            JOIN vn_asset_packs AS pack ON pack.id = item.pack_id
            WHERE pack.owner_user_id = ? AND (
                (item.id = ? AND (item.generated_file_id IS NULL OR COALESCE(item.storage_ref, '') = ''))
                OR item.storage_ref IN (?, ?) OR item.generated_file_id = ?
            )
            LIMIT 1
            """,
            (owner_user_id, item_id, storage_ref, storage_ref.replace("/", "\\"), generated_file_id),
            read_only=True,
        ).fetchone()
        return row is not None

    def count_items_for_generation(self, pack_id: int) -> int:
        """Count visible items and active reservations, excluding terminal reservations."""
        self._ensure_schema_initialized()
        row = self.db.execute_query(
            """
            SELECT COUNT(*) AS item_count FROM vn_asset_items AS item
            WHERE item.pack_id = ? AND NOT EXISTS (
                SELECT 1 FROM vn_asset_generation_recipes AS recipe
                WHERE recipe.item_id = item.id
                  AND recipe.outcome_status IN ('failed', 'cancelled')
            ) AND NOT EXISTS (
                SELECT 1 FROM vn_asset_legacy_variant_outcomes
                WHERE item_id = item.id AND outcome_status IN ('failed', 'cancelled')
            )
            """,
            (pack_id,),
            read_only=True,
        ).fetchone()
        return int(row["item_count"])

    def generation_capacity_used(
        self, pack_id: int, *, resuming_legacy_batch: int | None = None, materializing_legacy_batch: int | None = None,
    ) -> int:
        """Count occupied items plus accepted output slots which have no item yet.

        V1 recipe rows are already durable reservations. Older V0 batches have
        only a promised count until their worker creates an item. Their staged
        items already occupy capacity before storage registration completes.
        """
        materialized = self.count_items_for_generation(pack_id)
        row = self.db.execute_query(
            """WITH legacy_holds AS (
                 SELECT b.id, CASE
                     WHEN b.id = ? THEN b.total_variants
                     WHEN b.status = 'failed' THEN COALESCE(b.legacy_reserved_count, b.enqueued_count)
                     ELSE MAX(COALESCE(b.legacy_reserved_count, 0), b.planned_count, b.total_variants) END AS reserved,
                     b.completed_count, b.failed_count
                 FROM vn_asset_batches b WHERE b.pack_id = ? AND b.recipe_version = 0
                   AND b.status NOT IN ('completed', 'cancelled')
                   AND (b.status != 'failed' OR (b.enqueue_error IS NOT NULL AND b.failed_count = 0))
               ), linked_variants AS (
                 SELECT json_extract(i.source_context_snapshot_json, '$.batch_id') AS batch_id,
                        MAX(i.generated_file_id IS NOT NULL) AS published
                 FROM vn_asset_items i WHERE i.pack_id = ? AND i.source = 'generated'
                   AND CASE WHEN json_valid(i.source_context_snapshot_json)
                       THEN json_extract(i.source_context_snapshot_json, '$.slot_id') = i.slot_id
                        AND json_extract(i.source_context_snapshot_json, '$.variant_index') = i.variant_index END
                 GROUP BY batch_id, i.slot_id, i.variant_index
               ), linked AS (
                 SELECT batch_id, SUM(published) AS published, SUM(1 - published) AS staged
                 FROM linked_variants GROUP BY batch_id
               )
               SELECT
                 (SELECT COUNT(*) FROM vn_asset_batches b JOIN vn_asset_generation_recipes r ON r.batch_id = b.id
                  WHERE b.pack_id = ? AND b.recipe_version = 1 AND r.outcome_status = 'planned'
                    AND r.item_id IS NULL AND b.status NOT IN ('completed', 'cancelled', 'failed'))
                 + COALESCE((SELECT SUM(MAX(0, h.reserved - h.failed_count - MAX(h.completed_count, COALESCE(linked.published, 0))
                                          - COALESCE(linked.staged, 0)
                                          - CASE WHEN h.id = ? THEN 1 ELSE 0 END))
                             FROM legacy_holds h LEFT JOIN linked ON linked.batch_id = h.id), 0)""",
            (resuming_legacy_batch, pack_id, pack_id, pack_id, materializing_legacy_batch),
            read_only=True,
        ).fetchone()
        return materialized + int(row[0])

    def admit_legacy_fanout(
        self, batch_id: int, *, pack_id: int, owner_id: int, item_limit: int,
        dispatch_queue: str, authored_slots: list[dict[str, Any]] | None = None,
        read_existing_jobs: Callable[[Mapping[int, int]], set[tuple[int, int]]],
    ) -> tuple[list[tuple[int, int]], set[tuple[int, int]], str]:
        """Pin the bounded V0 plan and its Jobs queue under the pack's SQLite write lock."""
        with self.generation_transaction() as conn:
            row = conn.execute(
                """SELECT b.* FROM vn_asset_batches b JOIN vn_asset_packs p ON p.id = b.pack_id
                   WHERE b.id = ? AND b.pack_id = ? AND b.recipe_version = 0
                     AND b.requested_by_user_id = ? AND p.owner_user_id = ?""",
                (batch_id, pack_id, owner_id, owner_id),
            ).fetchone()
            if row is None:
                raise VNAssetGenerationError("vn_asset_job_owner_mismatch", batch_id=batch_id)
            if row["status"] in {"cancelled", "completed"} or (row["status"] == "failed" and row["failed_count"]):
                raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
            owned_slots = conn.execute("SELECT id, variant_count FROM vn_asset_slots WHERE pack_id = ? ORDER BY id",
                                       (pack_id,)).fetchall()
            if row["legacy_plan_json"] is not None:
                plan = json.loads(row["legacy_plan_json"])
            elif authored_slots is not None:
                plan = [(slot["slot_id"], slot["variant_count"]) for slot in authored_slots]
            else:
                selected_ids, override = legacy_generation_controls(row["options_json"], batch_id)
                plan = [(slot["id"], slot["variant_count"] if override is None else override)
                        for slot in owned_slots if not selected_ids or slot["id"] in selected_ids]
                if selected_ids and len(plan) != len(selected_ids):
                    raise VNAssetGenerationError("vn_asset_legacy_plan_invalid", batch_id=batch_id)
                if (row["status"] in {"planned", "queued"} and not row["enqueued_count"]
                        and row["total_slots"] and row["total_slots"] != len(plan)):
                    raise VNAssetGenerationError("vn_asset_legacy_plan_mismatch", batch_id=batch_id)
            counts = dict(plan)
            owned_ids = {slot["id"] for slot in owned_slots}
            if (len(counts) != len(plan) or not counts.keys() <= owned_ids or
                    any(type(n) is not int or not 0 <= n <= DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT for n in counts.values())):
                raise VNAssetGenerationError("vn_asset_legacy_plan_invalid", batch_id=batch_id)
            total = sum(n for _, n in plan)
            if total != row["total_variants"]:
                raise VNAssetGenerationError("vn_asset_legacy_plan_mismatch", batch_id=batch_id)
            if total and (
                total > item_limit or self.generation_capacity_used(pack_id, resuming_legacy_batch=batch_id) > item_limit
            ):
                raise VNAssetGenerationError(ERROR_ITEM_LIMIT_EXCEEDED, batch_id=batch_id)
            dispatched = read_existing_jobs(counts)
            # Preserve the existing Jobs/slot failure provenance until fanout actually succeeds.
            conn.execute(
                """UPDATE vn_asset_batches SET legacy_plan_json = COALESCE(legacy_plan_json, ?),
                   legacy_dispatch_queue = COALESCE(legacy_dispatch_queue, ?),
                   legacy_reserved_count = ? WHERE id = ?""", (_json_dump(plan), dispatch_queue, total, batch_id),
            )
            return plan, dispatched, row["legacy_dispatch_queue"] or dispatch_queue

    def count_items_referencing_generated_file(
        self,
        generated_file_id: int,
        *,
        exclude_item_id: int | None = None,
    ) -> int:
        self._ensure_schema_initialized()
        if exclude_item_id is None:
            cursor = self.db.execute_query(
                "SELECT COUNT(*) AS count FROM vn_asset_items WHERE generated_file_id = ?",
                (generated_file_id,),
                read_only=True,
            )
        else:
            cursor = self.db.execute_query(
                """
                SELECT COUNT(*) AS count
                FROM vn_asset_items
                WHERE generated_file_id = ? AND id != ?
                """,
                (generated_file_id, exclude_item_id),
                read_only=True,
            )
        row = cursor.fetchone()
        return int(row["count"] if row is not None else 0)

    def get_cancelled_variant_storage_item(
        self, *, batch_id: int, slot_id: int, variant_index: int,
        pack_id: int, user_id: int, generated_file_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Admit cleanup of a hidden terminal reservation by exact variant identity.

        Verify owner/pack/recipe identity and, when supplied, reject every item
        reference from another item to the file. Without a file ID, only discover
        the reservation; with its exact current file ID, detach the unpublished
        attachment under variant write admission. Registration, item, recipe and
        counters remain discoverable; no ledger or accounting row is removed.
        This is not a distributed transaction with storage. Native errors propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            with closing(
                conn.execute(
                    """WITH receipt AS (
                    SELECT batch_id, slot_id, item_id, outcome_status, 1 AS version FROM vn_asset_generation_recipes
                    WHERE batch_id = ? AND slot_id = ? AND variant_index = ? AND outcome_status IN ('cancelled', 'failed')
                    UNION ALL
                    SELECT batch_id, slot_id, item_id, outcome_status, 0 AS version FROM vn_asset_legacy_variant_outcomes
                    WHERE batch_id = ? AND slot_id = ? AND variant_index = ? AND outcome_status IN ('cancelled', 'failed')
                ) SELECT item.* FROM receipt AS recipe
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                JOIN vn_asset_items AS item ON item.id = recipe.item_id
                JOIN vn_asset_packs AS pack ON pack.id = item.pack_id
                WHERE batch.recipe_version = recipe.version
                  AND ((batch.status = 'cancelled' AND (recipe.version = 0 OR recipe.outcome_status = 'cancelled'))
                       OR (recipe.version = 1 AND recipe.outcome_status = 'failed'
                           AND CASE WHEN json_valid(item.backend_metadata_json)
                               THEN json_extract(item.backend_metadata_json, '$.failed_storage_handoff') END = 1)
                       OR (recipe.version = 0 AND batch.status IN ('failed', 'completed')))
                  AND batch.pack_id = ? AND batch.requested_by_user_id = ?
                  AND item.pack_id = batch.pack_id AND item.slot_id = recipe.slot_id
                  AND pack.owner_user_id = ? AND item.review_status = 'hidden'
                  AND (? IS NULL OR item.generated_file_id IS NULL OR item.generated_file_id = ?)
                  AND (? IS NULL OR NOT EXISTS (
                      SELECT 1 FROM vn_asset_items
                      WHERE generated_file_id = ? AND id != item.id
                  ))""",
                    (
                        batch_id,
                        slot_id,
                        variant_index,
                        batch_id,
                        slot_id,
                        variant_index,
                        pack_id,
                        user_id,
                        user_id,
                        generated_file_id,
                        generated_file_id,
                        generated_file_id,
                        generated_file_id,
                    ),
                )
            ) as cursor:
                row = cursor.fetchone()
            if row is None:
                return None
            item = dict(row)
            if generated_file_id is not None and item["generated_file_id"] is not None:
                with closing(conn.execute(
                    """UPDATE vn_asset_items SET generated_file_id = NULL, storage_ref = NULL
                    WHERE id = ? AND generated_file_id = ?""",
                    (item["id"], generated_file_id),
                )):
                    pass
                item["generated_file_id"] = None
                item["storage_ref"] = None
            return item

    def restore_item_parents(
        self, *, pack_id: int, owner_user_id: int, parents: list[tuple[int, int]],
    ) -> None:
        """Attach imported depth items only to backgrounds owned by the same live pack."""
        if not parents:
            return
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            for child_id, parent_id in parents:
                cursor = conn.execute(
                    """
                    UPDATE vn_asset_items AS child
                    SET parent_item_id = ?,
                        updated_at = CASE WHEN parent_item_id IS NULL THEN CURRENT_TIMESTAMP ELSE updated_at END
                    WHERE child.id = ? AND child.pack_id = ?
                      AND (child.parent_item_id IS NULL OR child.parent_item_id = ?)
                      AND EXISTS (
                          SELECT 1 FROM vn_asset_packs AS pack
                          JOIN vn_asset_slots AS depth ON depth.pack_id = pack.id AND depth.id = child.slot_id
                          JOIN vn_asset_items AS parent ON parent.pack_id = pack.id AND parent.id = ?
                          JOIN vn_asset_slots AS background ON background.pack_id = pack.id AND background.id = parent.slot_id
                          WHERE pack.id = child.pack_id AND pack.owner_user_id = ? AND pack.deleted = 0
                            AND depth.asset_type = 'depth_companion' AND background.asset_type = 'background'
                      )
                    """,
                    (parent_id, child_id, pack_id, parent_id, parent_id, owner_user_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError("import_item_parent_conflict")

    def update_item_review(
        self,
        item_id: int,
        *,
        review_status: str,
        preferred: bool | None = None,
        verified_file: VNAssetApprovalFile | None = None,
    ) -> dict[str, Any] | None:
        """Update review state only while the verified approval reference matches."""
        self._ensure_schema_initialized()
        current_item = self.get_item(item_id)
        if current_item is None:
            return None

        next_preferred = preferred
        if review_status != "approved":
            next_preferred = False

        file_id, mime_type = verified_file or (None, None)
        with self.db.transaction() as conn:
            if next_preferred is True:
                conn.execute(
                    """
                    UPDATE vn_asset_items
                    SET preferred = 0, updated_at = CURRENT_TIMESTAMP
                    WHERE pack_id = ? AND slot_id = ? AND id != ?
                    """,
                    (current_item["pack_id"], current_item["slot_id"], item_id),
                )
            cursor = conn.execute(
                """
                UPDATE vn_asset_items
                SET review_status = ?, preferred = COALESCE(?, preferred), updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND (? = 0 OR (generated_file_id = ? AND COALESCE(mime_type, '') = ?))
                """,
                (review_status, next_preferred, item_id, int(verified_file is not None), file_id, mime_type or ""),
            )
            if verified_file is not None and cursor.rowcount != 1:
                raise VNAssetApprovalConflict(item_id)
        return self.get_item(item_id)

    def review_references(
        self,
        item_ids: list[int],
        *,
        owner_user_id: int,
        pack_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve every distinct reviewable item in first-seen order or raise before mutation."""
        self._ensure_schema_initialized()
        return self._review_references(self.db.get_connection(), item_ids, owner_user_id, pack_id)

    def _review_references(
        self, conn: Any, item_ids: list[int], owner_user_id: int, pack_id: int | None
    ) -> list[dict[str, Any]]:
        """Use one connection for the pack, staging and batched visibility checks."""
        staged = self._import_staging_ids(conn, pack_id)
        if pack_id is not None and (
            pack_id in staged["packs"]
            or conn.execute(
                "SELECT 1 FROM vn_asset_packs WHERE id = ? AND owner_user_id = ? AND deleted = 0",
                (pack_id, owner_user_id),
            ).fetchone() is None
        ):
            raise ValueError("pack_not_found")
        references: list[dict[str, Any]] = []
        for batch in batched(dict.fromkeys(item_ids), _ID_BATCH_SIZE):
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"""
                SELECT item.id, item.pack_id, item.generated_file_id, item.mime_type
                FROM vn_asset_items AS item
                JOIN vn_asset_packs AS pack ON pack.id = item.pack_id
                WHERE item.id IN ({placeholders})
                  AND pack.owner_user_id = ? AND pack.deleted = 0 AND (? IS NULL OR pack.id = ?)
                  AND NOT (
                      item.source = 'uploaded' AND item.review_status = 'hidden' AND item.generated_file_id IS NULL
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM vn_asset_generation_recipes
                      WHERE item_id = item.id AND outcome_status != 'completed'
                  ) AND NOT EXISTS (
                      SELECT 1 FROM vn_asset_legacy_variant_outcomes
                      WHERE item_id = item.id AND outcome_status != 'completed'
                  ) AND NOT EXISTS (
                      SELECT 1 FROM vn_pack_import_journal
                      WHERE id = CASE WHEN json_valid(item.source_context_snapshot_json)
                          THEN json_extract(item.source_context_snapshot_json, '$.vnpack_import.import_id') END
                        AND completed_at IS NULL
                  )
                """,  # nosec B608
                (*batch, owner_user_id, pack_id, pack_id),
            ).fetchall()
            visible = {
                row["id"]: dict(row)
                for row in rows
                if row["pack_id"] not in staged["packs"] and row["id"] not in staged["items"]
            }
            if len(visible) != len(batch):
                raise ValueError("item_not_found")
            references.extend(visible[item_id] for item_id in batch)
        return references

    def bulk_update_item_review(
        self,
        item_ids: list[int],
        *,
        owner_user_id: int,
        pack_id: int | None = None,
        review_status: str,
        verified_files: Mapping[int, VNAssetApprovalFile] | None = None,
    ) -> list[dict[str, Any]]:
        """Validate all targets, update and hydrate within the same SQLite write transaction."""
        self._ensure_schema_initialized()
        if not item_ids:
            return []

        # External file checks precede this transaction. Verify their identities again
        # after BEGIN IMMEDIATE, while no other writer can change the references.
        updated: dict[int, dict[str, Any]] = {}
        with self.db.savepoint_transaction() as conn:
            references = self._review_references(conn, item_ids, owner_user_id, pack_id)
            if review_status == "approved" and verified_files is not None:
                for row in references:
                    checked = verified_files.get(row["id"])
                    if (
                        checked is None
                        or row["generated_file_id"] != checked[0]
                        or (row["mime_type"] or "") != (checked[1] or "")
                    ):
                        raise VNAssetApprovalConflict(row["id"])

            for batch in batched((row["id"] for row in references), _ID_BATCH_SIZE):
                placeholders = ",".join("?" for _ in batch)
                cursor = conn.execute(
                    f"""
                    UPDATE vn_asset_items
                    SET review_status = ?, preferred = CASE WHEN ? = 'approved' THEN preferred ELSE 0 END,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id IN ({placeholders})
                    """,  # nosec B608
                    (review_status, review_status, *batch),
                )
                if cursor.rowcount != len(batch):
                    raise ValueError("item_not_found")
                rows = conn.execute(
                    f"""
                    SELECT item.*, slot.asset_type AS slot_asset_type
                    FROM vn_asset_items AS item JOIN vn_asset_slots AS slot ON slot.id = item.slot_id
                    WHERE item.id IN ({placeholders})
                    """,  # nosec B608
                    batch,
                ).fetchall()
                if len(rows) != len(batch):
                    raise ValueError("item_not_found")
                updated.update((row["id"], dict(row)) for row in rows)
        return [updated[item_id] for item_id in item_ids]

    def create_batch(
        self,
        *,
        pack_id: int,
        requested_by_user_id: int,
        status: str = "planned",
        total_slots: int = 0,
        total_variants: int = 0,
        planned_count: int | None = None,
        job_batch_id: str | None = None,
        options: Mapping[str, Any] | None = None,
        recipes: list[Mapping[str, Any]] | None = None,
        idempotency_receipt: Mapping[str, str] | None = None,
        recipe: Mapping[str, Any] | None = None,
        execution_recipe: Mapping[str, Any] | None = None,
        source_batch_id: int | None = None,
    ) -> dict[str, Any]:
        """Persist a batch and both independently supplied recipe representations.

        Args:
            recipes: Frozen per-variant entries with slot_id, variant_index and
                recipe; a nonempty list matching planned_count (or total_variants)
                selects the V1 outcome ledger. None retains legacy execution.
            idempotency_receipt: Exact scoped in-progress receipt to link in the
                same transaction; an unclaimed or already-linked receipt fails.
            recipe: Authored batch snapshot; queued positive-count slots acquire
                latest-generation display ownership, never queue/lease authority.
            execution_recipe: Optional already-pinned execution snapshot.
            source_batch_id: Retry provenance, validated by the service.

        Returns:
            The persisted batch, with nullable snapshot/source fields and the
            ledger version. Neither representation is inferred from the other;
            absent historical snapshots do not authorize regeneration.

        Raises:
            VNAssetGenerationError: Recipe count or receipt admission fails.
            KeyError, TypeError, ValueError: Supplied entries cannot be serialized
                or interpreted. Database errors propagate; all inserts, receipt
                linkage and slot ownership updates roll back together.
        """
        self._ensure_schema_initialized()
        if recipes is not None:
            expected_count = total_variants if planned_count is None else planned_count
            if not recipes or len(recipes) != expected_count:
                raise VNAssetGenerationError("vn_asset_recipe_count_mismatch", pack_id=pack_id)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO vn_asset_batches (
                    pack_id,
                    job_batch_id,
                    requested_by_user_id,
                    status,
                    total_slots,
                    total_variants,
                    planned_count,
                    options_json,
                    recipe_version,
                    recipe_json,
                    execution_recipe_json,
                    source_batch_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pack_id,
                    job_batch_id,
                    requested_by_user_id,
                    status,
                    total_slots,
                    total_variants,
                    total_variants if planned_count is None else planned_count,
                    json.dumps(dict(options or {})),
                    1 if recipes is not None else 0,
                    json.dumps(dict(recipe)) if recipe is not None else None,
                    json.dumps(dict(execution_recipe)) if execution_recipe is not None else None,
                    source_batch_id,
                ),
            )
            batch_id = cursor.lastrowid
            if idempotency_receipt is not None:
                linked = conn.execute(
                    """
                    UPDATE vn_asset_idempotency_records
                    SET batch_id = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE owner_user_id = ? AND scope = ? AND resource_id = ?
                      AND idempotency_key = ? AND payload_hash = ?
                      AND status = 'in_progress' AND batch_id IS NULL
                    """,
                    (
                        batch_id,
                        requested_by_user_id,
                        idempotency_receipt["scope"],
                        idempotency_receipt["resource_id"],
                        idempotency_receipt["idempotency_key"],
                        idempotency_receipt["payload_hash"],
                    ),
                )
                if linked.rowcount != 1:
                    raise VNAssetGenerationError("vn_asset_generation_receipt_not_claimed", pack_id=pack_id)
            if recipes is not None:
                for entry in recipes:
                    conn.execute(
                        """
                        INSERT INTO vn_asset_generation_recipes (
                            batch_id, slot_id, variant_index, recipe_json
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (
                            batch_id,
                            int(entry["slot_id"]),
                            int(entry["variant_index"]),
                            json.dumps(dict(entry["recipe"])),
                        ),
                    )
            if recipe is not None and status == "queued":
                conn.executemany(
                    """UPDATE vn_asset_slots SET latest_generation_batch_id = ?, updated_at = CURRENT_TIMESTAMP
                       WHERE id = ? AND pack_id = ?""",
                    (
                        (batch_id, int(slot["slot_id"]), pack_id)
                        for slot in recipe.get("slots", [])
                        if int(slot["variant_count"]) > 0
                    ),
                )
        batch = self.get_batch(batch_id)
        if batch is None:
            raise RuntimeError("created_batch_not_found")
        return batch

    def fail_batch_enqueue(self, batch_id: int, error: str) -> None:
        """Record a rejected parent job on the batch and its owned slots atomically."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            batch = conn.execute(
                "SELECT pack_id, recipe_json, status FROM vn_asset_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                raise ValueError("vn_asset_batch_not_found")
            if batch["status"] != "queued":
                return
            conn.execute(
                """UPDATE vn_asset_batches SET status = 'failed', enqueue_error = ?,
                   updated_at = CURRENT_TIMESTAMP WHERE id = ?""",
                (error, batch_id),
            )
            recipe = json.loads(batch["recipe_json"]) if batch["recipe_json"] else {"slots": []}
            conn.executemany(
                """UPDATE vn_asset_slots SET status = 'failed', last_error = ?,
                   last_failed_batch_id = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND pack_id = ? AND latest_generation_batch_id = ?""",
                (
                    (error, batch_id, int(slot["slot_id"]), int(batch["pack_id"]), batch_id)
                    for slot in recipe["slots"]
                    if int(slot["variant_count"]) > 0
                ),
            )

    def set_execution_recipe_if_absent(
        self, batch_id: int, recipe: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Pin recipe only for an absent execution snapshot and return the batch.

        Existing JSON is immutable, including an explicit empty snapshot.
        Missing batches raise ValueError; serialization/database errors propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """UPDATE vn_asset_batches SET execution_recipe_json = ?,
                   updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND execution_recipe_json IS NULL""",
                (json.dumps(dict(recipe)), batch_id),
            )
        batch = self.get_batch(batch_id)
        if batch is None:
            raise ValueError("vn_asset_batch_not_found")
        return batch

    def complete_batch_fanout(
        self,
        batch_id: int,
        *,
        planned_count: int,
        enqueued_count: int,
        total_slots: int,
    ) -> dict[str, Any]:
        """Record complete fanout without replacing V1 outcome-derived status.

        V0 enqueue-only failures can recover their owned display. V1 terminal
        outcomes are never reopened by fanout recovery. Counters for published
        or failed variants remain untouched; missing batches raise ValueError
        and database/reconciliation errors propagate atomically.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            # Recover the enqueue outcome without erasing children that already persisted an image.
            recovering = conn.execute(
                """SELECT 1 FROM vn_asset_batches
                   WHERE id = ? AND recipe_version = 0 AND status = 'failed' AND enqueue_error IS NOT NULL
                     AND failed_count = 0""",
                (batch_id,),
            ).fetchone()
            if recovering is not None:
                conn.execute(
                    """UPDATE vn_asset_slots
                       SET status = CASE WHEN EXISTS (
                           SELECT 1 FROM vn_asset_items AS item
                           WHERE item.slot_id = vn_asset_slots.id AND item.source = 'generated'
                             AND (item.generated_file_id IS NOT NULL OR item.storage_ref IS NOT NULL)
                             AND CASE WHEN json_valid(item.source_context_snapshot_json)
                               THEN json_extract(item.source_context_snapshot_json, '$.batch_id')
                               END = ?
                       ) THEN 'reviewing' ELSE 'generating' END,
                       last_error = NULL, last_failed_batch_id = NULL,
                       updated_at = CURRENT_TIMESTAMP
                       WHERE latest_generation_batch_id = ? AND last_failed_batch_id = ?""",
                    (batch_id, batch_id, batch_id),
                )
            conn.execute(
                """UPDATE vn_asset_batches
                   SET status = CASE
                       WHEN status IN ('queued', 'enqueued')
                         OR (recipe_version = 0 AND status = 'failed'
                             AND enqueue_error IS NOT NULL AND failed_count = 0)
                       THEN 'enqueued' ELSE status END,
                       planned_count = ?, enqueued_count = ?,
                       legacy_reserved_count = CASE WHEN recipe_version = 0 THEN ? ELSE legacy_reserved_count END,
                       enqueue_error = CASE
                           WHEN recipe_version = 1 AND status IN ('failed', 'cancelled')
                           THEN enqueue_error ELSE NULL END,
                       total_slots = ?, total_variants = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE id = ?""",
                (planned_count, enqueued_count, planned_count, total_slots, planned_count, batch_id),
            )
            conn.execute(
                """UPDATE vn_asset_batches
                   SET status = 'completed', completed_at = COALESCE(completed_at, CURRENT_TIMESTAMP),
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND status = 'enqueued' AND failed_count = 0
                     AND planned_count >= 0 AND completed_count >= planned_count""",
                (batch_id,),
            )
        batch = self.get_batch(batch_id)
        if batch is None:
            raise ValueError("vn_asset_batch_not_found")
        return batch

    def fail_batch_fanout_if_active(
        self,
        batch_id: int,
        *,
        error: str,
        planned_count: int | None = None,
        enqueued_count: int | None = None,
        failed_slot_ids: Iterable[int] = (),
        reserved_count: int | None = None,
    ) -> dict[str, Any]:
        """Record active fanout errors with version-specific recovery semantics.

        V1 keeps outcome-derived status/counters and slot provenance: partial
        enqueue records progress/error for recovery of the same original batch.
        V0 retains exhausted-fanout failure of only the supplied still-owned
        slots or same-pack NULL legacy ownership. Terminal V1 rows are unchanged.
        Return the persisted batch; missing batches raise ValueError and
        database errors roll back writes.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """UPDATE vn_asset_batches
                   SET status = CASE WHEN recipe_version = 0 THEN 'failed' ELSE status END,
                       legacy_reserved_count = CASE WHEN recipe_version = 0 THEN COALESCE(?, ?, legacy_reserved_count, enqueued_count) END,
                       planned_count = COALESCE(?, planned_count),
                       enqueued_count = COALESCE(?, enqueued_count),
                       enqueue_error = ?, updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND (
                       status IN ('queued', 'enqueued', 'processing')
                       OR (recipe_version = 0 AND status = 'failed'
                           AND enqueue_error IS NOT NULL AND failed_count = 0)
                   )""",
                (reserved_count, enqueued_count, planned_count, enqueued_count, error, batch_id),
            )
            if cursor.rowcount:
                conn.executemany(
                    """UPDATE vn_asset_slots
                       SET status = 'failed', last_error = ?, last_failed_batch_id = ?,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE id = ?
                         AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)
                         AND pack_id = (
                             SELECT pack_id FROM vn_asset_batches WHERE id = ? AND recipe_version = 0
                         )""",
                    ((error, batch_id, slot_id, batch_id, batch_id) for slot_id in failed_slot_ids),
                )
        batch = self.get_batch(batch_id)
        if batch is None:
            raise ValueError("vn_asset_batch_not_found")
        return batch

    def legacy_variant_result(
        self, batch_id: int, slot_id: int, variant_index: int, *, job_id: str | None,
        validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Read the V0 reservation or receipt, adopting an unambiguous pre-upgrade publication.

        Historical aggregate counts cannot identify the transition that wrote an item.
        Consume an unattributed historical success if available, or credit the
        newly proven outcome. Require matching stored job, pack, slot, batch and
        variant identities; another delivery's file is never adopted.
        """
        self._ensure_schema_initialized()
        key = (batch_id, slot_id, variant_index)
        with self.db.transaction() as conn:
            _lock_variant(conn, *key)
            outcome = conn.execute(
                """SELECT outcome_status, item_id AS id, generated_file_id, b.pack_id, r.slot_id
                   FROM vn_asset_legacy_variant_outcomes r JOIN vn_asset_batches b ON b.id = r.batch_id
                   WHERE r.batch_id = ? AND r.slot_id = ? AND r.variant_index = ?""", key,
            ).fetchone()
            if outcome is not None:
                if outcome["outcome_status"] in {"pending", "completed"}:
                    return dict(outcome)
                if outcome["outcome_status"] == "failed":
                    raise VNAssetGenerationError("vn_asset_variant_failed", batch_id=batch_id, slot_id=slot_id)
                return None
            candidates = conn.execute(
                """WITH historical AS (
                   SELECT i.id, i.generated_file_id, i.pack_id, i.slot_id, i.generation_job_id,
                          CASE WHEN json_valid(i.source_context_snapshot_json) THEN
                              json_extract(i.source_context_snapshot_json, '$.batch_id') = b.id AND
                              json_extract(i.source_context_snapshot_json, '$.pack_id') = i.pack_id AND
                              json_extract(i.source_context_snapshot_json, '$.slot_id') = i.slot_id AND
                              json_extract(i.source_context_snapshot_json, '$.variant_index') = i.variant_index
                          END AS matches_context
                   FROM vn_asset_items i JOIN vn_asset_batches b ON b.pack_id = i.pack_id
                   WHERE b.id = ? AND b.recipe_version = 0 AND i.slot_id = ? AND i.variant_index = ?
                     AND i.source = 'generated' AND i.generated_file_id > 0 AND i.storage_ref IS NOT NULL
                   ) SELECT * FROM historical WHERE matches_context OR generation_job_id = ? LIMIT 2""",
                (*key, job_id),
            ).fetchall()
            if not candidates:
                return None
            if (not job_id or len(candidates) != 1 or not candidates[0]["matches_context"]
                    or candidates[0]["generation_job_id"] != job_id):
                raise VNAssetGenerationError("vn_asset_legacy_variant_ambiguous", batch_id=batch_id, slot_id=slot_id)
            item = dict(candidates[0])
            if validate_authority is not None:
                validate_authority()
            conn.execute(
                """INSERT INTO vn_asset_legacy_variant_outcomes
                   (batch_id, slot_id, variant_index, outcome_status, item_id, generated_file_id)
                   VALUES (?, ?, ?, 'completed', ?, ?)""", (*key, item["id"], item["generated_file_id"]),
            )
            missing_credit = conn.execute(
                """SELECT status != 'cancelled' AND completed_count < (
                       SELECT COUNT(*) FROM vn_asset_legacy_variant_outcomes
                       WHERE batch_id = ? AND outcome_status = 'completed'
                   ) FROM vn_asset_batches WHERE id = ?""", (batch_id, batch_id),
            ).fetchone()[0]
            if missing_credit:
                _increment_legacy_completion(conn, batch_id)
            return {**item, "outcome_status": "completed"}

    def reserve_legacy_variant_item(
        self, batch_id: int, slot_id: int, variant_index: int, *, item_fields: Mapping[str, Any],
        render_tag: str | None = None, validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Allocate one storage source per historical variant, even across Jobs redelivery."""
        self._ensure_schema_initialized()
        key = (batch_id, slot_id, variant_index)
        with self.db.transaction() as conn:
            _lock_variant(conn, *key)
            if validate_authority is not None:
                validate_authority()
            row = conn.execute(
                """SELECT b.status, r.outcome_status, r.item_id FROM vn_asset_batches b
                   JOIN vn_asset_slots s ON s.pack_id = b.pack_id AND s.id = ?
                   LEFT JOIN vn_asset_legacy_variant_outcomes r
                     ON r.batch_id = b.id AND r.slot_id = s.id AND r.variant_index = ?
                   WHERE b.id = ? AND b.recipe_version = 0 AND b.pack_id = ?""",
                (slot_id, variant_index, batch_id, item_fields["pack_id"]),
            ).fetchone()
            if row is None or (row["status"] in {"completed", "cancelled"} and row["outcome_status"] != "completed"):
                raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
            if row["outcome_status"] == "failed":
                raise VNAssetGenerationError("vn_asset_variant_failed", batch_id=batch_id, slot_id=slot_id)
            if row["item_id"] is not None:
                item = self.get_item(row["item_id"])
                if item is None:
                    raise VNAssetGenerationError("vn_asset_recipe_item_missing", batch_id=batch_id)
            else:
                item = self.create_item(slot_id=slot_id, variant_index=variant_index, review_status="hidden", **item_fields)
                conn.execute(
                    """INSERT INTO vn_asset_legacy_variant_outcomes
                       (batch_id, slot_id, variant_index, outcome_status, item_id) VALUES (?, ?, ?, 'pending', ?)""",
                    (*key, item["id"]),
                )
            if render_tag is not None and row["outcome_status"] != "completed":
                conn.execute(
                    """UPDATE vn_asset_legacy_variant_outcomes
                       SET pending_renders_json = json_set(COALESCE(pending_renders_json, '{}'), ?, json(?))
                       WHERE batch_id = ? AND slot_id = ? AND variant_index = ?""",
                    (f'$."{render_tag}"', _json_dump(dict(item_fields)), *key),
                )
            return item

    def record_batch_variant_success(
        self, batch_id: int, slot_id: int, variant_index: int, item_id: int, *, storage: Mapping[str, Any],
        registration_tags: Iterable[str] = (), delivery_fingerprint: str | None = None,
        validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Attach storage, publish the reserved item and count its first success atomically."""
        key = (batch_id, slot_id, variant_index)
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            _lock_variant(conn, *key)
            row = conn.execute(
                """SELECT b.status, b.pack_id, r.outcome_status, r.item_id, r.generated_file_id, r.pending_renders_json
                   FROM vn_asset_legacy_variant_outcomes r JOIN vn_asset_batches b ON b.id = r.batch_id
                   WHERE r.batch_id = ? AND r.slot_id = ? AND r.variant_index = ?""", key,
            ).fetchone()
            if row is None or row["item_id"] != item_id:
                raise VNAssetGenerationError("vn_asset_recipe_item_missing", batch_id=batch_id, item_id=item_id)
            if row["outcome_status"] == "completed":
                return {"id": item_id, "pack_id": row["pack_id"], "slot_id": slot_id,
                        "generated_file_id": row["generated_file_id"]}
            if row["status"] in {"completed", "cancelled"} or row["outcome_status"] != "pending":
                raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
            if validate_authority is not None:
                validate_authority()
            # The registration can belong to a competing render or a previous process.
            # Only its stored tag identifies the matching prompt, model and dimensions.
            renders = json.loads(row["pending_renders_json"] or "{}")
            matches = [renders[tag] for tag in registration_tags if isinstance(tag, str) and tag in renders]
            render = matches[0] if len(matches) == 1 else {}
            metadata = {
                **render.get("backend_metadata", {}),
                "content_type": storage["mime_type"], "bytes_len": storage["bytes"],
            }
            context = dict(render.get("source_context_snapshot") or {
                "batch_id": batch_id, "pack_id": row["pack_id"], "slot_id": slot_id, "variant_index": variant_index,
            })
            if delivery_fingerprint:
                context["legacy_delivery_fingerprint"] = delivery_fingerprint
            item = self.update_item_storage(
                item_id, generated_file_id=storage["generated_file_id"], storage_ref=storage["storage_ref"],
                mime_type=storage["mime_type"], bytes=storage["bytes"], width=render.get("width"),
                height=render.get("height"), backend_metadata=metadata,
            )
            if item is None or not item["generated_file_id"]:
                raise VNAssetGenerationError("vn_asset_item_storage_missing", batch_id=batch_id, item_id=item_id)
            conn.execute(
                """UPDATE vn_asset_items SET review_status = 'draft', source_prompt_snapshot_json = ?,
                   source_context_snapshot_json = ? WHERE id = ?""",
                (_json_or_none(render.get("source_prompt_snapshot")), _json_dump(context), item_id),
            )
            item["review_status"] = "draft"
            conn.execute(
                """UPDATE vn_asset_legacy_variant_outcomes SET outcome_status = 'completed', generated_file_id = ?, pending_renders_json = NULL
                   WHERE batch_id = ? AND slot_id = ? AND variant_index = ?""", (item["generated_file_id"], *key),
            )
            self.mark_slot_generation_succeeded(slot_id, batch_id)
            _increment_legacy_completion(conn, batch_id)
            return item

    def record_batch_variant_failure(
        self, batch_id: int, *, slot_id: int, variant_index: int, error: str,
        validate_authority: Callable[[], None] | None = None,
    ) -> None:
        """Accept one final failure per V0 variant while preserving committed or cancelled outcomes."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            if validate_authority is not None:
                validate_authority()
            accepted = conn.execute(
                """INSERT INTO vn_asset_legacy_variant_outcomes (batch_id, slot_id, variant_index, outcome_status)
                   SELECT b.id, s.id, ?, 'failed' FROM vn_asset_batches b
                   JOIN vn_asset_slots s ON s.pack_id = b.pack_id AND s.id = ?
                   WHERE b.id = ? AND b.recipe_version = 0 AND b.status NOT IN ('completed', 'cancelled')
                   ON CONFLICT(batch_id, slot_id, variant_index) DO UPDATE SET outcome_status = 'failed', pending_renders_json = NULL
                   WHERE outcome_status = 'pending'""", (variant_index, slot_id, batch_id),
            )
            if not accepted.rowcount:
                return
            conn.execute(
                """UPDATE vn_asset_slots
                   SET status = 'failed', last_error = ?, last_failed_batch_id = ?,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (error, batch_id, slot_id, batch_id),
            )
            conn.execute(
                """UPDATE vn_asset_batches
                   SET failed_count = failed_count + 1,
                       status = CASE WHEN status IN ('completed', 'cancelled') THEN status ELSE 'failed' END,
                       updated_at = CURRENT_TIMESTAMP
                   WHERE id = ?""",
                (batch_id,),
            )

    def get_batch(self, batch_id: int) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query("SELECT * FROM vn_asset_batches WHERE id = ?", (batch_id,), read_only=True)
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def begin_inline_legacy_display(
        self, batch_id: int, slot_id: int, *, on_acquired: Callable[[], None] | None = None,
    ) -> None:
        """Track one inline call's exact slot locally, without admitting execution.

        This display-only count is not shared across repository instances or
        processes. Jobs-backed work uses the authoritative reader instead.
        No transaction/connection is held across the caller's await.
        Serialize only the local counter update against owning-thread cleanup.
        Notify acquisition before transaction exit so a cancelled await cannot
        hide this delivery's cleanup ownership.
        """
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, None)
            key = (batch_id, slot_id)
            with self._inline_legacy_activity_lock:
                self._inline_legacy_activity[key] = self._inline_legacy_activity.get(key, 0) + 1
                if on_acquired is not None:
                    on_acquired()

    def finish_legacy_display(
        self, batch_id: int, slot_id: int, *, inline: bool, fallback_status: str | None,
        finishing_delivery: tuple[int, str] | None = None,
    ) -> None:
        """Clear local execution display and reconcile mixed-version work.

        Legacy outcome/counter writes remain with the worker. Without V1
        history keep its terminal display; on coroutine cancellation derive a
        non-sticky display. Body errors raise LegacyDisplayReconciliationError
        with a safe rollback message and internal original type/traceback.
        Transaction entry/exit errors propagate unchanged.
        Local cleanup occurs even if reconciliation fails; it creates no
        persisted claim or fence.
        Exclude only this exact finishing Jobs ID/lease during SDK handoff;
        replacement leases and siblings still contribute to display.
        The local counter lock never spans database admission or reconciliation.
        """
        if inline:
            key = (batch_id, slot_id)
            with self._inline_legacy_activity_lock:
                remaining = self._inline_legacy_activity.get(key, 0) - 1
                if remaining > 0:
                    self._inline_legacy_activity[key] = remaining
                else:
                    self._inline_legacy_activity.pop(key, None)
        with self.db.transaction() as conn:
            try:
                _lock_variant(conn, batch_id, slot_id, None)
                if conn.execute(
                    "SELECT 1 FROM vn_asset_batches WHERE id = ? AND status = 'cancelled'", (batch_id,),
                ).fetchone():
                    fallback_status = None
                mixed = conn.execute(
                    "SELECT 1 FROM vn_asset_generation_recipes WHERE slot_id = ? LIMIT 1", (slot_id,),
                ).fetchone()
                if mixed is not None or fallback_status is None:
                    self._refresh_slot_generation_status(
                        conn, slot_id, fallback_status=fallback_status, finishing_delivery=finishing_delivery,
                    )
            except Exception as exc:  # noqa: BLE001 - display rollback must not log provider/reader messages
                raise LegacyDisplayReconciliationError(exc) from None

    def _refresh_slot_generation_status(
        self, conn: Any, slot_id: int, *, fallback_status: str | None = None,
        finishing_delivery: tuple[int, str] | None = None,
        active_legacy_only: bool = False,
    ) -> None:
        """Read exact legacy activity after write admission, then reconcile V1.

        Failed V0 batches may still have executing children; cancelled batches
        never contribute. Published provenance settles only its exact Jobs
        delivery while completing. Aggregate counters are not liveness.
        active_legacy_only skips all display writes without verified legacy
        activity, retaining stale callers' authored ownership/provenance fences.
        For active_legacy_only, an observational Jobs-reader failure retains
        only verified inline activity; otherwise reader errors propagate.
        No execution admission is granted; all database operations outside
        that reader callback retain their original failure propagation.
        """
        slot = conn.execute(
            """
            SELECT slot.pack_id, pack.owner_user_id FROM vn_asset_slots AS slot
            JOIN vn_asset_packs AS pack ON pack.id = slot.pack_id WHERE slot.id = ?
            """, (slot_id,),
        ).fetchone()
        if slot is None:
            return
        batches = {int(row["id"]): str(row["status"]) for row in conn.execute(
            "SELECT id, status FROM vn_asset_batches WHERE pack_id = ? AND recipe_version = 0 AND status != 'cancelled'",
            (slot["pack_id"],),
        ).fetchall()}
        with self._inline_legacy_activity_lock:
            active = any(self._inline_legacy_activity.get((batch_id, slot_id), 0) for batch_id in batches)
        queued = False
        if batches and self.legacy_activity_reader is not None:
            settled: set[tuple[int, int, str]] = set()
            for row in conn.execute(
                """
                SELECT source_context_snapshot_json FROM vn_asset_items AS item
                WHERE slot_id = ? AND generated_file_id IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM vn_asset_generation_recipes WHERE item_id = item.id
                )
                """, (slot_id,),
            ).fetchall():
                context = json.loads(row["source_context_snapshot_json"] or "{}")
                if isinstance(context, dict) and all(type(context.get(key)) is int for key in ("batch_id", "variant_index")):
                    fingerprint = context.get("legacy_delivery_fingerprint")
                    if isinstance(fingerprint, str) and fingerprint:
                        settled.add((context["batch_id"], context["variant_index"], fingerprint))
            try:
                jobs_active, queued = self.legacy_activity_reader(
                    int(slot["pack_id"]), slot_id, int(slot["owner_user_id"]), batches, settled, finishing_delivery,
                )
            except Exception:  # noqa: BLE001 - only this observational callback is advisory on legacy start
                if not active_legacy_only:
                    raise
            else:
                active = active or jobs_active
        if active_legacy_only and not active:
            return
        _refresh_slot_generation_status(conn, slot_id, legacy_activity=(active, queued), fallback_status=fallback_status)

    def cancel_batch(self, batch_id: int) -> dict[str, Any] | None:
        """Cancel batch_id and return its row, or None if it does not exist.

        Reconcile already-cancelled V1 batches, preserving completed/failed
        recipes and counters. An already-reconciled V1 batch keeps its exact row,
        including updated_at, while slot reconciliation remains caller-owned.
        V0 keeps unconditional cancellation. Database failures propagate and
        roll back the transition.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            # Acquire write admission before observing the batch or its recipes.
            conn.execute("UPDATE vn_asset_batches SET status = status WHERE id = ?", (batch_id,))
            batch = conn.execute(
                "SELECT status, recipe_version, cancelled_count FROM vn_asset_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None:
                return None
            if int(batch["recipe_version"] or 0) == 0:
                conn.execute(
                    """UPDATE vn_asset_legacy_variant_outcomes SET outcome_status = 'cancelled', pending_renders_json = NULL
                       WHERE batch_id = ? AND outcome_status = 'pending'""", (batch_id,),
                )
                conn.execute(
                    "UPDATE vn_asset_batches SET status = 'cancelled', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (batch_id,),
                )
            elif batch["status"] not in {"completed", "failed"}:
                changed_recipes = conn.execute(
                    """
                    UPDATE vn_asset_generation_recipes SET outcome_status = 'cancelled'
                    WHERE batch_id = ? AND outcome_status NOT IN ('completed', 'failed', 'cancelled')
                    """,
                    (batch_id,),
                ).rowcount
                cancelled_count = conn.execute(
                    """SELECT COUNT(*) FROM vn_asset_generation_recipes
                       WHERE batch_id = ? AND outcome_status = 'cancelled'""",
                    (batch_id,),
                ).fetchone()[0]
                if (
                    batch["status"] != "cancelled"
                    or changed_recipes
                    or batch["cancelled_count"] != cancelled_count
                ):
                    conn.execute(
                        """UPDATE vn_asset_batches
                           SET status = 'cancelled', cancelled_count = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE id = ?""",
                        (cancelled_count, batch_id),
                    )
                for row in conn.execute(
                    "SELECT DISTINCT slot_id FROM vn_asset_generation_recipes WHERE batch_id = ?", (batch_id,)
                ).fetchall():
                    self._refresh_slot_generation_status(conn, int(row["slot_id"]))
        return self.get_batch(batch_id)

    def list_batches(self, pack_id: int) -> list[dict[str, Any]]:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query(
            "SELECT * FROM vn_asset_batches WHERE pack_id = ? ORDER BY id DESC",
            (pack_id,),
            read_only=True,
        )
        return [dict(row) for row in cursor.fetchall()]

    def fail_batch_integrity(self, batch_id: int, *, error: str) -> dict[str, Any] | None:
        """Atomically fail surviving unfinished V1 recipes and release capacity.

        Increment failed_count only for this transition, preserving historical
        terminal counts even when ledger rows are missing. Reconcile every
        surviving slot without changing approved items or bytes. Cancellation
        takes precedence: leftover recipes become cancelled, adding only new
        cancellations to historical counts. Completed batches are unchanged;
        a repeated failure is idempotent. Newly failed recipe slots record this
        batch's error/source only for its latest owner or same-pack NULL legacy
        ownership, without overriding derived review status. Cancelled batches
        never publish failure provenance.
        Missing rows do not imply new outcomes or permission to delete assets.
        Database/reconciliation failures propagate and roll back all changes.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute("UPDATE vn_asset_batches SET status=status WHERE id=?", (batch_id,))
            batch = conn.execute(
                "SELECT pack_id, status, recipe_version FROM vn_asset_batches WHERE id=?", (batch_id,),
            ).fetchone()
            if batch is None:
                return None
            if int(batch["recipe_version"] or 0) != 1:
                raise VNAssetGenerationError("vn_asset_recipe_version_unsupported", batch_id=batch_id)
            if batch["status"] == "completed":
                return self.get_batch(batch_id)
            cancelled = batch["status"] == "cancelled"
            newly_failed_slot_ids = [] if cancelled else [int(row["slot_id"]) for row in conn.execute(
                """
                SELECT DISTINCT slot_id FROM vn_asset_generation_recipes
                WHERE batch_id=? AND outcome_status NOT IN ('completed', 'failed', 'cancelled')
                """,
                (batch_id,),
            ).fetchall()]
            updated = conn.execute(
                """
                UPDATE vn_asset_generation_recipes SET outcome_status=?
                WHERE batch_id=? AND outcome_status NOT IN ('completed', 'failed', 'cancelled')
                """,
                ("cancelled" if cancelled else "failed", batch_id),
            ).rowcount
            if updated or batch["status"] not in {"failed", "cancelled"}:
                conn.execute(
                    """
                    UPDATE vn_asset_batches
                    SET status=CASE WHEN status='cancelled' THEN status ELSE 'failed' END,
                        enqueue_error=CASE WHEN status='cancelled' THEN enqueue_error ELSE ? END,
                        failed_count=failed_count+?, cancelled_count=cancelled_count+?,
                        updated_at=CURRENT_TIMESTAMP
                    WHERE id=?
                    """,
                    (error, 0 if cancelled else updated, updated if cancelled else 0, batch_id),
                )
                slots = conn.execute(
                    "SELECT DISTINCT slot_id FROM vn_asset_generation_recipes WHERE batch_id=? ORDER BY slot_id",
                    (batch_id,),
                ).fetchall()
                for row in slots:
                    self._refresh_slot_generation_status(conn, int(row["slot_id"]))
                conn.executemany(
                    """UPDATE vn_asset_slots SET last_error = ?, last_failed_batch_id = ?
                       WHERE id = ? AND pack_id = ?
                         AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                    ((error, batch_id, slot_id, batch["pack_id"], batch_id)
                     for slot_id in newly_failed_slot_ids),
                )
        return self.get_batch(batch_id)

    async def fail_batch_integrity_async(self, batch_id: int, *, error: str) -> dict[str, Any] | None:
        """Await complete integrity reconciliation on a new connection-owning thread.

        Keep this repository's inline activity and callback context. A dedicated
        one-operation executor cannot inherit an existing thread-local handle;
        only its new ChaChaNotes connection is closed, never caller/global pools.
        Cancellation waits for commit/rollback and cleanup; original operation
        failures still propagate even when cancellation was requested.
        Private memory and active caller transactions stay on the owner thread
        to preserve identity and caller rollback, so those modes may block.
        Schema setup remains caller-owned, as with async outcome observations.
        """
        self._ensure_schema_initialized()
        if self.db.is_memory_db or self.db.get_connection().in_transaction:
            return self.fail_batch_integrity(batch_id, error=error)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vn-integrity") as executor:
            operation = asyncio.get_running_loop().run_in_executor(
                executor, copy_context().run, partial(self._fail_batch_integrity_owned, batch_id, error=error),
            )
            cancellation: asyncio.CancelledError | None = None
            while not operation.done():
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError as exc:
                    cancellation = exc
            result = operation.result()
            if cancellation is not None:
                raise cancellation
            return result

    def _fail_batch_integrity_owned(self, batch_id: int, *, error: str) -> dict[str, Any] | None:
        """Run integrity reconciliation and dispose only the new executor-thread handle."""
        try:
            return self.fail_batch_integrity(batch_id, error=error)
        finally:
            self.db.close_connection()

    def list_batch_recipes(self, batch_id: int) -> list[dict[str, Any]]:
        """Return decoded recipes for batch_id in slot/variant order.

        Returns an empty list for an unknown batch; database/JSON errors propagate.
        """
        self._ensure_schema_initialized()
        rows = self.db.execute_query(
            """
            SELECT slot_id, variant_index, recipe_json
            FROM vn_asset_generation_recipes
            WHERE batch_id = ? ORDER BY slot_id, variant_index
            """,
            (batch_id,),
            read_only=True,
        ).fetchall()
        return [
            {
                "slot_id": int(row["slot_id"]),
                "variant_index": int(row["variant_index"]),
                "recipe": json.loads(row["recipe_json"]),
            }
            for row in rows
        ]

    def get_batch_recipe(
        self, batch_id: int, slot_id: int, variant_index: int
    ) -> dict[str, Any] | None:
        """Return the decoded recipe for the supplied variant IDs, or None.

        Database and malformed persisted JSON errors propagate to the caller.
        """
        self._ensure_schema_initialized()
        row = self.db.execute_query(
            """
            SELECT recipe_json FROM vn_asset_generation_recipes
            WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
            """,
            (batch_id, slot_id, variant_index),
            read_only=True,
        ).fetchone()
        return json.loads(row["recipe_json"]) if row is not None else None

    def get_variant_outcome(
        self, batch_id: int, slot_id: int, variant_index: int
    ) -> dict[str, Any] | None:
        """Return the outcome and fence for the supplied variant IDs, or None.

        This observation is not authority to mutate; database errors propagate.
        """
        self._ensure_schema_initialized()
        with closing(self.db.execute_query(_VARIANT_OUTCOME_QUERY, (batch_id, slot_id, variant_index), read_only=True)) as cursor:
            row = cursor.fetchone()
        return dict(row) if row is not None else None

    async def get_variant_outcome_async(
        self, batch_id: int, slot_id: int, variant_index: int,
    ) -> dict[str, Any] | None:
        """Observe normal file-backed outcomes off-thread using an owned reader.

        Only a plain dict/None crosses threads. Private memory and active caller
        transactions retain owner-thread reads to preserve connection-local
        state, so this is not a universal nonblocking I/O guarantee. Schema
        setup remains caller-owned. No cursor/transaction/pooled handle moves
        between threads or is closed by the reader; read failures propagate.
        """
        self._ensure_schema_initialized()
        if self.db.is_memory_db or self.db.get_connection().in_transaction:
            return self.get_variant_outcome(batch_id, slot_id, variant_index)
        return await asyncio.to_thread(
            _read_variant_outcome_file, self.db.db_path.as_uri(), batch_id, slot_id, variant_index,
        )

    async def run_worker_replay_operation(
        self, operation: Callable[[], _ReplayResult],
    ) -> _ReplayResult:
        """Await a complete worker replay read/transition on a fresh owning thread.

        The callback must materialize its result and finish all cursor/transaction
        work before returning. Only dict/None crosses the boundary. Close only the
        fresh thread's repository handle, including after an exception. Cancellation
        waits for commit/rollback/close and wins over a concurrent operation error.
        Without cancellation native operation errors propagate. Any required schema
        setup runs on the same thread as the operation. File-backed calls wait for
        a shared worker permit before dispatch. Private-memory databases and active
        caller transactions retain the synchronous owner-thread fallback.
        """
        return await self.run_pack_operation(operation)

    async def run_pack_operation(
        self, operation: Callable[_P, _R], /, *args: _P.args, **kwargs: _P.kwargs,
    ) -> _R:
        """Finish a synchronous pack phase and close its SQLite handle before returning.

        The callback must return materialized data and finish its transactions.
        Private in-memory data and an existing transaction stay on the caller.
        Inspect the SQLite thread-local directly to avoid opening or probing a
        database connection on the event loop just to decide where to run.
        """
        connection = getattr(self.db._local, "conn", None)
        if self.db.is_memory_db or (connection is not None and connection.in_transaction):
            self._ensure_schema_initialized()
            return operation(*args, **kwargs)

        def run_owned() -> _R:
            """Dispose only the new thread's connection after the full operation."""
            with pack_worker_connection(self.db):
                self._ensure_schema_initialized()
                return operation(*args, **kwargs)

        # Queue before creating a thread. Cancellation while waiting must not
        # dispatch a mutation. Once started, keep the permit through close.
        async with current_default_thread_limiter():
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vn-replay") as executor:
                pending = asyncio.get_running_loop().run_in_executor(executor, copy_context().run, run_owned)
                completion = asyncio.create_task(asyncio.wait({pending}))
                cancellation: asyncio.CancelledError | None = None
                while not completion.done():
                    try:
                        await asyncio.shield(completion)
                    except asyncio.CancelledError as exc:
                        cancellation = exc
                if cancellation is not None:
                    if not pending.cancelled():
                        pending.exception()
                    raise cancellation
                return pending.result()

    def claim_variant(
        self,
        *,
        batch_id: int,
        slot_id: int,
        variant_index: int,
        lease_id: str,
        attempt_token: str,
        item_fields: Mapping[str, Any],
        allow_takeover: bool = False,
        expected_claim_token: str | None = None,
        validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Admit a claim under the VN write lock with Jobs validation and token CAS.

        Variant IDs select the recipe; item_fields initialize its stable hidden
        item. lease_id/attempt_token identify this delivery. expected_claim_token
        must match the observed fence, and allow_takeover requires a fresh
        validate_authority callback. Returns the reserved item. Raises
        VNAssetGenerationError on a terminal variant, duplicate lease, changed
        fence, or unauthorized takeover; callback/database errors propagate.

        Jobs can move after admission; each later VN transition validates again.
        This deliberately does not hold a transaction across the two databases.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            if validate_authority is not None:
                validate_authority()
            row = conn.execute(
                """
                SELECT recipe.item_id, recipe.outcome_status, recipe.claim_lease_id, recipe.claim_token,
                       batch.status AS batch_status
                FROM vn_asset_generation_recipes AS recipe
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                WHERE recipe.batch_id = ? AND recipe.slot_id = ? AND recipe.variant_index = ?
                """,
                (batch_id, slot_id, variant_index),
            ).fetchone()
            if row is None:
                raise VNAssetGenerationError("vn_asset_recipe_not_found", batch_id=batch_id, slot_id=slot_id)
            if row["batch_status"] in {"cancelled", "failed", "completed"}:
                raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
            if row["outcome_status"] != "planned":
                raise VNAssetGenerationError("vn_asset_variant_terminal", batch_id=batch_id, slot_id=slot_id)
            if row["claim_lease_id"] == lease_id or (row["claim_lease_id"] is not None and not allow_takeover):
                raise VNAssetGenerationError(
                    "vn_asset_variant_in_progress", retryable=True,
                    batch_id=batch_id, slot_id=slot_id, variant_index=variant_index,
                )
            if row["claim_token"] != expected_claim_token:
                raise VNAssetGenerationError(
                    "vn_asset_variant_claim_changed", retryable=True,
                    batch_id=batch_id, slot_id=slot_id, variant_index=variant_index,
                )
            if allow_takeover and validate_authority is None:
                raise VNAssetGenerationError(
                    "vn_asset_job_lease_lost", retryable=True, batch_id=batch_id,
                )
            if row["item_id"] is None:
                item = self.create_item(
                    slot_id=slot_id, variant_index=variant_index,
                    review_status="hidden", **dict(item_fields),
                )
                item_id = int(item["id"])
            else:
                item_id = int(row["item_id"])
                item = self.get_item(item_id)
                if item is None:
                    raise VNAssetGenerationError("vn_asset_recipe_item_missing", batch_id=batch_id, item_id=item_id)
            conn.execute(
                """
                UPDATE vn_asset_generation_recipes
                SET item_id = ?, claim_lease_id = ?, claim_token = ?
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                """,
                (item_id, lease_id, attempt_token, batch_id, slot_id, variant_index),
            )
        return item

    def start_variant_generation(
        self, *, batch_id: int, slot_id: int, variant_index: int, attempt_token: str,
        validate_authority: Callable[[], None] | None = None,
    ) -> None:
        """Admit V1 generating state for a current claim under the VN write lock.

        Variant IDs and attempt_token must identify a planned recipe in a
        nonterminal batch. Jobs claims require validate_authority; inline claims
        need only their current token. The callback runs after write admission
        and before any visible slot change. Reconcile all work sharing the slot
        and clear older errors only for the latest owner (or unowned legacy
        display), retaining same-batch failure provenance. Raises retryable
        VNAssetGenerationError on lost
        authority, fence or terminal batch; callback/database errors propagate
        and roll back. Jobs changes after admission are not retroactive.
        """
        self._ensure_schema_initialized()
        context = {"batch_id": batch_id, "slot_id": slot_id, "variant_index": variant_index}
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            if validate_authority is not None:
                validate_authority()
            row = conn.execute(
                """
                SELECT recipe.outcome_status, recipe.claim_token, recipe.claim_lease_id,
                       batch.status AS batch_status
                FROM vn_asset_generation_recipes AS recipe
                JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
                WHERE recipe.batch_id = ? AND recipe.slot_id = ? AND recipe.variant_index = ?
                """,
                (batch_id, slot_id, variant_index),
            ).fetchone()
            if row is not None and row["batch_status"] in {"completed", "failed", "cancelled"}:
                raise VNAssetGenerationError("vn_asset_batch_terminal", retryable=True, **context)
            if row is None or row["outcome_status"] != "planned" or row["claim_token"] != attempt_token:
                raise VNAssetGenerationError("vn_asset_variant_claim_lost", retryable=True, **context)
            if row["claim_lease_id"] != "inline" and validate_authority is None:
                raise VNAssetGenerationError("vn_asset_job_lease_lost", retryable=True, **context)
            self._refresh_slot_generation_status(conn, slot_id)
            conn.execute(
                """UPDATE vn_asset_slots
                   SET last_error = CASE WHEN last_failed_batch_id = ? THEN last_error ELSE NULL END
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (batch_id, slot_id, batch_id),
            )

    def reserve_variant_item(
        self,
        *,
        batch_id: int,
        slot_id: int,
        variant_index: int,
        item_fields: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return a stable hidden item for the supplied legacy variant IDs.

        item_fields initializes the first reservation. Raises VNAssetGenerationError
        for missing recipes/items or terminal state; database errors propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT item_id, outcome_status FROM vn_asset_generation_recipes
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                """,
                (batch_id, slot_id, variant_index),
            ).fetchone()
            if row is None:
                raise VNAssetGenerationError("vn_asset_recipe_not_found", batch_id=batch_id, slot_id=slot_id)
            batch = conn.execute(
                "SELECT status FROM vn_asset_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None or batch["status"] in {"cancelled", "failed", "completed"}:
                raise VNAssetGenerationError("vn_asset_batch_terminal", batch_id=batch_id)
            if row["outcome_status"] in {"cancelled", "failed"}:
                raise VNAssetGenerationError("vn_asset_variant_terminal", batch_id=batch_id, slot_id=slot_id)
            if row["item_id"] is None:
                item = self.create_item(
                    slot_id=slot_id,
                    variant_index=variant_index,
                    review_status="hidden",
                    **dict(item_fields),
                )
                item_id = int(item["id"])
                conn.execute(
                    """
                    UPDATE vn_asset_generation_recipes SET item_id = ?
                    WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                    """,
                    (item_id, batch_id, slot_id, variant_index),
                )
            else:
                item_id = int(row["item_id"])
                item = self.get_item(item_id)
                if item is None:
                    raise VNAssetGenerationError("vn_asset_recipe_item_missing", batch_id=batch_id, item_id=item_id)
        return item

    def release_variant_claim(
        self, *, batch_id: int, slot_id: int, variant_index: int, attempt_token: str,
    ) -> None:
        """Release attempt_token for the supplied variant IDs, returning None.

        Only a planned inline claim can be released; stale tokens are a no-op.
        Database failures propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            released = conn.execute(
                """
                UPDATE vn_asset_generation_recipes SET claim_lease_id = NULL, claim_token = NULL
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                  AND claim_token = ? AND claim_lease_id = 'inline' AND outcome_status = 'planned'
                """,
                (batch_id, slot_id, variant_index, attempt_token),
            )
            if released.rowcount:
                self._refresh_slot_generation_status(conn, slot_id)

    def complete_variant(
        self, *, batch_id: int, slot_id: int, variant_index: int, item_id: int,
        attempt_token: str | None = None,
        validate_authority: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Publish item_id for the supplied variant IDs and return the item.

        attempt_token must match the fence (both None for legacy reservations).
        validate_authority admits publication after the write lock. Completed
        outcomes replay without mutation. Raises VNAssetGenerationError for
        identity, state, fence, or storage failures; callback/DB errors propagate.
        Slot failure provenance changes only for the latest owner (or unowned
        legacy display), retaining failures from a sibling in this same batch.
        """
        self._ensure_schema_initialized()
        context = {
            "batch_id": batch_id, "slot_id": slot_id, "variant_index": variant_index,
            "item_id": item_id, "operation": "complete_variant",
        }
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            row = conn.execute(
                """
                SELECT item_id, outcome_status, claim_token FROM vn_asset_generation_recipes
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                """,
                (batch_id, slot_id, variant_index),
            ).fetchone()
            if row is None or int(row["item_id"] or 0) != item_id:
                raise VNAssetGenerationError("vn_asset_recipe_item_mismatch", **context)
            if row["outcome_status"] in {"failed", "cancelled"}:
                raise VNAssetGenerationError("vn_asset_variant_failed", **context)
            if row["outcome_status"] == "completed":
                result = self.get_item(item_id)
                if result is None:
                    raise VNAssetGenerationError("vn_asset_recipe_item_missing", **context)
                return result
            if validate_authority is not None:
                validate_authority()
            if row["claim_token"] != attempt_token:
                raise VNAssetGenerationError(
                    "vn_asset_variant_claim_lost", retryable=True,
                    **context,
                )
            batch = conn.execute(
                "SELECT status FROM vn_asset_batches WHERE id = ?", (batch_id,)
            ).fetchone()
            if batch is None or batch["status"] in {"cancelled", "failed"}:
                raise VNAssetGenerationError("vn_asset_batch_terminal", **context)
            item = conn.execute(
                "SELECT generated_file_id FROM vn_asset_items WHERE id = ?",
                (item_id,),
            ).fetchone()
            if item is None or item["generated_file_id"] is None:
                raise VNAssetGenerationError("vn_asset_item_storage_missing", **context)
            conn.execute(
                "UPDATE vn_asset_items SET review_status = 'draft' WHERE id = ?",
                (item_id,),
            )
            conn.execute(
                """
                UPDATE vn_asset_generation_recipes SET outcome_status = 'completed'
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                """,
                (batch_id, slot_id, variant_index),
            )
            _refresh_batch_outcome_counts(conn, batch_id)
            self._refresh_slot_generation_status(conn, slot_id)
            conn.execute(
                """UPDATE vn_asset_slots
                   SET last_error = CASE WHEN last_failed_batch_id = ? THEN last_error ELSE NULL END,
                       last_failed_batch_id = CASE
                           WHEN last_failed_batch_id = ? THEN last_failed_batch_id ELSE NULL END
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (batch_id, batch_id, slot_id, batch_id),
            )
        result = self.get_item(item_id)
        if result is None:
            raise VNAssetGenerationError("completed_item_not_found", retryable=True, **context)
        return result

    def fail_variant(
        self, *, batch_id: int, slot_id: int, variant_index: int, error: str,
        attempt_token: str | None = None,
        validate_authority: Callable[[], None] | None = None,
    ) -> None:
        """Fail the supplied variant IDs with error and return None.

        attempt_token fences claimed work; None only admits unclaimed legacy
        reservations. validate_authority runs under the write lock. Terminal or
        stale outcomes are a no-op; callback/database failures propagate.
        Failure provenance is recorded only for the latest slot owner (or
        unowned legacy display), independently of durable per-variant outcomes.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            _lock_variant(conn, batch_id, slot_id, variant_index)
            if validate_authority is not None:
                validate_authority()
            updated = conn.execute(
                """
                UPDATE vn_asset_generation_recipes SET outcome_status = 'failed'
                WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
                  AND outcome_status NOT IN ('completed', 'failed', 'cancelled')
                  AND ((? IS NULL AND claim_token IS NULL) OR claim_token = ?)
                  AND EXISTS (
                      SELECT 1 FROM vn_asset_batches
                      WHERE id = ? AND status NOT IN ('cancelled', 'failed', 'completed')
                  )
                """,
                (batch_id, slot_id, variant_index, attempt_token, attempt_token, batch_id),
            )
            if not updated.rowcount:
                return
            if error in {"vn_asset_storage_handoff_retryable", "vn_asset_publication_retryable"}:
                # Only a publication failure may release a failed variant's bytes.
                # Provider and integrity failures must not authorize file removal.
                conn.execute(
                    """UPDATE vn_asset_items SET backend_metadata_json = json_set(
                           COALESCE(backend_metadata_json, '{}'), '$.failed_storage_handoff', 1)
                       WHERE review_status = 'hidden' AND id = (
                           SELECT item_id FROM vn_asset_generation_recipes
                           WHERE batch_id = ? AND slot_id = ? AND variant_index = ?)""",
                    (batch_id, slot_id, variant_index),
                )
            _refresh_batch_outcome_counts(conn, batch_id)
            self._refresh_slot_generation_status(conn, slot_id)
            conn.execute(
                """UPDATE vn_asset_slots SET last_error = ?, last_failed_batch_id = ?
                   WHERE id = ? AND (latest_generation_batch_id = ? OR latest_generation_batch_id IS NULL)""",
                (error, batch_id, slot_id, batch_id),
            )

    def mark_batch_enqueued(
        self,
        batch_id: int,
        *,
        planned_count: int,
        enqueued_count: int,
        total_slots: int,
    ) -> None:
        """Store batch_id's planned/enqueued/slot counts and return None.

        Child progress and terminal state are preserved; database errors propagate.
        """
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE vn_asset_batches
                SET status = CASE WHEN status IN ('queued', 'enqueued')
                                  THEN 'enqueued' ELSE status END,
                    planned_count = ?, enqueued_count = ?, enqueue_error = NULL,
                    total_slots = ?, total_variants = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (planned_count, enqueued_count, total_slots, planned_count, batch_id),
            )

    def update_batch(self, batch_id: int, fields: Mapping[str, Any]) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        update_values: list[tuple[str, Any]] = []
        for field_name, raw_value in fields.items():
            statement = _batch_update_statement(field_name)
            if statement is None:
                continue
            value = json.dumps(dict(raw_value)) if field_name == "options" else raw_value
            update_values.append((field_name, value))

        if not update_values:
            return self.get_batch(batch_id)

        with self.db.transaction() as conn:
            for field_name, value in update_values:
                statement = _batch_update_statement(field_name)
                if statement is None:
                    continue
                conn.execute(statement, (value, batch_id))
            conn.execute(
                "UPDATE vn_asset_batches SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (batch_id,),
            )
        return self.get_batch(batch_id)

    def retire_import_character(self, *, character_id: int, pack_id: int) -> bool:
        """Retire an unchanged import card unless another record has adopted it."""
        self._ensure_schema_initialized()
        with self.db.transaction() as conn:
            card = self.get_character(character_id)
            if card is None or card["version"] != 1 or card["client_id"] != self.db.client_id:
                return False
            referenced = conn.execute(
                """
                SELECT 1 FROM vn_asset_packs WHERE primary_character_id = ? AND id <> ?
                UNION ALL SELECT 1 FROM conversations WHERE character_id = ?
                UNION ALL SELECT 1 FROM character_exemplars WHERE character_id = ?
                UNION ALL SELECT 1 FROM persona_profiles WHERE character_card_id = ?
                LIMIT 1
                """,
                (character_id, pack_id, character_id, character_id, character_id),
            ).fetchone()
            if referenced:
                return False
            cast_rows = conn.execute(
                "SELECT cast_json FROM vn_asset_packs WHERE id <> ? AND cast_json IS NOT NULL",
                (pack_id,),
            ).fetchall()
            for cast_row in cast_rows:
                raw_cast = cast_row["cast_json"] if hasattr(cast_row, "keys") else cast_row[0]
                if not raw_cast:
                    continue
                try:
                    parsed_cast = json.loads(raw_cast)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed_cast, Mapping) and any(
                    isinstance(v, int) and not isinstance(v, bool) and v == character_id
                    for v in (parsed_cast.get("guest"), parsed_cast.get("lead"))
                ):
                    return False
            # Deleted cards still occupy their unique name. Free it for retries
            # while preserving the deleted pack's foreign key and sync history.
            store = self.db.character_store
            if not store.update_character_card(character_id, {"name": f"Discarded VN import {uuid4()}"}, 1):
                raise RuntimeError("import_character_rename_failed")
            if not store.soft_delete_character_card(character_id, 2):
                raise RuntimeError("import_character_delete_failed")
            return True

    def get_character(self, character_id: int) -> dict[str, Any] | None:
        self._ensure_schema_initialized()
        cursor = self.db.execute_query(
            "SELECT * FROM character_cards WHERE id = ? AND deleted = 0",
            (character_id,),
            read_only=True,
        )
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def _ensure_schema_initialized(self) -> None:
        if self._schema_initialized:
            return
        self.initialize_schema()

    def _primary_character_exists(self, primary_character_id: int) -> bool:
        cursor = self.db.execute_query(
            "SELECT 1 FROM character_cards WHERE id = ? AND deleted = 0",
            (primary_character_id,),
            read_only=True,
        )
        return cursor.fetchone() is not None

    def _slot_belongs_to_pack(self, pack_id: int, slot_id: int) -> bool:
        cursor = self.db.execute_query(
            "SELECT 1 FROM vn_asset_slots WHERE id = ? AND pack_id = ?",
            (slot_id, pack_id),
            read_only=True,
        )
        return cursor.fetchone() is not None


def _json_or_none(value: Mapping[str, Any] | None) -> str | None:
    if value is None:
        return None
    return _json_dump(dict(value))


def _read_variant_outcome_file(
    database_uri: str, batch_id: int, slot_id: int, variant_index: int,
) -> dict[str, Any] | None:
    """Open, read and close an independent read-only SQLite handle on this thread.

    This repository rejects non-SQLite backends before reaching this boundary.
    Match SQLiteBackend's 10-second busy timeout, without changing journal mode.
    No pool/checkpoint/global lifecycle effects; caller connections stay open.
    Return only detached row data; missing files and native read errors propagate.
    """
    with closing(sqlite3.connect(f"{database_uri}?mode=ro", uri=True, timeout=10.0)) as conn:
        conn.row_factory = sqlite3.Row
        with closing(conn.execute(_VARIANT_OUTCOME_QUERY, (batch_id, slot_id, variant_index))) as cursor:
            row = cursor.fetchone()
        return dict(row) if row is not None else None


def _json_dump(value: Any) -> str:
    return json.dumps(value)


_PORTABILITY_JOB_UPDATE_COLUMNS = {
    "operation": "operation",
    "status": "status",
    "stage": "stage",
    "pack_id": "pack_id",
    "preview_id": "preview_id",
    "import_id": "import_id",
    "archive_path": "archive_path",
    "archive_sha256": "archive_sha256",
    "canonical_payload_fingerprint": "canonical_payload_fingerprint",
    "progress": "progress_json",
    "warnings": "warnings_json",
    "error_code": "error_code",
    "error_message": "error_message",
    "download_url": "download_url",
    "expires_at": "expires_at",
}

_PORTABILITY_JOB_JSON_DEFAULTS = {
    "progress": {},
    "warnings": [],
}

_IMPORT_PREVIEW_UPDATE_COLUMNS = {
    "job_id": "job_id",
    "status": "status",
    "archive_path": "archive_path",
    "archive_sha256": "archive_sha256",
    "canonical_payload_fingerprint": "canonical_payload_fingerprint",
    "schema_version": "schema_version",
    "bundle_summary": "bundle_summary_json",
    "validation_warnings": "validation_warnings_json",
    "conflicts": "conflicts_json",
    "proposed_plan": "proposed_plan_json",
    "quota_estimate": "quota_estimate_json",
    "required_choices": "required_choices_json",
    "expires_at": "expires_at",
}

_IMPORT_PREVIEW_JSON_DEFAULTS = {
    "bundle_summary": {},
    "validation_warnings": [],
    "conflicts": [],
    "proposed_plan": {},
    "quota_estimate": {},
    "required_choices": [],
}

_IMPORT_JOURNAL_UPDATE_COLUMNS = {
    "job_id": "job_id",
    "status": "status",
    "stage": "stage",
    "trust_mode": "trust_mode",
    "target_mode": "target_mode",
    "target_pack_id": "target_pack_id",
    "archive_path": "archive_path",
    "archive_sha256": "archive_sha256",
    "canonical_payload_fingerprint": "canonical_payload_fingerprint",
    "id_maps": "id_maps_json",
    "created_records": "created_records_json",
    "cleanup_status": "cleanup_status_json",
    "warnings": "warnings_json",
    "error_code": "error_code",
    "error_message": "error_message",
    "completed_at": "completed_at",
}

_IMPORT_JOURNAL_JSON_DEFAULTS = {
    "id_maps": {},
    "created_records": {},
    "cleanup_status": {},
    "warnings": [],
}

_PORTABILITY_UPDATE_TABLE_COLUMNS = {
    "vn_pack_portability_jobs": frozenset(_PORTABILITY_JOB_UPDATE_COLUMNS.values()),
    "vn_pack_import_previews": frozenset(_IMPORT_PREVIEW_UPDATE_COLUMNS.values()),
    "vn_pack_import_journal": frozenset(_IMPORT_JOURNAL_UPDATE_COLUMNS.values()),
}


def _portability_update_values(
    fields: Mapping[str, Any],
    update_columns: Mapping[str, str],
    json_defaults: Mapping[str, Any],
) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = []
    for field_name, raw_value in fields.items():
        column_name = update_columns.get(field_name)
        if column_name is None:
            continue
        if field_name in json_defaults:
            default_value = json_defaults[field_name]
            value = _json_dump(default_value if raw_value is None else raw_value)
        else:
            value = raw_value
        values.append((column_name, value))

    return values


def _execute_portability_update(
    conn: Any,
    *,
    table_name: str,
    update_values: list[tuple[str, Any]],
    where_clause: str,
    where_params: list[Any],
) -> None:
    allowed_columns = _PORTABILITY_UPDATE_TABLE_COLUMNS.get(table_name)
    if allowed_columns is None:
        raise ValueError("unsupported_portability_update_table")
    if any(column_name not in allowed_columns for column_name, _ in update_values):
        raise ValueError("unsupported_portability_update_column")

    assignments = ", ".join(f"{column_name} = ?" for column_name, _ in update_values)
    # Identifiers are internal allowlists; user values stay parameterized.
    statement = (
        f"UPDATE {table_name} "  # nosec B608
        f"SET {assignments}, updated_at = CURRENT_TIMESTAMP "
        f"WHERE {where_clause}"
    )
    conn.execute(
        statement,
        tuple(value for _, value in update_values) + tuple(where_params),
    )


def _check_planned_outputs(
    conn: sqlite3.Connection,
    pack_id: int,
    incoming: Iterable[int],
    item_limit: int,
    *,
    replace_id: int | None = None,
) -> None:
    """Check capacity under ChaCha's BEGIN IMMEDIATE, including slots awaiting import publication.

    Excluding the edited slot by ID avoids subtracting a stale variant count read before admission.
    """
    requested = 0
    for count in incoming:
        if type(count) is not int or not 0 <= count <= DEFAULT_VN_ASSET_SLOT_VARIANT_LIMIT:
            raise ValueError(ERROR_SLOT_VARIANT_LIMIT_EXCEEDED)
        requested += count
    row = conn.execute(
        "SELECT COALESCE(SUM(variant_count), 0) AS reserved FROM vn_asset_slots WHERE pack_id = ? AND id IS NOT ?",
        (pack_id, replace_id),
    ).fetchone()
    if int(row["reserved"]) + requested > item_limit:
        raise ValueError(ERROR_ITEM_LIMIT_EXCEEDED)


def _slot_insert_kwargs(spec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "asset_type": spec["asset_type"],
        "slot_key": spec["slot_key"],
        "labels": spec.get("labels"),
        "prompt_template": spec.get("prompt_template"),
        "negative_prompt_template": spec.get("negative_prompt_template"),
        "variant_count": spec.get("variant_count", 1),
        "width": spec.get("width"),
        "height": spec.get("height"),
        "backend_override": spec.get("backend_override"),
        "model_override": spec.get("model_override"),
        "seed_policy": spec.get("seed_policy"),
        "requires_review": spec.get("requires_review", True),
        "required_for_runtime": spec.get("required_for_runtime", True),
        "depends_on_slot_id": spec.get("depends_on_slot_id"),
        "status": spec.get("status", "planned"),
        "last_error": spec.get("last_error"),
    }


def _pack_update_statement(field_name: str) -> str | None:
    statements = {
        "title": "UPDATE vn_asset_packs SET title = ? WHERE id = ?",
        "description": "UPDATE vn_asset_packs SET description = ? WHERE id = ?",
        "status": "UPDATE vn_asset_packs SET status = ? WHERE id = ?",
        "content_rating": "UPDATE vn_asset_packs SET content_rating = ? WHERE id = ?",
        "source_world_book_ids": (
            "UPDATE vn_asset_packs SET source_world_book_ids_json = ? WHERE id = ?"
        ),
        "scenario_notes": "UPDATE vn_asset_packs SET scenario_notes = ? WHERE id = ?",
        "style_prompt": "UPDATE vn_asset_packs SET style_prompt = ? WHERE id = ?",
        "negative_prompt": "UPDATE vn_asset_packs SET negative_prompt = ? WHERE id = ?",
        "default_backend": "UPDATE vn_asset_packs SET default_backend = ? WHERE id = ?",
        "default_model": "UPDATE vn_asset_packs SET default_model = ? WHERE id = ?",
        "default_dimensions": (
            "UPDATE vn_asset_packs SET default_dimensions_json = ? WHERE id = ?"
        ),
        "style_lock": "UPDATE vn_asset_packs SET style_lock_json = ? WHERE id = ?",
        "generation_budget": (
            "UPDATE vn_asset_packs SET generation_budget_json = ? WHERE id = ?"
        ),
    }
    return statements.get(field_name)


def _batch_update_statement(field_name: str) -> str | None:
    statements = {
        "job_batch_id": "UPDATE vn_asset_batches SET job_batch_id = ? WHERE id = ?",
        "status": "UPDATE vn_asset_batches SET status = ? WHERE id = ?",
        "total_slots": "UPDATE vn_asset_batches SET total_slots = ? WHERE id = ?",
        "total_variants": "UPDATE vn_asset_batches SET total_variants = ? WHERE id = ?",
        "planned_count": "UPDATE vn_asset_batches SET planned_count = ? WHERE id = ?",
        "enqueued_count": "UPDATE vn_asset_batches SET enqueued_count = ? WHERE id = ?",
        "enqueue_error": "UPDATE vn_asset_batches SET enqueue_error = ? WHERE id = ?",
        "completed_count": "UPDATE vn_asset_batches SET completed_count = ? WHERE id = ?",
        "failed_count": "UPDATE vn_asset_batches SET failed_count = ? WHERE id = ?",
        "cancelled_count": "UPDATE vn_asset_batches SET cancelled_count = ? WHERE id = ?",
        "started_at": "UPDATE vn_asset_batches SET started_at = ? WHERE id = ?",
        "completed_at": "UPDATE vn_asset_batches SET completed_at = ? WHERE id = ?",
        "options": "UPDATE vn_asset_batches SET options_json = ? WHERE id = ?",
    }
    return statements.get(field_name)


def _slot_update_statement(field_name: str) -> str | None:
    statements = {
        "asset_type": "UPDATE vn_asset_slots SET asset_type = ? WHERE id = ?",
        "slot_key": "UPDATE vn_asset_slots SET slot_key = ? WHERE id = ?",
        "labels": "UPDATE vn_asset_slots SET labels_json = ? WHERE id = ?",
        "prompt_template": "UPDATE vn_asset_slots SET prompt_template = ? WHERE id = ?",
        "negative_prompt_template": (
            "UPDATE vn_asset_slots SET negative_prompt_template = ? WHERE id = ?"
        ),
        "variant_count": "UPDATE vn_asset_slots SET variant_count = ? WHERE id = ?",
        "width": "UPDATE vn_asset_slots SET width = ? WHERE id = ?",
        "height": "UPDATE vn_asset_slots SET height = ? WHERE id = ?",
        "backend_override": "UPDATE vn_asset_slots SET backend_override = ? WHERE id = ?",
        "model_override": "UPDATE vn_asset_slots SET model_override = ? WHERE id = ?",
        "seed_policy": "UPDATE vn_asset_slots SET seed_policy_json = ? WHERE id = ?",
        "requires_review": "UPDATE vn_asset_slots SET requires_review = ? WHERE id = ?",
        "required_for_runtime": (
            "UPDATE vn_asset_slots SET required_for_runtime = ? WHERE id = ?"
        ),
        "depends_on_slot_id": (
            "UPDATE vn_asset_slots SET depends_on_slot_id = ? WHERE id = ?"
        ),
        "status": "UPDATE vn_asset_slots SET status = ? WHERE id = ?",
        "last_error": "UPDATE vn_asset_slots SET last_error = ? WHERE id = ?",
        "last_failed_batch_id": "UPDATE vn_asset_slots SET last_failed_batch_id = ? WHERE id = ?",
    }
    return statements.get(field_name)


def _require_sqlite_chacha_db(db: CharactersRAGDB) -> None:
    if getattr(db, "backend_type", None) != BackendType.SQLITE:
        raise NotImplementedError(
            "VN asset pack metadata currently supports SQLite ChaChaNotes databases only."
        )


def _ensure_batch_fanout_columns(conn: Any) -> None:
    """Add missing fanout/receipt/snapshot columns without rewriting existing values.

    Missing snapshots remain NULL and missing ledger versions remain V0.
    Return None; database errors propagate to the caller's migration transaction.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(vn_asset_batches)").fetchall()}
    # Minimal legacy batch tables can predate the status column.
    if "status" in columns:
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_vn_asset_batches_active_pack
               ON vn_asset_batches(pack_id) WHERE status IN ('queued', 'enqueued', 'processing')""")
    additions = {
        "planned_count": "ALTER TABLE vn_asset_batches ADD COLUMN planned_count INTEGER NOT NULL DEFAULT 0",
        "enqueued_count": "ALTER TABLE vn_asset_batches ADD COLUMN enqueued_count INTEGER NOT NULL DEFAULT 0",
        "enqueue_error": "ALTER TABLE vn_asset_batches ADD COLUMN enqueue_error TEXT",
        "recipe_version": "ALTER TABLE vn_asset_batches ADD COLUMN recipe_version INTEGER NOT NULL DEFAULT 0",
        "recipe_json": "ALTER TABLE vn_asset_batches ADD COLUMN recipe_json TEXT",
        "legacy_plan_json": "ALTER TABLE vn_asset_batches ADD COLUMN legacy_plan_json TEXT",
        "legacy_dispatch_queue": "ALTER TABLE vn_asset_batches ADD COLUMN legacy_dispatch_queue TEXT",
        "legacy_reserved_count": "ALTER TABLE vn_asset_batches ADD COLUMN legacy_reserved_count INTEGER",
        "execution_recipe_json": "ALTER TABLE vn_asset_batches ADD COLUMN execution_recipe_json TEXT",
        "source_batch_id": "ALTER TABLE vn_asset_batches ADD COLUMN source_batch_id INTEGER",
    }
    for column_name, statement in additions.items():
        if column_name not in columns:
            conn.execute(statement)

    idempotency_columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info(vn_asset_idempotency_records)").fetchall()
    }
    if "status" not in idempotency_columns:
        conn.execute(
            "ALTER TABLE vn_asset_idempotency_records "
            "ADD COLUMN status TEXT NOT NULL DEFAULT 'completed'"
        )
    if "storage_token" not in idempotency_columns:
        conn.execute("ALTER TABLE vn_asset_idempotency_records ADD COLUMN storage_token TEXT")
    if "storage_progress_json" not in idempotency_columns:
        conn.execute("ALTER TABLE vn_asset_idempotency_records ADD COLUMN storage_progress_json TEXT")
    if "batch_id" not in idempotency_columns:
        conn.execute(
            "ALTER TABLE vn_asset_idempotency_records "
            "ADD COLUMN batch_id INTEGER REFERENCES vn_asset_batches(id)"
        )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_vn_asset_idempotency_batch_id "
        "ON vn_asset_idempotency_records(batch_id) WHERE batch_id IS NOT NULL"
    )


def _ensure_recipe_outcome_columns(conn: Any) -> None:
    """Add missing recipe outcome/fence columns on conn; SQL failures propagate."""
    columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info(vn_asset_generation_recipes)").fetchall()
    }
    if "outcome_status" not in columns:
        conn.execute(
            "ALTER TABLE vn_asset_generation_recipes "
            "ADD COLUMN outcome_status TEXT NOT NULL DEFAULT 'planned'"
        )
    if "item_id" not in columns:
        conn.execute("ALTER TABLE vn_asset_generation_recipes ADD COLUMN item_id INTEGER")
    if "deleted_item_json" not in columns:
        conn.execute("ALTER TABLE vn_asset_generation_recipes ADD COLUMN deleted_item_json TEXT")
    if "claim_lease_id" not in columns:
        conn.execute("ALTER TABLE vn_asset_generation_recipes ADD COLUMN claim_lease_id TEXT")
    if "claim_token" not in columns:
        conn.execute("ALTER TABLE vn_asset_generation_recipes ADD COLUMN claim_token TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_vn_asset_generation_recipes_item_outcome "
        "ON vn_asset_generation_recipes(item_id, outcome_status)"
    )


def _increment_legacy_completion(conn: Any, batch_id: int) -> None:
    """Credit a proven V0 success inside its owning receipt transaction."""
    conn.execute(
        """UPDATE vn_asset_batches SET completed_count = completed_count + 1,
               status = CASE
                   WHEN status IN ('failed', 'completed', 'cancelled') THEN status
                   WHEN COALESCE(NULLIF(planned_count, 0), total_variants) > 0
                     AND completed_count + 1 >= COALESCE(NULLIF(planned_count, 0), total_variants)
                   THEN 'completed' ELSE 'processing' END,
               updated_at = CURRENT_TIMESTAMP WHERE id = ?""", (batch_id,),
    )
    conn.execute(
        """UPDATE vn_asset_batches SET completed_at = CURRENT_TIMESTAMP
           WHERE id = ? AND status = 'completed' AND completed_at IS NULL""", (batch_id,),
    )
    conn.execute(
        """UPDATE vn_asset_legacy_variant_outcomes
           SET outcome_status = 'cancelled', pending_renders_json = NULL
           WHERE batch_id = ? AND outcome_status = 'pending'
             AND EXISTS (SELECT 1 FROM vn_asset_batches WHERE id = ? AND status = 'completed')""",
        (batch_id, batch_id),
    )


def _lock_variant(conn: Any, batch_id: int | None, slot_id: int | None, variant_index: int | None) -> None:
    """Lock the variant selected by its IDs on conn; return None.

    The SQLite write lock serializes VN transitions, including cancellation.
    Missing IDs update no recipe; SQLite execution/locking failures propagate.
    """
    conn.execute(
        """
        UPDATE vn_asset_generation_recipes SET claim_token = claim_token
        WHERE batch_id = ? AND slot_id = ? AND variant_index = ?
        """,
        (batch_id, slot_id, variant_index),
    )


def _refresh_slot_generation_status(
    conn: Any, slot_id: int, *, legacy_activity: tuple[bool, bool] = (False, False),
    fallback_status: str | None = None,
) -> None:
    """Reconcile slot_id on the caller's write-locked SQLite transaction.

    Legacy activity comes from the write-admitted caller's Jobs reader/local
    execution display, not aggregate batch counters. V1 nonterminal batches
    contribute planned work: claimed recipes generate,
    unclaimed recipes queue. Published items use the same visibility predicate
    as list_items, so terminal reservations never become review candidates.
    Existing review precedence applies after work ends; failures with no
    published candidates are failed, even alongside cancellations. Historical
    completed recipes without items do not manufacture review readiness.
    A legacy terminal fallback fills only planned/cancelled display, never
    overriding review, skipped, active/queued work or a derived failure.
    An explicitly recorded failure still owned by the latest authored batch
    retains its display across older outcome reconciliation. This display guard
    also retains a NULL-owned failure only for a terminal V0 source in the same
    pack, unless a later V1 batch has planned work in a nonterminal batch or a
    surviving completed candidate on this slot. Planned work derives generating
    when claimed and queued when unclaimed. AUTOINCREMENT batch IDs order that
    history without inferring authored/latest ownership. Older V1 history and
    remaining publication by the same failed V0 do not bypass the guard;
    an unowned V1 failure never overrides review status through this guard.
    It neither admits execution nor changes any variant outcome or Jobs lease.
    Missing slots are a no-op; SQL errors propagate and roll back the caller's
    outcome transition. This repository does not support row-lock backends.
    """
    slot = conn.execute(
        """SELECT pack_id, status, required_for_runtime, last_failed_batch_id, latest_generation_batch_id
           FROM vn_asset_slots WHERE id = ?""", (slot_id,),
    ).fetchone()
    if slot is None:
        return
    if (
        slot["status"] == "failed"
        and slot["last_failed_batch_id"] is not None
        and (
            slot["last_failed_batch_id"] == slot["latest_generation_batch_id"]
            or (
                slot["latest_generation_batch_id"] is None
                and conn.execute(
                    """SELECT 1 FROM vn_asset_batches AS failed
                       WHERE failed.id = ? AND failed.pack_id = ?
                         AND failed.recipe_version = 0 AND failed.status = 'failed'
                         AND NOT EXISTS (
                             SELECT 1 FROM vn_asset_generation_recipes AS recipe
                             JOIN vn_asset_batches AS newer ON newer.id = recipe.batch_id
                             LEFT JOIN vn_asset_items AS item ON item.id = recipe.item_id
                               AND item.slot_id = recipe.slot_id AND item.pack_id = newer.pack_id
                             WHERE recipe.slot_id = ? AND newer.pack_id = failed.pack_id
                               AND newer.id > failed.id AND newer.recipe_version = 1
                               AND (
                                   (recipe.outcome_status = 'planned'
                                    AND newer.status NOT IN ('completed', 'failed', 'cancelled'))
                                   OR (recipe.outcome_status = 'completed' AND item.id IS NOT NULL
                                       AND NOT EXISTS (
                                           SELECT 1 FROM vn_asset_generation_recipes AS hidden
                                           WHERE hidden.item_id = item.id AND hidden.outcome_status != 'completed'
                                       ))
                               )
                         )""",
                    (slot["last_failed_batch_id"], slot["pack_id"], slot_id),
                ).fetchone() is not None
            )
        )
    ):
        return
    counts = conn.execute(
        """
        SELECT SUM(CASE WHEN recipe.outcome_status = 'planned'
                       AND batch.status NOT IN ('completed', 'failed', 'cancelled')
                       AND recipe.claim_token IS NOT NULL THEN 1 ELSE 0 END) AS active,
               SUM(CASE WHEN recipe.outcome_status = 'planned'
                       AND batch.status NOT IN ('completed', 'failed', 'cancelled')
                       AND recipe.claim_token IS NULL THEN 1 ELSE 0 END) AS queued,
               SUM(CASE WHEN recipe.outcome_status = 'failed' THEN 1 ELSE 0 END) AS failed,
               SUM(CASE WHEN recipe.outcome_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled
        FROM vn_asset_generation_recipes AS recipe
        JOIN vn_asset_batches AS batch ON batch.id = recipe.batch_id
        WHERE recipe.slot_id = ?
        """,
        (slot_id,),
    ).fetchone()
    statuses = [row["review_status"] for row in conn.execute(
        """
        SELECT item.review_status FROM vn_asset_items AS item
        WHERE item.slot_id = ? AND NOT EXISTS (
            SELECT 1 FROM vn_asset_generation_recipes AS recipe
            WHERE recipe.item_id = item.id AND recipe.outcome_status != 'completed'
        ) AND NOT EXISTS (
            SELECT 1 FROM vn_asset_legacy_variant_outcomes
            WHERE item_id = item.id AND outcome_status != 'completed'
        )
        """,
        (slot_id,),
    ).fetchall()]
    failed = int(counts["failed"] or 0)
    active = bool(counts["active"]) or legacy_activity[0]
    queued = bool(counts["queued"]) or legacy_activity[1]
    status = derive_slot_status(
        has_active_job=active,
        has_queued_job=queued,
        is_skipped=slot["status"] == "skipped",
        is_cancelled=bool(counts["cancelled"]),
        requested_variants=failed + len(statuses),
        failed_variants=failed,
        review_statuses=statuses,
        required_for_runtime=bool(slot["required_for_runtime"]),
    )
    if fallback_status is not None and status in {"planned", "cancelled"}:
        status = fallback_status
    conn.execute(
        "UPDATE vn_asset_slots SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (status, slot_id),
    )


def _refresh_batch_outcome_counts(conn: Any, batch_id: int) -> None:
    """Recount batch_id outcomes on conn; return None, propagating SQL errors.

    Terminal batches are never reopened by derived progress.
    """
    counts = conn.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN outcome_status = 'completed' THEN 1 ELSE 0 END) AS completed,
               SUM(CASE WHEN outcome_status = 'failed' THEN 1 ELSE 0 END) AS failed
        FROM vn_asset_generation_recipes WHERE batch_id = ?
        """,
        (batch_id,),
    ).fetchone()
    completed = int(counts["completed"] or 0)
    failed = int(counts["failed"] or 0)
    total = int(counts["total"] or 0)
    conn.execute(
        """
        UPDATE vn_asset_batches
        SET completed_count = ?, failed_count = ?,
            status = CASE
                WHEN status IN ('cancelled', 'failed') THEN status
                WHEN ? > 0 AND ? + ? >= ? THEN 'failed'
                WHEN ? > 0 AND ? >= ? THEN 'completed'
                ELSE 'processing'
            END,
            completed_at = CASE WHEN status NOT IN ('cancelled', 'failed')
                AND ? > 0 AND ? >= ? AND ? = 0
                THEN CURRENT_TIMESTAMP ELSE completed_at END,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (
            completed, failed,
            failed, completed, failed, total,
            total, completed, total,
            total, completed, total, failed,
            batch_id,
        ),
    )


def _ensure_slot_failure_column(conn: Any) -> None:
    """Add nullable slot failure/ownership fields, preserving existing provenance.

    Legacy rows remain unowned; return None and propagate database errors.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(vn_asset_slots)").fetchall()}
    if "last_failed_batch_id" not in columns:
        conn.execute("ALTER TABLE vn_asset_slots ADD COLUMN last_failed_batch_id INTEGER")
    if "latest_generation_batch_id" not in columns:
        conn.execute("ALTER TABLE vn_asset_slots ADD COLUMN latest_generation_batch_id INTEGER")
