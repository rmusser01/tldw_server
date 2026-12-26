"""Database migration for synthetic evaluation draft persistence."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from loguru import logger


def _upgrade_columns(cursor: sqlite3.Cursor) -> None:
    """Preserve existing defaults and leave unknown historical values NULL."""
    tables = (
        (
            "synthetic_eval_draft_samples",
            {"sample_id", "recipe_kind", "provenance", "review_state", "sample_payload_json", "created_at"},
            ("sample_metadata_json", "source_kind", "created_by", "review_summary_json", "updated_at"),
        ),
        (
            "synthetic_eval_review_actions",
            {"action_id", "sample_id", "action"},
            ("reviewer_id", "notes", "action_payload_json", "resulting_review_state", "created_at"),
        ),
        (
            "synthetic_eval_promotions",
            {"promotion_id", "sample_id"},
            (
                "dataset_id",
                "dataset_snapshot_ref",
                "promoted_by",
                "promotion_reason",
                "promotion_metadata_json",
                "created_at",
            ),
        ),
    )
    for table, required, additions in tables:
        columns = {row[0] for row in cursor.execute("SELECT lower(name) FROM pragma_table_info(?)", (table,))}
        if missing := required - columns:
            raise sqlite3.OperationalError(f"Missing required columns in {table}: {sorted(missing)}")
        for name in additions:
            if name not in columns:
                # Identifiers come only from the fixed table definitions above.
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {name} TEXT")


def _ensure_indexes(cursor: sqlite3.Cursor) -> None:
    """Check key columns and ordering even when an existing name skips creation."""
    indexes = (
        ("synthetic_eval_draft_samples", "idx_synth_eval_samples_recipe", ("recipe_kind",)),
        ("synthetic_eval_draft_samples", "idx_synth_eval_samples_provenance", ("provenance",)),
        ("synthetic_eval_draft_samples", "idx_synth_eval_samples_review_state", ("review_state",)),
        ("synthetic_eval_draft_samples", "idx_synth_eval_samples_created_at", ("created_at DESC",)),
        ("synthetic_eval_review_actions", "idx_synth_eval_actions_sample_created", ("sample_id", "created_at DESC")),
        ("synthetic_eval_promotions", "idx_synth_eval_promotions_sample_created", ("sample_id", "created_at DESC")),
        ("synthetic_eval_promotions", "idx_synth_eval_promotions_dataset", ("dataset_id",)),
    )
    for table, name, keys in indexes:
        cursor.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {table}({', '.join(keys)})")
        rows = cursor.execute(
            """
            SELECT lower(x.name), x.desc
            FROM pragma_index_list(?) AS i JOIN pragma_index_xinfo(i.name) AS x
            WHERE i.name = ? COLLATE NOCASE AND i.partial = 0 AND i."unique" = 0 AND x.key = 1
            ORDER BY x.seqno
            """,
            (table, name),
        )
        if tuple(f"{column} DESC" if descending else column for column, descending in rows) != keys:
            raise sqlite3.OperationalError(f"Incompatible synthetic evaluation index {name}")


def migrate_to_synthetic_eval_workflow(db_path: str) -> bool:
    """Upgrade the SQLite synthetic review workflow and its indexes atomically."""
    try:
        with closing(sqlite3.connect(db_path)) as conn, conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS synthetic_eval_draft_samples (
                    sample_id TEXT PRIMARY KEY,
                    recipe_kind TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    review_state TEXT NOT NULL DEFAULT 'draft',
                    sample_payload_json TEXT NOT NULL,
                    sample_metadata_json TEXT,
                    source_kind TEXT,
                    created_by TEXT,
                    review_summary_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS synthetic_eval_review_actions (
                    action_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reviewer_id TEXT,
                    notes TEXT,
                    action_payload_json TEXT,
                    resulting_review_state TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (sample_id) REFERENCES synthetic_eval_draft_samples(sample_id)
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS synthetic_eval_promotions (
                    promotion_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    dataset_id TEXT,
                    dataset_snapshot_ref TEXT,
                    promoted_by TEXT,
                    promotion_reason TEXT,
                    promotion_metadata_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (sample_id) REFERENCES synthetic_eval_draft_samples(sample_id)
                )
                """
            )

            _upgrade_columns(cursor)
            _ensure_indexes(cursor)

        logger.info("Applied synthetic eval workflow migration successfully")
        return True
    except Exception as exc:  # Retain the boolean migration contract.
        logger.error("Failed to migrate synthetic eval workflow schema: {}", exc)
        return False
