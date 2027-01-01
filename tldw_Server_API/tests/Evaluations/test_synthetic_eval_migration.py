"""SQLite v7 synthetic workflow upgrades through the migrator and normal startup."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.migrations_v7_synthetic_eval_workflow import (
    migrate_to_synthetic_eval_workflow,
)
from tldw_Server_API.app.core.DB_Management.synthetic_eval_repository import SyntheticEvalRepository

pytestmark = pytest.mark.integration


@pytest.fixture
def legacy_db(tmp_path: Path) -> Path:
    """Seed a review and promotion from before v7 added timestamps and dataset IDs."""
    path = tmp_path / "evaluations.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE synthetic_eval_draft_samples (
                sample_id TEXT PRIMARY KEY, recipe_kind TEXT NOT NULL, provenance TEXT NOT NULL,
                review_state TEXT NOT NULL DEFAULT 'draft', sample_payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE synthetic_eval_review_actions (
                action_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, action TEXT NOT NULL
            );
            CREATE TABLE synthetic_eval_promotions (
                promotion_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL
            );
            INSERT INTO synthetic_eval_draft_samples
                (sample_id, recipe_kind, provenance, sample_payload_json)
                VALUES ('s', 'rag_retrieval_tuning', 'real', '{}');
            INSERT INTO synthetic_eval_review_actions VALUES ('a', 's', 'edit');
            INSERT INTO synthetic_eval_promotions VALUES ('p', 's');
        """)
    return path


@pytest.mark.parametrize("existing_timestamps", [False, True])
def test_upgrade_preserves_history_and_retry_changes_nothing(legacy_db: Path, existing_timestamps: bool) -> None:
    if existing_timestamps:
        with closing(sqlite3.connect(legacy_db)) as conn:
            conn.executescript("""
                ALTER TABLE synthetic_eval_review_actions ADD COLUMN created_at TEXT DEFAULT '2024-05-17';
                ALTER TABLE synthetic_eval_promotions ADD COLUMN created_at TEXT DEFAULT '2024-05-17';
            """)

    assert migrate_to_synthetic_eval_workflow(str(legacy_db))
    timestamp = "2024-05-17" if existing_timestamps else None
    with closing(sqlite3.connect(legacy_db)) as conn:
        assert conn.execute(
            "SELECT action_id, sample_id, action, created_at FROM synthetic_eval_review_actions"
        ).fetchall() == [("a", "s", "edit", timestamp)]
        assert conn.execute(
            "SELECT promotion_id, sample_id, dataset_id, created_at FROM synthetic_eval_promotions"
        ).fetchall() == [("p", "s", None, timestamp)]
        for name, columns in {
            "idx_synth_eval_actions_sample_created": [("sample_id", 0), ("created_at", 1)],
            "idx_synth_eval_promotions_sample_created": [("sample_id", 0), ("created_at", 1)],
            "idx_synth_eval_promotions_dataset": [("dataset_id", 0)],
        }.items():
            assert (
                conn.execute(
                    "SELECT name, desc FROM pragma_index_xinfo(?) WHERE key = 1 ORDER BY seqno", (name,)
                ).fetchall()
                == columns
            )
        before = list(conn.iterdump())
    assert migrate_to_synthetic_eval_workflow(str(legacy_db))
    with closing(sqlite3.connect(legacy_db)) as conn:
        assert list(conn.iterdump()) == before


def test_startup_upgrades_legacy_file_before_review_and_promotion(legacy_db: Path) -> None:
    repo = SyntheticEvalRepository(EvaluationsDatabase(str(legacy_db)))
    action = repo.record_review_action(sample_id="s", action="approve")
    promotion = repo.record_promotion(sample_id="s", dataset_id="ds_new")
    assert action["created_at"] and promotion["created_at"]
    reopened = SyntheticEvalRepository(EvaluationsDatabase(str(legacy_db)))
    old_action = reopened.get_review_action("a")
    old_promotion = reopened.get_promotion("p")
    assert old_action is not None and old_action["action"] == "edit"
    assert old_promotion is not None and old_promotion["dataset_id"] is None
    assert reopened.get_review_action(action["action_id"]) == action
    assert reopened.get_promotion(promotion["promotion_id"]) == promotion


@pytest.mark.parametrize(
    ("invalid_ddl", "repair"),
    [
        (
            "ALTER TABLE synthetic_eval_review_actions RENAME COLUMN action TO legacy_action",
            "ALTER TABLE synthetic_eval_review_actions RENAME COLUMN legacy_action TO action",
        ),
        (
            "CREATE INDEX idx_synth_eval_promotions_dataset ON synthetic_eval_promotions(sample_id)",
            "DROP INDEX idx_synth_eval_promotions_dataset",
        ),
    ],
)
def test_incompatible_schema_does_not_leave_a_partial_upgrade(legacy_db: Path, invalid_ddl: str, repair: str) -> None:
    with closing(sqlite3.connect(legacy_db)) as conn:
        conn.execute(invalid_ddl)
        before = list(conn.iterdump())
    assert not migrate_to_synthetic_eval_workflow(str(legacy_db))
    with closing(sqlite3.connect(legacy_db)) as conn:
        assert list(conn.iterdump()) == before
        conn.execute(repair)
    assert migrate_to_synthetic_eval_workflow(str(legacy_db))
