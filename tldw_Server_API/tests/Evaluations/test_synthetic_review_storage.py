"""Verify synthetic review writes and exact batch pagination on both backends."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.synthetic_eval_repository import SyntheticEvalRepository

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> EvaluationsDatabase:
    """Use an isolated file or a PostgreSQL role without elevated privileges."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    return EvaluationsDatabase(str(tmp_path / "evaluations.db"), backend=backend)


@pytest.mark.parametrize(
    ("initial", "actions", "expected"),
    [
        ("synthetic_from_corpus", ["edit_and_approve"], "synthetic_human_edited"),
        ("synthetic_from_corpus", ["edit", "approve"], "synthetic_human_edited"),
        ("synthetic_from_corpus", ["approve"], "synthetic_from_corpus"),
        ("real", ["edit_and_approve"], "real"),
        ("real_edited", ["edit_and_approve"], "real_edited"),
    ],
)
def test_review_uses_one_checkout_per_action(
    db: EvaluationsDatabase, monkeypatch: pytest.MonkeyPatch, initial: str, actions: list[str], expected: str
) -> None:
    repo = SyntheticEvalRepository(db, owner_id="alice")
    repo.create_draft_sample(
        sample_id="draft", recipe_kind="rag_retrieval_tuning", sample_payload={}, provenance=initial
    )
    checkout = db.get_connection
    calls = 0

    @contextmanager
    def counted():
        nonlocal calls
        calls += 1
        with checkout() as connection:
            yield connection

    with monkeypatch.context() as patch:
        patch.setattr(db, "get_connection", counted)
        for index, action in enumerate(actions, start=1):
            repo.record_review_action(sample_id="draft", action=action, reviewer_id="alice")
            assert calls == index

    stored = repo.require_draft_sample("draft")
    assert stored["review_state"] == "approved"
    assert stored["provenance"] == expected
    assert [row["action"] for row in repo.list_review_actions("draft")] == actions


def test_migrated_queue_uses_exact_batch_index_for_count_and_pages(
    db: EvaluationsDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reapply production schema upgrades to populated tables from before the batch index."""
    sqlite = db.backend_type == BackendType.SQLITE
    batch = "batch_10%_v2"
    # Imported metadata has no length limit, including before the index existed.
    long_batch = "".join(f"imported-{i}" for i in range(2000))

    def row(sample: str, batch_id: str, owner: str = "alice") -> tuple[str, str, str]:
        return sample, json.dumps({"generation_batch_id": batch_id}, indent=2), owner

    records = [row(f"unrelated-{i}", f"other-{i}") for i in range(2500)]
    records.extend(row(f"wanted-{i}", batch) for i in range(5))
    records.extend(
        [
            row("underscore", "batchX10%_v2"),
            row("percent", "batch_10more_v2"),
            row("substring", f"prefix-{batch}-suffix"),
            row("foreign", batch, "bob"),
            row("long", long_batch),
        ]
    )
    with db.get_connection() as connection:
        connection.execute("DROP INDEX IF EXISTS idx_synth_eval_samples_batch")
        connection.executemany(
            """
            INSERT INTO synthetic_eval_draft_samples
                (sample_id, sample_metadata_json, created_by, recipe_kind, provenance, sample_payload_json, created_at)
            VALUES (?, ?, ?, 'rag_retrieval_tuning', 'synthetic_from_corpus', '{}', '2026-01-01 00:00:00')
            """,
            records,
        )
        connection.commit()

    if sqlite:
        db.initialize_sqlite_schema(db.db_path)
    else:
        with db.backend.transaction() as connection:
            db.create_postgres_schema(db.backend, connection)
    with db.get_connection() as connection:
        connection.execute("ANALYZE synthetic_eval_draft_samples")
        connection.commit()

    checkout = db.get_connection
    plans = []

    @contextmanager
    def explained():
        with checkout() as connection:

            def execute(sql, params):
                prefix = "EXPLAIN QUERY PLAN " if sqlite else "EXPLAIN "
                column = "detail" if sqlite else "QUERY PLAN"
                plan = connection.execute(prefix + sql, params).fetchall()
                plans.append(" ".join(item[column] for item in plan))
                return connection.execute(sql, params)

            yield SimpleNamespace(execute=execute)

    repo = SyntheticEvalRepository(db, owner_id="alice")
    assert repo.count_draft_samples(generation_batch_id=long_batch) == 1
    monkeypatch.setattr(db, "get_connection", explained)
    assert repo.count_draft_samples(generation_batch_id=batch) == 5
    pages = [repo.list_draft_samples(generation_batch_id=batch, limit=2, offset=offset) for offset in (0, 2, 4, 6)]
    assert [len(page) for page in pages] == [2, 2, 1, 0]
    assert [item["sample_id"] for page in pages for item in page] == [f"wanted-{i}" for i in reversed(range(5))]
    assert len(plans) == 5
    for plan in plans:
        assert "idx_synth_eval_samples_batch" in plan, plan
        assert ("SEARCH" if sqlite else "Index Cond:") in plan, plan


def test_sqlite_batch_migration_tolerates_malformed_legacy_metadata(tmp_path: Path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "legacy.db"))
    with db.get_connection() as connection:
        connection.execute("DROP INDEX IF EXISTS idx_synth_eval_samples_batch")
        connection.execute(
            """
            INSERT INTO synthetic_eval_draft_samples
                (sample_id, recipe_kind, provenance, sample_payload_json, sample_metadata_json)
            VALUES ('legacy', 'rag_retrieval_tuning', 'synthetic_from_corpus', '{}', 'invalid')
            """
        )
        connection.commit()
    db.initialize_sqlite_schema(db.db_path)
    repo = SyntheticEvalRepository(db)
    assert repo.count_draft_samples(generation_batch_id="unrelated") == 0
