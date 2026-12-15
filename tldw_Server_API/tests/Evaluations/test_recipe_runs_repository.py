from __future__ import annotations

import pytest
import sqlite3

from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import RunStatus
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipes.reporting import ConfidenceSummary, RecommendationSlot


def test_recipe_run_row_persists_snapshot_confidence_review_and_children(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))

    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="2026.03.29",
        status=RunStatus.RUNNING,
        dataset_snapshot_ref="snapshot://dataset-123@v4",
        dataset_content_hash="sha256:abc123",
        review_state="needs_review",
        confidence_summary=ConfidenceSummary(
            kind="bootstrap",
            confidence=0.74,
            sample_count=12,
            margin=0.12,
            judge_agreement=0.83,
        ),
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id=None,
                reason_code="no_qualified_candidate",
                explanation="No candidate satisfied the hard gate.",
            ),
        },
        child_run_ids=["child-1", "child-2"],
    )

    record = db.get_recipe_run(run_id)

    assert record is not None
    assert record.status is RunStatus.RUNNING
    assert record.recipe_version == "2026.03.29"
    assert record.review_state == "needs_review"
    assert record.dataset_snapshot_ref == "snapshot://dataset-123@v4"
    assert record.dataset_content_hash == "sha256:abc123"
    assert record.confidence_summary is not None
    assert record.confidence_summary.kind == "bootstrap"
    assert record.confidence_summary.sample_count == 12
    assert record.recommendation_slots["best_overall"].candidate_run_id is None
    assert record.recommendation_slots["best_overall"].reason_code == "no_qualified_candidate"
    assert record.child_run_ids == ["child-1", "child-2"]


def test_recipe_run_children_default_to_empty_list(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))

    with pytest.raises(ValueError, match="dataset_snapshot_ref or dataset_content_hash"):
        db.create_recipe_run(
            recipe_id="summarization_quality",
            recipe_version="2026.03.29",
            status=RunStatus.PENDING,
        )

    parent_run_id = db.create_recipe_run(
        recipe_id="summarization_quality",
        recipe_version="2026.03.29",
        status=RunStatus.PENDING,
        dataset_snapshot_ref="snapshot://dataset-123@v1",
    )

    assert db.list_recipe_run_children(parent_run_id) == []

    db.set_recipe_run_children(parent_run_id, [])

    assert db.list_recipe_run_children(parent_run_id) == []


def test_set_recipe_run_children_rejects_missing_parent(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))

    with pytest.raises(ValueError, match="parent recipe run does not exist"):
        db.set_recipe_run_children("missing-parent", ["child-a"])


def test_create_recipe_run_rolls_back_when_child_links_fail(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))

    with pytest.raises(sqlite3.IntegrityError):
        db.create_recipe_run(
            run_id="recipe-run-atomic",
            recipe_id="embeddings_model_selection",
            recipe_version="2026.03.29",
            status=RunStatus.PENDING,
            dataset_content_hash="sha256:atomic",
            child_run_ids=["child-a", "child-a"],
        )

    assert db.get_recipe_run("recipe-run-atomic") is None


def test_create_recipe_run_rejects_raw_none_recommendation_slots(tmp_path) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))

    with pytest.raises(ValueError, match="RecommendationSlot"):
        db.create_recipe_run(
            run_id="recipe-run-none-slot",
            recipe_id="summarization_quality",
            recipe_version="2026.03.29",
            status=RunStatus.PENDING,
            dataset_snapshot_ref="snapshot://dataset-123@v1",
            recommendation_slots={"best_overall": None},
        )

    assert db.get_recipe_run("recipe-run-none-slot") is None


def _completed_run(db, children):
    return db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status="completed",
        dataset_content_hash="sha256:example",
        metadata={"reuse_hash": "matching-hash", "owner_user_id": "17"},
        child_run_ids=children,
    )


def _read_run(db, run_id, method):
    if method == "detail":
        return db.get_recipe_run(run_id)
    return db.find_latest_recipe_run_by_reuse_hash(reuse_hash="matching-hash", owner_user_id="17")


@pytest.mark.parametrize("children", [[], ["z-last-lexically", "a-first-lexically"]])
@pytest.mark.parametrize("method", ["detail", "reuse"])
def test_recipe_read_opens_sqlite_once(tmp_path, monkeypatch, method, children):
    db = EvaluationsDatabase(str(tmp_path / "recipe.db"))
    run_id = _completed_run(db, children)
    opens = []
    connect = sqlite3.connect

    def counted_connect(*args, **kwargs):
        opens.append(args[0])
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counted_connect)
    result = _read_run(db, run_id, method)
    assert result.child_run_ids == children  # nosec B101
    assert result.run_id == run_id  # nosec B101
    assert opens == [db.db_path]  # nosec B101
    opens.clear()
    assert db.list_recipe_run_children(run_id) == children  # nosec B101
    assert opens == [db.db_path]  # nosec B101


@pytest.mark.postgres
@pytest.mark.parametrize(("capacity", "children"), [(1, []), (1, ["second", "first"]), (2, ["second", "first"])])
@pytest.mark.parametrize("method", ["detail", "reuse"])
def test_recipe_readers_complete_at_postgres_pool_capacity(pg_database_config, monkeypatch, capacity, children, method):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Barrier, Lock, local

    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    backend = PostgreSQLBackend(replace(pg_database_config, pool_size=capacity, pool_timeout=1))
    pool = backend.get_pool()
    try:
        db = EvaluationsDatabase(None, backend=backend)
        run_id = _completed_run(db, children)
        checkout, give_back = pool.get_connection, pool.return_connection
        readers_ready = Barrier(capacity, timeout=5)
        first_checkout = local()
        lock = Lock()
        total = occupied = peak = 0

        def synchronized_checkout():
            nonlocal total, occupied, peak
            connection = checkout()
            with lock:
                total += 1
                occupied += 1
                peak = max(peak, occupied)
            if not getattr(first_checkout, "done", False):
                first_checkout.done = True
                try:
                    readers_ready.wait()
                except BaseException:
                    counted_return(connection)
                    raise
            return connection

        def counted_return(connection):
            nonlocal occupied
            with lock:
                occupied -= 1
            give_back(connection)

        monkeypatch.setattr(pool, "get_connection", synchronized_checkout)
        monkeypatch.setattr(pool, "return_connection", counted_return)
        with ThreadPoolExecutor(max_workers=capacity) as workers:
            readers = [workers.submit(_read_run, db, run_id, method) for _ in range(capacity)]
            results = [reader.result(timeout=8) for reader in readers]
        assert [(r.run_id, r.child_run_ids) for r in results] == [(run_id, children)] * capacity  # nosec B101
        assert (total, peak, occupied) == (capacity, capacity, 0)  # nosec B101
    finally:
        pool.close_all()
