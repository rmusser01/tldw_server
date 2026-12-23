"""Persistence invariants of the synthetic evaluation review workflow."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier, Event

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.synthetic_eval_repository import SyntheticEvalRepository
from tldw_Server_API.app.core.Evaluations.synthetic_eval_service import SyntheticEvalWorkflowService


@pytest.fixture(params=["sqlite", "postgres"])
def workflow(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    try:
        db = EvaluationsDatabase(str(tmp_path / "evaluations.db"), backend=backend)
        yield SyntheticEvalWorkflowService(db=db, user_id="alice")
    finally:
        if backend is not None:
            backend.get_pool().close_all()


def _generate(workflow, **kwargs):
    return workflow.generate_draft_batch(recipe_kind="rag_retrieval_tuning", **kwargs)


def _ids(rows):
    return [row["sample_id"] for row in rows]


def _counts(db):
    with db.get_connection() as conn:
        return tuple(
            dict(conn.execute(sql).fetchone())["n"]
            for sql in (
                "SELECT COUNT(*) AS n FROM datasets",
                "SELECT COUNT(*) AS n FROM synthetic_eval_promotions",
            )
        )


def test_new_batches_keep_all_three_sources_and_the_first_review_snapshot(workflow):
    args = {
        "real_examples": [{"source_kind": "media_db", "query": "real"}],
        "seed_examples": [{"source_kind": "notes", "query": "seed"}],
        "target_sample_count": 3,
    }
    first = _generate(workflow, **args)
    selected = first.samples[1]["sample_id"]
    review = workflow.review_sample(selected, action="edit_and_approve")
    promotion = workflow.promote_samples(sample_ids=[selected], dataset_name="first snapshot")
    queue = workflow.list_queue(generation_batch_id=first.generation_batch_id)
    second = _generate(workflow, **args)
    assert set(_ids(first.samples)).isdisjoint(_ids(second.samples))
    assert {row["provenance"] for row in first.samples} == {
        "real",
        "synthetic_from_seed_examples",
        "synthetic_from_corpus",
    }
    assert workflow.list_queue(generation_batch_id=first.generation_batch_id) == queue
    assert set(_ids(workflow.list_queue(generation_batch_id=second.generation_batch_id)["data"])) == set(
        _ids(second.samples)
    )
    assert workflow.repository.list_review_actions(selected) == [review]
    assert workflow.repository.get_promotion(promotion.promotion_ids[0])["sample_id"] == selected
    assert workflow.db.get_dataset(promotion.dataset_id)["samples"][0]["sample_id"] == selected


@pytest.mark.parametrize("same_request", [False, True])
def test_duplicate_explicit_id_rejects_the_entire_batch(workflow, same_request):
    example = {"sample_id": "legacy-explicit", "source_kind": "media_db", "query": "original"}
    if same_request:
        examples = [example, example]
    else:
        original = _generate(workflow, real_examples=[example])
        examples = [{"sample_id": "new-first", "source_kind": "media_db"}, {**example, "query": "replacement"}]
    before = workflow.list_queue()
    with pytest.raises(ValueError, match="already exists|duplicate"):
        _generate(workflow, real_examples=examples)
    assert workflow.list_queue() == before
    if not same_request:
        assert workflow.repository.get_draft_sample("legacy-explicit") == original.samples[0]


def test_unapproved_or_missing_selection_writes_nothing(workflow):
    ids = _ids(_generate(workflow, target_sample_count=2).samples)
    workflow.review_sample(ids[0], action="approve")
    for selection in (ids, [ids[0], "missing"]):
        with pytest.raises(ValueError):
            workflow.promote_samples(sample_ids=selection, dataset_name="invalid")
        assert _counts(workflow.db) == (0, 0)
    assert [workflow.repository.get_draft_sample(i)["review_state"] for i in ids] == ["approved", "draft"]


def test_later_link_failure_rolls_back_dataset_and_earlier_links(workflow):
    ids = _ids(_generate(workflow, target_sample_count=2).samples)
    for sample_id in ids:
        workflow.review_sample(sample_id, action="approve")
    with workflow.db.get_connection() as conn:
        conn.execute("CREATE UNIQUE INDEX test_one_link_per_dataset ON synthetic_eval_promotions (dataset_id)")
        conn.commit()
    with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
        workflow.promote_samples(sample_ids=ids, dataset_name="native constraint")
    assert _counts(workflow.db) == (0, 0)
    assert [workflow.repository.get_draft_sample(i)["review_state"] for i in ids] == ["approved", "approved"]


def test_promotion_preserves_request_order_and_rejects_repeated_selection(workflow):
    ids = _ids(_generate(workflow, target_sample_count=4).samples)[::-1]
    for sample_id in ids:
        workflow.review_sample(sample_id, action="approve")
    with pytest.raises(ValueError, match="duplicate"):
        workflow.promote_samples(sample_ids=[ids[0], ids[0]], dataset_name="duplicate")
    assert _counts(workflow.db) == (0, 0)
    for expected_count in (1, 2):
        result = workflow.promote_samples(sample_ids=ids, dataset_name="snapshot")
        dataset = workflow.db.get_dataset(result.dataset_id)
        assert result.dataset_snapshot_ref == f"{result.dataset_id}@v{dataset['created']}"
        assert _ids(dataset["samples"]) == ids
        assert [workflow.repository.get_promotion(p)["sample_id"] for p in result.promotion_ids] == ids
        assert _counts(workflow.db) == (expected_count, expected_count * len(ids))


def test_committed_rejection_precedes_waiting_promotion(workflow, monkeypatch):
    sample_id = _ids(_generate(workflow, target_sample_count=1).samples)[0]
    workflow.review_sample(sample_id, action="approve")
    acquired = Event()
    get_connection = workflow.db.get_connection

    @contextmanager
    def observed():
        with get_connection() as conn:
            acquired.set()
            yield conn

    with get_connection() as writer, ThreadPoolExecutor(max_workers=1) as pool:
        writer.execute(
            "UPDATE synthetic_eval_draft_samples SET review_state = 'rejected' WHERE sample_id = ?", (sample_id,)
        )
        monkeypatch.setattr(workflow.db, "get_connection", observed)
        future = pool.submit(workflow.promote_samples, sample_ids=[sample_id], dataset_name="concurrent")
        try:
            assert acquired.wait(5)
        finally:
            writer.commit()
        with pytest.raises(ValueError, match="approved"):
            future.result(timeout=10)
    assert workflow.repository.get_draft_sample(sample_id)["review_state"] == "rejected"
    assert _counts(workflow.db) == (0, 0)


def test_workflow_keeps_distinct_owners_and_legacy_rows_separate(workflow):
    other = SyntheticEvalWorkflowService(db=workflow.db, user_id="bob")
    legacy = SyntheticEvalRepository(workflow.db)
    legacy.create_draft_sample(
        sample_id="old-unassigned", recipe_kind="rag_retrieval_tuning", sample_payload={}, provenance="real"
    )
    first = _generate(workflow, real_examples=[{"sample_id": "old-owned", "source_kind": "notes"}])
    second = _generate(other, target_sample_count=1)
    review = workflow.review_sample("old-owned", action="approve")
    promotion = workflow.promote_samples(sample_ids=["old-owned"], dataset_name="owned")
    assert _ids(workflow.list_queue()["data"]) == _ids(first.samples)
    assert other.list_queue()["total"] == 1
    assert _ids(other.list_queue()["data"]) == _ids(second.samples)
    assert other.repository.get_draft_sample("old-owned") is None
    assert other.repository.get_review_action(review["action_id"]) is None
    assert other.repository.list_review_actions("old-owned") == []
    assert other.repository.get_promotion(promotion.promotion_ids[0]) is None
    assert workflow.repository.get_draft_sample("old-unassigned") is None
    assert workflow.repository.get_review_action(review["action_id"]) == review
    with pytest.raises(ValueError):
        _generate(other, real_examples=[{"sample_id": "old-owned", "source_kind": "notes"}])
    assert workflow.repository.get_draft_sample("old-owned")["review_state"] == "approved"


def test_promotion_uses_one_selection_query_for_many_samples(tmp_path, monkeypatch):
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    workflow = SyntheticEvalWorkflowService(db=db, user_id="alice")
    ids = _ids(_generate(workflow, target_sample_count=36).samples)
    for sample_id in ids:
        workflow.review_sample(sample_id, action="approve")
    queries = []
    get_connection = db.get_connection

    @contextmanager
    def traced_connection():
        with get_connection() as conn:
            conn.set_trace_callback(queries.append)
            yield conn

    monkeypatch.setattr(db, "get_connection", traced_connection)
    workflow.promote_samples(sample_ids=ids, dataset_name="many")
    reads = [
        sql for sql in queries if sql.lstrip().upper().startswith("SELECT") and "synthetic_eval_draft_samples" in sql
    ]
    assert len(reads) == 1


def test_competing_batch_claims_commit_only_one_complete_batch(workflow):
    ready = Barrier(2)

    def submit(label, order):
        rows = [{"sample_id": sample_id, "source_kind": "media_db", "query": label} for sample_id in order]
        ready.wait(timeout=5)
        try:
            return _ids(_generate(workflow, real_examples=rows).samples)
        except ValueError as error:
            assert "duplicate" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit, "first", ["left", "shared-x", "shared-y"])
        second = pool.submit(submit, "second", ["right", "shared-y", "shared-x"])
        winners = [ids for item in (first, second) if (ids := item.result(timeout=10)) is not None]
    assert len(winners) == 1
    assert set(_ids(workflow.list_queue()["data"])) == set(winners[0])
