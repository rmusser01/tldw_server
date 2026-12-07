"""Owner-submitted relevance judgments across tuning admission, Jobs and reporting."""

import asyncio
import os

import pytest

from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_recipes import get_recipe_run_job_enqueuer
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_tuning import RAGRetrievalTuningRecipe
from tldw_Server_API.app.core.Evaluations.synthetic_eval_repository import SyntheticEvalRepository
from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import _rag_run_config


@pytest.fixture
def launch(monkeypatch, async_api_client, auth_headers):
    from tldw_Server_API.app.main import app

    async def retrieve(*, request, user_id):
        documents = [{"id": "10", "source": "media_db", "media_id": 10}]
        return {
            "documents": documents,
            "metadata": {"pre_rerank_documents": documents, "reranked_documents": documents},
        }

    monkeypatch.setenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", "true")
    monkeypatch.setattr(worker, "_run_unified_rag_request", retrieve)
    jobs = []

    def capture(record, *, owner_user_id):
        jobs.append(
            build_recipe_run_job_payload(run_id=record.run_id, recipe_id=record.recipe_id, owner_user_id=owner_user_id)
        )
        return "72"

    monkeypatch.setitem(app.dependency_overrides, get_recipe_run_job_enqueuer, lambda: capture)

    async def run(samples, **budget):
        config = _rag_run_config()
        config["weak_supervision_budget"] = budget
        created = await async_api_client.post(
            "/api/v1/evaluations/recipes/rag_retrieval_tuning/runs",
            headers=auth_headers,
            json={"dataset": samples, "run_config": config},
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["run_id"]
        if jobs:
            await asyncio.to_thread(worker.handle_recipe_run_job, {"id": 72, "payload": jobs.pop()})
        response = await async_api_client.get(f"/api/v1/evaluations/recipe-runs/{run_id}/report", headers=auth_headers)
        assert response.status_code == 200, response.text
        persisted = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"]).get_recipe_run(run_id)
        assert persisted.status.value == "completed"
        report = response.json()
        assert persisted.metadata["recipe_report"] == report["run"]["metadata"]["recipe_report"]
        assert persisted.model_dump(mode="json")["recommendation_slots"] == report["recommendation_slots"]
        return report

    return run


@pytest.fixture
def submit(async_api_client, auth_headers):
    async def approve(sample_id, query, grade):
        owner = get_single_user_instance().id_str
        repo = SyntheticEvalRepository(EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"]))
        repo.create_draft_sample(
            sample_id=sample_id,
            recipe_kind="rag_retrieval_tuning",
            sample_payload={"query": query},
            provenance="real",
            created_by=owner,
        )
        result = await async_api_client.post(
            f"/api/v1/evaluations/synthetic/queue/{sample_id}/review",
            headers=auth_headers,
            json={
                "action": "edit_and_approve",
                "action_payload": {"query": query, "targets": {"relevant_media_ids": [{"id": 10, "grade": grade}]}},
            },
        )
        assert result.status_code == 200, result.text
        return result.json()["action_id"]

    return approve


@pytest.mark.asyncio
async def test_unjudged_completed_run_has_no_measured_quality(launch):
    result = await launch([{"sample_id": "q", "query": "transit"}])
    assert result["recommendation_slots"]["best_overall"]["candidate_run_id"] is None
    assert result["run"]["review_state"] == "needs_review"
    assert result["confidence_summary"] is None
    data = result["run"]["metadata"]
    size = data["recipe_report"]["candidates"][0]["sample_count"]
    assert size == 0
    row = data["candidate_results"][0]["query_results"][0]
    assert row["metrics"].get("pre_rerank_recall_at_k") is None
    assert row["metrics"].get("post_rerank_ndcg_at_k") is None
    assert [hit["grade"] for hit in row["first_pass_hits"]] == [None]
    assert data["recipe_report"]["candidates"][0]["metrics"]["retrieval_quality_score"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("grade", [0, 3])
async def test_public_review_supplies_only_reserved_query_grade(launch, submit, grade):
    q1 = await submit("q1", "transit", grade)
    q2 = await submit("q2", "later", 3)
    entries = [
        {"sample_id": "q1", "query": "transit", "review_action_id": q1},
        {"sample_id": "q2", "query": "later", "review_action_id": q2},
    ]
    result = await launch(entries, max_review_samples=1, min_review_samples=1)
    data = result["run"]["metadata"]
    assert result["run"]["review_state"] == "approved"
    assert result["recommendation_slots"]["best_overall"]["candidate_run_id"] == "baseline"
    assert result["confidence_summary"]["sample_count"] == 1
    rows = data["candidate_results"][0]["query_results"]
    assert rows[0]["first_pass_hits"][0]["grade"] == grade
    assert rows[0]["review_action_id"] == q1
    assert rows[1]["first_pass_hits"][0]["grade"] is None
    assert data["review_sample"]["judgments"]["q1"]["reviewer_id"] == get_single_user_instance().id_str
    assert set(data["review_sample"]["judgments"]) == {"q1"}
    assert data["recipe_report"]["candidates"][0]["metrics"]["retrieval_quality_score"] == (0 if grade == 0 else 1)


@pytest.mark.asyncio
async def test_partial_and_exhausted_review_can_measure_without_declaring_a_winner(launch, submit):
    action = await submit("q1", "transit", 3)
    entries = [
        {"sample_id": "q1", "query": "transit", "review_action_id": action},
        {"sample_id": "q2", "query": "unknown"},
    ]
    partial = await launch(entries, min_review_samples=2, max_review_samples=2)
    exhausted = await launch(entries, min_review_samples=2, max_review_samples=1)
    none = await launch(entries, max_review_samples=0)
    for result, state in ((partial, "pending_review"), (exhausted, "budget_exhausted"), (none, "budget_exhausted")):
        assert result["recommendation_slots"]["best_overall"]["candidate_run_id"] is None
        assert result["run"]["metadata"]["review_sample"]["status"] == state
    assert partial["run"]["review_state"] == "in_review"
    assert partial["run"]["metadata"]["recipe_report"]["candidates"][0]["sample_count"] == 1
    assert none["run"]["metadata"]["review_sample"]["judgments"] == {}


def test_known_cost_is_independent_of_unavailable_local_quality():
    recipe = RAGRetrievalTuningRecipe()
    candidates = [
        {"candidate_id": name, "candidate_run_id": name, "cost_usd": cost, "is_local": True}
        for name, cost in (("a", 0.2), ("b", 0.1))
    ]
    result = recipe.build_report(
        dataset_mode="unlabeled",
        review_sample={"judgments": {}, "status": "pending_review"},
        corpus_scope={},
        candidate_results=candidates,
    )
    slots = result["recommendation_slots"]
    assert slots["best_cheap"]["candidate_run_id"] == "b"
    assert "quality 0" not in slots["best_cheap"]["explanation"]
    assert slots["best_local"]["candidate_run_id"] is None
    assert slots["best_overall"]["candidate_run_id"] is None


def test_approval_is_bound_to_owner_sample_query_scope_and_real_targets(tmp_path):
    database = EvaluationsDatabase(str(tmp_path / "review.db"))
    repository = SyntheticEvalRepository(database)
    service = RecipeRunsService(db=database, user_id="owner")
    approved, rejected = "approved", "rejected"
    cases = [
        ("other-owner", "another", "transit", {"relevant_media_ids": [10]}, approved),
        ("wrong-query", "owner", "different", {"relevant_media_ids": [10]}, approved),
        ("out-of-scope", "owner", "transit", {"relevant_media_ids": [22]}, approved),
        ("empty", "owner", "transit", {}, approved),
        ("missing-id", "owner", "transit", {"relevant_media_ids": [{"grade": 3}]}, approved),
        ("missing-grade", "owner", "transit", {"relevant_media_ids": [{"id": 10}]}, approved),
        ("rejected", "owner", "transit", {"relevant_media_ids": [10]}, rejected),
    ]
    entries = []
    for sample_id, owner, query, targets, state in cases:
        repository.create_draft_sample(
            sample_id=sample_id,
            recipe_kind="rag_retrieval_tuning",
            sample_payload={"query": query},
            provenance="real",
            created_by=owner,
        )
        review = repository.record_review_action(
            sample_id=sample_id,
            action="approve" if state == approved else "reject",
            reviewer_id=owner,
            action_payload={"query": query, "targets": targets},
            created_by=owner,
        )
        entries.append({"sample_id": sample_id, "query": "transit", "review_action_id": review["action_id"]})
    entries.append(
        {"sample_id": "wrong-sample", "query": "transit", "review_action_id": entries[1]["review_action_id"]}
    )
    config = _rag_run_config()
    config["weak_supervision_budget"] = {"review_sample_fraction": 1}
    result = service.validate_dataset("rag_retrieval_tuning", dataset=entries, run_config=config)
    assert result["valid"]
    assert result["review_sample"]["judgments"] == {}


@pytest.mark.asyncio
async def test_new_approval_state_changes_reuse_without_rewriting_older_report(launch, submit):
    owner = get_single_user_instance().id_str
    database = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    action_id = await submit("reviewed", "transit", 3)
    samples = [{"sample_id": "reviewed", "query": "transit", "review_action_id": action_id}]
    measured = await launch(samples)
    repository = SyntheticEvalRepository(database)
    repository.record_review_action(sample_id="reviewed", action="reject", reviewer_id=owner, created_by=owner)
    pending = await launch(samples)
    assert pending["run"]["run_id"] != measured["run"]["run_id"]
    assert pending["recommendation_slots"]["best_overall"]["candidate_run_id"] is None
    newer = repository.record_review_action(
        sample_id="reviewed",
        action="approve",
        reviewer_id=owner,
        created_by=owner,
        action_payload={"query": "transit", "targets": {"relevant_media_ids": [{"id": 10, "grade": 0}]}},
    )
    service = RecipeRunsService(db=database, user_id=owner)

    def validate(entries):
        return service.validate_dataset("rag_retrieval_tuning", dataset=entries, run_config=_rag_run_config())[
            "review_sample"
        ]

    assert not validate(samples)["judgments"]
    new_approval = validate([{**samples[0], "review_action_id": newer["action_id"]}])["judgments"]["reviewed"]
    assert new_approval["targets"]["relevant_media_ids"][0]["grade"] == 0
    old = RecipeRunsService(db=database, user_id=owner).get_report(measured["run"]["run_id"])
    assert old.recommendation_slots["best_overall"].candidate_run_id == "baseline"
    assert old.run.metadata["review_sample"]["judgments"]["reviewed"]["action_id"] == action_id


@pytest.mark.asyncio
async def test_labeled_query_uses_its_targets_without_a_review_lookup(launch, monkeypatch):
    def unexpected_lookup(*args):
        pytest.fail("A labeled run attempted to read human judgments")

    monkeypatch.setattr(EvaluationsDatabase, "get_approved_retrieval_review", unexpected_lookup)
    result = await launch(
        [
            {
                "sample_id": "labeled",
                "query": "transit",
                "targets": {"relevant_media_ids": [{"id": 10, "grade": 0}]},
                "review_action_id": "unused",
            }
        ]
    )
    assert result["run"]["review_state"] == "not_required"
    assert result["recommendation_slots"]["best_overall"]["candidate_run_id"] == "baseline"
    assert result["run"]["metadata"]["candidate_results"][0]["query_results"][0]["first_pass_hits"][0]["grade"] == 0


def test_legacy_unlabeled_report_retains_recorded_metrics(tmp_path):
    database = EvaluationsDatabase(str(tmp_path / "history.db"))
    inputs = {
        "dataset_mode": "unlabeled",
        "corpus_scope": {"sources": ["media_db"]},
        "review_sample": {"required": True, "sample_size": 1, "sample_ids": ["q"]},
        "candidate_results": [
            {
                "candidate_id": "old",
                "candidate_run_id": "old",
                "metrics": {"pre_rerank_recall_at_k": 0.25, "post_rerank_ndcg_at_k": 0.5},
                "sample_count": 1,
            }
        ],
    }
    run_id = database.create_recipe_run(
        recipe_id="rag_retrieval_tuning",
        recipe_version="1",
        dataset_content_hash="historical-2026",
        status="completed",
        metadata={"owner_user_id": "owner", "recipe_report_inputs": inputs},
    )
    report = RecipeRunsService(db=database, user_id="owner").get_report(run_id)
    assert report.recommendation_slots["best_overall"].candidate_run_id == "old"
    assert report.run.metadata["recipe_report"]["best_overall"]["metrics"]["retrieval_quality_score"] == pytest.approx(
        0.35
    )


def test_review_budget_bounds_reads_and_duplicate_references_cannot_fill_the_sample(tmp_path, monkeypatch):
    db = EvaluationsDatabase(str(tmp_path / "bounded.db"))
    service = RecipeRunsService(db=db, user_id="owner")
    reads = []

    def lookup(_self, action_id, sample_id, owner):
        reads.append((action_id, sample_id, owner))

    monkeypatch.setattr(EvaluationsDatabase, "get_approved_retrieval_review", lookup)
    samples = [{"sample_id": f"q{i}", "query": "query", "review_action_id": f"a{i}"} for i in range(5)]
    config = {
        **_rag_run_config(),
        "weak_supervision_budget": {"min_review_samples": 1, "max_review_samples": 2, "review_sample_fraction": 1},
    }
    assert service.validate_dataset("rag_retrieval_tuning", dataset=samples, run_config=config)["valid"]
    assert reads == [("a0", "q0", "owner"), ("a1", "q1", "owner")]
    duplicate = service.validate_dataset("rag_retrieval_tuning", dataset=[samples[0], samples[0]], run_config=config)
    assert not duplicate["valid"]
