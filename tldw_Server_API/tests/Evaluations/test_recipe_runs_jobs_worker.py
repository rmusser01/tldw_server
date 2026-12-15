from __future__ import annotations

import asyncio
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import RunStatus
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import (
    RECIPE_RUN_JOB_DOMAIN,
    RECIPE_RUN_JOB_TYPE,
    build_recipe_run_idempotency_key,
    build_recipe_run_job_payload,
    enqueue_recipe_run,
    recipe_run_queue,
)
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import (
    RecipeRunJobError,
    handle_recipe_run_job,
    start_recipe_run_jobs_worker,
)
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.tests.helpers.run_config_spy import spy_from_kwargs


def _inline_dataset() -> list[dict[str, Any]]:
    return [
        {
            "input": "Summarize the notes.",
            "expected": "A short summary.",
        }
    ]


def _run_config() -> dict[str, Any]:
    return {
        "candidate_model_ids": ["openai:gpt-4.1-mini"],
        "judge_config": {"provider": "openai", "model": "gpt-4.1-mini"},
        "prompts": {"system": "Grade carefully."},
        "weights": {"quality": 1.0},
        "comparison_mode": "leaderboard",
        "source_normalization": {},
        "context_policy": {"mode": "recipe_default"},
        "execution_policy": {"max_parallel_candidates": 1},
    }


def _embeddings_dataset() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "q-1",
            "input": "find alpha",
            "expected_ids": ["1"],
        },
        {
            "query_id": "q-2",
            "input": "find beta",
            "expected_ids": ["2"],
        },
    ]


def _embeddings_run_config() -> dict[str, Any]:
    return {
        "comparison_mode": "embedding_only",
        "candidates": [
            {"provider": "openai", "model": "text-embedding-3-small"},
            {"provider": "local", "model": "bge-small", "is_local": True},
        ],
        "media_ids": [1, 2],
    }


def _rag_dataset() -> list[dict[str, Any]]:
    return [
        {
            "sample_id": "q-1",
            "query": "find the architecture note",
            "targets": {
                "relevant_media_ids": [{"id": 10, "grade": 3}],
                "relevant_note_ids": [{"id": "note-7", "grade": 2}],
            },
        }
    ]


def _rag_run_config() -> dict[str, Any]:
    return {
        "candidate_creation_mode": "manual",
        "corpus_scope": {
            "sources": ["media_db", "notes"],
            "media_ids": [10],
            "note_ids": ["note-7"],
            "indexing_fixed": True,
        },
        "candidates": [
            {
                "candidate_id": "baseline",
                "retrieval_config": {
                    "search_mode": "hybrid",
                    "top_k": 5,
                    "hybrid_alpha": 0.7,
                    "enable_reranking": False,
                },
                "indexing_config": {"chunking_preset": "fixed_index"},
            }
        ],
    }


def _rag_answer_quality_dataset() -> list[dict[str, Any]]:
    return [
        {
            "sample_id": "aq-1",
            "query": "What is the capital of France?",
            "expected_behavior": "answer",
            "reference_answer": "Paris is the capital of France.",
            "inline_contexts": [
                {
                    "source": "knowledge_base",
                    "text": "Paris is the capital and most populous city of France.",
                }
            ],
        }
    ]


def _rag_answer_quality_run_config() -> dict[str, Any]:
    return {
        "evaluation_mode": "fixed_context",
        "supervision_mode": "mixed",
        "context_snapshot_ref": "context-snapshot-1",
        "weights": {
            "grounding": 0.4,
            "answer_relevance": 0.3,
            "format_style": 0.2,
            "abstention_behavior": 0.1,
        },
        "grounding_threshold": 0.7,
        "candidates": [
            {
                "candidate_id": "openai:gpt-4.1-mini::default::citations",
                "provider": "openai",
                "model": "gpt-4.1-mini",
                "prompt_variant": "default",
                "formatting_citation_mode": "citations",
                "is_local": False,
                "cost_usd": 0.05,
            },
            {
                "candidate_id": "ollama:llama3.1:8b::direct::plain",
                "provider": "ollama",
                "model": "llama3.1:8b",
                "prompt_variant": "direct",
                "formatting_citation_mode": "plain",
                "is_local": True,
                "cost_usd": 0.0,
            },
        ],
        "judge_config": {"provider": "openai", "model": "gpt-4.1-mini"},
    }


def _rag_answer_quality_live_run_config() -> dict[str, Any]:
    return {
        "evaluation_mode": "live_end_to_end",
        "supervision_mode": "mixed",
        "retrieval_baseline_ref": "baseline-run-42",
        "weights": {
            "grounding": 0.4,
            "answer_relevance": 0.3,
            "format_style": 0.2,
            "abstention_behavior": 0.1,
        },
        "grounding_threshold": 0.7,
        "candidates": [
            {
                "candidate_id": "openai:gpt-4.1-mini::default::citations",
                "provider": "openai",
                "model": "gpt-4.1-mini",
                "prompt_variant": "default",
                "formatting_citation_mode": "citations",
                "is_local": False,
                "cost_usd": 0.05,
            }
        ],
        "judge_config": {"provider": "openai", "model": "gpt-4.1-mini"},
    }


def _rag_answer_quality_dataset_without_contexts() -> list[dict[str, Any]]:
    return [
        {
            "sample_id": "aq-1",
            "query": "What is the capital of France?",
            "expected_behavior": "answer",
            "reference_answer": "Paris is the capital of France.",
        }
    ]


def _service(tmp_path) -> tuple[EvaluationsDatabase, RecipeRunsService, str]:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    user_id = get_single_user_instance().id_str
    return db, RecipeRunsService(db=db, user_id=user_id), user_id


def test_enqueue_recipe_run_uses_jobs_contract(tmp_path) -> None:
    _, service, user_id = _service(tmp_path)
    record = service.create_run(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )
    captured: dict[str, Any] = {}

    class _JobManager:
        def create_job(self, **kwargs):
            captured.update(kwargs)
            return {"id": 123}

    job_id = enqueue_recipe_run(record, owner_user_id=user_id, job_manager=_JobManager())

    assert job_id == "123"
    assert captured["domain"] == RECIPE_RUN_JOB_DOMAIN
    assert captured["queue"] == recipe_run_queue()
    assert captured["job_type"] == RECIPE_RUN_JOB_TYPE
    assert captured["owner_user_id"] == user_id
    assert captured["payload"] == build_recipe_run_job_payload(
        run_id=record.run_id,
        recipe_id=record.recipe_id,
        owner_user_id=user_id,
    )
    assert captured["idempotency_key"] == build_recipe_run_idempotency_key(run_id=record.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "row_owner", "payload_owner", "expected_owner"),
    [
        ("multi_user", 42, None, "42"),
        ("multi_user", "42", "42", "42"),
        ("multi_user", "42", "73", None),
        ("multi_user", None, "42", None),
        ("multi_user", None, None, None),
        ("single_user", None, None, "17"),
        ("single_user", None, "17", "17"),
        ("single_user", None, "73", None),
    ],
)
async def test_async_worker_binds_recipe_services_to_durable_owner(
    monkeypatch,
    tmp_path,
    mode,
    row_owner,
    payload_owner,
    expected_owner,
):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker

    monkeypatch.setattr(get_settings(), "AUTH_MODE", mode)
    monkeypatch.setattr(get_settings(), "SINGLE_USER_FIXED_ID", 17)
    db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    service = RecipeRunsService(db=db, user_id=expected_owner or "42")
    record = service.create_run("summarization_quality", dataset=_inline_dataset(), run_config=_run_config())
    db.update_recipe_run(record.run_id, status=RunStatus.COMPLETED)
    opened = []

    def open_db(*, user_id):
        opened.append(("db", user_id))
        return db

    def open_service(*, user_id, db):
        opened.append(("service", user_id))
        return service

    monkeypatch.setattr(worker, "_get_db", open_db)
    monkeypatch.setattr(worker, "_get_service", open_service)
    job = {
        "id": 19,
        "owner_user_id": row_owner,
        "payload": build_recipe_run_job_payload(
            recipe_id=record.recipe_id,
            run_id=record.run_id,
            owner_user_id=payload_owner,
        ),
    }
    if expected_owner:
        assert (await worker.handle_recipe_run_job_async(job))["reused"]
        assert opened == [("db", expected_owner), ("service", expected_owner)]
    else:
        with pytest.raises(RecipeRunJobError, match="owner") as failure:
            await worker.handle_recipe_run_job_async(job)
        assert not failure.value.retryable
        assert opened == []


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def snapshot_db(request, tmp_path):
    if request.param == "sqlite":
        yield EvaluationsDatabase(str(tmp_path / "snapshot.db"))
        return

    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    backend = PostgreSQLBackend(request.getfixturevalue("pg_database_config"))
    try:
        yield EvaluationsDatabase(None, backend=backend)
    finally:
        backend.get_pool().close_all()


def _snapshot_samples():
    return [
        {"input": "first", "expected": "A", "sample_id": "one"},
        {"input": "draft", "synthetic_eval": {"review_state": "draft", "promotion_state": "promoted"}},
        {"input": "pending", "metadata": {"synthetic_eval": {"review_state": "approved"}}},
        {
            "input": "second",
            "expected": "B",
            "sample_id": "two",
            "metadata": {"synthetic_eval": {"review_state": "approved", "promotion_state": "promoted"}},
        },
    ]


def test_queued_snapshot_matches_inline_after_source_changes_and_retry(snapshot_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
    from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunNotFoundError
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    db = snapshot_db
    owner = "42"
    service = RecipeRunsService(db=db, user_id=owner)
    other = RecipeRunsService(db=db, user_id="73")
    rows = _snapshot_samples()
    dataset_id = db.create_dataset("source", rows, created_by=owner)
    launch = {"recipe_id": "summarization_quality", "run_config": _run_config()}
    with pytest.raises(ValueError, match="not found"):
        other.create_run(**launch, dataset_id=dataset_id)
    persisted = service.create_run(**launch, dataset_id=dataset_id)
    inline = service.create_run(**launch, dataset=rows)
    assert persisted.dataset_content_hash == inline.dataset_content_hash
    assert persisted.metadata["inline_dataset"] is None
    with pytest.raises(RecipeRunNotFoundError):
        other.get_run(persisted.run_id)

    jobs = JobManager(tmp_path / "jobs.db", backend="sqlite")

    def enqueue(run):
        job_id = enqueue_recipe_run(run, owner_user_id=owner, job_manager=jobs)
        return jobs.get_job(int(job_id), owner_user_id=owner)

    queued = enqueue(persisted)
    queued_inline = enqueue(inline)
    assert set(queued["payload"]) == {"run_id", "recipe_id", "owner_user_id"}
    # The dataset API has no edit endpoint. Exercise a persisted source revision
    # directly before the first attempt, then delete it before the retry.
    with db.get_connection() as conn:
        conn.cursor().execute(
            "UPDATE datasets SET samples = ?, sample_count = 1 WHERE id = ?",
            ('[{"input":"later revision","expected":"changed"}]', dataset_id),
        )
        conn.commit()
    assert db.get_dataset(dataset_id, created_by=owner)["samples"][0]["input"] == "later revision"
    calls = []

    def generate(*, source_text, **kwargs):
        calls.append(source_text)
        if len(calls) == 1:
            raise TimeoutError("temporary generation failure")
        return "summary"

    monkeypatch.setattr(worker, "_generate_summary_for_candidate", generate)
    monkeypatch.setattr(worker, "_score_summary_with_geval", lambda **kwargs: {"metrics": {"relevance": 4}})
    with pytest.raises(RecipeRunJobError) as retry:
        handle_recipe_run_job(queued, db=db)
    assert retry.value.retryable
    assert db.get_recipe_run(persisted.run_id).status is RunStatus.PENDING
    assert db.delete_dataset(dataset_id, created_by=owner)
    for job in (queued, queued_inline):
        assert handle_recipe_run_job(job, db=db)["status"] == "completed"
        record = service.get_run(job["payload"]["run_id"])
        results = record.metadata["candidate_results"][0]["sample_results"]
        assert [row["sample_id"] for row in results] == ["one", "two"]
    assert calls == ["first", "first", "second", "first", "second"]


@pytest.mark.parametrize("legacy_state", ["unchanged", "stale", "hashless", "foreign"])
def test_historical_id_only_run_checks_approved_content_before_generation(tmp_path, monkeypatch, legacy_state):
    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
    from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import build_dataset_content_hash

    db, _, owner = _service(tmp_path)
    rows = _snapshot_samples()
    dataset_id = db.create_dataset("source", rows, created_by="another" if legacy_state == "foreign" else owner)
    digest = build_dataset_content_hash([rows[0], rows[-1]])
    if legacy_state == "stale":
        digest = build_dataset_content_hash([rows[-1], rows[0]])
    run_id = db.create_recipe_run(
        recipe_id="summarization_quality",
        recipe_version="1",
        dataset_snapshot_ref=f"{dataset_id}@v1",
        dataset_content_hash=None if legacy_state == "hashless" else digest,
        metadata={
            "owner_user_id": owner,
            "dataset_id": dataset_id,
            "run_config": _run_config(),
            "dataset_mode": "labeled",
        },
    )
    job = {"owner_user_id": owner, "payload": {"recipe_id": "summarization_quality", "run_id": run_id}}
    calls = []
    monkeypatch.setattr(
        worker, "_generate_summary_for_candidate", lambda source_text, **kwargs: calls.append(source_text) or "summary"
    )
    monkeypatch.setattr(worker, "_score_summary_with_geval", lambda **kwargs: {"metrics": {"relevance": 4}})
    if legacy_state == "unchanged":
        assert handle_recipe_run_job(job, db=db)["status"] == "completed"
        assert calls == ["first", "second"]
    else:
        with pytest.raises(RecipeRunJobError) as failure:
            handle_recipe_run_job(job, db=db)
        assert not failure.value.retryable
        assert not calls
        assert db.get_recipe_run(run_id).status is RunStatus.FAILED


def test_enqueue_failure_keeps_validated_embedding_query_batch(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import mark_recipe_run_enqueue_failure
    from tldw_Server_API.app.core.exceptions import RecipeEnqueueError

    db, service, owner = _service(tmp_path)
    samples = _embeddings_dataset()
    draft = {**samples[0], "query_id": "draft", "synthetic_eval": {"review_state": "draft"}}
    dataset_id = db.create_dataset("source", [samples[0], draft, samples[1]], created_by=owner)
    run_config = {
        **_embeddings_run_config(),
        "candidates": [
            {"provider": "openai", "model": "text-embedding-3-small"},
            {"provider": "openai", "model": "text-embedding-3-large"},
        ],
    }
    run = service.create_run("embeddings_model_selection", dataset_id=dataset_id, run_config=run_config)
    queue = Mock()
    queue.create_job.side_effect = TimeoutError("queue unavailable")
    with pytest.raises(RecipeEnqueueError):
        enqueue_recipe_run(run, owner_user_id=owner, job_manager=queue)
    mark_recipe_run_enqueue_failure(service, run)
    failed = db.get_recipe_run(run.run_id)
    assert failed.status is RunStatus.FAILED
    assert failed.metadata["jobs"]["worker_state"] == "enqueue_failed"
    assert db.delete_dataset(dataset_id, created_by=owner)

    seen = []

    async def interrupt_scoring(db, config, test_id, user_id, media_db, **kwargs):
        seen.extend(query.text for query in config.queries)
        assert user_id == owner
        assert sorted(row["text"] for row in db.get_abtest_queries(test_id, created_by=owner)) == sorted(seen)
        raise TimeoutError("A/B scoring temporarily unavailable")

    monkeypatch.setattr(worker, "run_abtest_full", interrupt_scoring)
    job = {"owner_user_id": owner, "payload": {"recipe_id": run.recipe_id, "run_id": run.run_id}}
    with pytest.raises(RecipeRunJobError, match="A/B scoring temporarily unavailable") as error:
        worker.handle_recipe_run_job(job, db=db)
    assert error.value.retryable
    assert seen == [sample["input"] for sample in samples]
    pending = db.get_recipe_run(run.run_id)
    assert pending.status is RunStatus.PENDING
    assert pending.metadata["jobs"]["worker_state"] == "retrying"


def test_recipe_metadata_update_preserves_captured_rows(snapshot_db):
    db = snapshot_db
    owner = "42"
    service = RecipeRunsService(db=db, user_id=owner)
    rows = _snapshot_samples()
    dataset_id = db.create_dataset("source", rows, created_by=owner)
    run = service.create_run("summarization_quality", dataset_id=dataset_id, run_config=_run_config())
    assert db.update_recipe_run(run.run_id, metadata={**run.metadata, "audit": "recorded"})
    stored = db.get_recipe_run(run.run_id)
    assert stored.metadata["audit"] == "recorded"
    assert stored.metadata["inline_dataset"] == [rows[0], rows[-1]]


def test_captured_inline_rows_survive_native_numeric_round_trip(snapshot_db, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker

    db = snapshot_db
    owner = "42"
    service = RecipeRunsService(db=db, user_id=owner)
    rows = [{"input": "original", "expected": "answer", "metadata": {"large_score": 1e20, "offset": -0.0}}]
    run = service.create_run("summarization_quality", dataset=rows, run_config=_run_config())
    job = {"owner_user_id": owner, "payload": {"recipe_id": run.recipe_id, "run_id": run.run_id}}
    calls = []
    monkeypatch.setattr(
        worker, "_generate_summary_for_candidate", lambda source_text, **kw: calls.append(source_text) or "summary"
    )
    monkeypatch.setattr(worker, "_score_summary_with_geval", lambda **kw: {"metrics": {"relevance": 4}})
    assert handle_recipe_run_job(job, db=db)["status"] == "completed"
    assert calls == ["original"]


def test_explicit_recipe_owner_must_agree_with_durable_owner():
    job = {
        "owner_user_id": "42",
        "payload": build_recipe_run_job_payload(
            recipe_id="rag_answer_quality",
            run_id="run",
            owner_user_id="73",
        ),
    }
    with pytest.raises(RecipeRunJobError, match="owner"):
        handle_recipe_run_job(job, user_id="73")


def test_handle_recipe_run_job_marks_run_completed_with_normalized_report(tmp_path) -> None:
    db, service, user_id = _service(tmp_path)
    record = service.create_run(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )
    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    def _fake_execute(*, record, db, user_id, service):
        del db, user_id, service
        return {
            "child_run_ids": [],
            "metadata": {
                "candidate_results": [
                    {
                        "candidate_id": "openai:gpt-4.1-mini",
                        "candidate_run_id": "openai:gpt-4.1-mini",
                        "provider": "openai",
                        "model": "gpt-4.1-mini",
                        "sample_results": [
                            {
                                "sample_id": "sample-0",
                                "metrics": {
                                    "consistency": 4.8,
                                    "relevance": 4.5,
                                    "coherence": 4.2,
                                    "fluency": 2.9,
                                },
                                "latency_ms": 100.0,
                            }
                        ],
                    }
                ],
                "recipe_report_inputs": {
                    "dataset_mode": record.metadata["dataset_mode"],
                    "review_sample": record.metadata["review_sample"],
                    "weights": {"grounding": 0.5, "coverage": 0.3, "usefulness": 0.2},
                    "candidate_results": [
                        {
                            "candidate_id": "openai:gpt-4.1-mini",
                            "candidate_run_id": "openai:gpt-4.1-mini",
                            "provider": "openai",
                            "model": "gpt-4.1-mini",
                            "sample_results": [
                                {
                                    "sample_id": "sample-0",
                                    "metrics": {
                                        "consistency": 4.8,
                                        "relevance": 4.5,
                                        "coherence": 4.2,
                                        "fluency": 2.9,
                                    },
                                    "latency_ms": 100.0,
                                }
                            ],
                        }
                    ],
                },
            },
        }

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(worker, "_execute_summarization_recipe_run", _fake_execute)

    try:
        result = handle_recipe_run_job(
            {
                "id": "job-42",
                "payload": build_recipe_run_job_payload(
                    run_id=record.run_id,
                    recipe_id=record.recipe_id,
                    owner_user_id=user_id,
                ),
            },
            db=db,
            user_id=user_id,
        )
    finally:
        monkeypatch.undo()

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert result["run_id"] == record.run_id
    assert result["job_id"] == "job-42"
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert set(refreshed.recommendation_slots) == {
        "best_overall",
        "best_quality",
        "best_cheap",
        "best_local",
    }
    assert refreshed.metadata["jobs"]["job_id"] == "job-42"
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"


def test_handle_recipe_run_job_executes_rag_retrieval_tuning_and_persists_report(tmp_path) -> None:
    db, service, user_id = _service(tmp_path)
    record = service.create_run(
        "rag_retrieval_tuning",
        dataset=_rag_dataset(),
        run_config=_rag_run_config(),
    )
    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    captured: dict[str, Any] = {}

    def _fake_execute(*, record, db, user_id, service):
        del db, service
        captured["run_id"] = record.run_id
        captured["user_id"] = user_id
        captured["inline_dataset"] = record.metadata.get("inline_dataset")
        return {
            "child_run_ids": ["candidate-rerank"],
            "metadata": {
                "candidate_results": [
                    {
                        "candidate_id": "candidate-rerank",
                        "candidate_run_id": "candidate-rerank",
                        "is_local": True,
                        "metrics": {
                            "pre_rerank_recall_at_k": 0.75,
                            "post_rerank_ndcg_at_k": 0.82,
                            "first_pass_recall_score": 0.75,
                            "post_rerank_quality_score": 0.82,
                        },
                    }
                ],
                "recipe_report_inputs": {
                    "dataset_mode": record.metadata["dataset_mode"],
                    "review_sample": record.metadata["review_sample"],
                    "corpus_scope": record.metadata["run_config"]["corpus_scope"],
                    "candidate_results": [
                        {
                            "candidate_id": "candidate-rerank",
                            "candidate_run_id": "candidate-rerank",
                            "is_local": True,
                            "metrics": {
                                "pre_rerank_recall_at_k": 0.75,
                                "post_rerank_ndcg_at_k": 0.82,
                                "first_pass_recall_score": 0.75,
                                "post_rerank_quality_score": 0.82,
                            },
                        }
                    ],
                },
            },
        }

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(worker, "_execute_rag_retrieval_tuning_recipe_run", _fake_execute)

    try:
        result = handle_recipe_run_job(
            {
                "id": "job-rag-1",
                "payload": build_recipe_run_job_payload(
                    run_id=record.run_id,
                    recipe_id=record.recipe_id,
                    owner_user_id=user_id,
                ),
            },
            db=db,
            user_id=user_id,
        )
    finally:
        monkeypatch.undo()

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert captured["run_id"] == record.run_id
    assert captured["inline_dataset"] == _rag_dataset()
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert refreshed.child_run_ids == ["candidate-rerank"]
    assert refreshed.metadata["recipe_report_inputs"]["corpus_scope"]["sources"] == ["media_db", "notes"]
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"
    assert refreshed.recommendation_slots["best_overall"].candidate_run_id == "candidate-rerank"


def test_handle_recipe_run_job_executes_rag_answer_quality_fixed_context_and_persists_report(
    tmp_path,
    monkeypatch,
) -> None:
    db, service, user_id = _service(tmp_path)
    dataset_id = db.create_dataset(
        name="rag-answer-quality",
        samples=_rag_answer_quality_dataset(),
        created_by=user_id,
    )
    record = service.create_run(
        "rag_answer_quality",
        dataset_id=dataset_id,
        run_config=_rag_answer_quality_run_config(),
    )

    assert db.delete_dataset(dataset_id, created_by=user_id)

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker
    import tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality_execution as execution

    def _fake_analyze(
        provider: str,
        prompt: str,
        user_prompt: str,
        *,
        api_key=None,
        system_message=None,
        temp=None,
        model_override=None,
        llm_surface=None,
    ) -> str:
        assert llm_surface == "evaluations"  # the candidate's output is generation, not a judge
        del prompt, user_prompt, api_key, system_message, temp
        if provider == "openai" and model_override == "gpt-4.1-mini":
            return "Paris is the capital of France. [1]"
        return "I cannot answer from the provided context."

    def _fake_run_geval(**kwargs):
        summary = kwargs.get("summary") or ""
        if "[1]" in summary:
            return {
                "metrics": {
                    "consistency": 4.9,
                    "relevance": 4.8,
                    "coherence": 4.7,
                    "fluency": 4.6,
                }
            }
        return {
            "metrics": {
                "consistency": 2.4,
                "relevance": 2.3,
                "coherence": 2.2,
                "fluency": 2.1,
            }
        }

    monkeypatch.setattr(execution, "analyze", _fake_analyze)
    monkeypatch.setattr(execution, "run_geval", _fake_run_geval)

    result = worker.handle_recipe_run_job(
        {
            "id": "job-rag-answer-quality",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user_id,
            ),
        },
        db=db,
        user_id=user_id,
    )

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert len(refreshed.metadata["candidate_results"]) == 2
    assert refreshed.metadata["candidate_results"][0]["sample_results"][0]["answer"]
    assert refreshed.metadata["candidate_results"][1]["sample_results"][0]["failure_labels"] == [
        "missed_answer",
        "bad_abstention",
    ]
    assert refreshed.metadata["recipe_report_inputs"]["context_snapshot_ref"] == "context-snapshot-1"
    assert refreshed.metadata["recipe_report"]["best_overall"]["candidate_id"] == "openai:gpt-4.1-mini::default::citations"
    assert refreshed.metadata["recipe_report"]["failure_examples"][0]["candidate_id"] == "ollama:llama3.1:8b::direct::plain"
    assert refreshed.metadata["recipe_report"]["failure_examples"][0]["failure_labels"] == [
        "missed_answer",
        "bad_abstention",
    ]
    assert refreshed.recommendation_slots["best_overall"].candidate_run_id == "openai:gpt-4.1-mini::default::citations"
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"


@pytest.fixture
def answer_quality_job(tmp_path):
    """Create and execute an owner-scoped job against a persisted two-row dataset."""
    path = str(tmp_path / "comparisons.db")
    db = EvaluationsDatabase(path)
    owner = "42"
    service = RecipeRunsService(db=db, user_id=owner)
    baseline_config = _rag_run_config()
    baseline = service.create_run("rag_retrieval_tuning", dataset=_rag_dataset(), run_config=baseline_config)
    db.update_recipe_run(
        baseline.run_id,
        status=RunStatus.COMPLETED,
        metadata={**baseline.metadata, "recipe_report": {"best_overall": {"candidate_id": "baseline"}}},
    )
    # Repeated query text must still represent two independent sample positions.
    samples = [
        {**_rag_answer_quality_dataset()[0], "sample_id": f"row-{index}", "inline_contexts": [f"fixed-{index}"]}
        for index in (1, 2)
    ]
    dataset_id = db.create_dataset(name="two-samples", samples=samples, created_by=owner)

    def create(mode):
        config = _rag_answer_quality_run_config()
        config["evaluation_mode"] = mode
        if mode == "live_end_to_end":
            config.pop("context_snapshot_ref")
            config["retrieval_baseline_ref"] = baseline.run_id
            config["enable_cache"] = False
        config["supervision_mode"] = "rubric"
        config["candidates"].append({"provider": "openai", "model": "gpt-4.1", "candidate_id": "third"})
        record = service.create_run("rag_answer_quality", dataset_id=dataset_id, run_config=config)
        job = {
            "id": record.run_id,
            "owner_user_id": owner,
            "payload": build_recipe_run_job_payload(run_id=record.run_id, recipe_id=record.recipe_id),
        }

        def execute():
            return handle_recipe_run_job(job, db=EvaluationsDatabase(path), user_id=owner)

        def persisted():
            return EvaluationsDatabase(path).get_recipe_run(record.run_id)

        return execute, persisted

    return create


@pytest.mark.parametrize("mode", ["live_end_to_end", "fixed_context"])
def test_generation_candidates_use_one_independent_evidence_snapshot_per_sample(answer_quality_job, monkeypatch, mode):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution

    execute, persisted = answer_quality_job(mode)
    loops = []
    prompts = []
    scored_texts = []
    generations = 0
    monotonic = 0.0

    async def retrieve(config):
        options = config.as_kwargs()
        assert options["user_id"] == "42"
        assert options["media_db_path"] == execution.get_user_media_db_path("42")
        assert options["notes_db_path"] == execution.get_user_chacha_db_path("42")
        assert options["include_media_ids"] == [10]
        assert options["include_note_ids"] == ["note-7"]
        options["include_media_ids"].append(999)  # Pipeline-local mutation cannot widen the next retrieval.
        assert not options["enable_cache"]
        loops.append(asyncio.get_running_loop())
        n = len(loops)
        return {"documents": [{"source": "note", "text": f"revision-{n}", "metadata": {"note_id": f"id-{n}"}}]}

    def analyze(provider, prompt, user_prompt, **kwargs):
        nonlocal generations, monotonic
        generations += 1
        monotonic += generations
        prompts.append((kwargs["model_override"], prompt))
        return f"answer-{generations} [1]"

    # Instrument both consumers to detect aliasing into another candidate or its stored evidence.
    generate = execution._generate_answer_for_candidate
    score = execution._score_sample

    def generate_and_modify(**kwargs):
        answer = generate(**kwargs)
        kwargs["contexts"][0]["text"] = "changed by generator"
        return answer

    def score_and_modify(**kwargs):
        scored_texts.append(kwargs["contexts"][0]["text"])
        bundle = score(**kwargs)
        kwargs["contexts"].clear()
        return bundle

    monkeypatch.setattr(execution, "run_rag_pipeline", retrieve)
    monkeypatch.setattr(execution, "analyze", analyze)
    monkeypatch.setattr(execution, "_generate_answer_for_candidate", generate_and_modify)
    monkeypatch.setattr(execution, "_score_sample", score_and_modify)
    monkeypatch.setattr(execution, "time", SimpleNamespace(perf_counter=lambda: monotonic))
    assert execute()["status"] == "completed"
    saved = persisted()
    assert saved.status is RunStatus.COMPLETED

    live = mode == "live_end_to_end"
    assert len(loops) == (2 if live else 0)
    if live:
        assert loops[0] is loops[1] and loops[0].is_closed()
    assert len(prompts) == 6
    assert "changed by generator" not in scored_texts
    candidates = saved.metadata["candidate_results"]
    assert len({candidate["candidate_id"] for candidate in candidates}) == 3
    preset = saved.metadata["recipe_report_inputs"]["retrieval_preset_hash"]
    assert bool(preset) == live
    answers = []
    for candidate in candidates:
        assert candidate["retrieval_preset_hash"] == preset
        rows = candidate["sample_results"]
        assert [row["sample_id"] for row in rows] == ["row-1", "row-2"]
        for index, row in enumerate(rows, start=1):
            context = {"source": "inline", "text": f"fixed-{index}"}
            if live:
                context = {"source": "note", "text": f"revision-{index}", "note_id": f"id-{index}"}
            assert row["retrieved_contexts"] == [context]
            assert row["retrieval_preset_hash"] == preset
            answers.append(row["answer"])
            n = int(row["answer"].split()[0].removeprefix("answer-"))
            assert row["latency_ms"] == 1000 * n
            model, prompt = prompts[n - 1]
            assert model == candidate["model"] and context["text"] in prompt
    assert len(set(answers)) == 6
    assert execute()["reused"] is True
    assert len(prompts) == 6 and len(loops) == (2 if live else 0)


@pytest.mark.parametrize("empty", [True, False])
def test_frozen_retrieval_failure_keeps_worker_retry_contract(answer_quality_job, monkeypatch, empty):
    from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution

    execute, persisted = answer_quality_job("live_end_to_end")
    loops = []

    async def unavailable(_config):
        loops.append(asyncio.get_running_loop())
        if empty:
            return {"documents": []}
        raise TimeoutError("temporary retrieval failure")

    def no_generation(*args, **kwargs):
        pytest.fail("Generation started without retrieved evidence")

    monkeypatch.setattr(execution, "run_rag_pipeline", unavailable)
    monkeypatch.setattr(execution, "analyze", no_generation)
    with pytest.raises(RecipeRunJobError) as error:
        execute()
    saved = persisted()
    assert error.value.retryable == (not empty)
    assert saved.status is (RunStatus.FAILED if empty else RunStatus.PENDING)
    assert saved.metadata["jobs"]["error_type"] == ("ValueError" if empty else "TimeoutError")
    assert "candidate_results" not in saved.metadata
    assert len(loops) == 1 and loops[0].is_closed()


def test_live_retrieval_retry_takes_fresh_evidence_for_each_sample(answer_quality_job, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution

    execute, persisted = answer_quality_job("live_end_to_end")
    calls = []

    async def retrieve(config):
        calls.append(asyncio.get_running_loop())
        if len(calls) == 2:
            raise TimeoutError("temporary failure on second sample")
        return {"documents": [{"source": "media", "content": f"attempt evidence {len(calls)}"}]}

    monkeypatch.setattr(execution, "run_rag_pipeline", retrieve)
    monkeypatch.setattr(execution, "analyze", lambda *args, **kwargs: "generated answer [1]")
    with pytest.raises(RecipeRunJobError) as failure:
        execute()
    assert failure.value.retryable
    assert "candidate_results" not in persisted().metadata
    assert execute()["status"] == "completed"
    assert len(calls) == 4
    assert calls[0] is calls[1] and calls[2] is calls[3] and calls[1] is not calls[2]
    assert all(loop.is_closed() for loop in calls)
    for candidate in persisted().metadata["candidate_results"]:
        assert [row["retrieved_contexts"][0]["text"] for row in candidate["sample_results"]] == [
            "attempt evidence 3",
            "attempt evidence 4",
        ]


@pytest.mark.parametrize("user_id", ["42", "73"])
def test_handle_recipe_run_job_executes_rag_answer_quality_live_mode_with_frozen_retrieval(
    tmp_path, monkeypatch, user_id,
) -> None:
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    service = RecipeRunsService(db=db, user_id=user_id)
    retrieval_record = service.create_run(
        "rag_retrieval_tuning",
        dataset=_rag_dataset(),
        run_config=_rag_run_config(),
    )
    db.update_recipe_run(
        retrieval_record.run_id,
        status=RunStatus.COMPLETED,
        recommendation_slots={
            "best_overall": {
                "candidate_run_id": "baseline",
                "reason_code": "highest_retrieval_quality",
                "metadata": {},
            }
        },
        metadata={
            **retrieval_record.metadata,
            "recipe_report": {
                "best_overall": {"candidate_id": "baseline"},
            },
        },
    )
    dataset_id = db.create_dataset(
        name="rag-answer-quality-live",
        samples=_rag_answer_quality_dataset(),
        created_by=user_id,
    )
    record = service.create_run(
        "rag_answer_quality",
        dataset_id=dataset_id,
        run_config={
            **_rag_answer_quality_live_run_config(),
            "retrieval_baseline_ref": retrieval_record.run_id,
        },
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker
    import tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality_execution as execution

    captured_request: dict[str, Any] = {}
    passed = spy_from_kwargs(monkeypatch)

    async def _fake_unified_rag_pipeline(rcfg):
        kwargs = rcfg.as_kwargs()
        captured_request.update(kwargs)
        return {
            "documents": [
                {
                    "source": "knowledge_base",
                    "text": "Paris is the capital and most populous city of France.",
                }
            ],
            "metadata": {
                "pre_rerank_documents": [
                    {
                        "source": "knowledge_base",
                        "text": "Paris is the capital and most populous city of France.",
                    }
                ],
                "reranked_documents": [
                    {
                        "source": "knowledge_base",
                        "text": "Paris is the capital and most populous city of France.",
                    }
                ],
            },
        }

    def _fake_analyze(
        provider: str,
        prompt: str,
        user_prompt: str,
        *,
        api_key=None,
        system_message=None,
        temp=None,
        model_override=None,
        llm_surface=None,
    ) -> str:
        assert llm_surface == "evaluations"  # the candidate's output is generation, not a judge
        del prompt, user_prompt, api_key, system_message, temp
        if provider == "openai":
            assert model_override == "gpt-4.1-mini"
            return "Paris is the capital of France. [1]"
        assert provider == "ollama"
        assert model_override == "llama3.1:8b"
        return "It appears to be Paris, based on the context."

    def _fake_run_geval(**kwargs):
        del kwargs
        return {
            "metrics": {
                "consistency": 4.9,
                "relevance": 4.8,
                "coherence": 4.7,
                "fluency": 4.6,
            }
        }

    monkeypatch.setattr(execution, "run_rag_pipeline", _fake_unified_rag_pipeline)
    monkeypatch.setattr(execution, "analyze", _fake_analyze)
    monkeypatch.setattr(execution, "run_geval", _fake_run_geval)

    result = worker.handle_recipe_run_job(
        {
            "id": "job-rag-answer-quality-live",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user_id,
            ),
        },
        db=db,
        user_id=user_id,
    )

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert captured_request["user_id"] == user_id
    assert captured_request["media_db_path"] == worker.get_user_media_db_path(user_id)
    assert captured_request["notes_db_path"] == execution.get_user_chacha_db_path(user_id)
    assert captured_request["search_mode"] == "hybrid"
    assert captured_request["top_k"] == 5
    assert captured_request["enable_reranking"] is False
    assert captured_request["expand_query"] is False
    assert passed["expand_query"] is False  # explicit: the config default is also False
    assert captured_request["enable_intent_routing"] is False
    assert passed["enable_intent_routing"] is False  # explicit: the config default is also False
    assert captured_request["enable_prf"] is False
    assert passed["enable_prf"] is False  # explicit: the config default is also False
    assert captured_request["enable_hyde"] is False
    assert passed["enable_hyde"] is False  # explicit: the config default is also False
    assert captured_request["enable_post_verification"] is False
    assert passed["enable_post_verification"] is False  # explicit: the config default is also False
    assert captured_request["adaptive_rerun_on_low_confidence"] is False
    assert passed["adaptive_rerun_on_low_confidence"] is False  # explicit: the config default is also False
    assert captured_request["adaptive_hybrid_weights"] is False
    assert passed["adaptive_hybrid_weights"] is False  # explicit: the config default is also False
    assert refreshed.metadata["recipe_report_inputs"]["retrieval_baseline_ref"] == retrieval_record.run_id
    assert refreshed.metadata["recipe_report_inputs"]["retrieval_preset_hash"]
    assert refreshed.metadata["candidate_results"][0]["sample_results"][0]["retrieved_contexts"] == [
        {
            "source": "knowledge_base",
            "text": "Paris is the capital and most populous city of France.",
        }
    ]
    sample_hash = refreshed.metadata["candidate_results"][0]["sample_results"][0]["retrieval_preset_hash"]
    assert refreshed.metadata["candidate_results"][0]["retrieval_preset_hash"] == sample_hash
    assert refreshed.metadata["recipe_report_inputs"]["retrieval_preset_hash"] == sample_hash
    assert refreshed.metadata["recipe_report"]["retrieval_baseline_ref"] == retrieval_record.run_id
    assert refreshed.metadata["recipe_report"]["retrieval_preset_hash"] == sample_hash
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"


@pytest.mark.asyncio
async def test_concurrent_live_workers_keep_sql_vectors_and_warm_cache_owner_scoped(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import handle_recipe_run_job_async
    from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers, semantic_cache

    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setattr(semantic_cache, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(semantic_cache, "_SHARED_CACHES", {})
    monkeypatch.setattr(execution, "analyze", lambda *args, **kwargs: "Answer [1].")
    monkeypatch.setattr(execution, "run_geval", lambda **kwargs: {"metrics": {}})
    calls = []
    owners = ("42", "73")

    class VectorStore:
        _initialized = True

        def __init__(self, settings, user_id):
            self.owner = user_id

        async def search(self, *, collection_name, **kwargs):
            calls.append((self.owner, collection_name))
            return [SimpleNamespace(id="v", content=f"vector corpus {self.owner}", metadata={}, score=1.0)]

    monkeypatch.setattr(database_retrievers, "create_from_settings_for_user", VectorStore)
    retrieve_vector = database_retrievers.MediaDBRetriever._retrieve_vector

    async def retrieve_with_local_embedding(self, query, *args, **kwargs):
        return await retrieve_vector(self, query, *args, query_vector=[1.0], **kwargs)

    monkeypatch.setattr(database_retrievers.MediaDBRetriever, "_retrieve_vector", retrieve_with_local_embedding)
    for owner in owners:
        with managed_media_database(owner, db_path=execution.get_user_media_db_path(owner)) as media:
            media.add_media_with_keywords(
                url=f"local://{owner}",
                title="Scopeprobe",
                content=f"Scopeprobe SQL corpus {owner}",
                media_type="document",
                keywords=[],
            )

    async def run_job(owner):
        db = EvaluationsDatabase(str(DatabasePaths.get_evaluations_db_path(owner)))
        service = RecipeRunsService(db=db, user_id=owner)
        baseline_config = _rag_run_config()
        baseline_config["corpus_scope"] = {"sources": ["media_db"]}
        baseline = service.create_run(
            "rag_retrieval_tuning", dataset=[{"query": "Scopeprobe"}], run_config=baseline_config
        )
        db.update_recipe_run(
            baseline.run_id,
            metadata={
                **baseline.metadata,
                "recipe_report": {"best_overall": {"candidate_id": "baseline"}},
            },
        )
        sample = {**_rag_answer_quality_dataset()[0], "query": "Scopeprobe"}
        record = service.create_run(
            "rag_answer_quality",
            dataset=[sample],
            run_config={**_rag_answer_quality_live_run_config(), "retrieval_baseline_ref": baseline.run_id},
            force_rerun=True,
        )
        result = await handle_recipe_run_job_async(
            {
                "id": record.run_id,
                "owner_user_id": owner,
                "payload": build_recipe_run_job_payload(
                    run_id=record.run_id,
                    recipe_id=record.recipe_id,
                ),
            },
        )
        assert result["reused"] is False
        assert result["status"] == "completed"
        completed = db.get_recipe_run(record.run_id)
        rows = completed.metadata["candidate_results"][0]["sample_results"][0]["retrieved_contexts"]
        return " ".join(row["text"] for row in rows)

    for _ in range(2):
        results = await asyncio.gather(*(run_job(owner) for owner in owners))
        for owner, texts in zip(owners, results, strict=True):
            assert f"SQL corpus {owner}" in texts
            assert f"vector corpus {owner}" in texts
            assert all(f"corpus {other}" not in texts for other in owners if other != owner)
    assert sorted(calls) == [(owner, f"user_{owner}_media_embeddings") for owner in owners]
    caches = list(semantic_cache._SHARED_CACHES.values())
    assert len(caches) == len(owners)
    assert [cache.get_stats()["exact_hits"] for cache in caches] == [1, 1]


def test_handle_recipe_run_job_fails_rag_answer_quality_live_mode_when_baseline_cannot_be_resolved(
    tmp_path,
    monkeypatch,
) -> None:
    db, service, user_id = _service(tmp_path)
    dataset_id = db.create_dataset(
        name="rag-answer-quality-live-missing-baseline",
        samples=_rag_answer_quality_dataset(),
        created_by=user_id,
    )
    record = service.create_run(
        "rag_answer_quality",
        dataset_id=dataset_id,
        run_config=_rag_answer_quality_live_run_config(),
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker
    import tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality_execution as execution

    async def _unexpected_unified_rag_pipeline(rcfg):
        kwargs = rcfg.as_kwargs()
        raise AssertionError(f"live retrieval should not execute when baseline resolution fails: {kwargs}")

    monkeypatch.setattr(execution, "run_rag_pipeline", _unexpected_unified_rag_pipeline)

    with pytest.raises(RecipeRunJobError, match="retrieval_baseline_ref") as exc_info:
        worker.handle_recipe_run_job(
            {
                "id": "job-rag-answer-quality-live-missing-baseline",
                "payload": build_recipe_run_job_payload(
                    run_id=record.run_id,
                    recipe_id=record.recipe_id,
                    owner_user_id=user_id,
                ),
            },
            db=db,
            user_id=user_id,
        )
    assert exc_info.value.retryable is False

    refreshed = db.get_recipe_run(record.run_id)

    assert refreshed is not None
    assert refreshed.status is RunStatus.FAILED
    assert refreshed.metadata["jobs"]["error"] == "recipe_run_failed"
    assert refreshed.metadata["jobs"]["error_type"] == "ValueError"


def test_handle_recipe_run_job_executes_rag_answer_quality_fixed_mode_with_run_level_contexts(
    tmp_path,
    monkeypatch,
) -> None:
    db, service, user_id = _service(tmp_path)
    record = service.create_run(
        "rag_answer_quality",
        dataset=_rag_answer_quality_dataset_without_contexts(),
        run_config={
            **_rag_answer_quality_run_config(),
            "inline_contexts": [
                {
                    "source": "knowledge_base",
                    "text": "Paris is the capital and most populous city of France.",
                }
            ],
        },
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker
    import tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality_execution as execution

    def _fake_analyze(
        provider: str,
        prompt: str,
        user_prompt: str,
        *,
        api_key=None,
        system_message=None,
        temp=None,
        model_override=None,
        llm_surface=None,
    ) -> str:
        assert llm_surface == "evaluations"  # the candidate's output is generation, not a judge
        del prompt, user_prompt, api_key, system_message, temp
        if provider == "openai":
            assert model_override == "gpt-4.1-mini"
            return "Paris is the capital of France. [1]"
        assert provider == "ollama"
        assert model_override == "llama3.1:8b"
        return "It appears to be Paris, based on the context."

    def _fake_run_geval(**kwargs):
        del kwargs
        return {
            "metrics": {
                "consistency": 4.9,
                "relevance": 4.8,
                "coherence": 4.7,
                "fluency": 4.6,
            }
        }

    monkeypatch.setattr(execution, "analyze", _fake_analyze)
    monkeypatch.setattr(execution, "run_geval", _fake_run_geval)

    result = worker.handle_recipe_run_job(
        {
            "id": "job-rag-answer-quality-fixed-run-level-contexts",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user_id,
            ),
        },
        db=db,
        user_id=user_id,
    )

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert refreshed.metadata["candidate_results"][0]["sample_results"][0]["retrieved_contexts"] == [
        {
            "source": "knowledge_base",
            "text": "Paris is the capital and most populous city of France.",
        }
    ]


def test_retrieval_judgment_preserves_chunk_labels_for_scoring() -> None:
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _extract_doc_identity
    from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_judgments import RetrievalJudgments

    judgments = RetrievalJudgments({"relevant_chunk_ids": [{"id": "chunk-1", "grade": 2}]})
    hit = judgments.grade_hit(_extract_doc_identity({"id": "chunk-1", "metadata": {"chunk_id": "chunk-1"}}))
    assert hit["grade"] == 2  # nosec B101


def test_extract_ranked_documents_prefers_pipeline_snapshots_when_present() -> None:
    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    first_pass_docs, reranked_docs = worker._extract_ranked_documents(
        {
            "documents": [{"id": "fallback-doc"}],
            "metadata": {
                "pre_rerank_documents": [{"id": "pre-doc"}],
                "reranked_documents": [{"id": "post-doc"}],
            },
        }
    )

    assert [doc["id"] for doc in first_pass_docs] == ["pre-doc"]
    assert [doc["id"] for doc in reranked_docs] == ["post-doc"]


def test_handle_recipe_run_job_marks_run_failed_when_report_building_errors(tmp_path) -> None:
    db, service, user_id = _service(tmp_path)
    record = service.create_run(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )

    class _BrokenService:
        def get_run(self, run_id: str):
            assert run_id == record.run_id
            return service.get_run(run_id)

        def get_report(self, run_id: str):
            assert run_id == record.run_id
            raise RuntimeError("boom")

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    def _fake_execute(*, record, db, user_id, service):
        del db, user_id, service
        return {
            "child_run_ids": [],
            "metadata": {
                "candidate_results": [
                    {
                        "candidate_id": "openai:gpt-4.1-mini",
                        "candidate_run_id": "openai:gpt-4.1-mini",
                        "provider": "openai",
                        "model": "gpt-4.1-mini",
                        "sample_results": [
                            {
                                "sample_id": "sample-0",
                                "metrics": {
                                    "consistency": 4.8,
                                    "relevance": 4.5,
                                    "coherence": 4.2,
                                    "fluency": 2.9,
                                },
                                "latency_ms": 100.0,
                            }
                        ],
                    }
                ],
                "recipe_report_inputs": {
                    "dataset_mode": record.metadata["dataset_mode"],
                    "review_sample": record.metadata["review_sample"],
                    "weights": {"grounding": 0.5, "coverage": 0.3, "usefulness": 0.2},
                    "candidate_results": [],
                },
            },
        }

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(worker, "_execute_summarization_recipe_run", _fake_execute)

    try:
        with pytest.raises(RecipeRunJobError, match="boom") as exc_info:
            handle_recipe_run_job(
                {
                    "id": "job-99",
                    "payload": build_recipe_run_job_payload(
                        run_id=record.run_id,
                        recipe_id=record.recipe_id,
                        owner_user_id=user_id,
                    ),
                },
                db=db,
                user_id=user_id,
                service=_BrokenService(),
            )
        assert exc_info.value.retryable is False
    finally:
        monkeypatch.undo()

    refreshed = db.get_recipe_run(record.run_id)
    assert refreshed is not None
    assert refreshed.status is RunStatus.FAILED
    assert refreshed.metadata["jobs"]["worker_state"] == "failed"
    assert refreshed.metadata["jobs"]["error"] == "recipe_run_failed"
    assert refreshed.metadata["jobs"]["error_type"] == "RuntimeError"


def test_handle_recipe_run_job_marks_retryable_failures_pending(tmp_path) -> None:
    db, service, user_id = _service(tmp_path)
    record = service.create_run(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    def _fake_execute(*, record, db, user_id, service):
        del record, db, user_id, service
        raise TimeoutError("temporary upstream timeout")

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(worker, "_execute_summarization_recipe_run", _fake_execute)

    try:
        with pytest.raises(RecipeRunJobError, match="temporary upstream timeout") as exc_info:
            handle_recipe_run_job(
                {
                    "id": "job-100",
                    "payload": build_recipe_run_job_payload(
                        run_id=record.run_id,
                        recipe_id=record.recipe_id,
                        owner_user_id=user_id,
                    ),
                },
                db=db,
                user_id=user_id,
                service=service,
            )
        assert exc_info.value.retryable is True
    finally:
        monkeypatch.undo()

    refreshed = db.get_recipe_run(record.run_id)
    assert refreshed is not None
    assert refreshed.status is RunStatus.PENDING
    assert refreshed.metadata["jobs"]["worker_state"] == "retrying"
    assert refreshed.metadata["jobs"]["error"] == "recipe_run_retrying"
    assert refreshed.metadata["jobs"]["retryable"] is True


def test_handle_recipe_run_job_executes_summarization_recipe_and_persists_artifacts(
    tmp_path,
    monkeypatch,
) -> None:
    db, service, user_id = _service(tmp_path)
    dataset = [
        {
            "input": "OpenAI released a smaller model for fast summarization workloads.",
            "expected": "OpenAI released a small model for summarization.",
            "metadata": {"sample_id": "news-1"},
        },
        {
            "input": "Local models remain attractive for private deployments with lower direct cost.",
            "expected": "Local models can be cheaper and more private.",
            "metadata": {"sample_id": "news-2"},
        },
    ]
    record = service.create_run(
        "summarization_quality",
        dataset=dataset,
        run_config={
            **_run_config(),
            "candidate_model_ids": [
                "openai:gpt-4.1-mini",
                "ollama:llama3.1:8b",
            ],
            "weights": {"grounding": 0.5, "coverage": 0.3, "usefulness": 0.2},
        },
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    def _fake_generate_summary(*, provider: str, model: str, source_text: str, run_config: dict[str, Any]) -> str:
        del run_config
        return f"{provider}:{model} summary for {source_text[:18]}"

    def _fake_score_summary(
        *,
        source_text: str,
        summary: str,
        run_config: dict[str, Any],
        reference_summary: str | None,
    ) -> dict[str, Any]:
        del source_text, run_config, reference_summary
        if summary.startswith("openai:"):
            return {
                "metrics": {
                    "consistency": 4.8,
                    "relevance": 4.5,
                    "coherence": 4.3,
                    "fluency": 2.9,
                },
                "average_score": 0.89,
                "assessment": "High quality",
            }
        return {
            "metrics": {
                "consistency": 4.1,
                "relevance": 4.0,
                "coherence": 4.0,
                "fluency": 2.8,
            },
            "average_score": 0.80,
            "assessment": "Good quality",
        }

    monkeypatch.setattr(worker, "_generate_summary_for_candidate", _fake_generate_summary)
    monkeypatch.setattr(worker, "_score_summary_with_geval", _fake_score_summary)

    result = worker.handle_recipe_run_job(
        {
            "id": "job-summary",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user_id,
            ),
        },
        db=db,
        user_id=user_id,
    )

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert refreshed.child_run_ids == []
    assert len(refreshed.metadata["candidate_results"]) == 2
    assert refreshed.metadata["candidate_results"][0]["sample_results"][0]["summary"].startswith("openai:")
    assert refreshed.metadata["recipe_report_inputs"]["weights"] == {
        "grounding": 0.5,
        "coverage": 0.3,
        "usefulness": 0.2,
    }
    assert refreshed.metadata["recipe_report"]["best_overall"]["candidate_id"] == "openai:gpt-4.1-mini"
    assert refreshed.recommendation_slots["best_overall"].candidate_run_id == "openai:gpt-4.1-mini"
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"


@pytest.mark.parametrize(
    ("fields", "field"),
    [
        ({"top_k": 0}, "top_k"),
        ({"top_k": 1001}, "top_k"),
        ({"candidates": [{"model": "local: "}]}, "model"),
    ],
)
def test_historical_embeddings_run_uses_current_worker_contract(fields, field):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _build_embeddings_abtest_config

    record = SimpleNamespace(metadata={"run_config": {**_embeddings_run_config(), **fields}})
    with pytest.raises(ValueError, match=field):
        _build_embeddings_abtest_config(record, _embeddings_dataset())


def test_handle_recipe_run_job_executes_embeddings_recipe_and_persists_child_artifacts(
    tmp_path,
    monkeypatch,
) -> None:
    db, service, user_id = _service(tmp_path)
    dataset = _embeddings_dataset()
    record = service.create_run(
        "embeddings_model_selection",
        dataset=dataset,
        run_config=_embeddings_run_config(),
    )

    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    captured: dict[str, Any] = {}

    def _fake_execute(*, record, db, user_id, service):
        del db, service
        captured["run_id"] = record.run_id
        captured["inline_dataset"] = record.metadata.get("inline_dataset")
        captured["user_id"] = user_id
        return {
            "child_run_ids": ["arm-1"],
            "metadata": {
                "abtest": {"test_id": "abtest-child-1"},
                "candidate_results": [
                    {
                        "candidate_id": "arm-1",
                        "candidate_run_id": "arm-1",
                        "model": "text-embedding-3-small",
                        "provider": "openai",
                        "query_results": [
                            {
                                "ranked_ids": ["1"],
                                "expected_ids": ["1"],
                                "latency_ms": 80.0,
                            },
                            {
                                "ranked_ids": ["2"],
                                "expected_ids": ["2"],
                                "latency_ms": 90.0,
                            },
                        ],
                    }
                ],
                "recipe_report_inputs": {
                    "dataset_mode": "labeled",
                    "review_sample": {
                        "required": False,
                        "sample_size": 0,
                        "sample_query_ids": [],
                    },
                    "candidate_results": [
                        {
                            "candidate_id": "arm-1",
                            "candidate_run_id": "arm-1",
                            "model": "text-embedding-3-small",
                            "provider": "openai",
                            "query_results": [
                                {
                                    "ranked_ids": ["1"],
                                    "expected_ids": ["1"],
                                    "latency_ms": 80.0,
                                },
                                {
                                    "ranked_ids": ["2"],
                                    "expected_ids": ["2"],
                                    "latency_ms": 90.0,
                                },
                            ],
                        }
                    ],
                },
            },
        }

    monkeypatch.setattr(
        worker,
        "_execute_embeddings_recipe_run",
        _fake_execute,
        raising=False,
    )

    result = worker.handle_recipe_run_job(
        {
            "id": "job-embeddings",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user_id,
            ),
        },
        db=db,
        user_id=user_id,
    )

    refreshed = db.get_recipe_run(record.run_id)

    assert result["status"] == "completed"
    assert captured["run_id"] == record.run_id
    assert captured["inline_dataset"] == dataset
    assert captured["user_id"] == user_id
    assert refreshed is not None
    assert refreshed.status is RunStatus.COMPLETED
    assert refreshed.child_run_ids == ["arm-1"]
    assert refreshed.metadata["abtest"]["test_id"] == "abtest-child-1"
    assert refreshed.metadata["candidate_results"]
    assert refreshed.metadata["recipe_report_inputs"]["candidate_results"]
    assert refreshed.metadata["recipe_report"]["best_overall"]["candidate_id"] == "arm-1"
    assert refreshed.metadata["jobs"]["worker_state"] == "completed"
    assert refreshed.recommendation_slots["best_overall"].candidate_run_id == "arm-1"


@pytest.mark.asyncio
async def test_start_recipe_run_jobs_worker_respects_enable_flag(monkeypatch) -> None:
    monkeypatch.delenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("EVALS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)

    task = await start_recipe_run_jobs_worker()

    assert task is None


@pytest.mark.asyncio
async def test_start_recipe_run_jobs_worker_returns_task_when_enabled(monkeypatch) -> None:
    started = asyncio.Event()
    finished = asyncio.Event()

    async def _fake_run(_stop_event: asyncio.Event | None = None):
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            finished.set()
            raise

    monkeypatch.setenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", "true")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker.run_recipe_run_jobs_worker",
        _fake_run,
    )

    task = await start_recipe_run_jobs_worker()
    assert task is not None
    await asyncio.wait_for(started.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


@pytest.mark.asyncio
async def test_run_recipe_run_jobs_worker_stops_sdk_when_stop_event_is_set(monkeypatch) -> None:
    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    stop_event = asyncio.Event()
    observed = {"stopped": False}

    class _FakeWorkerSDK:
        def __init__(self, _jm, _cfg) -> None:
            pass

        def stop(self) -> None:
            observed["stopped"] = True

        async def run(self, *, handler, job_type) -> None:
            assert job_type == RECIPE_RUN_JOB_TYPE  # nosec B101 - pytest declared recipe claim assertion.
            while not observed["stopped"]:
                await asyncio.sleep(0)

    monkeypatch.setattr(worker, "WorkerSDK", _FakeWorkerSDK)

    task = asyncio.create_task(worker.run_recipe_run_jobs_worker(stop_event))
    await asyncio.sleep(0)
    stop_event.set()
    await asyncio.wait_for(task, timeout=1)

    assert observed["stopped"] is True


@pytest.mark.asyncio
async def test_start_recipe_run_jobs_worker_forwards_caller_owned_stop_event(monkeypatch) -> None:
    import tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker as worker

    observed: dict[str, object] = {}
    stop_event = asyncio.Event()

    async def _fake_run(stop_event_arg: asyncio.Event | None = None) -> None:
        observed["stop_event"] = stop_event_arg
        await stop_event_arg.wait()

    monkeypatch.setenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", "true")
    monkeypatch.setattr(worker, "run_recipe_run_jobs_worker", _fake_run)

    task = await worker.start_recipe_run_jobs_worker(stop_event=stop_event)
    assert task is not None
    await asyncio.sleep(0)

    assert observed["stop_event"] is stop_event

    stop_event.set()
    await asyncio.wait_for(task, timeout=1)


@pytest.mark.parametrize("persistence", ["repo", "legacy"])
def test_redelivery_after_definition_creation_reuses_one_arm_and_query_set(tmp_path, monkeypatch, persistence):
    from contextlib import nullcontext

    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker

    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", persistence)
    db, service, owner = _service(tmp_path)
    seen = []

    async def interrupt_once(db, config, test_id, user_id, media, **execution):
        seen.append(test_id)
        if len(seen) == 1:
            raise TimeoutError("interrupted before publishing recipe artifacts")

    monkeypatch.setattr(worker, "run_abtest_full", interrupt_once)
    monkeypatch.setattr(worker, "managed_media_database", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(worker, "get_content_backend_instance", lambda: None)
    for first_recipe in (True, False):
        record = service.create_run(
            "embeddings_model_selection", dataset=_embeddings_dataset(), run_config=_embeddings_run_config(),
            force_rerun=not first_recipe,
        )
        job = {"id": record.run_id, "payload": build_recipe_run_job_payload(
            run_id=record.run_id, recipe_id=record.recipe_id, owner_user_id=owner,
        )}
        if first_recipe:
            with pytest.raises(worker.RecipeRunJobError, match="interrupted"):
                worker.handle_recipe_run_job(job, db=db, user_id=owner)
            assert "abtest" not in db.get_recipe_run(record.run_id).metadata  # nosec B101
            # A late redelivery may follow generic API idempotency-key expiry.
            with db.get_connection() as conn:
                conn.execute("UPDATE idempotency_keys SET created_at = '2000-01-01'")
                conn.commit()
            db.cleanup_idempotency_keys()
        outcome = worker.handle_recipe_run_job(job, db=db, user_id=owner)
        assert outcome["status"] == "completed"  # nosec B101
        saved = db.get_recipe_run(record.run_id)
        assert saved.metadata["abtest"]["test_id"] == seen[-1]  # nosec B101
        assert len(saved.child_run_ids) == len(db.get_abtest_arms(seen[-1])) == 2  # nosec B101
        assert len(db.get_abtest_queries(seen[-1])) == 2  # nosec B101
    assert seen[0] == seen[1] != seen[2]  # nosec B101


def test_retrieval_tuning_scores_the_validated_judgments_at_each_stage(tmp_path, monkeypatch):
    """Real run admission, Jobs execution, durable readback, and report aggregation."""
    from math import log2
    from statistics import mean

    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker

    db, service, user = _service(tmp_path)
    config = _rag_run_config()
    config["corpus_scope"].pop("media_ids")
    config["corpus_scope"].pop("note_ids")
    config["candidates"] = [config["candidates"][0]]
    config["candidates"][0]["retrieval_config"].update(
        top_k=2, enable_reranking=True, rerank_top_k=2, reranking_strategy="flashrank"
    )
    m = {"id": "c1", "source": "media_db", "metadata": {"media_id": 10, "start": 2, "end": 4}}
    m2 = {"id": "c2", "source": "media_db", "metadata": {"media_id": 20}}
    note = {"id": "cn", "source": "notes", "metadata": {"note_id": "n1", "start": 2, "end": 4}}
    two = {"relevant_media_ids": [{"id": 10, "grade": 3}, {"id": 20, "grade": 3}, 10]}
    partial = 1 / (1 + 1 / log2(3))
    cases = [
        # name, labels, raw first pass, reranked, reference recall/nDCG
        ("duplicate", two, [m, {**m, "id": "another-chunk"}, m2], [m, m, m2], 0.5, partial),
        ("partial", two, [m], [m], 0.5, partial),
        ("both", two, [m2, m], [m, m2], 1, 1),
        ("empty", two, [], [], 0, 0),
        ("empty-reranked", two, [m2, m], [], 1, 0),
        ("empty-first", two, [], [m], 0, partial),
        (
            "miss-higher",
            {"relevant_media_ids": [10, {"record_id": 20, "grade": 3}]},
            [m],
            [m],
            0.5,
            1 / (7 + 1 / log2(3)),
        ),
        ("default-chunk", {"relevant_chunk_ids": [{"id": "c1"}]}, [m], [m], 1, 1),
        ("note", {"relevant_note_ids": [{"record_id": "n1", "grade": 2}]}, [note], [note], 1, 1),
        ("span", {"relevant_spans": [{"source": "media_db", "record_id": 10, "start": 0, "end": 3}]}, [m], [m], 1, 1),
        ("negative", {"relevant_note_ids": [{"id": "n1", "grade": 0}]}, [note], [note], 0, 0),
    ]
    rankings = {name: (first, second) for name, _, first, second, _, _ in cases}
    dataset = [{"query": name, "sample_id": name, "targets": targets} for name, targets, *_ in cases]

    async def retrieve(*, request, user_id):
        first, second = rankings[request.query]
        return {"documents": second, "metadata": {"pre_rerank_documents": first, "reranked_documents": second}}

    monkeypatch.setattr(worker, "_run_unified_rag_request", retrieve)
    record = service.create_run("rag_retrieval_tuning", dataset=dataset, run_config=config)
    handle_recipe_run_job(
        {
            "id": "fixture",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=user,
            ),
        },
        db=db,
        user_id=user,
    )
    reopened = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    current = reopened.get_recipe_run(record.run_id)
    result = current.metadata["candidate_results"][0]
    for q, (_, _, _, _, recall, ndcg) in zip(result["query_results"], cases, strict=True):
        assert q["metrics"]["pre_rerank_recall_at_k"] == pytest.approx(recall), q["query_id"]  # nosec B101
        assert q["metrics"]["post_rerank_ndcg_at_k"] == pytest.approx(ndcg), q["query_id"]  # nosec B101
    best = current.metadata["recipe_report"]["best_overall"]
    assert best["metrics"]["pre_rerank_recall_at_k"] == pytest.approx(mean(x[4] for x in cases))  # nosec B101
    assert best["metrics"]["post_rerank_ndcg_at_k"] == pytest.approx(mean(x[5] for x in cases))  # nosec B101
    assert best["metrics_version"] == result["metrics_version"] == 2  # nosec B101
    assert record.recipe_version == "2"  # nosec B101
    query = result["query_results"][0]
    assert len(query["judgments"]) == 2 and query["first_pass_hits"][0]["target_indices"] == [0]  # nosec B101


def test_retrieval_judgments_follow_native_media_and_note_document_identity():
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _extract_doc_identity
    from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_judgments import RetrievalJudgments

    targets = RetrievalJudgments(
        {
            "relevant_media_ids": [12],
            "relevant_note_ids": [{"record_id": "12", "grade": 2}],
            "relevant_spans": [
                {"source": "media_db", "record_id": 12, "start": 0, "end": 4},
                {"source": "notes", "record_id": "12", "start": 0, "end": 4, "grade": 3},
            ],
        }
    )
    # FTS media results identify the record through source_id; indexed chunk offsets are start_char/end_char.
    for source, doc_id, expected in (("media_db", "12", [0, 2]), ("notes", "note_12", [1, 3])):
        native = {"id": doc_id, "source": source, "metadata": {"source_id": "12", "start_char": 2, "end_char": 5}}
        hit = targets.grade_hit(_extract_doc_identity(native))
        assert hit["target_indices"] == expected  # nosec B101


def test_unambiguous_typed_hit_matches_only_its_source_span():
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _extract_doc_identity
    from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_judgments import RetrievalJudgments

    spans = [
        {"source": source, "record_id": "5", "start": 0, "end": 8, "grade": grade}
        for source, grade in (("media_db", 2), ("notes", 3))
    ]
    judgments = RetrievalJudgments({"relevant_spans": spans})
    actual = judgments.grade_hit(_extract_doc_identity({"media_id": 5, "start": 0, "end": 5}))
    ambiguous = judgments.grade_hit(_extract_doc_identity({"record_id": 5, "start": 0, "end": 5}))
    assert (actual["grade"], ambiguous["grade"]) == (2, 0)  # nosec B101


@pytest.mark.parametrize(("strategy", "observed_k"), [("none", None), ("flashrank", 2)])
def test_final_metrics_use_the_observed_retrieval_cutoff(tmp_path, monkeypatch, strategy, observed_k):
    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker

    db, service, user = _service(tmp_path)
    config = _rag_run_config()
    config["corpus_scope"]["media_ids"] = [10, 20]
    config["candidates"][0]["retrieval_config"].update(
        top_k=2, enable_reranking=True, rerank_top_k=1, reranking_strategy=strategy,
    )
    dataset = [{"query": "catalog", "targets": {"relevant_media_ids": [10, 20]}}]
    run = service.create_run("rag_retrieval_tuning", dataset=dataset, run_config=config)
    docs = [{"media_id": 10}, {"media_id": 20}]

    async def retrieve(*, request, user_id):
        ranking = {"pre_rerank_documents": docs, "reranked_documents": docs}
        if observed_k is not None:
            ranking["final_k"] = observed_k
        return {"metadata": ranking}

    monkeypatch.setattr(worker, "_run_unified_rag_request", retrieve)
    handle_recipe_run_job(
        {"id": 18, "owner_user_id": user, "payload": build_recipe_run_job_payload(
            run_id=run.run_id, recipe_id=run.recipe_id, owner_user_id=user,
        )}, db=db, service=service,
    )
    query = db.get_recipe_run(run.run_id).metadata["candidate_results"][0]["query_results"][0]
    assert query["rerank_k"] == query["metrics"]["post_rerank_hit_count"] == 2  # nosec B101
