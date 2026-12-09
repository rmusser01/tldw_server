"""Exercise the actual Jobs adapter and pipeline with a small offline retrieval backend."""

import contextlib
from math import log2
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as live
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.pipeline import rerank as rerank_stage
from tldw_Server_API.app.core.RAG.rag_service.types import Document
from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import _rag_run_config
from tldw_Server_API.tests.helpers.run_config_spy import spy_from_kwargs


def _spy_stage_rankings(monkeypatch):
    captured = []
    real_capture = worker.capture_evaluation_stage_rankings

    @contextlib.contextmanager
    def spy():
        with real_capture() as rankings:
            captured.append(rankings)
            yield rankings

    monkeypatch.setattr(worker, "capture_evaluation_stage_rankings", spy)
    return captured


def _setup(tmp_path, monkeypatch, owner, *, rerank, strategy=None):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    db = EvaluationsDatabase(str(tmp_path / "eval.db"))
    service = RecipeRunsService(db=db, user_id=owner)
    cfg = _rag_run_config()
    cfg["corpus_scope"] = {"sources": ["media_db"], "indexing_fixed": True}
    cfg["candidates"][0]["retrieval_config"].update(
        search_mode="fts",
        top_k=2,
        enable_reranking=rerank,
        rerank_top_k=1,
        reranking_strategy=strategy or ("flashrank" if rerank else "none"),
    )
    record = service.create_run(
        "rag_retrieval_tuning",
        dataset=[
            {
                "query": "catalog",
                "targets": {"relevant_media_ids": [{"id": 20, "grade": 3}]},
            }
        ],
        run_config=cfg,
    )
    job = {
        "id": 17,
        "owner_user_id": owner,
        "payload": build_recipe_run_job_payload(
            run_id=record.run_id,
            recipe_id=record.recipe_id,
            owner_user_id=owner,
        ),
    }
    return db, service, job


@pytest.mark.parametrize(
    ("owner", "rerank", "keep", "strategy"),
    [
        ("41", True, True, "flashrank"),
        ("42", False, True, "none"),
        ("43", True, False, "flashrank"),
        ("50", True, True, "none"),
    ],
)
def test_live_tuning_persists_actual_bounded_rankings(tmp_path, monkeypatch, owner, rerank, keep, strategy):
    db, service, job = _setup(tmp_path, monkeypatch, owner, rerank=rerank, strategy=strategy)
    calls = []
    pipeline_options = spy_from_kwargs(monkeypatch)
    stage_captures = _spy_stage_rankings(monkeypatch)

    class Corpus:
        def __init__(self, db_paths, *, user_id, **kwargs):
            self.scope = (user_id, Path(db_paths["media_db"]), Path(db_paths["notes_db"]))
            self.retrievers = {}

        async def retrieve(self, query, **kwargs):
            calls.append((self.scope, query, kwargs["top_k"]))
            return [
                Document(
                    id=f"chunk-{i}",
                    content="private document body",
                    metadata={
                        "media_id": i,
                        "title": "private title",
                        "path": "private path",
                    },
                    score=0.9,
                    start_char=0,
                    end_char=7,
                )
                for i in (10, 20)
            ]

    class Scorer:
        async def rerank(self, query, docs):
            return list(reversed(docs)) if keep else []

    monkeypatch.setattr(up, "MultiDatabaseRetriever", Corpus)
    monkeypatch.setattr(up, "create_reranker", lambda *a, **kw: Scorer())
    result = worker.handle_recipe_run_job(job, db=db, service=service)
    reopened = EvaluationsDatabase(str(tmp_path / "eval.db")).get_recipe_run(job["payload"]["run_id"])
    candidate = reopened.metadata["candidate_results"][0]
    query = candidate["query_results"][0]
    first, final = query["first_pass_hits"], query["reranked_hits"]
    assert result["status"] == "completed"  # nosec B101
    assert pipeline_options["enable_generation"] is False and pipeline_options["enable_streaming"] is False  # nosec B101
    assert pipeline_options["debug_mode"] is False and pipeline_options["enable_reranking"] is rerank  # nosec B101
    assert pipeline_options["user_id"] == owner  # nosec B101
    assert len(calls) == 1 and calls[0][1:] == ("catalog", 2)  # nosec B101
    actual_owner, media, notes = calls[0][0]
    assert actual_owner == owner and media.parent.name == notes.parent.name == owner  # nosec B101
    assert [h["chunk_id"] for h in first] == ["chunk-10", "chunk-20"]  # nosec B101
    expected = (["chunk-20"] if keep else []) if rerank and strategy != "none" else ["chunk-10", "chunk-20"]
    assert [h["chunk_id"] for h in final] == expected  # nosec B101
    assert [h["grade"] for h in first] == [0, 3]  # nosec B101
    assert query["metrics"]["post_rerank_hit_count"] == len(expected)  # nosec B101
    expected_ndcg = (1 if keep else 0) if rerank and strategy != "none" else 1 / log2(3)
    assert query["metrics"]["post_rerank_ndcg_at_k"] == pytest.approx(expected_ndcg, abs=1e-6)  # nosec B101
    assert "evaluation_stage_rankings" not in pipeline_options  # nosec B101
    assert len(stage_captures) == 1  # nosec B101
    assert "private" not in str(stage_captures[0])  # nosec B101
    assert rerank_stage.get_evaluation_stage_rankings() is None  # nosec B101
    assert "private" not in str(first + final)  # nosec B101
    assert first[0]["start"] == 0 and first[0]["end"] == 7  # nosec B101


def test_missing_stage_trace_is_recorded_as_job_failure(tmp_path, monkeypatch):
    db, service, job = _setup(tmp_path, monkeypatch, "44", rerank=True)

    async def early_return(*args, **kwargs):
        return {"documents": [{"id": "only-final"}]}

    monkeypatch.setattr(live, "run_rag_pipeline", early_return)
    with pytest.raises(worker.RecipeRunJobError) as error:
        worker.handle_recipe_run_job(job, db=db, service=service)
    assert "stage" in str(error.value.__cause__).lower()  # nosec B101
    record = db.get_recipe_run(job["payload"]["run_id"])
    assert record.metadata["jobs"]["worker_state"] == "failed"  # nosec B101
    assert record.metadata["jobs"]["error_type"] == "RetrievalStageRankingsUnavailable"  # nosec B101


@pytest.mark.parametrize("populated", [False, True])
def test_live_tuning_reads_real_owner_media_and_preserves_an_empty_corpus(tmp_path, monkeypatch, populated):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database

    owner = "45"
    db, service, job = _setup(tmp_path, monkeypatch, owner, rerank=False)
    with managed_media_database("pytest", db_path=get_user_media_db_path(owner)) as media:
        if populated:
            media_id, _, _ = media.add_media_with_keywords(
                title="catalog", media_type="text", content="catalog", keywords=[]
            )
    worker.handle_recipe_run_job(job, db=db, service=service)
    result = db.get_recipe_run(job["payload"]["run_id"]).metadata["candidate_results"][0]["query_results"][0]
    ids = [str(media_id)] if populated else []
    assert [hit["media_id"] for hit in result["first_pass_hits"]] == ids  # nosec B101
    assert [hit["media_id"] for hit in result["reranked_hits"]] == ids  # nosec B101


def test_no_reranker_preserves_real_final_evidence_selection(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database

    db, service, job = _setup(tmp_path, monkeypatch, "46", rerank=False)
    with managed_media_database("pytest", db_path=get_user_media_db_path("46")) as media:
        media.add_media_with_keywords(title="catalog", media_type="text", content="catalog", keywords=[])

    finish_answer = up._post_processing.finish_answer

    async def select_no_evidence(config, state):
        await finish_answer(config, state)
        state.result.documents = []

    monkeypatch.setattr(up._post_processing, "finish_answer", select_no_evidence)
    worker.handle_recipe_run_job(job, db=db, service=service)
    query = db.get_recipe_run(job["payload"]["run_id"]).metadata["candidate_results"][0]["query_results"][0]
    assert len(query["first_pass_hits"]) == 1 and query["reranked_hits"] == []  # nosec B101


def test_live_tuning_rejects_a_payload_owner_disagreeing_with_job_row(tmp_path, monkeypatch):
    db, service, job = _setup(tmp_path, monkeypatch, "47", rerank=False)
    job["payload"]["owner_user_id"] = "48"
    with pytest.raises(worker.RecipeRunJobError, match="recipe_job_owner_mismatch"):
        worker.handle_recipe_run_job(job, db=db, service=service)
    assert db.get_recipe_run(job["payload"]["run_id"]).status.value == "pending"  # nosec B101


def test_backend_error_reaches_normal_jobs_failure_without_scoring(tmp_path, monkeypatch):
    db, service, job = _setup(tmp_path, monkeypatch, "49", rerank=False)

    class BrokenCorpus:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, **kwargs):
            raise RuntimeError("fixture retrieval failure")

    monkeypatch.setattr(up, "MultiDatabaseRetriever", BrokenCorpus)
    with pytest.raises(worker.RecipeRunJobError, match="pipeline error"):
        worker.handle_recipe_run_job(job, db=db, service=service)
    record = db.get_recipe_run(job["payload"]["run_id"])
    assert record.status.value == "failed"  # nosec B101
    assert "candidate_results" not in record.metadata  # nosec B101


def test_unavailable_reranker_does_not_publish_a_truncated_fallback(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database

    db, service, job = _setup(tmp_path, monkeypatch, "51", rerank=True)
    with managed_media_database("pytest", db_path=get_user_media_db_path("51")) as media:
        for title in ("North", "South"):
            media.add_media_with_keywords(title=title, media_type="text", content="catalog " + title, keywords=[])
    stage_captures = _spy_stage_rankings(monkeypatch)
    monkeypatch.setattr(up, "create_reranker", None)
    with pytest.raises(worker.RecipeRunJobError, match="pipeline error"):
        worker.handle_recipe_run_job(job, db=db, service=service)
    assert len(stage_captures) == 1  # nosec B101
    capture = stage_captures[0]
    assert capture["final_k"] == len(capture["reranked_documents"]) == 2  # nosec B101
    assert capture["pre_rerank_documents"] == capture["reranked_documents"]  # nosec B101
    assert rerank_stage.get_evaluation_stage_rankings() is None  # nosec B101
    assert db.get_recipe_run(job["payload"]["run_id"]).metadata["jobs"]["worker_state"] == "failed"  # nosec B101
