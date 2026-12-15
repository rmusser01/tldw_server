"""Evidence and latency contracts across the SQLite recipe worker and reports."""

import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload
from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import _inline_dataset, _run_config, _service


def _job(db, service, record, owner):
    return worker.handle_recipe_run_job(
        {
            "id": "evidence-job",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=record.recipe_id,
                owner_user_id=owner,
            ),
        },
        db=db,
        user_id=owner,
        service=service,
    )


def _raw_metadata(db, run_id):
    with db.get_connection() as conn:
        return conn.execute("SELECT metadata_json FROM evaluation_recipe_runs WHERE run_id = ?", (run_id,)).fetchone()[
            0
        ]


def test_summary_generation_latency_controls_ranking_and_keeps_total(tmp_path, monkeypatch):
    db, service, owner = _service(tmp_path)
    config = {**_run_config(), "candidate_model_ids": ["openai:fast", "openai:slow"]}
    dataset = _inline_dataset()
    record = service.create_run("summarization_quality", dataset=dataset, run_config=config)
    clock = 0.0

    def generate(*, model, **kwargs):
        nonlocal clock
        clock += {"fast": 0.1, "slow": 0.5}[model]
        return f"answer-{model}"

    def judge(*, summary, **kwargs):
        nonlocal clock
        clock += {"answer-fast": 2.0, "answer-slow": 0.05}[summary]
        return {"metrics": {"consistency": 4.0, "relevance": 4.0, "coherence": 4.0, "fluency": 4.0}}

    monkeypatch.setattr(worker, "_generate_summary_for_candidate", generate)
    monkeypatch.setattr(worker, "_score_summary_with_geval", judge)
    monkeypatch.setattr(worker, "time", SimpleNamespace(perf_counter=lambda: clock))
    assert _job(db, service, record, owner)["status"] == "completed"
    metadata = json.loads(_raw_metadata(db, record.run_id))
    samples = [candidate["sample_results"][0] for candidate in metadata["candidate_results"]]
    assert [s["latency_ms"] for s in samples] == pytest.approx([100, 500])
    assert [s["total_latency_ms"] for s in samples] == pytest.approx([2100, 550])
    report = service.get_report(record.run_id)
    assert report.recommendation_slots["best_overall"].candidate_run_id == "openai:fast"
    assert service.create_run("summarization_quality", dataset=dataset, run_config=config).run_id == record.run_id


@pytest.mark.parametrize("layout", ["both", "nested", "canonical"])
def test_retry_reuses_durable_rag_evidence_and_report_context(tmp_path, monkeypatch, layout):
    from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import (
        _rag_answer_quality_dataset,
        _rag_answer_quality_run_config,
    )

    db, service, owner = _service(tmp_path)
    record = service.create_run(
        "rag_answer_quality", dataset=_rag_answer_quality_dataset(), run_config=_rag_answer_quality_run_config()
    )
    marker = "long-result-" + "x" * 4096
    candidates = [
        {
            "candidate_id": "arm-frozen",
            "model": "fixture",
            "sample_count": 1,
            "candidate_run_id": "arm-frozen",
            "metrics": {"grounding": 1.0, "answer_relevance": 1.0, "format_style": 1.0, "abstention_behavior": 1.0},
            "sample_results": [
                {
                    "judgment_status": "ok",
                    "reference_comparison": {"status": "ok", "metrics": {"consistency": 4}},
                    "metrics": {"consistency": 4},
                    "rubric": {"grounding": 1, "answer_relevance": 1, "format_style": 1, "abstention_behavior": 1},
                }
            ],
            "proof": marker,
        }
    ]
    review = {"required": True, "sample_size": 1, "sample_ids": ["s-frozen"]}
    arguments = {
        "dataset_mode": "labeled",
        "review_sample": review,
        "evaluation_mode": "live_end_to_end",
        "retrieval_preset_hash": "preset-frozen",
    }
    metadata = {**record.metadata, "recipe_report_inputs": arguments}
    if layout in {"both", "nested"}:
        arguments["candidate_results"] = candidates
    if layout in {"both", "canonical"}:
        metadata["candidate_results"] = candidates
    # Insert the historical JSON verbatim, bypassing normalization on current writes.
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE evaluation_recipe_runs SET metadata_json = ? WHERE run_id = ?",
            (json.dumps(metadata), record.run_id),
        )
        conn.commit()

    # A retry with durable sample evidence must never regenerate it.
    def unexpected(**kwargs):
        pytest.fail("retry repeated provider work")

    monkeypatch.setattr(worker, "execute_rag_answer_quality_recipe_run", unexpected)
    assert _job(db, service, record, owner)["status"] == "completed"
    raw = _raw_metadata(db, record.run_id)
    assert raw.count(marker) == 1
    stored = json.loads(raw)
    assert "candidate_results" not in stored["recipe_report_inputs"]
    assert stored["candidate_results"] == candidates
    report = service.get_report(record.run_id)
    built = report.run.metadata["recipe_report"]
    assert built["review_sample"] == review
    assert built["retrieval_preset_hash"] == "preset-frozen"
    assert built["evaluation_mode"] == "live_end_to_end"
    assert built["best_overall"]["candidate_id"] == "arm-frozen"
    assert report.run.metadata["recipe_report_inputs"]["candidate_results"] == candidates


@pytest.mark.parametrize(
    "recipe_id",
    [
        "embeddings_model_selection",
        "summarization_quality",
        "rag_retrieval_tuning",
        "rag_answer_quality",
        "persona_dialogue_tree_robustness",
    ],
)
def test_each_registered_executor_persists_one_copy_and_reuses_its_report(tmp_path, monkeypatch, recipe_id):
    from contextlib import nullcontext

    from tldw_Server_API.app.core.Evaluations.embeddings_abtest_service import abtest_result_prefix
    from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as answer
    from tldw_Server_API.tests.Evaluations import test_persona_dialogue_tree_recipe_jobs_worker as persona
    from tldw_Server_API.tests.Evaluations import test_recipe_runs_jobs_worker as fixtures

    cases = {
        "embeddings_model_selection": (fixtures._embeddings_dataset, fixtures._embeddings_run_config),
        "summarization_quality": (fixtures._inline_dataset, fixtures._run_config),
        "rag_retrieval_tuning": (fixtures._rag_dataset, fixtures._rag_run_config),
        "rag_answer_quality": (fixtures._rag_answer_quality_dataset, fixtures._rag_answer_quality_run_config),
        "persona_dialogue_tree_robustness": (persona._scenario_dataset, persona._run_config),
    }
    dataset_factory, config_factory = cases[recipe_id]
    dataset, config = dataset_factory(), config_factory()
    db, service, owner = _service(tmp_path)
    record = service.create_run(recipe_id, dataset=dataset, run_config=config)

    async def fake_abtest(db, config, test_id, owner, media_db, *, execution_id):
        assert execution_id == f"recipe:{record.run_id}"
        prefix = abtest_result_prefix(execution_id)
        assert db.set_abtest_status(test_id, "running", score_run=prefix, admit_run=True)
        for arm in db.get_abtest_arms(test_id):
            for query in db.get_abtest_queries(test_id):
                arm_id, query_id = arm["arm_id"], query["query_id"]
                db.insert_abtest_result(
                    test_id, arm_id, query_id, ["1"], latency_ms=9, result_id=f"{prefix}{arm_id}:{query_id}",
                )
        assert db.set_abtest_status(test_id, "completed", score_run=prefix, stats_json={"score_run": prefix})

    async def fake_retrieve(**kwargs):
        documents = [{"id": "1", "text": "retrieved"}]
        return {
            "documents": documents,
            "metadata": {"pre_rerank_documents": documents, "reranked_documents": documents},
        }

    metrics = {"consistency": 4.0, "relevance": 4.0, "coherence": 4.0, "fluency": 4.0}
    monkeypatch.setattr(worker, "run_abtest_full", fake_abtest)
    monkeypatch.setattr(worker, "managed_media_database", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(worker, "_run_unified_rag_request", fake_retrieve)
    monkeypatch.setattr(worker, "_generate_summary_for_candidate", lambda **kwargs: "summary")
    monkeypatch.setattr(worker, "_score_summary_with_geval", lambda **kwargs: {"metrics": metrics})
    monkeypatch.setattr(answer, "analyze", lambda *args, **kwargs: "Paris [1]")
    monkeypatch.setattr(answer, "run_geval", lambda **kwargs: {"metrics": metrics})
    marker = f"{recipe_id}-evidence-" + "X" * 4096
    # Put a distinctive payload in the actual executor's evidence before persistence.
    execute = worker._execute_recipe_run

    def marked_execution(**kwargs):
        artifacts = execute(**kwargs)
        metadata = artifacts["metadata"]
        if recipe_id == "persona_dialogue_tree_robustness":
            metadata["robustness_results"][0]["cases"][0]["evidence"] = marker
            metadata["trace_artifacts"][0]["evidence"] = "trace-" + "Y" * 4096
        else:
            result = metadata["candidate_results"][0]
            samples = result.get("sample_results") or result["query_results"]
            samples[0]["evidence"] = marker
        return artifacts

    monkeypatch.setattr(worker, "_execute_recipe_run", marked_execution)
    assert _job(db, service, record, owner)["status"] == "completed"
    raw = _raw_metadata(db, record.run_id)
    assert raw.count(marker) == 1
    persisted = json.loads(raw)
    assert not {"candidate_results", "target_results", "trace_artifacts"} & persisted["recipe_report_inputs"].keys()
    public = service.get_run(record.run_id).metadata
    if recipe_id == "persona_dialogue_tree_robustness":
        assert raw.count("trace-" + "Y" * 4096) == 1
        assert public["recipe_report"]["target_results"][0]["cases"][0]["evidence"] == marker
    else:
        assert public["recipe_report_inputs"]["candidate_results"] == public["candidate_results"]
    report = service.get_report(record.run_id)
    assert _job(db, service, record, owner)["reused"]
    reused = service.create_run(recipe_id, dataset=dataset, run_config=config)
    assert reused.run_id == record.run_id
    assert service.get_report(reused.run_id) == report


@pytest.mark.parametrize("size", [1024, 16384, 65536])
def test_raw_storage_size_removes_the_repeated_evidence_term(tmp_path, size):
    db, service, owner = _service(tmp_path)
    record = service.create_run("summarization_quality", dataset=_inline_dataset(), run_config=_run_config())
    sizes = []
    for length in (0, size):
        evidence = [{"candidate_id": "arm", "sample_results": [{"summary": "Z" * length}]}]
        metadata = {
            "candidate_results": evidence,
            "recipe_report_inputs": {"candidate_results": evidence, "weights": {}},
        }
        db.update_recipe_run(record.run_id, metadata=metadata)
        raw = _raw_metadata(db, record.run_id)
        sizes.append((len(json.dumps(metadata, sort_keys=True).encode()), len(raw.encode())))
    old_empty, stored_empty = sizes[0]
    old_full, stored_full = sizes[1]
    assert old_full - old_empty == 2 * size
    assert stored_full - stored_empty == size


def test_legacy_summary_rows_keep_the_recorded_latency_without_a_total(tmp_path):
    db, service, owner = _service(tmp_path)
    record = service.create_run("summarization_quality", dataset=_inline_dataset(), run_config=_run_config())
    sample = {"latency_ms": 2100, "metrics": {"consistency": 4, "relevance": 4, "coherence": 4, "fluency": 4}}
    candidates = [{"candidate_id": "legacy", "candidate_run_id": "legacy", "sample_results": [sample]}]
    db.update_recipe_run(record.run_id, metadata={**record.metadata, "candidate_results": candidates})
    report = service.get_report(record.run_id).run.metadata
    assert report["recipe_report"]["best_overall"]["latency_ms"] == 2100
    assert "total_latency_ms" not in report["candidate_results"][0]["sample_results"][0]


def test_differing_legacy_evidence_keeps_each_public_value(tmp_path):
    db, service, owner = _service(tmp_path)
    data = {
        "candidate_results": [{"candidate_id": "historical-top"}],
        "recipe_report_inputs": {"candidate_results": [{"candidate_id": "historical-report"}]},
        "robustness_results": [{"target_id": "historical-target"}],
        "recipe_report": {"summary": {}},
    }
    run_id = db.create_recipe_run(recipe_id="sample", recipe_version="1", dataset_content_hash="hash", metadata=data)
    assert json.loads(_raw_metadata(db, run_id)) == data
    assert service.get_run(run_id).metadata == data
    custom = {**data, "_recipe_shared_lists_v1": {"unrelated": [12]}}
    db.update_recipe_run(run_id, metadata=custom)
    assert db.get_recipe_run(run_id).metadata == custom


@pytest.mark.postgres
def test_postgres_compact_evidence_and_historical_report(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService

    backend = PostgreSQLBackend(pg_database_config)
    try:
        db = EvaluationsDatabase(None, backend=backend)
        service = RecipeRunsService(db=db, user_id="1")
        marker = "postgres-evidence-" + "X" * 4096
        evidence = [
            {
                "candidate_id": "arm",
                "sample_results": [
                    {"summary": marker, "metrics": {"consistency": 4, "relevance": 4, "coherence": 4, "fluency": 4}}
                ],
            }
        ]
        nested = {"dataset_mode": "labeled", "review_sample": {}, "candidate_results": evidence}
        metadata = {"recipe_report_inputs": nested, "candidate_results": evidence}
        run_id = db.create_recipe_run(
            recipe_id="summarization_quality", recipe_version="1", dataset_content_hash="hash", metadata=metadata
        )
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT metadata_json FROM evaluation_recipe_runs WHERE run_id = ?", (run_id,))
            raw = cursor.fetchone()["metadata_json"]
            assert json.dumps(raw).count(marker) == 1
            cursor.execute(
                "UPDATE evaluation_recipe_runs SET metadata_json = ? WHERE run_id = ?",
                (json.dumps({"recipe_report_inputs": nested}), run_id),
            )
            conn.commit()
        assert service.get_report(run_id).run.metadata["recipe_report"]["best_overall"]["candidate_id"] == "arm"
        db.update_recipe_run(run_id, metadata=service.get_run(run_id).metadata)
        assert db.get_recipe_run(run_id).metadata["recipe_report_inputs"]["candidate_results"] == evidence
    finally:
        backend.get_pool().close_all()


def test_mixed_recipe_arguments_round_trip_through_direct_and_public_readers(tmp_path):
    db, service, _ = _service(tmp_path)
    candidates = [{"candidate_id": "arm", "data": "cand-" + "x" * 63}]
    targets = [{"target_id": "t", "data": "target-" + "y" * 63}]
    traces = [{"unrelated": "trace-" + "z" * 63}]
    metadata = {
        "candidate_results": candidates,
        "robustness_results": targets,
        "recipe_report_inputs": {
            "candidate_results": candidates,
            "target_results": targets,
            "trace_artifacts": traces,
            "custom": "keep",
        },
        "recipe_report": {"target_results": targets, "trace_artifacts": {"$ref": "#/trace_artifacts"}},
    }
    run_id = db.create_recipe_run(
        recipe_id="custom", recipe_version="1", dataset_content_hash="hash", metadata=metadata
    )
    assert db.get_recipe_run(run_id).metadata == metadata
    assert service.get_run(run_id).metadata == metadata
    db.update_recipe_run(run_id, metadata=db.get_recipe_run(run_id).metadata)
    assert db.get_recipe_run(run_id).metadata == metadata
    raw = _raw_metadata(db, run_id)
    assert raw.count(targets[0]["data"]) == raw.count(candidates[0]["data"]) == raw.count(traces[0]["unrelated"]) == 1


@pytest.mark.parametrize(("top", "nested"), [(True, 1), (1, 1.0), (-0.0, 0.0)])
def test_python_equal_but_distinct_json_values_remain_distinct(tmp_path, top, nested):
    db, service, _ = _service(tmp_path)
    metadata = {
        "candidate_results": [{"metrics": [top]}],
        "recipe_report_inputs": {"candidate_results": [{"metrics": [nested]}]},
    }
    run_id = db.create_recipe_run(
        recipe_id="custom", recipe_version="1", dataset_content_hash="hash", metadata=metadata
    )
    for record in (db.get_recipe_run(run_id), service.get_run(run_id)):
        assert json.dumps(record.metadata, sort_keys=True) == json.dumps(metadata, sort_keys=True)
