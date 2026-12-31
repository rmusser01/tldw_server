"""Regression tests for Evaluations & Benchmarks retroactive fixes (TASK-17889)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import benchmark_api
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_benchmarks
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import benchmark_loaders, benchmark_registry, qa_recipe_runner
from tldw_Server_API.app.core.Evaluations.benchmark_recipes import CategorySampling, QARecipe
from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import DaemonCapacityError

pytestmark = pytest.mark.unit


def test_benchmark_loaders_unwraps_simple_bench_eval_data_and_streams_json_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4888: simple_bench eval_data envelope unwraps and _json_document reads bounded chunks."""
    read_sizes: list[int] = []
    payload = json.dumps({"eval_data": [{"prompt": "Q1", "answer": "A"}, {"prompt": "Q2", "answer": "B"}]}).encode()

    class RecordingReader(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            read_sizes.append(int(size if size is not None else -1))
            return super().read(size)

    from contextlib import contextmanager

    @contextmanager
    def fake_open_source(_source: str, _stop=None):
        yield RecordingReader(payload)

    monkeypatch.setattr(benchmark_loaders, "_open_source", fake_open_source)
    rows = benchmark_loaders.DatasetLoader.load_json("https://example.test/simple_bench_public.json")
    assert rows == [{"prompt": "Q1", "answer": "A"}, {"prompt": "Q2", "answer": "B"}]
    assert read_sizes and all(0 < sz <= 65536 for sz in read_sizes)


def test_qa_recipe_select_questions_limit_zero_returns_empty() -> None:
    """#4888: select_questions(..., limit=0) returns [] without consuming rows even with random_sample=True."""
    for random_sample in (False, True):
        pulled = 0

        def _gen():
            nonlocal pulled
            for row in ({"question": "Q1", "category": "a"}, {"question": "Q2", "category": "b"}):
                pulled += 1
                yield row

        recipe = QARecipe(sampling=CategorySampling(stratified=False, random_sample=random_sample))
        assert qa_recipe_runner.select_questions(_gen(), recipe, limit=0) == []
        assert pulled == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [benchmark_api, evaluations_benchmarks])
async def test_benchmark_run_maps_capacity_timeout_and_filter_miss(
    endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4888: DaemonCapacityError->503, TimeoutError->504, unmatched filter_categories->400."""
    fake_cfg = SimpleNamespace(evaluation_type="multiple_choice", dataset_source="x.json", dataset_format="json")
    fake_reg = SimpleNamespace(get=lambda _name: fake_cfg, create_evaluator=lambda _name: object())
    monkeypatch.setattr(benchmark_registry, "get_registry", lambda: fake_reg)
    monkeypatch.setattr(endpoint, "enforce_llm_quota_on_own_key", AsyncMock(return_value=None))
    user = SimpleNamespace(id=1, username="u1")
    req = endpoint.BenchmarkRunRequest(limit=2, filter_categories=["none"], save_results=False)

    monkeypatch.setattr(
        benchmark_loaders,
        "load_benchmark_dataset_async",
        AsyncMock(side_effect=DaemonCapacityError("busy")),
    )
    with pytest.raises(HTTPException) as exc_503:
        await endpoint.run_benchmark("simple_bench", req, current_user=user)
    assert exc_503.value.status_code == 503

    monkeypatch.setattr(
        benchmark_loaders,
        "load_benchmark_dataset_async",
        AsyncMock(side_effect=TimeoutError("timed out")),
    )
    with pytest.raises(HTTPException) as exc_504:
        await endpoint.run_benchmark("simple_bench", req, current_user=user)
    assert exc_504.value.status_code == 504

    monkeypatch.setattr(
        benchmark_loaders,
        "load_benchmark_dataset_async",
        AsyncMock(return_value=[]),
    )
    with pytest.raises(HTTPException) as exc_400:
        await endpoint.run_benchmark("simple_bench", req, current_user=user)
    assert exc_400.value.status_code == 400


@pytest.mark.asyncio
async def test_benchmark_samples_maps_capacity_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """#4888: get_benchmark_samples maps DaemonCapacityError->503 and TimeoutError->504."""
    fake_cfg = SimpleNamespace(evaluation_type="multiple_choice", dataset_source="x.json", dataset_format="json")
    fake_reg = SimpleNamespace(get=lambda _name: fake_cfg)
    monkeypatch.setattr(benchmark_registry, "get_registry", lambda: fake_reg)

    monkeypatch.setattr(
        benchmark_loaders,
        "load_benchmark_dataset_async",
        AsyncMock(side_effect=DaemonCapacityError("busy")),
    )
    with pytest.raises(HTTPException) as exc_503:
        await benchmark_api.get_benchmark_samples("simple_bench", limit=5)
    assert exc_503.value.status_code == 503

    monkeypatch.setattr(
        benchmark_loaders,
        "load_benchmark_dataset_async",
        AsyncMock(side_effect=TimeoutError("timed out")),
    )
    with pytest.raises(HTTPException) as exc_504:
        await benchmark_api.get_benchmark_samples("simple_bench", limit=5)
    assert exc_504.value.status_code == 504


def test_claim_reusable_abtest_arm_ignores_mutable_sharing_metadata(tmp_path: Path) -> None:
    """#4859: Concurrent borrowers claiming the same donor arm both succeed despite shared_with updates."""
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    donor_id = db.create_abtest(name="donor", config={"arms": []}, created_by="u1")
    b1_id = db.create_abtest(name="b1", config={"arms": []}, created_by="u1")
    b2_id = db.create_abtest(name="b2", config={"arms": []}, created_by="u1")
    with db._abtest_collection_transaction("u1") as conn:
        db._write_abtest_arm(
            conn,
            donor_id,
            0,
            "openai",
            "m1",
            8,
            "hash-1",
            "pipe-1",
            "col_donor_0",
            "ready",
            {"chunks": 2},
            {"corpus_hash": "c1", "collection_hash": "hash-1"},
        )
    candidate = db.get_abtest_arms(donor_id)[0]
    # Both b1 and b2 saw the same candidate snapshot before b1 claimed it and mutated shared_with.
    arm1 = db.claim_reusable_abtest_arm(
        test_id=b1_id,
        arm_index=0,
        candidate=dict(candidate),
        owner="u1",
        collection_hash="hash-1",
        pipeline_hash="pipe-1",
        dimensions=8,
        collection_exists=lambda _name: True,
        remove_collection=lambda _name: True,
    )
    arm2 = db.claim_reusable_abtest_arm(
        test_id=b2_id,
        arm_index=0,
        candidate=dict(candidate),
        owner="u1",
        collection_hash="hash-1",
        pipeline_hash="pipe-1",
        dimensions=8,
        collection_exists=lambda _name: True,
        remove_collection=lambda _name: True,
    )
    assert arm1 == f"arm_{b1_id}_0"
    assert arm2 == f"arm_{b2_id}_0"

    # Legacy donor starting with metadata_json=NULL must remain reusable after borrower 1 writes sharing keys.
    null_donor_id = db.create_abtest(name="null_donor", config={"arms": []}, created_by="u1")
    nb1_id = db.create_abtest(name="nb1", config={"arms": []}, created_by="u1")
    nb2_id = db.create_abtest(name="nb2", config={"arms": []}, created_by="u1")
    with db._abtest_collection_transaction("u1") as conn:
        db._write_abtest_arm(
            conn,
            null_donor_id,
            0,
            "openai",
            "m1",
            8,
            "hash-null",
            "pipe-null",
            "col_null_donor_0",
            "ready",
            {"chunks": 2},
            None,
        )
    null_candidate = db.get_abtest_arms(null_donor_id)[0]
    assert null_candidate["metadata_json"] is None
    assert (
        db.claim_reusable_abtest_arm(
            test_id=nb1_id,
            arm_index=0,
            candidate=dict(null_candidate),
            owner="u1",
            collection_hash="hash-null",
            pipeline_hash="pipe-null",
            dimensions=8,
            collection_exists=lambda _name: True,
            remove_collection=lambda _name: True,
        )
        == f"arm_{nb1_id}_0"
    )
    assert (
        db.claim_reusable_abtest_arm(
            test_id=nb2_id,
            arm_index=0,
            candidate=dict(null_candidate),
            owner="u1",
            collection_hash="hash-null",
            pipeline_hash="pipe-null",
            dimensions=8,
            collection_exists=lambda _name: True,
            remove_collection=lambda _name: True,
        )
        == f"arm_{nb2_id}_0"
    )


def test_preflight_abtest_score_inputs_rejects_snapshot_change_and_unreceipted_partials(tmp_path: Path) -> None:
    """#4859: preflight_abtest_score_inputs rejects changed snapshot or unreceipted partial rows before rebuild."""
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    t1 = db.create_abtest(name="t1", config={"arms": []}, created_by="u1")
    db.set_abtest_status(t1, "running", score_run="run1_", admit_run=True)
    # Fresh run passes preflight.
    assert db.preflight_abtest_score_inputs(t1, "run1_", [(f"arm_{t1}_0", "hash-1")], "u1") is True
    # Pin run1_ to hash-1.
    identity = json.dumps([(f"arm_{t1}_0", "hash-1", "8")])
    assert db.bind_abtest_score_inputs(t1, "run1_", identity, "u1") is True
    # Matching snapshot passes; changed snapshot fails immediately.
    assert db.preflight_abtest_score_inputs(t1, "run1_", [(f"arm_{t1}_0", "hash-1")], "u1") is True
    assert db.preflight_abtest_score_inputs(t1, "run1_", [(f"arm_{t1}_0", "hash-2")], "u1") is False

    # Unreceipted legacy partial result fails preflight.
    t2 = db.create_abtest(name="t2", config={"arms": []}, created_by="u1")
    db.set_abtest_status(t2, "running", score_run="run2_", admit_run=True)
    db.insert_abtest_result(
        result_id="run2_partial",
        test_id=t2,
        arm_id=f"arm_{t2}_0",
        query_id="q1",
        ranked_ids=["1"],
        scores=[1.0],
        metrics={},
        latency_ms=1.0,
    )
    assert db.preflight_abtest_score_inputs(t2, "run2_", [(f"arm_{t2}_0", "hash-1")], "u1") is False


@pytest.mark.asyncio
async def test_unified_evaluation_service_uses_is_test_context_for_completion_webhook(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#4935: unified_evaluation_service awaits completion webhook under is_test_context() even when TEST_MODE unset."""
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TESTING", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    svc = UnifiedEvaluationService(db_path=str(tmp_path / "evals.db"), enable_webhooks=True)
    send_mock = AsyncMock(return_value=None)
    svc.webhook_manager = SimpleNamespace(send_webhook=send_mock)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.ms_g_eval.run_geval",
        lambda *_a, **_kw: {"average_score": 0.9, "metrics": {}, "explanations": {}, "assessment": "ok"},
    )
    monkeypatch.setattr(svc, "_store_evaluation_result", AsyncMock(return_value="eval-1"))
    await svc.evaluate_geval(source_text="src", summary="sum", user_id="u1")
    assert send_mock.await_count == 1


@pytest.mark.asyncio
async def test_build_collections_vector_only_aborts_before_arm_reservation_when_preflight_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#4859 + streaming build seam: changed snapshot aborts before arm build or embedding."""
    from unittest.mock import MagicMock

    from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import EmbeddingsABTestConfig
    from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as abtest_svc

    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    test_id = db.create_abtest(name="retry-preflight", config={"arms": []}, created_by="u1")
    db.set_abtest_status(test_id, "running", score_run="run1_", admit_run=True)
    # Pin run1_ to a different collection hash than the current corpus produces.
    assert db.bind_abtest_score_inputs(
        test_id, "run1_", json.dumps([(f"arm_{test_id}_0", "stale-hash", "4")]), "u1"
    )

    config = EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "retrieval": {"k": 5, "search_mode": "vector"},
            "queries": [{"text": "q1", "expected_ids": [1]}],
        }
    )
    fake_snapshot = SimpleNamespace(texts=[(1, "fresh corpus text")], digest="fresh-digest")
    monkeypatch.setattr(abtest_svc, "load_snapshot", lambda *_a, **_kw: fake_snapshot)
    monkeypatch.setattr(abtest_svc, "get_collection_manager", lambda **_kw: SimpleNamespace())
    monkeypatch.setattr(abtest_svc, "_get_model_revision", lambda *_a, **_kw: {"revision": "v1"})

    embed_mock = AsyncMock(side_effect=AssertionError("_embed_arm must not run on preflight failure"))
    monkeypatch.setattr(abtest_svc, "_embed_arm", embed_mock)
    start_mock = MagicMock(side_effect=AssertionError("start_abtest_arm_build must not run on preflight failure"))
    monkeypatch.setattr(db, "start_abtest_arm_build", start_mock)

    with pytest.raises(abtest_svc.EmbeddingsABTestRunError) as exc_info:
        await abtest_svc.build_collections_vector_only(
            db,
            config,
            test_id,
            "u1",
            media_db=SimpleNamespace(),
            score_run_prefix="run1_",
        )
    assert exc_info.value.retryable is False
    assert embed_mock.await_count == 0
    assert start_mock.call_count == 0
