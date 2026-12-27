from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
    get_eval_request_user,
)
from tldw_Server_API.app.api.v1.schemas.evaluation_recipe_schemas import RecommendationSlot
from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import RunStatus
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_recipes import (
    get_recipe_config_updater,
    get_recipe_run_job_enqueuer,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified import (
    router as evaluations_unified_router,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance
from tldw_Server_API.app.core.AuthNZ.permissions import EVALS_READ
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import (
    RECIPE_RUN_REUSE_ENTITY_TYPE,
    RecipeRunsService,
)
from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import build_dataset_content_hash
from tldw_Server_API.app.core.exceptions import RecipeEnqueueError

pytestmark = [pytest.mark.integration]


@pytest.fixture(autouse=True)
def _override_recipe_run_enqueue_dependency():
    from tldw_Server_API.app.main import app

    def _noop_enqueue(record, *, owner_user_id=None, job_manager=None):
        del record, owner_user_id, job_manager
        return "job-noop"

    app.dependency_overrides[get_recipe_run_job_enqueuer] = lambda: _noop_enqueue
    yield
    app.dependency_overrides.pop(get_recipe_run_job_enqueuer, None)


@pytest.fixture(autouse=True)
def _enable_recipe_worker_by_default(monkeypatch) -> None:
    monkeypatch.setenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", "true")


def _inline_dataset() -> list[dict[str, Any]]:
    return [
        {
            "input": "Summarize the meeting notes.",
            "expected": "A concise summary of the meeting notes.",
        }
    ]


def _run_config() -> dict[str, Any]:
    return {
        "candidate_model_ids": [
            "openai:gpt-4.1-mini",
            "local:mistral-small",
        ],
        "judge_config": {
            "provider": "openai",
            "model": "gpt-4.1-mini",
        },
        "prompts": {
            "system": "Compare model outputs.",
        },
        "weights": {
            "quality": 0.8,
            "cost": 0.2,
        },
        "comparison_mode": "leaderboard",
        "source_normalization": {
            "strip_citations": True,
        },
        "context_policy": {
            "mode": "strict",
        },
        "execution_policy": {
            "max_parallel_candidates": 2,
        },
    }


def _embeddings_run_config() -> dict[str, Any]:
    return {
        "comparison_mode": "embedding_only",
        "candidates": [
            {"provider": "openai", "model": "text-embedding-3-small"},
            {"provider": "local", "model": "bge-small", "is_local": True},
        ],
        "media_ids": [1, 2],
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


def _mark_recipe_run_completed(db: EvaluationsDatabase, run_id: str) -> None:
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE evaluation_recipe_runs
            SET status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE run_id = ?
            """,
            (RunStatus.COMPLETED.value, run_id),
        )
        conn.commit()


def _set_reuse_mapping(
    db: EvaluationsDatabase,
    *,
    reuse_hash: str,
    user_id: str,
    run_id: str,
) -> None:
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE idempotency_keys
            SET entity_id = ?
            WHERE user_id = ? AND entity_type = ? AND idempotency_key = ?
            """,
            (run_id, user_id, RECIPE_RUN_REUSE_ENTITY_TYPE, reuse_hash),
        )
        conn.commit()


@pytest.mark.parametrize("endpoint", ["validate-dataset", "runs"])
@pytest.mark.parametrize("explicit", [False, True], ids=["cartesian", "explicit"])
async def test_persona_admission_precedes_expansion_and_enqueue(
    async_api_client, auth_headers, monkeypatch, endpoint, explicit
):
    from tldw_Server_API.app.core.Evaluations.recipes import persona_dialogue_tree_robustness as persona
    from tldw_Server_API.app.main import app

    targets = {"personas": [{"id": "a"}, {"id": "b"}], "character_targets": [{"id": "c"}, {"id": "d"}]}
    if explicit:
        targets = {"targets": [{"persona": {"id": str(i)}} for i in range(4)]}
    rows = [{"prompt": "A short greeting", "candidates": [{"text": "Hello"}, {"text": "Welcome"}]}]
    monkeypatch.setenv("EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK", "11")
    monkeypatch.setattr(persona, "_normalize_targets", lambda *_: pytest.fail("materialized rejected targets"))
    monkeypatch.setitem(
        app.dependency_overrides,
        get_recipe_run_job_enqueuer,
        lambda: lambda **_: pytest.fail("enqueued rejected work"),
    )

    response = await async_api_client.post(
        f"/api/v1/evaluations/recipes/persona_dialogue_tree_robustness/{endpoint}",
        json={"dataset": rows, "run_config": targets},
        headers=auth_headers,
    )
    if endpoint == "validate-dataset":
        assert response.status_code == 200 and response.json()["valid"] is False
        assert "11" in " ".join(response.json()["errors"])
    else:
        assert response.status_code == 400
        assert "11" in response.json()["detail"]


def test_evaluations_unified_router_registers_recipe_routes_before_eval_id_routes() -> None:
    paths = [route.path for route in iter_served_routes(evaluations_unified_router.routes) if hasattr(route, "path")]

    assert "/evaluations/recipes" in paths
    assert "/evaluations/recipe-runs/{run_id}" in paths
    assert paths.index("/evaluations/recipes") < paths.index("/evaluations/{eval_id}")


@pytest.mark.asyncio
async def test_recipe_manifest_endpoints(async_api_client, auth_headers) -> None:
    list_response = await async_api_client.get(
        "/api/v1/evaluations/recipes",
        headers=auth_headers,
    )

    assert list_response.status_code == 200
    manifests = list_response.json()
    assert any(item["recipe_id"] == "summarization_quality" for item in manifests)
    rag_manifest = next(
        item for item in manifests if item["recipe_id"] == "rag_retrieval_tuning"
    )
    assert rag_manifest["launchable"] is True
    assert rag_manifest["capabilities"]["corpus_sources"] == ["media_db", "notes"]
    assert rag_manifest["default_run_config"]["candidate_creation_mode"] == "auto_sweep"

    detail_response = await async_api_client.get(
        "/api/v1/evaluations/recipes/rag_retrieval_tuning",
        headers=auth_headers,
    )

    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["recipe_id"] == "rag_retrieval_tuning"
    assert detail["launchable"] is True
    assert detail["capabilities"]["candidate_creation_modes"] == ["auto_sweep", "manual"]
    assert detail["default_run_config"]["corpus_scope"]["sources"] == ["media_db", "notes"]


@pytest.mark.asyncio
async def test_recipe_launch_readiness_endpoint_reports_worker_disabled_by_default(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    monkeypatch.delenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("EVALS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)

    response = await async_api_client.get(
        "/api/v1/evaluations/recipes/summarization_quality/launch-readiness",
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["recipe_id"] == "summarization_quality"
    assert body["ready"] is False
    assert body["can_enqueue_runs"] is False
    assert body["can_reuse_completed_runs"] is True
    assert body["runtime_checks"]["recipe_run_worker_enabled"] is False
    assert "recipe worker is not running" in body["message"]


@pytest.mark.asyncio
async def test_recipe_launch_readiness_endpoint_reports_worker_enabled(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    monkeypatch.setenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", "true")

    response = await async_api_client.get(
        "/api/v1/evaluations/recipes/summarization_quality/launch-readiness",
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["can_enqueue_runs"] is True
    assert body["runtime_checks"]["recipe_run_worker_enabled"] is True


@pytest.mark.asyncio
async def test_recipe_launch_readiness_endpoint_reports_rag_worker_disabled_state(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    monkeypatch.delenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("EVALS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)

    response = await async_api_client.get(
        "/api/v1/evaluations/recipes/rag_retrieval_tuning/launch-readiness",
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["recipe_id"] == "rag_retrieval_tuning"
    assert body["ready"] is False
    assert body["can_enqueue_runs"] is False
    assert body["can_reuse_completed_runs"] is True
    assert "recipe worker is not running" in body["message"]


@pytest.mark.asyncio
async def test_recipe_validate_dataset_endpoint_rejects_invalid_payload_shape(
    async_api_client,
    auth_headers,
) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/validate-dataset",
        json={"dataset": {"input": "not-a-list"}},
        headers=auth_headers,
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_recipe_validate_dataset_endpoint_returns_errors(async_api_client, auth_headers) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/validate-dataset",
        json={
            "dataset": [
                {"input": "valid prompt", "expected": "summary"},
                {"input": "missing label partner"},
            ]
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert body["errors"]


@pytest.mark.asyncio
async def test_recipe_validate_dataset_endpoint_returns_404_for_unknown_recipe(
    async_api_client,
    auth_headers,
) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/not_a_real_recipe/validate-dataset",
        json={"dataset": _inline_dataset()},
        headers=auth_headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe not found"


@pytest.mark.asyncio
async def test_recipe_validate_dataset_endpoint_accepts_rag_retrieval_tuning(
    async_api_client,
    auth_headers,
) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/rag_retrieval_tuning/validate-dataset",
        json={"dataset": _rag_dataset(), "run_config": _rag_run_config()},
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["dataset_mode"] == "labeled"
    assert body["corpus_scope"]["sources"] == ["media_db", "notes"]


@pytest.mark.asyncio
async def test_recipe_run_create_metadata_and_report_endpoints(async_api_client, auth_headers) -> None:
    payload = {
        "dataset": _inline_dataset(),
        "run_config": _run_config(),
    }

    create_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json=payload,
        headers=auth_headers,
    )

    assert create_response.status_code == 202
    created = create_response.json()
    assert created["status"] == "pending"
    assert created["metadata"]["run_config"] == payload["run_config"]
    assert created["metadata"]["owner_user_id"]

    run_id = created["run_id"]

    metadata_response = await async_api_client.get(
        f"/api/v1/evaluations/recipe-runs/{run_id}",
        headers=auth_headers,
    )

    assert metadata_response.status_code == 200
    assert metadata_response.json()["run_id"] == run_id

    report_response = await async_api_client.get(
        f"/api/v1/evaluations/recipe-runs/{run_id}/report",
        headers=auth_headers,
    )

    assert report_response.status_code == 200
    report = report_response.json()
    assert report["run"]["run_id"] == run_id
    assert set(report["recommendation_slots"]) == {
        "best_overall",
        "best_quality",
        "best_cheap",
        "best_local",
    }
    for slot in report["recommendation_slots"].values():
        assert slot["candidate_run_id"] is None
        assert slot["reason_code"] is not None


@pytest.fixture
def embeddings_launch_store(tmp_path, monkeypatch, request):
    from tldw_Server_API.app.core.Evaluations import recipe_runs_service
    from tldw_Server_API.app.main import app

    if getattr(request, "param", "sqlite") == "postgres":
        from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
        from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

        params = request.getfixturevalue("pg_eval_params")
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(
                backend_type=BackendType.POSTGRESQL,
                pg_host=params["host"],
                pg_port=int(params["port"]),
                pg_database=params["database"],
                pg_user=params["user"],
                pg_password=params.get("password"),
            )
        )
        request.addfinalizer(backend.get_pool().close_all)
        db = EvaluationsDatabase(":memory:", backend=backend)
    else:
        db = EvaluationsDatabase(str(tmp_path / "launch.db"))
    owner = get_single_user_instance().id_str
    service = RecipeRunsService(db=db, user_id=owner)
    jobs = []
    monkeypatch.setattr(recipe_runs_service, "get_recipe_runs_service_for_user", lambda _: service)

    def enqueue(record, *, owner_user_id, **_):
        jobs.append((record.run_id, owner_user_id))
        return "job-embedding"

    monkeypatch.setitem(app.dependency_overrides, get_recipe_run_job_enqueuer, lambda: enqueue)
    return db, owner, jobs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "error_field"),
    [
        ({"top_k": 0}, "top_k"),
        ({"top_k": -1}, "top_k"),
        ({"top_k": 1001}, "top_k"),
        ({"top_k": 1.5}, "top_k"),
        ({"top_k": "private-invalid-value"}, "top_k"),
        ({"candidates": []}, "candidates"),
        ({"candidates": [{"provider": "local"}]}, "model"),
        ({"candidates": [{"model": "unqualified"}]}, "provider"),
        ({"candidates": [{"model": " :example"}]}, "provider"),
        ({"candidates": [{"model": "local: "}]}, "model"),
        ({"candidates": [{"model": {"private-invalid-value": 1}}]}, "model"),
        (
            {"candidates": [{"provider": "local", "model": "example", "dimensions": "private-invalid-value"}]},
            "dimensions",
        ),
        ({"candidates": [None]}, "candidates"),
    ],
)
async def test_embedding_launch_rejects_invalid_input_before_any_write(
    async_api_client, auth_headers, embeddings_launch_store, fields, error_field
):
    db, _, jobs = embeddings_launch_store
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/embeddings_model_selection/runs",
        json={"dataset": _embeddings_dataset(), "run_config": {**_embeddings_run_config(), **fields}},
        headers=auth_headers,
    )
    assert response.status_code == 400
    assert error_field in response.json()["detail"]
    assert "private-invalid-value" not in response.json()["detail"]
    assert not jobs
    with db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM evaluation_recipe_runs").fetchone()[0] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "expected_k", "mode"),
    [
        ({}, 10, "vector"),
        ({"top_k": 1}, 1, "vector"),
        ({"top_k": "1000", "comparison_mode": "retrieval_stack"}, 1000, "hybrid"),
    ],
)
async def test_embedding_launch_and_worker_share_the_effective_abtest_config(
    async_api_client, auth_headers, embeddings_launch_store, monkeypatch, fields, expected_k, mode
):
    import asyncio
    import json
    from contextlib import nullcontext

    from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload

    db, owner, jobs = embeddings_launch_store
    config = {
        **_embeddings_run_config(),
        **fields,
        "candidates": [
            {"candidate_id": "a", "provider": " local ", "model": "collection:version", "dimensions": 128},
            {"candidate_id": "b", "model": "remote:family:model"},
        ],
    }
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/embeddings_model_selection/runs",
        json={"dataset": _embeddings_dataset(), "run_config": config},
        headers=auth_headers,
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert jobs == [(run_id, owner)]
    record = db.get_recipe_run(run_id)
    assert record.metadata["run_config"].get("top_k", 10) == expected_k

    observed = []

    async def score(_db, config, test_id, _owner, _media, *, execution_id=None):
        del execution_id
        observed.append((config, test_id))

    monkeypatch.setattr(worker, "run_abtest_full", score)
    monkeypatch.setattr(worker, "managed_media_database", lambda **_: nullcontext(None))
    monkeypatch.setattr(worker, "get_content_backend_instance", lambda: None)
    payload = build_recipe_run_job_payload(run_id=run_id, recipe_id=record.recipe_id, owner_user_id=owner)
    result = await asyncio.to_thread(
        worker.handle_recipe_run_job, {"id": "job-embedding", "payload": payload}, db=db, user_id=owner
    )
    assert result["status"] == "completed"
    abtest, test_id = observed[0]
    assert (abtest.retrieval.k, abtest.retrieval.search_mode) == (expected_k, mode)
    assert [(a.provider, a.model, a.dimensions) for a in abtest.arms] == [
        ("local", "collection:version", 128),
        ("remote", "family:model", None),
    ]
    definition = db.get_abtest(test_id, created_by=owner)["config_json"]
    if isinstance(definition, str):
        definition = json.loads(definition)
    assert definition["retrieval"]["k"] == expected_k
    assert [(arm["provider"], arm["model"]) for arm in definition["arms"]] == [
        ("local", "collection:version"), ("remote", "family:model")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("embeddings_launch_store", ["postgres"], indirect=True)
async def test_postgres_embedding_recipe_admission_and_worker_config(
    async_api_client, auth_headers, embeddings_launch_store
):
    from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _build_embeddings_abtest_config

    db, owner, jobs = embeddings_launch_store
    path = "/api/v1/evaluations/recipes/embeddings_model_selection/runs"
    config = {**_embeddings_run_config(), "candidates": [{"model": "local:family:version"}]}
    invalid = await async_api_client.post(
        path,
        json={"dataset": _embeddings_dataset(), "run_config": {**config, "top_k": 1001}},
        headers=auth_headers,
    )
    assert invalid.status_code == 400 and "top_k" in invalid.json()["detail"]
    assert not jobs
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) AS run_count FROM evaluation_recipe_runs")
        assert cursor.fetchone()["run_count"] == 0

    accepted = await async_api_client.post(
        path,
        json={"dataset": _embeddings_dataset(), "run_config": {**config, "top_k": 1000}},
        headers=auth_headers,
    )
    assert accepted.status_code == 202
    run_id = accepted.json()["run_id"]
    assert jobs == [(run_id, owner)]
    saved = db.get_recipe_run(run_id)
    abtest = _build_embeddings_abtest_config(saved, saved.metadata["inline_dataset"])
    assert abtest.retrieval.k == 1000
    assert [(arm.provider, arm.model) for arm in abtest.arms] == [("local", "family:version")]


@pytest.mark.asyncio
async def test_recipe_run_create_endpoint_returns_404_for_unknown_recipe(
    async_api_client,
    auth_headers,
) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/not_a_real_recipe/runs",
        json={
            "dataset": _inline_dataset(),
            "run_config": _run_config(),
        },
        headers=auth_headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Recipe not found"


@pytest.mark.asyncio
async def test_recipe_run_create_endpoint_accepts_rag_retrieval_tuning(
    async_api_client,
    auth_headers,
) -> None:
    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/rag_retrieval_tuning/runs",
        json={
            "dataset": _rag_dataset(),
            "run_config": _rag_run_config(),
        },
        headers=auth_headers,
    )

    assert response.status_code == 202
    body = response.json()
    assert body["recipe_id"] == "rag_retrieval_tuning"
    assert body["metadata"]["run_config"]["corpus_scope"]["sources"] == ["media_db", "notes"]
    assert body["metadata"]["inline_dataset"] == _rag_dataset()


@pytest.mark.asyncio
async def test_embeddings_recipe_run_create_persists_inline_dataset(async_api_client, auth_headers) -> None:
    payload = {
        "dataset": _embeddings_dataset(),
        "run_config": _embeddings_run_config(),
    }

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/embeddings_model_selection/runs",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 202
    body = response.json()
    assert body["metadata"]["inline_dataset"] == payload["dataset"]
    assert body["metadata"]["run_config"]["media_ids"] == [1, 2]


@pytest.mark.parametrize(("current_provider", "current_model"), [("onnx", "small"), ("google", "retired")])
@pytest.mark.asyncio
async def test_embeddings_recipe_reports_disabled_providers(
    async_api_client, auth_headers, monkeypatch, current_provider, current_model,
) -> None:
    from tldw_Server_API.app.core.Embeddings import simplified_config
    from tldw_Server_API.app.core.Evaluations.recipes import embeddings_recipe_hints as hints

    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    config = simplified_config.EmbeddingsConfig(
        default_provider=current_provider,
        default_model=current_model,
        providers=[
            simplified_config.ProviderConfig(name="onnx", models=["small"], enabled=False),
            simplified_config.ProviderConfig(name="google", models=["small"], enabled=False, api_key="fixture-key"),
            simplified_config.ProviderConfig(name="local_api", models=["small"]),
            simplified_config.ProviderConfig(name="openai", models=["small"], api_key="fixture-key"),
            simplified_config.ProviderConfig(name="cohere", models=["small"]),
        ],
    )
    monkeypatch.setattr(simplified_config, "get_config", lambda: config)
    monkeypatch.setattr(hints, "should_enforce_embedding_policy", lambda _user=None: False)
    response = await async_api_client.get(
        "/api/v1/evaluations/recipes/embeddings_model_selection/candidates", headers=auth_headers,
    )
    assert response.status_code == 200
    body = response.json()
    current = body["current"]
    assert current == body["candidates"][0]
    assert (current["provider"], current["model"], current["default"]) == (current_provider, current_model, True)
    candidates = {(item["provider"], item["model"]): item for item in body["candidates"]}
    assert len(candidates) == len(body["candidates"])
    for key, item in candidates.items():
        if key[0] in {"onnx", "google"}:
            assert item["status"] == "disallowed_provider"
            assert "disabled" in item["status_reason"].lower()
    assert {key for key, item in candidates.items() if item["status"] == "ready"} == {
        ("local_api", "small"), ("openai", "small"),
    }
    assert candidates[("cohere", "small")]["status"] == "missing_key"
    assert "fixture-key" not in response.text


@pytest.mark.asyncio
async def test_embeddings_recipe_candidates_endpoint_returns_current_model(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.recipes.embeddings_recipe_hints.build_embedding_recipe_candidate_hints",
        lambda *, user: {
            "recipe_id": "embeddings_model_selection",
            "current": {
                "provider": "openai",
                "model": "text-embedding-3-small",
                "is_local": False,
                "default": True,
                "status": "ready",
            },
            "candidates": [
                {
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "is_local": False,
                    "default": True,
                    "status": "ready",
                }
            ],
            "warnings": [],
        },
    )

    response = await async_api_client.get(
        "/api/v1/evaluations/recipes/embeddings_model_selection/candidates",
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["recipe_id"] == "embeddings_model_selection"
    assert body["current"]["provider"] == "openai"
    assert body["candidates"][0]["model"] == "text-embedding-3-small"


@pytest.mark.asyncio
async def test_embeddings_recipe_apply_preview_returns_copy_config_for_completed_run(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    user_id = get_single_user_instance().id_str
    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_embeddings_dataset()),
        metadata={"owner_user_id": user_id},
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "apply_eligible": True,
                    "apply_warnings": ["Existing indexes may need rebuild."],
                },
            )
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.recipes.embeddings_recipe_hints.get_current_embedding_config",
        lambda: {"provider": "huggingface", "model": "Qwen/Qwen3-Embedding-0.6B"},
    )

    response = await async_api_client.post(
        f"/api/v1/evaluations/recipe-runs/{run_id}/apply-preview",
        json={"slot_name": "best_overall", "candidate_run_id": "arm-1"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["apply_eligible"] is True
    assert body["apply_available"] is True
    assert body["copy_config"]["Embeddings"] == {
        "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small",
    }
    assert body["reindex_required"] is True


@pytest.mark.asyncio
async def test_embeddings_recipe_apply_preview_rejects_non_embeddings_recipe_run(
    async_api_client,
    auth_headers,
) -> None:
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    run_id = db.create_recipe_run(
        recipe_id="summarization_quality",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_inline_dataset()),
        metadata={"owner_user_id": get_single_user_instance().id_str},
    )

    response = await async_api_client.post(
        f"/api/v1/evaluations/recipe-runs/{run_id}/apply-preview",
        json={"slot_name": "best_overall"},
        headers=auth_headers,
    )

    assert response.status_code == 409
    assert "not 'embeddings_model_selection'" in response.json()["detail"]


@pytest.mark.asyncio
async def test_embeddings_recipe_apply_endpoint_updates_config_and_audits(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    from tldw_Server_API.app.main import app

    monkeypatch.delenv("EMBEDDINGS_DEFAULT_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDINGS_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDINGS_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDINGS_MODEL", raising=False)
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_embeddings_dataset()),
        metadata={"owner_user_id": get_single_user_instance().id_str},
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "apply_eligible": True,
                },
            )
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.recipes.embeddings_recipe_hints.get_current_embedding_config",
        lambda: {"provider": "huggingface", "model": "Qwen/Qwen3-Embedding-0.6B"},
    )
    update_config_spy = MagicMock(return_value=Path("/tmp/config.txt.pre-setup-test.bak"))
    app.dependency_overrides[get_recipe_config_updater] = lambda: update_config_spy
    try:
        response = await async_api_client.post(
            f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
            json={
                "slot_name": "best_overall",
                "candidate_run_id": "arm-1",
                "confirmed_provider": "openai",
                "confirmed_model": "text-embedding-3-small",
            },
            headers=auth_headers,
        )
    finally:
        app.dependency_overrides.pop(get_recipe_config_updater, None)

    assert response.status_code == 200
    assert update_config_spy.call_args.args[0] == {
        "Embeddings": {
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
        }
    }
    assert update_config_spy.call_args.kwargs == {"create_backup": True}
    body = response.json()
    assert body["applied"] is True
    assert Path(body["backup_path"]) == update_config_spy.return_value
    assert body["audit_ref"] == "embedding_recipe_apply_audit"

    updated_run = db.get_recipe_run(run_id)
    audit = updated_run.metadata["embedding_recipe_apply_audit"]
    assert audit["slot"] == "best_overall"
    assert audit["candidate_run_id"] == "arm-1"
    assert audit["previous"] == {
        "provider": "huggingface",
        "model": "Qwen/Qwen3-Embedding-0.6B",
    }
    assert audit["proposed"] == {
        "provider": "openai",
        "model": "text-embedding-3-small",
    }
    assert audit["new"] == audit["proposed"]


@pytest.mark.asyncio
async def test_embeddings_recipe_apply_endpoint_refuses_env_override_without_mutation(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("EMBEDDINGS_DEFAULT_PROVIDER", "env-provider")
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_embeddings_dataset()),
        metadata={"owner_user_id": get_single_user_instance().id_str},
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "apply_eligible": True,
                },
            )
        },
    )
    update_config_spy = MagicMock()
    app.dependency_overrides[get_recipe_config_updater] = lambda: update_config_spy
    try:
        response = await async_api_client.post(
            f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
            json={
                "slot_name": "best_overall",
                "candidate_run_id": "arm-1",
                "confirmed_provider": "openai",
                "confirmed_model": "text-embedding-3-small",
            },
            headers=auth_headers,
        )
    finally:
        app.dependency_overrides.pop(get_recipe_config_updater, None)

    assert response.status_code == 409
    assert "environment variable" in response.json()["detail"]
    update_config_spy.assert_not_called()
    assert "embedding_recipe_apply_audit" not in db.get_recipe_run(run_id).metadata


@pytest.mark.asyncio
async def test_embeddings_recipe_apply_endpoint_sanitizes_config_write_failures(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    from tldw_Server_API.app.main import app

    monkeypatch.delenv("EMBEDDINGS_DEFAULT_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDINGS_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDINGS_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDINGS_MODEL", raising=False)
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_embeddings_dataset()),
        metadata={"owner_user_id": get_single_user_instance().id_str},
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "apply_eligible": True,
                },
            )
        },
    )
    update_config_spy = MagicMock(side_effect=FileNotFoundError("/secret/config.txt"))
    app.dependency_overrides[get_recipe_config_updater] = lambda: update_config_spy
    try:
        response = await async_api_client.post(
            f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
            json={
                "slot_name": "best_overall",
                "candidate_run_id": "arm-1",
                "confirmed_provider": "openai",
                "confirmed_model": "text-embedding-3-small",
            },
            headers=auth_headers,
        )
    finally:
        app.dependency_overrides.pop(get_recipe_config_updater, None)

    assert response.status_code == 500
    assert response.json()["detail"] == "The requested resource was not found"
    update_config_spy.assert_called_once()
    audit = db.get_recipe_run(run_id).metadata["embedding_recipe_apply_audit"]
    assert audit["status"] == "failed"
    assert audit["failure"] == "config_update_failed"


@pytest.mark.asyncio
async def test_embeddings_recipe_preview_read_only_user_cannot_advertise_live_apply(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    from tldw_Server_API.app.main import app

    read_only_user = SimpleNamespace(
        id=77,
        id_str="reader_77",
        roles=[],
        permissions=[EVALS_READ],
    )

    async def _read_only_request_user():
        return read_only_user

    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    run_id = db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(_embeddings_dataset()),
        metadata={"owner_user_id": "reader_77"},
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "apply_eligible": True,
                },
            )
        },
    )
    update_config_spy = MagicMock()
    app.dependency_overrides[get_recipe_config_updater] = lambda: update_config_spy
    app.dependency_overrides[get_eval_request_user] = _read_only_request_user
    try:
        preview_response = await async_api_client.post(
            f"/api/v1/evaluations/recipe-runs/{run_id}/apply-preview",
            json={"slot_name": "best_overall", "candidate_run_id": "arm-1"},
            headers=auth_headers,
        )
        apply_response = await async_api_client.post(
            f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
            json={
                "slot_name": "best_overall",
                "candidate_run_id": "arm-1",
                "confirmed_provider": "openai",
                "confirmed_model": "text-embedding-3-small",
            },
            headers=auth_headers,
        )
    finally:
        app.dependency_overrides.pop(get_eval_request_user, None)
        app.dependency_overrides.pop(get_recipe_config_updater, None)

    assert preview_response.status_code == 200
    preview_body = preview_response.json()
    assert preview_body["apply_eligible"] is True
    assert preview_body["apply_available"] is False
    assert preview_body["copy_config"]["Embeddings"] == {
        "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small",
    }
    assert apply_response.status_code == 403
    update_config_spy.assert_not_called()


@pytest.mark.asyncio
async def test_recipe_run_create_endpoint_enqueues_pending_job(
    async_api_client,
    auth_headers,
) -> None:
    from tldw_Server_API.app.main import app

    captured: dict[str, Any] = {}

    def _capture_enqueue(record, *, owner_user_id=None, job_manager=None):
        del job_manager
        captured["run_id"] = record.run_id
        captured["owner_user_id"] = owner_user_id
        return "job-123"

    app.dependency_overrides[get_recipe_run_job_enqueuer] = lambda: _capture_enqueue

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": _inline_dataset(),
            "run_config": _run_config(),
        },
        headers=auth_headers,
    )

    assert response.status_code == 202
    body = response.json()
    assert captured["run_id"] == body["run_id"]
    assert captured["owner_user_id"] == get_single_user_instance().id_str


@pytest.mark.asyncio
async def test_recipe_run_create_endpoint_marks_run_failed_when_enqueue_fails(
    async_api_client,
    auth_headers,
) -> None:
    from tldw_Server_API.app.main import app

    def _raise_enqueue(record, *, owner_user_id=None, job_manager=None):
        del record, owner_user_id, job_manager
        raise RecipeEnqueueError()

    app.dependency_overrides[get_recipe_run_job_enqueuer] = lambda: _raise_enqueue

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": _inline_dataset(),
            "run_config": _run_config(),
        },
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "recipe_run_enqueue_failed"

    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    user_id = get_single_user_instance().id_str
    reuse_hash = RecipeRunsService(db=db, user_id=user_id).build_reuse_hash(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )
    failed_run_id = db.lookup_idempotency(
        RECIPE_RUN_REUSE_ENTITY_TYPE,
        reuse_hash,
        user_id,
    )
    assert failed_run_id is not None
    failed_run = db.get_recipe_run(failed_run_id)
    assert failed_run is not None
    assert failed_run.status is RunStatus.FAILED
    assert failed_run.metadata["jobs"]["worker_state"] == "enqueue_failed"
    assert failed_run.metadata["jobs"]["error"] == "recipe_run_enqueue_failed"
    assert failed_run.metadata["jobs"]["error_message"] == "Failed to enqueue recipe run."


@pytest.mark.asyncio
async def test_recipe_run_create_endpoint_rejects_new_pending_run_when_worker_disabled(
    async_api_client,
    auth_headers,
    monkeypatch,
) -> None:
    monkeypatch.delenv("EVALUATIONS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)
    monkeypatch.delenv("EVALS_RECIPE_RUN_JOBS_WORKER_ENABLED", raising=False)

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": _inline_dataset(),
            "run_config": _run_config(),
        },
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "recipe_run_worker_disabled"

    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    user_id = get_single_user_instance().id_str
    reuse_hash = RecipeRunsService(db=db, user_id=user_id).build_reuse_hash(
        "summarization_quality",
        dataset=_inline_dataset(),
        run_config=_run_config(),
    )
    failed_run_id = db.lookup_idempotency(
        RECIPE_RUN_REUSE_ENTITY_TYPE,
        reuse_hash,
        user_id,
    )
    assert failed_run_id is not None
    failed_run = db.get_recipe_run(failed_run_id)
    assert failed_run is not None
    assert failed_run.status is RunStatus.FAILED
    assert failed_run.metadata["jobs"]["worker_state"] == "disabled"
    assert failed_run.metadata["jobs"]["error"] == "recipe_run_worker_disabled"


@pytest.mark.asyncio
async def test_recipe_run_endpoint_reuses_completed_run_unless_forced(async_api_client, auth_headers) -> None:
    db_path = os.environ["EVALUATIONS_TEST_DB_PATH"]
    db = EvaluationsDatabase(db_path)
    user_id = get_single_user_instance().id_str
    dataset = _inline_dataset()
    run_config = _run_config()
    create_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert create_response.status_code == 202
    created = create_response.json()
    reuse_hash = created["metadata"]["reuse_hash"]

    assert (
        db.lookup_idempotency(
            RECIPE_RUN_REUSE_ENTITY_TYPE,
            reuse_hash,
            user_id,
        )
        == created["run_id"]
    )

    _mark_recipe_run_completed(db, created["run_id"])

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    reused = response.json()
    assert reused["run_id"] == created["run_id"]
    assert reused["status"] == "completed"
    assert (
        db.lookup_idempotency(
            RECIPE_RUN_REUSE_ENTITY_TYPE,
            reuse_hash,
            user_id,
        )
        == created["run_id"]
    )

    forced_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
            "force_rerun": True,
        },
        headers=auth_headers,
    )

    assert forced_response.status_code == 202
    forced = forced_response.json()
    assert forced["run_id"] != created["run_id"]
    assert forced["status"] == "pending"


@pytest.mark.asyncio
async def test_recipe_run_endpoint_repairs_stale_reuse_mapping_to_latest_completed_run(
    async_api_client,
    auth_headers,
) -> None:
    db_path = os.environ["EVALUATIONS_TEST_DB_PATH"]
    db = EvaluationsDatabase(db_path)
    user_id = get_single_user_instance().id_str
    dataset = _inline_dataset()
    run_config = _run_config()

    first_create_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert first_create_response.status_code == 202
    first_run = first_create_response.json()
    reuse_hash = first_run["metadata"]["reuse_hash"]
    db.record_idempotency(
        RECIPE_RUN_REUSE_ENTITY_TYPE,
        reuse_hash,
        first_run["run_id"],
        user_id,
    )

    forced_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
            "force_rerun": True,
        },
        headers=auth_headers,
    )

    assert forced_response.status_code == 202
    forced_run = forced_response.json()
    _mark_recipe_run_completed(db, forced_run["run_id"])
    _set_reuse_mapping(
        db,
        reuse_hash=reuse_hash,
        user_id=user_id,
        run_id=first_run["run_id"],
    )

    reused_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert reused_response.status_code == 200
    reused = reused_response.json()
    assert reused["run_id"] == forced_run["run_id"]
    assert reused["status"] == "completed"
    assert (
        db.lookup_idempotency(
            RECIPE_RUN_REUSE_ENTITY_TYPE,
            reuse_hash,
            user_id,
        )
        == forced_run["run_id"]
    )


@pytest.mark.asyncio
async def test_recipe_run_endpoint_does_not_reuse_completed_run_from_other_user(
    async_api_client,
    auth_headers,
) -> None:
    db_path = os.environ["EVALUATIONS_TEST_DB_PATH"]
    db = EvaluationsDatabase(db_path)
    dataset = _inline_dataset()
    run_config = _run_config()
    current_user_id = get_single_user_instance().id_str
    reuse_hash = RecipeRunsService(db=db, user_id=current_user_id).build_reuse_hash(
        "summarization_quality",
        dataset=dataset,
        run_config=run_config,
    )

    other_user_run_id = db.create_recipe_run(
        recipe_id="summarization_quality",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(dataset),
        metadata={
            "run_config": run_config,
            "reuse_hash": reuse_hash,
            "owner_user_id": "other-user",
        },
    )
    _mark_recipe_run_completed(db, other_user_run_id)

    reused_response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert reused_response.status_code == 202
    reused = reused_response.json()
    assert reused["run_id"] != other_user_run_id
    assert reused["metadata"]["owner_user_id"] == current_user_id


@pytest.mark.asyncio
async def test_recipe_run_endpoint_reuses_legacy_completed_run_without_owner_in_single_user_mode(
    async_api_client,
    auth_headers,
) -> None:
    db_path = os.environ["EVALUATIONS_TEST_DB_PATH"]
    db = EvaluationsDatabase(db_path)
    dataset = _inline_dataset()
    run_config = _run_config()
    reuse_hash = RecipeRunsService(
        db=db,
        user_id=get_single_user_instance().id_str,
    ).build_reuse_hash(
        "summarization_quality",
        dataset=dataset,
        run_config=run_config,
    )

    legacy_run_id = db.create_recipe_run(
        recipe_id="summarization_quality",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash=build_dataset_content_hash(dataset),
        metadata={
            "run_config": run_config,
            "reuse_hash": reuse_hash,
        },
    )

    response = await async_api_client.post(
        "/api/v1/evaluations/recipes/summarization_quality/runs",
        json={
            "dataset": dataset,
            "run_config": run_config,
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    reused = response.json()
    assert reused["run_id"] == legacy_run_id
    assert reused["status"] == "completed"


@pytest.mark.asyncio
async def test_persisted_dataset_launch_exposes_hash_and_keeps_samples_private(async_api_client, auth_headers):
    from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import build_dataset_content_hash

    owner = get_single_user_instance().id_str
    db = EvaluationsDatabase(os.environ["EVALUATIONS_TEST_DB_PATH"])
    approved = _inline_dataset()
    draft = {**approved[0], "synthetic_eval": {"review_state": "draft"}}
    dataset_id = db.create_dataset("mixed", [draft, *approved], created_by=owner)
    path = "/api/v1/evaluations/recipes/summarization_quality"
    body = {"dataset_id": dataset_id, "run_config": _run_config()}
    checked = await async_api_client.post(f"{path}/validate-dataset", json=body, headers=auth_headers)
    assert checked.status_code == 200
    assert checked.json()["sample_count"] == len(approved)
    launch = await async_api_client.post(f"{path}/runs", json=body, headers=auth_headers)
    assert launch.status_code == 202
    record = launch.json()
    assert (
        record["dataset_content_hash"] == checked.json()["dataset_content_hash"] == build_dataset_content_hash(approved)
    )
    assert record["metadata"]["inline_dataset"] is None
    assert db.get_recipe_run(record["run_id"]).metadata["inline_dataset"] == approved
