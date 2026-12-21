"""Round-trip submitted and computed evaluations through the mounted Prompt Studio API."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import require_expected_user
from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import get_prompt_studio_db, get_prompt_studio_user
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_evaluations as endpoint
from tldw_Server_API.app.core import testing
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime

pytestmark = pytest.mark.integration
URL = "/api/v1/prompt-studio/evaluations"


@pytest.fixture
def studio(prompt_studio_dual_backend_db):
    backend, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Evaluation history", user_id="1")
    prompt = db.create_prompt(project_id=project["id"], name="Grounded prompt", user_prompt="Reply {word}")
    cases = [
        db.create_test_case(
            project_id=project["id"], name=word, inputs={"word": word}, expected_outputs={"response": word}
        )["id"]
        for word in ("red", "blue")
    ]
    app = FastAPI()
    app.include_router(endpoint.router)

    async def request_db():
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[get_prompt_studio_db] = request_db
    app.dependency_overrides[get_prompt_studio_user] = lambda: {"user_id": "1", "client_id": "api"}
    app.dependency_overrides[require_expected_user] = lambda: None
    with TestClient(app) as client:
        yield SimpleNamespace(
            backend=backend,
            db=db,
            client=client,
            ids=cases,
            identity={"project_id": project["id"], "prompt_id": prompt["id"]},
        )


def reads(studio, eval_id):
    detail = studio.client.get(f"{URL}/{eval_id}")
    listing = studio.client.get(URL, params=studio.identity)
    assert detail.status_code == listing.status_code == 200  # nosec B101
    return detail.json(), next(item for item in listing.json()["evaluations"] if item["id"] == eval_id)


@pytest.mark.parametrize(("status", "terminal"), [
    ("completed", True), ("failed", True), ("cancelled", True), ("pending", False), ("running", False),
])
@pytest.mark.parametrize("metrics", [None, {"accuracy": 0}], ids=["without-metrics", "with-metrics"])
def test_initial_status_determines_completion_time(studio, status, terminal, metrics):
    created = studio.db.create_evaluation(**studio.identity, status=status, aggregate_metrics=metrics)
    studio.db.close_connection()
    stored = studio.db.get_evaluation(created["id"])
    assert stored["status"] == status and stored["aggregate_metrics"] == metrics  # nosec B101
    assert stored["started_at"] is not None  # nosec B101
    expected = stored["started_at"] if terminal else None
    assert stored["completed_at"] == created["completed_at"] == expected  # nosec B101
    for view in reads(studio, created["id"]):
        assert view["completed_at"] == (expected.isoformat() if terminal else None)  # nosec B101


def test_submitted_metrics_receive_independent_durable_identities(studio, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Submitted metrics must not resolve credentials or execute a provider")

    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", unexpected)
    monkeypatch.setattr(EvaluationManager, "_call_adapter_text", unexpected)
    monkeypatch.setattr(testing, "is_test_context", lambda: False)
    records = []
    for index in (0, 1):
        metrics = {"accuracy": index, "custom_metrics": {"counts": [index, 2]}}
        config = {"model_name": "offline-score", "temperature": 0.25}
        response = studio.client.post(
            URL,
            json={
                **studio.identity,
                "metrics": metrics,
                "config": {
                    **config,
                    "api_key_name": "private-key-label",
                    "api_endpoint": "https://example.invalid/private",
                },
                "name": f"Attempt {index}",
                "description": "Offline measurement",
                "run_async": bool(index),
            },
        )
        assert response.status_code == 200, response.text  # nosec B101
        row = response.json()
        assert row["id"] > 0  # nosec B101
        assert row["status"] == "completed" and row["completed_at"]  # nosec B101
        assert row["metrics"] == row["aggregate_metrics"] == metrics  # nosec B101
        assert row["model_configs"] == [config] and row["config"] == config  # nosec B101
        assert row["test_case_ids"] == [] and not row["test_run_ids"]  # nosec B101
        assert reads(studio, row["id"]) == (row, row)  # nosec B101
        stored = studio.db.get_evaluation(row["id"])
        assert stored["aggregate_metrics"] == metrics and stored["model_configs"] == [config]  # nosec B101
        records.append(row)
    assert records[0]["id"] != records[1]["id"] and records[0]["uuid"] != records[1]["uuid"]  # nosec B101
    for field in ("prompt_id", "project_id"):
        refused = studio.client.post(URL, json={**studio.identity, field: 999999, "metrics": {"accuracy": 0}})
        assert refused.status_code == 404  # nosec B101
    assert studio.db.list_evaluations(**studio.identity)["pagination"]["total"] == 2  # nosec B101


def test_reads_preserve_legacy_null_labels_and_only_public_configuration(studio):
    config = {"model": "older-model", "temperature": 0, "api_key": "private-label", "headers": {"x": "private"}}
    row = studio.db.create_evaluation(**studio.identity, model_configs=config)
    for view in reads(studio, row["id"]):
        assert view["name"] is None and view["description"] is None  # nosec B101
        assert view["config"] == {"model": "older-model", "temperature": 0}  # nosec B101
        assert view["model_configs"] == [view["config"]]  # nosec B101
        assert view["test_case_ids"] == [] and view["aggregate_metrics"] is None  # nosec B101


@pytest.fixture
def provider(monkeypatch):
    calls = []

    class Runtime:
        async def resolve(self, provider, *, model=None):
            return SimpleNamespace(api_key=None, app_config={}, credentials_resolved=True)

        async def mark_used(self, selected):
            return True

        async def close(self):
            pass

    def echo(**kwargs):
        calls.append(kwargs)
        return kwargs["messages_payload"][-1]["content"].split()[-1]

    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", lambda **kw: Runtime())
    monkeypatch.setattr(EvaluationManager, "_call_adapter_text", staticmethod(echo))
    return calls


def test_inference_still_requires_credentials_before_creating_a_record(studio, provider, monkeypatch):
    monkeypatch.setattr(testing, "is_test_context", lambda: False)
    response = studio.client.post(URL, json={**studio.identity, "test_case_ids": studio.ids})
    assert response.status_code == 503  # nosec B101
    assert response.json()["detail"]["error_code"] == "missing_provider_credentials"  # nosec B101
    assert studio.db.list_evaluations(**studio.identity)["evaluations"] == [] and not provider  # nosec B101


@pytest.mark.parametrize("run_async", [False, True])
def test_computed_default_model_settings_survive_reload(studio, provider, run_async):
    result = studio.client.post(URL, json={**studio.identity, "test_case_ids": studio.ids, "run_async": run_async})
    assert result.status_code == 200, result.text  # nosec B101
    created = result.json()
    expected = {"provider": "openai", "model": "gpt-3.5-turbo", "temperature": 0.7, "max_tokens": 1000}
    assert created["config"] == expected and created["model_configs"] == [expected]  # nosec B101
    assert reads(studio, created["id"]) == (created, created)  # nosec B101
    assert all(call["model"] == expected["model"] for call in provider) and len(provider) == 2  # nosec B101


@pytest.mark.parametrize("run_async", [False, True])
def test_manual_only_public_evaluation_preserves_null_grades(studio, provider, monkeypatch, run_async):
    if run_async:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setattr(testing, "is_test_mode", lambda: False)
    manual = studio.db.create_reviewed_case(
        studio.identity["project_id"],
        {"name": "Review answer", "inputs": {"word": "red"}},
        {
            "capture_uuid": str(uuid4()),
            "source_prompt_id": studio.identity["prompt_id"],
            "grading_mode": "human_review",
        },
        creator="1",
        limit=10,
    )
    response = studio.client.post(
        URL,
        json={
            **studio.identity,
            "test_case_ids": [manual["id"]],
            "run_async": run_async,
            "config": {"provider": "ollama", "model": "local-model"},
        },
    )
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["status"] == ("running" if run_async else "completed")
    detail, listed = reads(studio, created["id"])
    assert listed == detail
    assert detail["status"] == "completed"
    assert (
        detail["metrics"]
        == detail["aggregate_metrics"]
        == {
            "average_score": None,
            "total_tests": 1,
            "passed": 0,
            "failed": 0,
            "unscored": 1,
            "pass_rate": None,
        }
    )
    if not run_async:
        assert created == detail
    assert len(provider) == len(detail["test_run_ids"]) == 1


@pytest.mark.parametrize("mode", ["sync", "background", "inline-background"])
def test_computed_evaluations_keep_recorded_settings_and_runs(studio, monkeypatch, provider, mode):
    if mode == "background":
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setattr(testing, "is_test_mode", lambda: False)
    config = {
        "provider": "ollama",
        "model_name": "local-model",
        "temperature": 0.23,
        "max_tokens": 37,
        "timeout_seconds": 11,
        "top_p": 0.81,
    }
    for label in ("First snapshot", "Second snapshot"):
        payload = {
            **studio.identity,
            "name": label,
            "description": f"About {label}",
            "test_case_ids": studio.ids,
            "model_configs": [
                {**config, "api_key_name": "private-key-label", "api_endpoint": "private-endpoint"},
            ],
            "run_async": mode != "sync",
        }
        result = studio.client.post(URL, json=payload)
        assert result.status_code == 200, result.text  # nosec B101
        created = result.json()
        detail, listed = reads(studio, created["id"])
        assert detail == listed  # nosec B101
        assert created["status"] == ("running" if mode == "background" else "completed")  # nosec B101
        assert created["name"] == detail["name"] == label  # nosec B101
        assert created["description"] == detail["description"] == payload["description"]  # nosec B101
        assert created["config"] == detail["config"] == config  # nosec B101
        assert created["model_configs"] == detail["model_configs"] == [config]  # nosec B101
        assert created["created_at"] == detail["created_at"] and created["test_case_ids"] == studio.ids  # nosec B101
        assert detail["metrics"]["total_tests"] == 2 and detail["status"] == "completed"  # nosec B101
        runs = [studio.db.get_test_run(run_id) for run_id in detail["test_run_ids"]]
        assert sorted(run["test_case_id"] for run in runs) == sorted(studio.ids)  # nosec B101
        assert all(run["model_name"] == "local-model" and run["model_params"]["max_tokens"] == 37 for run in runs)  # nosec B101
        assert all(run["model_params"]["temperature"] == 0.23 for run in runs)  # nosec B101
        assert "private-" not in str(studio.db.get_evaluation(created["id"])["model_configs"])  # nosec B101
        if mode != "background":
            assert created == detail  # nosec B101
    assert len(provider) == 4  # nosec B101
    assert all(call["timeout"] == 11 and call["provider"] == "ollama" for call in provider)  # nosec B101


@pytest.mark.asyncio
async def test_worker_records_completion_time_when_credential_resolution_fails(studio):
    row = studio.db.create_evaluation(**studio.identity, model_configs=[{"model": "offline-model"}])
    assert row["status"] == "running" and row["completed_at"] is None  # nosec B101
    runtime = AsyncMock()
    runtime.resolve.side_effect = RuntimeError("private-resolution-detail")

    await endpoint.run_evaluation_async(row["id"], studio.db, credential_runtime=runtime)

    runtime.resolve.assert_awaited_once_with("openai", model="offline-model")
    runtime.close.assert_awaited_once_with()
    studio.db.close_connection()
    failed = studio.db.get_evaluation(row["id"])
    assert failed["status"] == "failed" and failed["completed_at"] is not None  # nosec B101
    assert failed["error_message"] and "private-resolution-detail" not in failed["error_message"]  # nosec B101
    for view in reads(studio, row["id"]):
        assert view["completed_at"] == failed["completed_at"].isoformat()  # nosec B101
        assert view["status"] == "failed" and view["error_message"] == failed["error_message"]  # nosec B101


@pytest.mark.asyncio
async def test_worker_retains_legacy_integer_case_ids_and_single_config(studio, provider):
    row = studio.db.create_evaluation(**studio.identity, model_configs={"api_name": "ollama", "model": "older"})
    studio.db.update_evaluation(row["id"], {"test_case_ids": [str(case_id) for case_id in studio.ids]})
    await endpoint.run_evaluation_async(row["id"], studio.db)
    detail, listed = reads(studio, row["id"])
    assert detail == listed and detail["test_case_ids"] == studio.ids  # nosec B101
    assert detail["status"] == "completed" and len(detail["test_run_ids"]) == 2  # nosec B101
    assert len(provider) == 2 and all(call["model"] == "older" for call in provider)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("test_case_ids", "invalid-private-fragment"),
        ("test_case_ids", "[]"),
        ("test_case_ids", {"1": "invalid-private-fragment"}),
        ("test_case_ids", [True]),
        ("model_configs", "invalid-private-fragment"),
        ("model_configs", ["invalid-private-fragment"]),
        ("model_configs", [{"temperature": "invalid-private-fragment"}]),
    ],
)
async def test_worker_reports_invalid_stored_inputs_without_running_cases(studio, provider, field, bad_value):
    db = studio.db
    row = db.create_evaluation(**studio.identity, test_case_ids=studio.ids, model_configs={"model": "local-model"})
    db.update_evaluation(row["id"], {field: bad_value})
    await endpoint.run_evaluation_async(row["id"], db, user_id=1)
    stored = db.get_evaluation(row["id"])
    assert stored["status"] == "failed"  # nosec B101
    assert stored["error_message"] and "invalid-private-fragment" not in stored["error_message"]  # nosec B101
    assert not stored["test_run_ids"] and stored["aggregate_metrics"] is None and not provider  # nosec B101
    detail, listed = reads(studio, row["id"])
    assert detail == listed and detail["status"] == "failed"  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_ids", "configs"),
    [
        ("[{malformed", "[]"),
        (bytes([255]), "[]"),
        ("[]", bytes([255])),
    ],
    ids=["invalid-text", "invalid-case-bytes", "invalid-config-bytes"],
)
async def test_invalid_historical_sqlite_json_is_visible_as_failed(isolated_db, provider, case_ids, configs):
    project = isolated_db.create_project(name="Legacy", user_id="1")
    prompt = isolated_db.create_prompt(project_id=project["id"], name="Legacy prompt", user_prompt="Reply")
    row = isolated_db.create_evaluation(project_id=project["id"], prompt_id=prompt["id"])
    with isolated_db.transaction() as conn:
        conn.execute(
            "UPDATE prompt_studio_evaluations SET test_case_ids = ?, model_configs = ? WHERE id = ?",
            (case_ids, configs, row["id"]),
        )
    await endpoint.run_evaluation_async(row["id"], isolated_db)
    stored = isolated_db.get_evaluation(row["id"])
    assert stored["status"] == "failed" and stored["aggregate_metrics"] is None  # nosec B101
    assert not provider  # nosec B101


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize(
    "selection",
    [
        {"model_configs": [{"provider": "ollama", "model": "first"}, {"model": "second"}]},
        {"config": {"api_endpoint": "ollama", "model_name": "local"}},
    ],
)
def test_ambiguous_dispatch_is_rejected_before_creating_work(studio, monkeypatch, run_async, selection):
    """Never bill the first model alone or default an endpoint override to OpenAI."""
    runtime = AsyncMock()
    monkeypatch.setattr(endpoint._provider_credential_runtime, "ProviderCredentialRuntime", lambda **kw: runtime)
    result = studio.client.post(
        URL, json={**studio.identity, **selection, "test_case_ids": studio.ids, "run_async": run_async}
    )
    assert result.status_code == 422
    runtime.resolve.assert_not_awaited()
    assert studio.db.list_evaluations(**studio.identity)["evaluations"] == []


def test_precomputed_metrics_preserve_multiple_configurations(studio, provider):
    """Provenance can list several models without making inference requests."""
    configs = [{"provider": "ollama", "model_name": "first"}, {"model": "second"}]
    result = studio.client.post(
        URL, json={**studio.identity, "model_configs": configs, "metrics": {"accuracy": 0.75}}
    )
    assert result.status_code == 200, result.text
    for row in (result.json(), *reads(studio, result.json()["id"])):
        assert row["model_configs"] == configs
        assert row["config"] == configs[0]
        assert row["status"] == "completed"
    assert not provider


@pytest.mark.asyncio
async def test_worker_rejects_ambiguous_stored_models_before_resolution(studio):
    """Older rows with multiple model inputs cannot be executed as a single request."""
    runtime = AsyncMock()
    configs = [{"model": "one"}, {"model": "two"}]
    row = studio.db.create_evaluation(**studio.identity, test_case_ids=studio.ids, model_configs=configs)
    await endpoint.run_evaluation_async(row["id"], studio.db, credential_runtime=runtime)
    runtime.resolve.assert_not_awaited()
    runtime.close.assert_awaited_once_with()
    failed = studio.db.get_evaluation(row["id"])
    assert failed["status"] == "failed" and failed["completed_at"] is not None
    assert not failed["test_run_ids"] and failed["model_configs"] == configs


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize(
    "selection",
    [
        {"config": {"provider": "ollama", "model_name": "local-model"}},
        {"model_configs": [{"api_name": "ollama", "model": "local-model"}]},
    ],
)
def test_dispatch_selects_requested_resolver_and_gateway_adapter(studio, monkeypatch, run_async, selection):
    """Exercise the production manager, runner, credential runtime and adapter lookup."""
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import evaluation_manager
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ResolvedByokCredentials
    from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters

    resolutions, adapters, models = [], [], []

    async def resolve(provider, **kwargs):
        resolutions.append(provider)
        return ResolvedByokCredentials(
            provider=provider, api_key=None, app_config={}, credential_fields={}, source="server", allowlisted=True
        )

    class LocalAdapter:
        def chat(self, request, timeout=None):
            models.append(request["model"])
            return {"choices": [{"message": {"content": "red"}}]}

    def adapter_for(provider):
        adapters.append(provider)
        return LocalAdapter()

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(endpoint._testing, "is_test_mode", lambda: False)
    monkeypatch.setattr(evaluation_manager, "is_test_mode", lambda: False)
    monkeypatch.setattr(endpoint._provider_credential_runtime, "resolve_byok_credentials", resolve)
    route_gateway_adapters(monkeypatch, adapter_for)
    result = studio.client.post(
        URL, json={**studio.identity, **selection, "test_case_ids": studio.ids[:1], "run_async": run_async}
    )
    assert result.status_code == 200, result.text
    assert result.json()["status"] == ("running" if run_async else "completed")
    assert resolutions == ["ollama"]
    assert adapters == ["ollama"]
    assert models == ["local-model"]
    detail, listed = reads(studio, result.json()["id"])
    assert detail == listed and detail["status"] == "completed"
