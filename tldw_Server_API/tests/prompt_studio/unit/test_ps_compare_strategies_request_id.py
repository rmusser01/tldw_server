import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def override_db_dependency(app, monkeypatch, isolated_db):
    from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps

    db = isolated_db
    project = db.create_project("Comparison", user_id="1")
    prompt = db.create_prompt(project["id"], "Review", user_prompt="Review {{q}}")
    cases = [db.create_test_case(project["id"], name=str(i), inputs={"q": str(i)},
                                 expected_outputs={"response": "reviewed"}) for i in range(4)]


    async def _override_db():
        return db

    app.dependency_overrides[deps.get_prompt_studio_db] = _override_db

    # Permit write access without real checks for this unit test
    async def _ok(*args, **kwargs):
        return True

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps.require_project_write_access", _ok, raising=True)

    yield db, project["id"], prompt["id"], [case["id"] for case in cases]
    app.dependency_overrides.pop(deps.get_prompt_studio_db, None)


def test_compare_strategies_propagates_request_id_for_each_job(app, monkeypatch, override_db_dependency):


    db, project_id, prompt_id, case_ids = override_db_dependency
    captured_payloads = []

    # Patch Prompt Studio Jobs adapter to capture each payload
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter as ps_jobs

    def fake_create_job(  # noqa: D401
        self,
        *,
        user_id=None,
        job_type=None,
        entity_id=None,
        payload=None,
        project_id=None,
        priority=5,
        max_retries=3,
        request_id=None,
        trace_id=None,
        idempotency_key=None,
    ):
        captured_payloads.append(payload)
        return {"id": 9000 + len(captured_payloads), "status": "queued"}

    monkeypatch.setattr(ps_jobs.PromptStudioJobsAdapter, "create_job", fake_create_job, raising=True)

    client = TestClient(app)
    strategies = ["iterative", "mipro", "bootstrap"]
    r = client.post(
        "/api/v1/prompt-studio/optimizations/compare-strategies",
        json={
            "prompt_id": prompt_id,
            "test_case_ids": case_ids,
            "strategies": strategies,
            "model_configuration": {
                "provider": "openai",
                "model_name": "gpt-4o-mini",
            },
        },
        headers={
            "X-API-KEY": "test-api-key-12345",
            "X-Request-ID": "req-ps-compare-001",
        },
    )
    assert r.status_code == 200, r.text
    assert len(captured_payloads) == len(strategies)
    assert all(p.get("request_id") == "req-ps-compare-001" for p in captured_payloads)
    assert [p.get("optimization_uuid") for p in captured_payloads] == [
        db.get_optimization(i)["uuid"] for i in r.json()["data"]["optimization_ids"]
    ]


def test_compare_strategies_mixed_case_request_id_header(app, monkeypatch, override_db_dependency):


    db, project_id, prompt_id, case_ids = override_db_dependency
    captured_payloads = []

    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter as ps_jobs

    def fake_create_job(  # noqa: D401
        self,
        *,
        user_id=None,
        job_type=None,
        entity_id=None,
        payload=None,
        project_id=None,
        priority=5,
        max_retries=3,
        request_id=None,
        trace_id=None,
        idempotency_key=None,
    ):
        captured_payloads.append(payload)
        return {"id": 8000 + len(captured_payloads), "status": "queued"}

    monkeypatch.setattr(ps_jobs.PromptStudioJobsAdapter, "create_job", fake_create_job, raising=True)

    client = TestClient(app)
    r = client.post(
        "/api/v1/prompt-studio/optimizations/compare-strategies",
        json={
            "prompt_id": prompt_id,
            "test_case_ids": case_ids[-2:],
            "strategies": ["iterative", "mipro"],
            "model_configuration": {
                "provider": "openai",
                "model_name": "gpt-4o-mini",
            },
        },
        headers={
            "X-API-KEY": "test-api-key-12345",
            "x-request-id": "req-ps-compare-mixed-01",  # mixed-case header
        },
    )
    assert r.status_code == 200, r.text
    assert len(captured_payloads) == 2
    assert all(
        payload.get("request_id") == "req-ps-compare-mixed-01"
        for payload in captured_payloads
    )


def test_compare_rejects_unsupported_strategy_before_side_effects(
    app,
    monkeypatch,
    override_db_dependency,
):
    db, project_id, prompt_id, case_ids = override_db_dependency
    captured_payloads = []

    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import jobs_adapter as ps_jobs

    def fake_create_job(self, **kwargs):
        captured_payloads.append(kwargs.get("payload"))
        return {"id": 7001, "status": "queued"}

    monkeypatch.setattr(
        ps_jobs.PromptStudioJobsAdapter,
        "create_job",
        fake_create_job,
        raising=True,
    )

    client = TestClient(app)
    response = client.post(
        "/api/v1/prompt-studio/optimizations/compare-strategies",
        json={
            "prompt_id": prompt_id,
            "test_case_ids": case_ids[:1],
            "strategies": ["iterative", "quantum_search"],
        },
        headers={"X-API-KEY": "test-api-key-12345"},
    )

    assert response.status_code == 422
    assert db.list_optimizations(project_id=project_id)["pagination"]["total"] == 0
    assert captured_payloads == []
