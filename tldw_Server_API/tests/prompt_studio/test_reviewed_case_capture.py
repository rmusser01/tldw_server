"""Reviewed captures keep their source evidence and grade once through Studio."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import require_expected_user
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_test_cases as routes
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner

BASE = "/api/v1/prompt-studio/test-cases"


@pytest.fixture
def studio(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Reviewed answers", user_id="7")
    prompt = db.create_prompt(project["id"], "Assign", user_prompt="Owner: {{q}}")
    app = FastAPI()
    app.include_router(routes.router)

    async def connection():
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[deps.get_prompt_studio_db] = connection
    app.dependency_overrides[deps.get_prompt_studio_user] = lambda: {"user_id": "7", "is_admin": False}
    app.dependency_overrides[deps.get_security_config] = lambda: SimpleNamespace(max_test_cases=1)
    app.dependency_overrides[require_expected_user] = lambda: True
    with TestClient(app) as client:
        yield db, project["id"], prompt["id"], client


def capture(project_id, prompt_id, mode="exact_response"):
    return {
        "project_id": project_id,
        "name": "No owner",
        "description": "No one accepted ownership",
        "inputs": {"q": "edited input"},
        "expected_outputs": {"response": "Unassigned"} if mode == "exact_response" else None,
        "review_capture": {
            "capture_uuid": str(uuid4()),
            "source_prompt_id": prompt_id,
            "grading_mode": mode,
            "run_inputs": {"q": "original input"},
            "observed_output": "Sam",
            "provider": "ollama",
            "model": "test",
        },
    }


def test_capture_concurrent_replay_conflict_detail_and_family(studio):
    db, project, source, client = studio
    body = capture(project, source)
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(lambda _: client.post(BASE + "/create", json=body), range(2)))
    assert [r.status_code for r in replies] == [201, 201]
    case_id = replies[0].json()["data"]["id"]
    assert replies[1].json()["data"]["id"] == case_id
    assert client.post(BASE + "/create", json={**body, "description": "Different"}).status_code == 409
    detail = client.get(f"{BASE}/get/{case_id}").json()["data"]
    assert detail["review_capture"]["run_inputs"] != detail["inputs"]
    assert detail["review_capture"]["observed_output"] == "Sam"
    child = db.create_prompt_version(source, name="Renamed", change_description="revise")
    db.delete_prompt(source, hard_delete=True)
    family = client.get(f"{BASE}/list/{project}", params={"family_prompt_id": child["id"]})
    assert [row["id"] for row in family.json()["data"]] == [case_id]
    assert "observed_output" not in family.text
    assert "observed_output" not in str(db.list_test_cases_for_export(project))
    foreign = db.create_project("Other", user_id="8")
    unrelated = db.create_prompt(foreign["id"], "Assign")
    assert client.post(BASE + "/create", json=capture(project, unrelated["id"])).status_code == 404
    assert client.get(f"{BASE}/list/{project}", params={"family_prompt_id": unrelated["id"]}).status_code == 404


@pytest.mark.parametrize(
    ("mode", "answer", "outcome", "score"),
    [
        ("exact_response", " Unassigned ", "passed", 1.0),
        ("exact_response", "Sam", "failed", 0.0),
        ("human_review", "Sam", "human_review", None),
    ],
)
def test_http_rerun_and_history_share_one_grade(studio, monkeypatch, mode, answer, outcome, score):
    db, project, source, client = studio
    saved = client.post(BASE + "/create", json=capture(project, source, mode))
    assert saved.status_code == 201, saved.text
    case_id = saved.json()["data"]["id"]
    calls = []

    def provider(self, **kwargs):
        calls.append(kwargs["messages_payload"])
        return answer

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    revision = db.create_prompt_version(source, change_description="next")
    response = client.post(
        BASE + "/run",
        json={"prompt_id": revision["id"], "test_case_ids": [case_id], "provider": "ollama", "model": "test"},
    )
    assert response.status_code == 200, response.text
    run = response.json()["results"][0]
    assert len(calls) == 1
    assert db.list_test_runs(project)["pagination"]["total"] == 1
    detail = client.get(f"{BASE}/runs/{run['id']}")
    assert detail.status_code == 200, detail.text
    assert (
        detail.json()["data"]["scores"]
        == run["scores"]
        == {
            "outcome": outcome,
            "grading_mode": mode,
            "aggregate_score": score,
        }
    )


@pytest.mark.asyncio
async def test_manual_only_evaluation_has_no_automatic_winner(studio, monkeypatch):
    db, project, prompt, client = studio
    saved = client.post(BASE + "/create", json=capture(project, prompt, "human_review"))
    case = saved.json()["data"]["id"]
    evaluation = db.create_evaluation(project_id=project, prompt_id=prompt, test_case_ids=[case])
    manager = EvaluationManager(db)
    monkeypatch.setattr(manager, "_call_adapter_text", lambda **kwargs: "Unassigned")
    await manager.run_evaluation_with_existing_record(
        evaluation_id=evaluation["id"],
        prompt_id=prompt,
        test_case_ids=[case],
        model="test",
        provider="ollama",
    )
    metrics = db.get_evaluation(evaluation["id"])["aggregate_metrics"]
    assert metrics["average_score"] is None and metrics["pass_rate"] is None
    assert metrics["unscored"] == 1 and metrics["failed"] == 0
    assert db.list_test_runs(project)["pagination"]["total"] == 1
    assert manager.compare_evaluations([evaluation["id"]])["metrics_comparison"]["best_performer"] is None
