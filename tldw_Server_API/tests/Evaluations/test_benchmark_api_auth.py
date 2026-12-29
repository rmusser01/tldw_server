"""Benchmark API routes must require evals.read / evals.manage (TASK-13399).

The ratchet fix in route_auth_ratchet.py made these routes visible for the
first time: list/info/samples had no auth dependency at all, and run/
simpleqa-evaluate had only a rate limiter (not an authenticator). Mirrors the
auth test pattern already used for evaluations_datasets.py.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_auth
from tldw_Server_API.app.api.v1.router_registry import iter_admin_router_specs, register_router_specs
from tldw_Server_API.app.core.AuthNZ.permissions import EVALS_MANAGE, EVALS_READ
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

pytestmark = pytest.mark.unit


def _make_app(*, enabled: bool = True) -> FastAPI:
    """Return a standalone app mounting only the benchmarks router."""
    app = FastAPI()
    specs = [spec for spec in iter_admin_router_specs() if spec.route_key == "benchmarks"]
    with patch("tldw_Server_API.app.core.config.route_enabled", return_value=enabled) as gate:
        assert register_router_specs(app, specs) == int(enabled)
    gate.assert_called_once_with("benchmarks", default_stable=False)
    return app


def _override_user(app: FastAPI, permissions: list[str], user_id: int = 1) -> None:
    """Override the app's eval auth deps with a fake user holding ``permissions``."""

    async def _verify_api_key_override() -> str:
        """Stand in for API-key verification; the test never checks the key itself."""
        return f"user_{user_id}"

    async def _get_user_override() -> User:
        """Return a fake authenticated user whose permissions the test controls live."""
        return User(
            id=user_id,
            username="tester",
            email=None,
            is_active=True,
            permissions=list(permissions),
            is_admin=False,
        )

    app.dependency_overrides[evaluations_auth.verify_api_key] = _verify_api_key_override
    app.dependency_overrides[evaluations_auth.get_eval_request_user] = _get_user_override


def test_read_routes_reject_unauthenticated_requests() -> None:
    """GET list/info/samples must 401 without credentials."""
    app = _make_app()
    with TestClient(app) as client:
        assert client.get("/api/v1/benchmarks/list").status_code == 401
        assert client.get("/api/v1/benchmarks/demo/info").status_code == 401
        assert client.get("/api/v1/benchmarks/demo/samples").status_code == 401


def test_run_routes_reject_unauthenticated_requests() -> None:
    """POST run/simpleqa-evaluate must 401 without credentials."""
    app = _make_app()
    with TestClient(app) as client:
        assert client.post("/api/v1/benchmarks/demo/run", json={}).status_code == 401
        assert (
            client.post(
                "/api/v1/benchmarks/simpleqa/evaluate",
                params={"question": "2+2?"},
            ).status_code
            == 401
        )


def test_read_routes_reject_missing_evals_read_permission() -> None:
    """GET list must 403 without evals.read and 200 with it."""
    app = _make_app()
    current_permissions: list[str] = []
    _override_user(app, current_permissions)

    with TestClient(app) as client:
        current_permissions[:] = []
        forbidden = client.get("/api/v1/benchmarks/list")
        assert forbidden.status_code == 403

        current_permissions[:] = [EVALS_READ]
        allowed = client.get("/api/v1/benchmarks/list")
        assert allowed.status_code == 200, allowed.text


def test_evals_read_is_not_enough_to_run_a_benchmark() -> None:
    """evals.read alone must not satisfy the run/evaluate routes' evals.manage gate."""
    app = _make_app()
    current_permissions: list[str] = [EVALS_READ]
    _override_user(app, current_permissions)

    with TestClient(app) as client:
        run_forbidden = client.post("/api/v1/benchmarks/demo/run", json={})
        assert run_forbidden.status_code == 403

        evaluate_forbidden = client.post(
            "/api/v1/benchmarks/simpleqa/evaluate",
            params={"question": "2+2?"},
        )
        assert evaluate_forbidden.status_code == 403


def test_run_routes_accept_evals_manage_permission(monkeypatch) -> None:
    """evals.manage must pass the auth layer for both run and simpleqa-evaluate."""
    app = _make_app()
    grader = _grader(monkeypatch, "GRADE: correct\nEXPLANATION: Arithmetic")
    current_permissions: list[str] = [EVALS_MANAGE]
    _override_user(app, current_permissions)

    with TestClient(app) as client:
        # A nonexistent benchmark name clears the auth layer and 404s on lookup,
        # proving the permission check itself is not what's blocking the request.
        run_resp = client.post("/api/v1/benchmarks/does-not-exist/run", json={})
        assert run_resp.status_code == 404, run_resp.text

        evaluate_resp = client.post(
            "/api/v1/benchmarks/simpleqa/evaluate",
            params={"question": "2+2?"},
            json=_ANSWER,
        )
        assert evaluate_resp.status_code == 200, evaluate_resp.text
        assert evaluate_resp.json()["grade"] == "correct"
        grader.assert_awaited_once()


@pytest.mark.parametrize(
    ("body", "stored", "expected", "asks"),
    [({}, "openai", 404, ["openai"]), ({}, "anthropic", 402, ["openai"]), ({"api_key": "sk-raw"}, "openai", 402, [])],
    ids=["own-key", "server-key", "raw-api-key"],
)
def test_run_route_names_its_provider_to_the_llm_quota(monkeypatch, body, stored, expected, asks) -> None:
    """The standalone run route checks the LLM quota before it looks up the benchmark (TASK-13638), naming its
    provider: a run on the user's own key goes on to the benchmark lookup (here a 404); a run on the server's key,
    or on a raw ``api_key`` (which counts, so the route names no provider), gets the 402 (TASK-15426)."""
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work, users_own_key

    refuse_llm_work(monkeypatch)
    asked = users_own_key(monkeypatch, stored)
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])

    with TestClient(app) as client:
        response = client.post("/api/v1/benchmarks/does-not-exist/run", json=body)

    assert asked == asks
    if expected == 402:
        assert_llm_quota_402(response)
    else:
        assert response.status_code == expected, response.text


def test_a_run_saved_by_default_is_stored_for_its_user(monkeypatch, tmp_path) -> None:
    """A run with ``save_results`` (the default) returns 200 and is stored in the user's own evaluations database
    under their id. The route stored its rate limiter as ``user_id``, so ``json.dumps`` failed with a 500 after every
    item's LLM calls had run (TASK-15426, review of PR B)."""
    import asyncio
    import json
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager

    async def _evaluate(_manager, **_kwargs):
        return {"score": 0.8, "explanation": "ok"}

    item = {
        "name": "m",
        "description": "d",
        "evaluation_prompt": "{q}",
        "input_data": {"q": "q"},
        "scoring_criteria": {},
    }
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry",
        lambda: SimpleNamespace(
            get=lambda _name: SimpleNamespace(evaluation_type="demo"),
            create_evaluator=lambda _name: SimpleNamespace(format_for_custom_metric=lambda _item: item),
        ),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset", lambda *_a, **_k: [{"q": "q"}]
    )
    monkeypatch.setattr(EvaluationManager, "evaluate_custom_metric", _evaluate)
    app = _make_app()
    ids = {}
    for owner in (7, 8):
        _override_user(app, [EVALS_MANAGE], user_id=owner)
        with TestClient(app) as client:
            response = client.post("/api/v1/benchmarks/demo/run", json={"limit": 1})
        assert response.status_code == 200, response.text
        ids[owner] = response.json()["evaluation_id"]
        assert ids[owner]

    for owner, other in ((7, 8), (8, 7)):
        manager = EvaluationManager(user_id=owner)
        stored = asyncio.run(manager.get_evaluation(ids[owner]))
        assert stored and json.loads(stored["metadata"])["user_id"] == str(owner)
        assert asyncio.run(manager.get_evaluation(ids[other])) is None


_SIMPLEQA = "/api/v1/benchmarks/simpleqa/evaluate"
_ANSWER = {"expected_answer": "4", "model_response": "four"}


def _grader(monkeypatch, reply):
    """Keep the prompt and grade parser real and replace the remote provider."""
    from tldw_Server_API.app.core.Evaluations import qa_recipe_runner

    call = AsyncMock(return_value={"choices": [{"message": {"content": reply}}]})
    monkeypatch.setattr(qa_recipe_runner, "perform_chat_api_call_async", call)
    return call


def test_benchmarks_are_optional():
    with TestClient(_make_app(enabled=False)) as client:
        assert client.get("/api/v1/benchmarks/list").status_code == 404
        assert client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER).status_code == 404


@pytest.mark.parametrize(("strict", "grade"), [(True, "incorrect"), (False, "not_attempted")])
def test_grade_one_supplied_response_on_personal_key(monkeypatch, strict, grade):
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    )
    from tldw_Server_API.tests.helpers.llm_quota import refuse_llm_work, users_own_key

    app = _make_app()
    _override_user(app, [EVALS_MANAGE], user_id=7)
    refuse_llm_work(monkeypatch)
    requested = users_own_key(monkeypatch)
    grader = _grader(monkeypatch, f"GRADE: {grade}\nEXPLANATION: judged")
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?", "strict_grading": strict}, json=_ANSWER)
    assert response.status_code == 200, response.text
    assert response.json() == {"question": "2+2?", "grade": grade, "explanation": "judged"}
    grader.assert_awaited_once()
    kwargs = grader.await_args.kwargs
    assert requested == ["openai"]
    assert kwargs[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] is not None
    assert kwargs["llm_surface"] == "internal.eval_judge"
    prompt = kwargs["messages"][-1]["content"]
    assert "Question: 2+2?" in prompt and "Expected Answer: 4" in prompt and "Model Answer: four" in prompt
    assert ("Any factual inaccuracy" in prompt) is strict


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"model_response": "four"},
        {"expected_answer": "4"},
        {**_ANSWER, "model_response": "  "},
        {**_ANSWER, "expected_answer": ""},
    ],
)
def test_missing_answer_cannot_be_graded(monkeypatch, payload):
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    grader = _grader(monkeypatch, "GRADE: correct")
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=payload)
    assert response.status_code == 422
    grader.assert_not_awaited()


def test_simpleqa_respects_quota_before_grading(monkeypatch):
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work, users_own_key

    refuse_llm_work(monkeypatch)
    users_own_key(monkeypatch, "groq")
    grader = _grader(monkeypatch, "GRADE: correct")
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert_llm_quota_402(response)
    grader.assert_not_awaited()


@pytest.mark.parametrize("failure", ["no-grade", "truncated", "unavailable"])
def test_unusable_judge_response_does_not_invent_a_grade(monkeypatch, failure):
    grader = _grader(monkeypatch, "private marker")
    if failure == "unavailable":
        grader.side_effect = RuntimeError("private marker")
    elif failure == "truncated":
        grader.return_value = {"choices": [{"message": {"content": "GRADE: correct"}, "finish_reason": "length"}]}
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert response.status_code == 502
    assert "private marker" not in response.text
    assert "grade" not in response.json()
    grader.assert_awaited_once()


def test_simpleqa_without_grader_is_unavailable(monkeypatch):
    import sys

    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    monkeypatch.setitem(sys.modules, "tldw_Server_API.app.core.Evaluations.qa_recipe_runner", None)
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert response.status_code == 503
    assert response.json() == {"detail": "SimpleQA grader unavailable"}


def test_simpleqa_preserves_quota_refusal_at_dispatch(monkeypatch):
    from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError

    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    grader = _grader(monkeypatch, "")
    grader.side_effect = LLMQuotaExceededError(
        category="llm_tokens_per_month", current=5, limit=5, message="quota reached", retry_after=60
    )
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert response.status_code == 402
    assert response.json()["detail"]["error"] == "limit_exceeded"
    grader.assert_awaited_once()


@pytest.mark.parametrize(
    ("error_code", "expected_status"),
    [("provider_disabled", 403), ("credential_store_unavailable", 503)],
)
def test_simpleqa_preserves_admin_provider_policy_refusals(monkeypatch, error_code, expected_status):
    from tldw_Server_API.app.core.exceptions import ChatConfigurationError

    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    grader = _grader(monkeypatch, "")
    grader.side_effect = ChatConfigurationError("admin refused", provider="openai", error_code=error_code)
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert detail["error_code"] == error_code
    assert detail["message"]
    grader.assert_awaited_once()


def test_simpleqa_returns_400_for_content_filtered_judge_reply(monkeypatch):
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    grader = _grader(monkeypatch, "")
    grader.return_value = {"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}
    with TestClient(app) as client:
        response = client.post(_SIMPLEQA, params={"question": "2+2?"}, json=_ANSWER)
    assert response.status_code == 400
    assert "content filter" in response.json()["detail"].lower()
    grader.assert_awaited_once()


@pytest.mark.rate_limit
@pytest.mark.parametrize("route", [_SIMPLEQA, "/api/v1/benchmarks/unknown/run"])
async def test_resource_governor_limits_benchmark_work(monkeypatch, tmp_path, route):
    """Use the shipped route map and a one-request evaluation bucket."""
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
    from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware
    from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader, PolicyReloadConfig

    monkeypatch.delenv("RG_POLICY_PATH", raising=False)
    shipped = Path(__file__).resolve().parents[2] / "Config_Files" / "resource_governor_policies.yaml"
    config = yaml.safe_load(shipped.read_text())
    config["policies"]["evals.default"] = {"requests": {"rpm": 1, "burst": 1.0}, "scopes": ["ip"]}
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(config))
    loader = PolicyLoader(path, PolicyReloadConfig(enabled=False))
    await loader.load_once()
    app = _make_app()
    _override_user(app, [EVALS_MANAGE])
    app.add_middleware(RGSimpleMiddleware)
    app.state.rg_policy_loader = loader
    app.state.rg_governor = MemoryResourceGovernor(policy_loader=loader)
    grader = _grader(monkeypatch, "GRADE: correct")
    with TestClient(app) as client:
        responses = [client.post(route, params={"question": "2+2?"}, json=_ANSWER) for _ in range(2)]
    assert responses[0].status_code == (200 if route == _SIMPLEQA else 404)
    assert responses[1].status_code == 429
    assert responses[1].json()["policy_id"] == "evals.default"
    assert grader.await_count == int(route == _SIMPLEQA)
