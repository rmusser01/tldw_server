"""Optimization iteration JSON fields through the mounted API and both native stores."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import get_prompt_studio_db, get_prompt_studio_user
from tldw_Server_API.app.api.v1.endpoints.prompt_studio.prompt_studio_optimization import router

pytestmark = pytest.mark.integration


@pytest.fixture
def iterations_api(prompt_studio_dual_backend_db):
    engine, db = prompt_studio_dual_backend_db
    project = db.create_project("Iteration history", user_id="7")
    prompt = db.create_prompt(project["id"], "Prompt", user_prompt="{x}")
    optimization = db.create_optimization(
        project_id=project["id"], name="Test", initial_prompt_id=prompt["id"], optimizer_type="mipro",
    )
    app = FastAPI()
    app.include_router(router)

    async def leased_db():
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[get_prompt_studio_db] = leased_db
    app.dependency_overrides[get_prompt_studio_user] = lambda: {"user_id": "7", "is_admin": False}
    with TestClient(app) as client:
        yield engine, db, client, f"/api/v1/prompt-studio/optimizations/iterations/{optimization['id']}"


def test_iteration_post_and_list_preserve_objects_empty_and_null(iterations_api):
    _, _, client, url = iterations_api
    fields = [
        {"prompt_variant": {"nested": {"literal": '{"v":1}'}}, "metrics": {"score": 0}},
        {"prompt_variant": {}, "metrics": {}}, {"prompt_variant": None, "metrics": None}, {},
    ]
    expected = [(row.get("prompt_variant"), row.get("metrics")) for row in fields]
    for number, field in enumerate(fields, 1):
        result = client.post(url, json={"iteration_number": number, **field})
        assert result.status_code == 200, result.text
        record = result.json()["data"]
        assert (record["prompt_variant"], record["metrics"]) == expected[number - 1]

    result = client.get(url)
    assert result.status_code == 200, result.text
    assert [(r["prompt_variant"], r["metrics"]) for r in result.json()["data"]["iterations"]] == expected
    assert client.post(url, json={"iteration_number": 5, "metrics": '{"score":1}'}).status_code == 422


def test_iteration_list_normalizes_individual_historical_fields_without_rewriting(iterations_api):
    engine, db, client, url = iterations_api
    # Parameters here are JSON documents, as written by an older producer.
    cases = [
        (' { "literal": "{text}" } ', json.dumps('{"looks":"structured"}'), {"literal": "{text}"}, None),
        ("[]", "{}", None, {}), ("false", "7", None, None), (None, '{"valid":true}', None, {"valid": True}),
    ]
    if engine == "sqlite":
        # SQLite's JSON affinity also accepts malformed text and arbitrary BLOBs.
        cases.extend([
            ('{"sibling":1}', "{bad json", {"sibling": 1}, None),
            (b"\xff\xfe", '{"ok":1}', None, {"ok": 1}),
            ('{"notfinite":NaN}', r'{"surrogate":"\ud800"}', None, None),
        ])

    for number, (variant, metrics, _, _) in enumerate(cases, 1):
        created = client.post(url, json={"iteration_number": number})
        assert created.status_code == 200, created.text
        with db.transaction() as conn:
            db._cursor_exec(
                conn,
                "UPDATE prompt_studio_optimization_iterations SET prompt_variant=?, metrics=? WHERE id=?",
                (variant, metrics, created.json()["data"]["id"]),
            )
    select = "SELECT prompt_variant, metrics FROM prompt_studio_optimization_iterations ORDER BY iteration_number"
    with db.transaction() as conn:
        before = [tuple(row) for row in db._cursor_exec(conn, select).fetchall()]
    result = client.get(url)
    assert result.status_code == 200, result.text
    assert [(r["prompt_variant"], r["metrics"]) for r in result.json()["data"]["iterations"]] == [
        (variant, metrics) for _, _, variant, metrics in cases
    ]
    with db.transaction() as conn:
        assert [tuple(row) for row in db._cursor_exec(conn, select).fetchall()] == before
