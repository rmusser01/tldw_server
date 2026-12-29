"""Exercise the saved-version wire contract through FastAPI on both Studio stores."""

import json
import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_scores import VARIANTS
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import selection
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_worker import (
    PromptStudioJobsAdapter,
    StudioRunner,
    process,
)

ROOT = "/api/v1/prompt-studio"
OPT = ROOT + "/optimizations"
pytestmark = pytest.mark.integration


def install_provider(monkeypatch):
    """Use a distinct response per cell with only the combined version correct."""
    payloads, calls = [], []

    def enqueue(self, **kwargs):
        payloads.append(kwargs["payload"])
        return {"uuid": str(uuid4())}

    def respond(self, **kwargs):
        messages = kwargs["messages_payload"]
        assert (kwargs["provider"], kwargs["model"], kwargs["temperature"], kwargs["max_tokens"]) == (
            "ollama",
            "test",
            0.7,
            1000,
        )
        text = messages[-1]["content"]
        role = "rewrite" if "Who owns" in text else "original"
        if any(m["role"] == "assistant" for m in messages):
            role += "_examples"
        answer = f"{role} for {text.strip().rstrip('?')[-1]}"
        calls.append((answer, messages))
        return answer

    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", enqueue)
    monkeypatch.setattr(StudioRunner, "_call_adapter", respond)
    return payloads, calls


def contract_selection(db, owner):
    """Prepare training and held-out cases with deterministic expected answers."""
    data = selection(db, owner=owner)
    for index, cid in enumerate(data["test_case_ids"]):
        db.update_test_case(cid, {"expected_outputs": {"response": f"rewrite_examples for {index}"}})
    return data


def unpack(response):
    """Require a successful Studio envelope."""
    assert response.status_code in (200, 201), response.text[:240]
    assert response.json()["success"]
    return response.json()["data"]


def replay(client, db, monkeypatch, owner, headers):
    """Recover one accepted job and inspect every answer over HTTP."""
    payloads, calls = install_provider(monkeypatch)
    data = contract_selection(db, owner)
    preview = unpack(client.post(OPT + "/ablation/preview", json=data, headers=headers))
    assert preview["evaluation_count"] == 8 and not calls and not payloads
    assert set(preview["example_ids"]) <= set(preview["training_ids"])
    assert not set(preview["example_ids"]) & set(preview["held_out_ids"])
    approved = dict(data, preview_digest=preview["digest"], approved_examples_digest=preview["examples_digest"])
    submit = {**headers, "Idempotency-Key": str(uuid4())}
    url = OPT + "/ablation/create"
    receipt = unpack(client.post(url, json=approved, headers=submit))
    oid = receipt["optimization"]["id"]
    assert "examples" not in receipt["optimization"]["final_metrics"]["held_out"]
    monkeypatch.setattr(PromptStudioJobsAdapter, "get_latest_job_for_entity", lambda *args, **kwargs: None)
    monkeypatch.setattr(PromptStudioJobsAdapter, "list_jobs_for_entity", lambda *args, **kwargs: [])

    def check_history(status):
        history = unpack(client.get(f"{OPT}/history/{oid}", headers=headers))
        assert history["progress"]["status"] == status
        summary = history["optimization"]["final_metrics"]["held_out"]
        assert summary["protocol"] == "studio_ablation_v1"
        assert {"examples", "rows", "digest", "example_ids", "examples_digest"}.isdisjoint(summary)

    check_history("pending")
    monkeypatch.delenv("TLDW_PS_ABLATION_ENABLED")
    retry = unpack(client.post(url, json=approved, headers=submit))
    assert retry["optimization"]["id"] == oid and retry["job_id"] == receipt["job_id"]
    assert len(payloads) == 1
    client.portal.call(process, db, payloads[0], oid)
    assert len(calls) == 8
    check_history("completed")
    detail = f"{OPT}/get/{oid}"
    record = unpack(client.get(detail, headers=headers))
    held = record["final_metrics"]["held_out"]
    assert record["status"] == "completed"
    assert held["complete_count"] == held["held_out_count"] == 2
    assert held["examples"] == preview["examples"]
    assert held["recommended_prompt_id"] == held["variants"]["rewrite_examples"]["prompt_id"]
    assert [r["case_id"] for r in held["rows"]] == preview["held_out_ids"]
    dispatched = dict(calls)
    assert len(dispatched) == 8
    runs = []
    for row in held["rows"]:
        cid = row["case_id"]
        index = data["test_case_ids"].index(cid)
        assert row["grader"] == "exact_response"
        demos = []
        for source in ("original", "rewrite"):
            messages = dispatched[f"{source}_examples for {index}"]
            assert messages[-1:] == dispatched[f"{source} for {index}"]
            demos.append(messages[:-1])
        assert demos[0] == demos[1] and len(demos[0]) == 2 * len(preview["examples"])
        for demo_index, example in enumerate(preview["examples"]):
            question, answer = demos[0][2 * demo_index : 2 * demo_index + 2]
            assert (question["role"], answer["role"]) == ("user", "assistant")
            assert json.loads(question["content"].removeprefix("Example input: ")) == example["inputs"]
            assert json.loads(answer["content"].removeprefix("Example output: ")) == example["outputs"]
        for role in VARIANTS:
            cell = row["cells"][role]
            run = unpack(client.get(f"{ROOT}/test-cases/runs/{cell['run_id']}", headers=headers))
            assert run["ablation"] == {
                "optimization_uuid": record["uuid"],
                "case_id": cid,
                "variant": role,
                "protocol": "studio_ablation_v1",
                "preview_digest": preview["digest"],
                "prompt_id": held["variants"][role]["prompt_id"],
            }
            assert run["inputs"] == {"q": str(index)}
            assert run["outputs"]["response"] == f"{role} for {index}"
            assert run["scores"]["aggregate_score"] == cell["score"] == int(role == "rewrite_examples")
            runs.append(run)
    assert len({r["id"] for r in runs}) == 8
    assert unpack(client.get(detail, headers=headers))["final_metrics"]["held_out"] == held
    assert len(calls) == 8
    return {"request": data, "preview": preview, "receipt": receipt, "record": record, "runs": runs}


def comparable_wire(result: dict) -> dict:
    """Normalize generated identities and clock measurements, retaining all numeric case/run IDs."""

    record = result["record"]
    preview = result["preview"]
    # Both approval identifiers bind generated revision timestamps. Replace each
    # consistently so mismatched references anywhere in the capture still fail.
    encoded = json.dumps(result)
    for raw, marker in ((record["uuid"], "OPT"), (preview["digest"], "SPLIT"), (preview["examples_digest"], "DEMOS")):
        assert raw
        encoded = encoded.replace(raw, marker)
    data = json.loads(encoded)
    job = data["receipt"]
    UUID(job["job_id"])
    job["job_id"] = "JOB"
    for entry in [job["optimization"], data["record"], *data["runs"]]:
        for field in ("started_at", "completed_at", "updated_at", "created_at", "execution_time_ms"):
            if entry.get(field) is not None:
                entry[field] = "TIME"
    for run in data["runs"]:
        UUID(run["uuid"])
        run["uuid"] = "RUN"
    for variant in data["record"]["final_metrics"]["held_out"]["variants"].values():
        latency = variant["usage"]["latency_ms"]
        assert latency["mean"] >= 0
        latency["mean"] = "TIME"
    return data


def test_http_contract(prompt_studio_dual_backend_db, monkeypatch):
    """Shared route contract for SQLite and PostgreSQL."""

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization, prompt_studio_test_cases
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    backend, db = prompt_studio_dual_backend_db
    app = FastAPI()
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=7)
    app.include_router(prompt_studio_optimization.router)
    app.include_router(prompt_studio_test_cases.router)
    app.dependency_overrides[deps.get_prompt_studio_db] = lambda: db
    monkeypatch.setattr(deps, "get_current_active_user", lambda: {"id": 7})
    with TestClient(app) as client:
        result = replay(client, db, monkeypatch, "7", {"X-TLDW-Expected-User-ID": "7"})
    if backend == "sqlite":
        capture = comparable_wire(result)
        if fixture := os.getenv("TLDW_PS_CHATBOOK_ABLATION_FIXTURE"):
            expected = json.loads(Path(fixture).read_text(encoding="utf-8"))
            assert capture == comparable_wire(expected)


@pytest.mark.asyncio
async def test_foreign_original_cannot_be_checkpointed_or_published(prompt_studio_dual_backend_db, monkeypatch):
    """Same case, version, grade and preview, but a run from a different experiment."""
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_worker import publish
    from tldw_Server_API.tests.prompt_studio.integration.test_ablation_worker import experiment

    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    first, oid, _, preview = await experiment(db, monkeypatch, data)
    await process(db, first, oid)
    second, other, _, again = await experiment(db, monkeypatch, data, "second")
    assert preview["held_out_ids"] == again["held_out_ids"]
    cid = preview["held_out_ids"][0]
    foreign = db.get_bootstrap_state(oid)["sides"][str(cid)]["original"]
    checkpoint = db.checkpoint_bootstrap_side
    attempts = []

    def check(opt_id, **kwargs):
        if kwargs["case_id"] == cid and kwargs["side"] == "original":
            assert foreign["score"] == kwargs["outcome"]["score"]
            with pytest.raises(ValueError, match="run identity"):
                checkpoint(opt_id, **{**kwargs, "outcome": foreign})
            attempts.append(opt_id)
        return checkpoint(opt_id, **kwargs)

    monkeypatch.setattr(db, "checkpoint_bootstrap_side", check)

    async def before_completion(result):
        state = db.get_bootstrap_state(other)
        state["sides"][str(cid)]["original"] = foreign
        with pytest.raises(ValueError, match="run identity"):
            publish(db, state, (state["attempt"], state["lease"]), lambda: True)
        attempts.append(other)

    await process(db, second, other, before_completion=before_completion)
    assert attempts == [other, other]
