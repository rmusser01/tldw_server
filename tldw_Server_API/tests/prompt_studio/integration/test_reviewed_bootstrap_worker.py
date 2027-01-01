"""Exercise held-out comparisons through the durable processor and real Studio renderer."""

from uuid import uuid4

import pytest
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import OptimizationCreate
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.comparison_scores import matches_checkpointed_report
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.tests.prompt_studio.test_structured_prompt_versions import _make_prompt_definition_payload


async def admit(db, monkeypatch, *, structured=False, exact=True, actor="7"):
    project = db.create_project("Bootstrap", user_id="7")["id"]
    format_args = {"user_prompt": "Assign {{input}}"}
    if structured:
        format_args = {
            "prompt_format": "structured",
            "prompt_schema_version": 1,
            "prompt_definition": _make_prompt_definition_payload("Assign {{input}}"),
        }
    signature = db.create_signature(project, "Output", input_schema=[], output_schema=[{"name": "frozen_owner"}])
    prompt = db.create_prompt(project, "Assign", signature_id=signature["id"], **format_args)
    cases = []
    for i in range(6):
        if not exact:
            cases.append(
                db.create_test_case(
                    project, f"row-{i}", inputs={"input": str(i)}, expected_outputs={"response": "Unassigned"}
                )["id"]
            )
            continue
        row = db.create_reviewed_case(
            project,
            {
                "name": f"row-{i}",
                "inputs": {"input": str(i), "row_id": i},
                "expected_outputs": {"response": "Unassigned"},
            },
            {
                "grading_mode": "exact_response",
                "source_prompt_id": prompt["id"],
                "capture_uuid": str(uuid4()),
                "observed_output": "Sam",
                "run_inputs": {"input": str(i)},
                "provider": "local",
                "model": "test",
            },
            creator="7",
            limit=10,
        )
        cases.append(row["id"])

    queued = []

    def enqueue(adapter, **params):
        queued.append(params["payload"])
        return {"uuid": "test-job"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", enqueue)
    request = OptimizationCreate(
        project_id=project,
        initial_prompt_id=prompt["id"],
        test_case_ids=cases,
        optimization_config={
            "optimizer_type": "bootstrap",
            "target_metric": "aggregate_score",
            "model_config": {"provider": "ollama", "model": "test"},
        },
    )
    scope = {"user_id": actor, "is_admin": True}
    preview = (await api.preview_bootstrap(optimization_data=request, db=db, user_context=scope, _=True)).data
    request.preview_digest = preview["digest"]
    launch = await api.create_optimization(
        optimization_data=request,
        db=db,
        _=True,
        security_config={},
        request=Request({"type": "http", "headers": []}),
        user_context=scope,
        idempotency_key="capture-test",
    )
    opt_id = launch.data["optimization"]["id"]
    return queued[0], opt_id, prompt, preview


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True], ids=["legacy", "structured"])
async def test_worker_uses_approved_examples_and_frozen_answers(isolated_db, monkeypatch, structured):
    db = isolated_db
    payload, opt_id, prompt, preview = await admit(db, monkeypatch, structured=structured)
    db.update_signature(prompt["signature_id"], {"output_schema": [{"name": "edited_owner"}]})
    db.update_test_case(preview["held_out_ids"][0], {"expected_outputs": {"response": "edited after launch"}})
    calls = []

    def provider(self, **kwargs):
        messages = kwargs["messages_payload"]
        calls.append(messages)
        return "Unassigned" if any(m["role"] == "assistant" for m in messages) else "Sam"

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    await JobProcessor(db).process_optimization_job(
        payload, opt_id, holdout_attempt=(1, "lease-one"), validate_holdout_lease=lambda: True
    )
    report = db.get_optimization(opt_id)["final_metrics"]["held_out"]
    assert report["graded_pair_count"] == len(preview["held_out_ids"])
    assert report["gained"] == report["graded_pair_count"]
    assert report["recommended_prompt_id"] == report["candidate_prompt_id"] != prompt["id"]
    assert len(calls) == report["graded_pair_count"] * 2
    assert all("frozen_owner" in str(messages) and "edited_owner" not in str(messages) for messages in calls)
    # Render the persisted version exactly as a later Studio run would.
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor

    saved = db.get_prompt(report["recommended_prompt_id"])
    saved_signature = db.get_signature(saved["signature_id"])
    first_id = preview["held_out_ids"][0]
    rendered = PromptExecutor._build_prompt_request(saved, saved_signature, db.get_test_case(first_id)["inputs"])
    assert rendered["messages"] == calls[1]
    assert db.get_signature(prompt["signature_id"])["output_schema"] == [{"name": "edited_owner"}]
    candidate_state = db.get_bootstrap_state(opt_id)
    demo_ids = {demo["source_case_id"] for demo in candidate_state["demonstrations"]}
    assert all(demo["source_task_digest"] for demo in candidate_state["demonstrations"])
    assert demo_ids and demo_ids <= set(preview["training_ids"])
    assert demo_ids.isdisjoint(preview["held_out_ids"])
    for messages in (rows for rows in calls if any(m["role"] == "assistant" for m in rows)):
        assert all("Unassigned" in m["content"] for m in messages if m["role"] == "assistant")
        assert all("Sam" not in m["content"] and "row_id" not in m["content"] for m in messages)
    again = await JobProcessor(db).process_optimization_job(payload, opt_id)
    assert again["optimized_prompt_id"] == report["recommended_prompt_id"]
    assert len(calls) == report["graded_pair_count"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["cancelled", "access_revoked", "cancel_on_commit"])
async def test_final_checkpoint_cannot_publish_a_stopped_candidate(
    prompt_studio_dual_backend_db, monkeypatch, reason: str
) -> None:
    """Scored pairs are evidence, but only a committed completion can recommend a change."""
    _, db = prompt_studio_dual_backend_db
    payload, opt_id, original, preview = await admit(db, monkeypatch)
    pre_publish = []

    def provider(_self, **kwargs) -> str:
        messages = kwargs["messages_payload"]
        return "Unassigned" if any(m["role"] == "assistant" for m in messages) else "Sam"

    async def stop_after_scoring() -> bool:
        pre_publish.append(db.get_optimization(opt_id)["final_metrics"]["held_out"])
        return reason == "cancelled"

    async def check_access(_actor: str) -> None:
        if pre_publish and reason == "access_revoked":
            raise ValueError("Prompt Studio project access is unavailable")

    async def stop_at_commit(_results: dict) -> None:
        if reason == "cancel_on_commit":
            db.set_optimization_status(opt_id, "cancelled", mark_completed=True)

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    run = JobProcessor(db).process_optimization_job(
        payload, opt_id, holdout_attempt=(1, "last-pair"), validate_holdout_lease=lambda: True,
        before_finalize=stop_after_scoring, before_completion=stop_at_commit, validate_holdout_access=check_access,
    )
    if reason == "access_revoked":
        with pytest.raises(ValueError, match="project access"):
            await run
    else:
        result = await run
        assert result["optimized_prompt_id"] == original["id"]

    row = db.get_optimization(opt_id)
    if reason == "cancel_on_commit":
        reason = "cancelled"
    assert row["status"] == ("cancelled" if reason == "cancelled" else "failed")
    for report, expected in ((pre_publish[0], "running"), (row["final_metrics"]["held_out"], reason)):
        assert report["gained"] == len(preview["held_out_ids"]) > 0
        assert report["recommended_prompt_id"] == original["id"]
        assert report["decision_reason"] == expected


@pytest.mark.asyncio
async def test_demonstrations_cannot_remove_the_held_out_question(isolated_db, monkeypatch):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor

    db = isolated_db
    monkeypatch.setattr(PromptExecutor, "MAX_TOTAL_PROMPT_LENGTH", 128)
    payload, opt_id, original, preview = await admit(db, monkeypatch)
    calls = []

    def provider(self, **kwargs):
        calls.append(kwargs["messages_payload"])
        return "Unassigned"

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    await JobProcessor(db).process_optimization_job(
        payload, opt_id, holdout_attempt=(1, "active"), validate_holdout_lease=lambda: True
    )
    report = db.get_optimization(opt_id)["final_metrics"]["held_out"]
    assert len(calls) == len(preview["held_out_ids"])
    assert report["failed_side_count"] == report["held_out_count"]
    assert all(pair["candidate"]["reason"] == "prompt_length_limit" for pair in report["pairs"])
    assert report["candidate_mean"] is None and report["recommended_prompt_id"] == original["id"]


@pytest.mark.asyncio
async def test_zero_score_training_never_creates_a_candidate(isolated_db, monkeypatch):
    db = isolated_db
    payload, opt_id, original, preview = await admit(db, monkeypatch, exact=False)
    calls = []

    def miss(self, **kwargs):
        calls.append(kwargs["messages_payload"])
        return "Sam"

    monkeypatch.setattr(StudioRunner, "_call_adapter", miss)
    await JobProcessor(db).process_optimization_job(
        payload, opt_id, holdout_attempt=(1, "first"), validate_holdout_lease=lambda: True
    )
    report = db.get_optimization(opt_id)["final_metrics"]["held_out"]
    assert len(calls) == len(preview["training_ids"])
    assert report["decision_reason"] == "no_usable_demonstrations"
    assert report["candidate_prompt_id"] is None and report["recommended_prompt_id"] == original["id"]
    assert report["not_run_side_count"] == 2 * report["held_out_count"]
    state = db.get_bootstrap_state(opt_id)
    assert state["training_exhausted"] is True
    assert matches_checkpointed_report(state, report)
    assert not matches_checkpointed_report({**state, "training_exhausted": False}, report)


@pytest.mark.asyncio
async def test_resume_reuses_candidate_and_keeps_a_timeout_out_of_means(isolated_db, monkeypatch):
    db = isolated_db
    payload, opt_id, original, _ = await admit(db, monkeypatch)
    calls = []

    def provider(self, **kwargs):
        calls.append(kwargs["messages_payload"])
        if len(calls) == 2:
            raise TimeoutError("fixture timeout")
        return "Unassigned"

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    # Lose the lease just after the first checkpoint is durable.
    owner = [True]
    checkpoint = db.checkpoint_bootstrap_side

    def finish_one(*args, **kwargs):
        written = checkpoint(*args, **kwargs)
        owner[0] = False
        return written

    with monkeypatch.context() as m:
        m.setattr(db, "checkpoint_bootstrap_side", finish_one)
        with pytest.raises(RuntimeError, match="lease"):
            await JobProcessor(db).process_optimization_job(
                payload,
                opt_id,
                holdout_attempt=(1, "first"),
                validate_holdout_lease=lambda: owner[0],
                manage_failure_status=False,
            )
    db.update_signature(original["signature_id"], {"output_schema": [{"name": "changed_on_retry"}]})
    candidate = db.get_bootstrap_state(opt_id)["candidate_id"]
    assert candidate and len(calls) == 1
    await JobProcessor(db).process_optimization_job(
        payload, opt_id, holdout_attempt=(2, "redelivery"), validate_holdout_lease=lambda: True
    )
    report = db.get_optimization(opt_id)["final_metrics"]["held_out"]
    assert report["candidate_prompt_id"] == candidate and len(calls) == 4
    assert all("frozen_owner" in str(messages) and "changed_on_retry" not in str(messages) for messages in calls)
    assert report["graded_pair_count"] == report["failed_side_count"] == 1
    assert report["baseline_mean"] is None and report["candidate_mean"] is None
    assert report["recommended_prompt_id"] == original["id"]
    assert matches_checkpointed_report(db.get_bootstrap_state(opt_id), report)
    assert not matches_checkpointed_report(db.get_bootstrap_state(opt_id), {**report, "graded_pair_count": 9})
