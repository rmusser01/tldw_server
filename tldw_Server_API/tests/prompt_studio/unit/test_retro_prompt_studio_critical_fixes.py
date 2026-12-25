"""Regression tests for retroactive Prompt Studio fixes (#5230, #5218, #5201 / TASK-17868)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_reports import (
    EvaluationReportGenerator,
    ReportManager,
    _stored_json,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services import jobs_worker
from tldw_Server_API.app.core.Prompt_Management.structured_prompts.assembler import (
    StructuredPromptAssemblyError,
    assemble_prompt_definition,
)


@pytest.mark.unit
def test_mark_retry_pending_clears_timestamps_without_input_error(tmp_path) -> None:
    """_mark_retry_pending_safely uses clear_started_at/clear_completed_at cleanly (#5230 C1)."""
    db = PromptStudioDatabase(str(tmp_path / "ps.db"), "client")
    try:
        project = db.create_project(name="P1", description="d")
        prompt = db.create_prompt(
            project_id=project["id"],
            name="Pr1",
            system_prompt="sys",
            user_prompt="usr",
        )
        opt = db.create_optimization(
            project_id=project["id"],
            name="Opt1",
            initial_prompt_id=prompt["id"],
            optimizer_type="iterative",
            optimization_config={"max_iterations": 1},
        )
        running = db.update_optimization(
            opt["id"],
            {"status": "running"},
            set_started_at=True,
        )
        assert running["started_at"] is not None

        processor = SimpleNamespace(db=db)
        err = jobs_worker.PromptStudioJobError("transient upstream failure", retryable=True)
        lost_to_cancel = jobs_worker._mark_retry_pending_safely(
            processor,
            opt["id"],
            err,
            expected_uuid=opt["uuid"],
        )
        assert lost_to_cancel is False
        reloaded = db.get_optimization(opt["id"])
        assert reloaded is not None
        assert reloaded["status"] == "pending"
        assert reloaded["started_at"] is None
        assert reloaded["completed_at"] is None
        assert reloaded["error_message"] == "transient upstream failure"

        # If concurrently cancelled, _mark_retry_pending_safely detects the cancellation loss.
        db.update_optimization(opt["id"], {"status": "cancelled"}, set_completed_at=True)
        lost_again = jobs_worker._mark_retry_pending_safely(
            processor,
            opt["id"],
            err,
            expected_uuid=opt["uuid"],
        )
        assert lost_again is True
        after_cancel = db.get_optimization(opt["id"])
        assert after_cancel is not None
        assert after_cancel["status"] == "cancelled"
    finally:
        db.close()


@pytest.mark.unit
def test_evaluation_report_does_not_fabricate_zero_score_and_handles_malformed_json() -> None:
    """NULL/empty aggregate_metrics yields None overall_score and malformed JSON does not crash (#5218)."""
    import json

    gen = EvaluationReportGenerator()
    payload = json.loads(
        gen.generate_json_report(
            {
                "evaluation_id": 1,
                "status": "completed",
                "total_tests": 0,
                "successful_tests": 0,
                "success_rate": 0,
                "aggregated_metrics": {},
            }
        )
    )
    assert payload["summary"]["overall_score"] is None

    assert _stored_json("{not valid json", {}) == {}
    assert _stored_json("not-a-list", []) == []

    captured_ids: list[list[int]] = []

    class _FakeDB:
        def get_evaluation(self, _eid: int) -> dict[str, Any]:
            return {
                "id": 1,
                "project_id": 9,
                "prompt_id": 3,
                "status": "completed",
                "test_run_ids": '["10", "bad", true, 20]',
                "aggregate_metrics": "{corrupt",
                "completed_at": None,
            }

        def get_report_runs(self, _pid: int, ids: list[int]) -> list[dict[str, Any]]:
            captured_ids.append(ids)
            return []

    mgr = ReportManager(_FakeDB())
    res = mgr._get_evaluation_results(1)
    assert res is not None
    assert captured_ids == [[10, 20]]
    assert res["aggregated_metrics"] == {}


@pytest.mark.unit
def test_nonstrict_structured_assembly_rejects_oversized_expansion_before_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-strict assemble_prompt_definition enforces max_total_length before _render_block_messages (#5201 I3)."""
    from tldw_Server_API.app.core.Prompt_Management.structured_prompts import assembler as _asm

    def _must_not_render(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("_render_block_messages must not run when expanded length exceeds max_total_length")

    monkeypatch.setattr(_asm, "_render_block_messages", _must_not_render)
    definition = {
        "schema_version": 1,
        "variables": [{"name": "x", "required": True}],
        "blocks": [
            {"id": "b1", "name": "user_prompt", "role": "user", "content": "{{x}}" * 100, "is_template": True, "enabled": True, "order": 0}
        ],
    }
    with pytest.raises(StructuredPromptAssemblyError) as exc_info:
        assemble_prompt_definition(
            definition,
            {"x": "A" * 500},
            resolved_inputs=False,
            max_total_length=1000,
        )
    assert exc_info.value.code == "prompt_length_limit"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_run_test_cases_simple_maps_prompt_length_limit_to_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /test-cases/run maps prompt_length_limit to HTTP 400 instead of unhandled 500 (#5201 I1)."""
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_test_cases as ep

    class _FakeRuntime:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def resolve(self, *_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                api_key="k",
                provider="openai",
                app_config={},
                credentials_resolved=True,
            )

        async def close(self) -> None:
            return None

    class _FakeManager:
        def __init__(self, _db: Any) -> None:
            pass

        async def run_batch_tests(self, **_kwargs: Any) -> Any:
            raise StructuredPromptAssemblyError("prompt_length_limit", "Prompt too long")

    async def _allow_access(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(ep._test_case_manager, "TestCaseManager", _FakeManager)
    monkeypatch.setattr(ep._provider_credential_runtime, "ProviderCredentialRuntime", _FakeRuntime)
    monkeypatch.setattr(ep._byok_helpers, "derive_trusted_credential_scope", lambda *_a, **_kw: (1, [], [], None))
    monkeypatch.setattr(ep._prompt_studio_deps, "require_project_access", _allow_access)
    monkeypatch.setattr(ep, "authoritative_prompt_project", lambda *_a, **_kw: ({"id": 1, "project_id": 1}, 1))
    monkeypatch.setattr(ep, "require_test_cases_in_project", lambda *_a, **_kw: [1])

    payload = SimpleNamespace(
        prompt_id=1,
        project_id=1,
        test_case_ids=[1],
        model="gpt-4o-mini",
        provider="openai",
    )
    with pytest.raises(HTTPException) as exc_info:
        await ep.run_test_cases_simple(
            payload=payload,
            request=SimpleNamespace(),
            db=SimpleNamespace(),
            user_context={"user_id": 1},
        )
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["error_code"] == "prompt_length_limit"
