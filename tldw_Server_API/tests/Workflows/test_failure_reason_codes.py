import asyncio

import pytest

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.exceptions import AdapterError, LLMPolicyRefusal
from tldw_Server_API.app.core.Workflows import engine as engine_mod
from tldw_Server_API.app.core.Workflows.failures import (
    _DEFINITION_REASONS,
    _NON_RETRIABLE_REASONS,
    _POLICY_REASONS,
    build_failure_envelope,
    normalize_reason_code,
)
from tldw_Server_API.app.core.Workflows.investigation import build_run_investigation

pytestmark = pytest.mark.unit

_PROSE = "The provider rejected the credential while listing its models."


@pytest.mark.parametrize(
    "text, code",
    [
        ("download_failed: HTTP 500 from origin", "download_failed"),
        ("402: quota exceeded for model", "402"),
        ("rate_limited; retry after 30", "rate_limited"),
        ("runtime_error", "runtime_error"),
        ("assigned_to_required", "assigned_to_required"),
        ("deadline_exceeded", "deadline_exceeded"),
        ("capacity_exhausted", "capacity_exhausted"),
        ("timeout_exceeded after 30s", "timeout_exceeded"),
        (_PROSE, "runtime_error"),
        ("Could not reach http://host:8080: connection refused", "runtime_error"),
        ("Error while rendering the template", "runtime_error"),
        ("", ""),
    ],
)
def test_normalize_reason_code_keeps_codes_and_never_returns_prose(text, code):
    assert normalize_reason_code(text) == code
    assert normalize_reason_code(RuntimeError(text)) == code


def test_timeouts_map_to_timeout():
    assert normalize_reason_code(TimeoutError("Timed out waiting for the provider")) == "timeout"
    assert normalize_reason_code(asyncio.TimeoutError()) == "timeout"
    env = build_failure_envelope(asyncio.TimeoutError(), step_type="llm")
    assert (env.reason_code_core, env.category, env.retryable) == ("timeout", "timeout", True)


def test_every_known_code_normalizes_to_itself():
    codes = (
        _NON_RETRIABLE_REASONS
        | _POLICY_REASONS
        | _DEFINITION_REASONS
        | {"timeout", "runtime_error", "moderation_unavailable"}
    )
    for code in codes:
        assert normalize_reason_code(code) == code


def test_llm_policy_refusal_keeps_its_code():
    assert normalize_reason_code(LLMPolicyRefusal("400 refused")) == LLMPolicyRefusal.failure_code


def test_engine_reason_code_from_error_matches():
    assert engine_mod._reason_code_from_error(RuntimeError(_PROSE)) == "runtime_error"
    assert engine_mod._reason_code_from_error("download_failed: x") == "download_failed"
    assert engine_mod._reason_code_from_error(ModerationExecutionError("deadline_exceeded")) == "moderation_unavailable"


def test_prose_failure_is_retryable_and_categorised_runtime():
    env = build_failure_envelope(RuntimeError(_PROSE), step_type="llm")
    assert env.reason_code_core == "runtime_error"
    assert env.retryable is True
    assert env.category == "runtime"


@pytest.mark.asyncio
async def test_investigation_primary_failure_has_code_not_prose(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-prose-failure"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "prose-failure",
            "version": 1,
            "steps": [{"id": "s1", "type": "prompt", "config": {"template": "ok"}}],
        },
    )

    async def _failing_adapter(_config, _context):
        raise RuntimeError(_PROSE)

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _failing_adapter)

    await engine_mod.WorkflowEngine(db).start_run(run_id)

    investigation = build_run_investigation(db, run_id=run_id)
    assert investigation["primary_failure"]["reason_code_core"] == "runtime_error"
