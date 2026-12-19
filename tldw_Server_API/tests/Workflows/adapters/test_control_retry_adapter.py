"""Exercise the retry wrapper via the catalog model and a registered step."""

import asyncio
import json
from unittest.mock import AsyncMock, call

import pytest

from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Workflows.adapters.control import state

pytestmark = pytest.mark.asyncio

STEP = {"type": "retry_fixture", "config": {"message": "hello"}}


@pytest.fixture
def registered_step(monkeypatch):
    """Use a test-local catalog entry without replacing the dispatcher."""
    registry = state.registry
    registry.get_spec("retry")
    monkeypatch.setattr(registry, "_adapters", registry._adapters.copy())
    step = AsyncMock()
    registry.register(STEP["type"])(step)
    return step


@pytest.fixture
def probe(monkeypatch, registered_step):
    """Run validated catalog settings with a controlled clock."""
    spec = state.registry.get_spec("retry")
    sleep = AsyncMock()
    monkeypatch.setattr(state.asyncio, "sleep", sleep)

    async def run(context=None, **settings):
        validated = spec.config_model.model_validate({"step": STEP, **settings})
        return await spec.func(validated.model_dump(), context if context is not None else {})

    return registered_step, sleep, run


@pytest.mark.parametrize("attempts", [1, 3])
@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.unit
async def test_catalog_budget_includes_first_attempt(probe, attempts, raises):
    step, sleep, run = probe
    if raises:
        step.side_effect = RuntimeError("transient at /private/location")
    else:
        step.return_value = {"error": "transient"}
    context = {"inputs": {"source": "fixture"}}
    result = await run(context, max_attempts=attempts, delay_ms=125, backoff_multiplier=1.5)
    assert step.await_args_list == [call(STEP["config"], context)] * attempts  # nosec B101
    assert sleep.await_args_list == [call(0.125), call(0.1875)][: attempts - 1]  # nosec B101
    assert result == {  # nosec B101
        "success": False,
        "attempts": attempts,
        "error": "retry_step_error" if raises else "transient",
    }


@pytest.mark.unit
async def test_nested_defaults_and_success_preserve_output(probe):
    step, sleep, _ = probe
    step.side_effect = [{"error": "busy"}, RuntimeError("busy"), {"value": 7}]
    result = await state.run_retry_adapter({"step": STEP, "retry_on_errors": ["busy"]}, {})
    assert result == {"result": {"value": 7}, "attempts": 3, "success": True}  # nosec B101
    assert sleep.await_args_list == [call(1.0), call(2.0)]  # nosec B101


@pytest.mark.parametrize("retries", [0, 3])
@pytest.mark.unit
async def test_flat_config_retains_retry_count_and_capped_seconds(probe, retries):
    step, sleep, _ = probe
    step.return_value = {"error": "busy"}
    config = {
        "step_type": STEP["type"],
        "step_config": STEP["config"],
        "max_retries": retries,
        "backoff_base": 3,
        "backoff_max": 4,
    }
    result = await state.run_retry_adapter(config, {})
    assert result == {"error": "busy", "success": False, "attempts": retries + 1}  # nosec B101
    assert step.await_args_list == [call(STEP["config"], {})] * (retries + 1)  # nosec B101
    assert sleep.await_args_list == [call(1), call(3), call(4)][:retries]  # nosec B101


@pytest.mark.unit
async def test_public_retry_settings_apply_to_stored_flat_step(probe):
    step, sleep, _ = probe
    step.return_value = {"error": "busy"}
    result = await state.run_retry_adapter({"step_type": STEP["type"], "max_attempts": 2, "delay_ms": 0}, {})
    assert result == {"error": "busy", "success": False, "attempts": 2}  # nosec B101
    assert step.await_count == 2  # nosec B101
    sleep.assert_not_awaited()


class _ReportedFailure(dict):
    """An adapter can supply a safe reason code separately from its direct output."""

    reason_code = "validation_error:invalid_strategy"
    retryable = False


@pytest.mark.parametrize(
    ("failure", "patterns", "reason"),
    [
        ({"error": "permanent"}, ["busy"], "permanent"),
        ({"error": "busy", "retryable": False}, None, "busy"),
        ({"error": "validation_error:bad_input"}, None, "validation_error:bad_input"),
        (_ReportedFailure(error="private detail"), None, _ReportedFailure.reason_code),
        (RuntimeError("private failure"), ["busy"], "retry_step_error"),
        (ValueError("validation_error:private"), None, "retry_step_error"),
    ],
)
@pytest.mark.unit
async def test_terminal_failure_is_not_a_success(probe, failure, patterns, reason):
    step, sleep, run = probe
    step.side_effect = [failure]
    result = await run(retry_on_errors=patterns)
    assert result == {"error": reason, "attempts": 1, "success": False}  # nosec B101
    assert step.await_count == 1  # nosec B101
    sleep.assert_not_awaited()


@pytest.mark.parametrize("when", ["before_wait", "during_wait", "from_step"])
@pytest.mark.unit
async def test_cancellation_stays_visible_to_the_engine(probe, when):
    step, sleep, run = probe
    cancelled = asyncio.Event()

    async def attempt(config, context):
        if when == "from_step":
            return {"__status__": "cancelled"}
        if when == "before_wait":
            cancelled.set()
        return {"error": "busy"}

    step.side_effect = attempt
    sleep.side_effect = lambda seconds: cancelled.set()
    result = await run({"is_cancelled": cancelled.is_set}, delay_ms=60000)
    assert result == {"__status__": "cancelled"}  # nosec B101
    assert step.await_count == 1  # nosec B101
    if when == "during_wait":
        assert sleep.await_count == 1 and sleep.await_args.args[0] < 60  # nosec B101
    else:
        sleep.assert_not_awaited()


@pytest.mark.parametrize("error", [asyncio.CancelledError(), ModerationExecutionError("worker_crashed")])
@pytest.mark.unit
async def test_control_exceptions_propagate_once(probe, error):
    step, sleep, run = probe
    step.side_effect = error
    with pytest.raises(type(error)):
        await run()
    assert step.await_count == 1  # nosec B101
    sleep.assert_not_awaited()


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"step": {}}, "missing_step_type"),
        ({"step": {"type": "retry_fixture", "config": "bad"}}, "invalid_retry_config"),
        ({"step": STEP, "max_attempts": 0}, "invalid_retry_config"),
        ({"step": STEP, "delay_ms": -1}, "invalid_retry_config"),
    ],
)
@pytest.mark.unit
async def test_malformed_wrapped_step_never_runs(probe, config, reason):
    step, sleep, _ = probe
    result = await state.run_retry_adapter(config, {})
    assert result == {"error": reason, "result": None}  # nosec B101
    step.assert_not_awaited()
    sleep.assert_not_awaited()


@pytest.mark.unit
async def test_public_config_uses_nested_step_and_uncapped_catalog_delay(probe):
    step, sleep, run = probe
    step.side_effect = [{"error": "busy"}, {"error": "busy"}, {"ok": True}]
    result = await run(
        max_attempts=3,
        delay_ms=20000,
        backoff_multiplier=2,
        step_type="ignored",
        max_retries=0,
        backoff_base=1,
    )
    assert result == {"result": {"ok": True}, "attempts": 3, "success": True}  # nosec B101
    assert sleep.await_args_list == [call(20.0), call(40.0)]  # nosec B101


@pytest.mark.integration
async def test_inner_attempts_share_one_engine_attempt(registered_step, tmp_path):
    """The wrapper retries without consuming the engine's independent retry count."""
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    registered_step.side_effect = [{"error": "busy"}, {"value": "ready"}]
    config = {"step": STEP, "max_attempts": 2, "delay_ms": 0}
    db = WorkflowsDatabase(str(tmp_path / "workflow.db"))
    try:
        db.create_run(
            run_id="wrapper",
            tenant_id="default",
            user_id="1",
            inputs={},
            workflow_id=None,
            definition_version=1,
            definition_snapshot={
                "name": "nested-attempts",
                "version": 1,
                "steps": [{"id": "wrapped", "type": "retry", "retry": 1, "config": config}],
            },
        )
        await WorkflowEngine(db).start_run("wrapper")
        run = db.get_run("wrapper")
        assert json.loads(run.outputs_json) == {  # nosec B101
            "result": {"value": "ready"},
            "attempts": 2,
            "success": True,
        }
        assert registered_step.await_count == 2  # nosec B101
        assert len(db.list_step_attempts(run_id="wrapper", step_id="wrapped")) == 1  # nosec B101
    finally:
        db.close()
