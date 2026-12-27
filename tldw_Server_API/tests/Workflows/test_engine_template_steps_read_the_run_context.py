"""Prompt Template and Template Render read the same run context (TASK-16535.22)."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine
from tldw_Server_API.app.core.Workflows.registry import StepTypeRegistry

pytestmark = pytest.mark.unit


def test_template_step_descriptions_say_what_they_read():
    steps = {step.name: step.description for step in StepTypeRegistry().list()}
    prompt, template_render = steps["prompt"], steps["template_render"]
    for description in (prompt, template_render):
        assert "run inputs" in description
        assert "earlier steps' outputs" in description
        assert "does not call a model" in description
    assert "file" in template_render
    assert "file" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("step_type", ["prompt", "template_render"])
async def test_template_steps_read_the_same_run_context(tmp_path, step_type):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = f"run-template-context-{step_type}"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={"topic": "autumn"},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "template-context",
            "version": 1,
            "steps": [
                {"id": "s1", "type": "prompt", "config": {"template": "first-{{ inputs.topic }}"}},
                {"id": "s2", "type": step_type, "config": {"template": "<{{ inputs.topic }}|{{ prev.text }}|{{ s1.text }}>"}},
            ],
        },
    )

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    step = db.get_latest_step_run(run_id=run_id, step_id="s2")
    assert json.loads(step["outputs_json"])["text"] == "<autumn|first-autumn|first-autumn>"


@pytest.mark.asyncio
async def test_template_render_does_not_fill_secrets_into_step_data(tmp_path):
    """Outside text that holds a template expression must not get the run's secrets on the second render."""
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-template-render-secrets"
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="1",
        inputs={"page": "page says {{ secrets.TOKEN }}"},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "template-render-secrets",
            "version": 1,
            "steps": [{"id": "s1", "type": "template_render", "config": {"template": "{{ inputs.page }}"}}],
        },
    )
    WorkflowEngine.set_run_secrets(run_id, {"TOKEN": "s3cr3t"})

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    step = db.get_latest_step_run(run_id=run_id, step_id="s1")
    assert json.loads(step["outputs_json"])["text"] == "page says {{ secrets.TOKEN }}"
