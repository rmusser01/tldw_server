"""Merge-queue contract of frontend-required.yml (spec sections 4.6, 4.8 and 4.9).

Spec: Docs/superpowers/specs/2026-10-04-merge-queue-design.md
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "frontend-required.yml"
CHECKOUT_ACTION = "actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd"
GATE = "frontend-required"
TICK = "queue-tick"
CHANGES_GUARD = "Require change detection success"
LICENSE_GUARD = "Require the license audit to have passed"
SHARD_GUARD = "Require frontend unit shard success"


def _wf() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _jobs() -> dict:
    return _wf()["jobs"]


def _normalized(expression: object) -> str:
    return re.sub(r"\s+", "", str(expression))


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _run_step(step: dict, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 B607 - runs the workflow's own step script
        ["bash", "-c", step["run"]],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


# --- 4.8: the manual-dispatch name guard ----------------------------------------------------


def test_every_dispatch_publishes_the_diagnostic_name():
    """D2: no dispatch publishes the protected name, whoever started it; a pull_request run does."""
    name = _jobs()[GATE]["name"]
    assert _normalized(name) == _normalized(
        "${{ github.event_name == 'workflow_dispatch' && 'frontend-required-diagnostic' || 'frontend-required' }}"
    )
    assert "github.actor" not in WORKFLOW.read_text(encoding="utf-8")


def test_nothing_else_in_the_workflow_depends_on_who_dispatched_it():
    """Nothing in the workflow depends on who dispatched it: every dispatch publishes the diagnostic name."""
    rendered = json.dumps(_wf())  # parsed values only: comments are not behaviour
    assert rendered.count("github.actor") == 0
    assert rendered.count("frontend-required-diagnostic") == 1
    assert "triggering_actor" not in rendered


# --- 4.9: the lane's gate must be red when its shards did not pass ---------------------------
#
# Since TASK-15788 this workflow is a lane of required-checks.yml. The orchestrator's aggregate
# turns a license wait that did not pass, or change detection that did not succeed, red
# (test_required_checks_workflow.py); this gate still judges its own unit shards.


def test_gate_job_judges_its_unit_shards_whatever_they_concluded():
    jobs = _jobs()
    assert _normalized(jobs[GATE]["if"]) == "always()&&!cancelled()"
    assert _needs(jobs[GATE]) == ["frontend-unit-tests", "outbound-browser"]
    assert "continue-on-error" not in jobs[GATE]
    assert not {"changes", "await_license", "admission"} & set(jobs)
    names = [step.get("name") for step in jobs[GATE]["steps"]]
    assert names[0] == SHARD_GUARD
    assert CHANGES_GUARD not in names and LICENSE_GUARD not in names


def test_gate_ends_red_when_the_unit_shards_did_not_succeed():
    jobs = _jobs()
    steps = jobs[GATE]["steps"]
    guard = steps[0]
    assert guard["name"] == SHARD_GUARD
    for changed, result, ok in [
        ("true", "success", True), ("false", "skipped", True),
        ("true", "failure", False), ("true", "cancelled", False), ("true", "skipped", False),
        ("false", "success", False), ("", "skipped", False),
    ]:
        done = _run_step(guard, TLDW_FRONTEND_CHANGED=changed, UNIT_SHARDS_RESULT=result)
        assert (done.returncode == 0) is ok, (changed, result, done.stdout + done.stderr)
    # Nothing later in the job runs once a guard failed, unless it is itself gated on an input
    # that would have kept it from mattering.
    for step in steps[1:]:
        condition = str(step.get("if", ""))
        if "always()" in condition or "failure()" in condition:
            assert "inputs." in condition, step.get("name")


# --- 4.6: the queue-tick moved to the orchestrator ------------------------------------------------


def test_the_lane_holds_no_queue_tick_and_no_write_permissions():
    """A called workflow cannot ask for more permissions than its caller grants (TASK-15788)."""
    jobs = _jobs()
    assert TICK not in jobs
    assert all("write" not in json.dumps(job.get("permissions", {})) for job in jobs.values())
