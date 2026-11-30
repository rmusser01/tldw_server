"""Workflow shape for the batch queue (TASK-15790; spec sections 3 and 7).

The App key lives in the `merge-queue` environment. Only the `queue-land` job names that environment
or any secret, only after a kick on dev handed it a candidate, and only with batching on. Its whole
shape is pinned in test_license_first_workflow_contracts.py (`_assert_exact_queue_land`); these tests
pin where it may and may not appear across every workflow, and what turns it on.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest
import yaml

from tldw_Server_API.tests.CI.test_license_first_workflow_contracts import _assert_exact_queue_land
from tldw_Server_API.tests.CI.test_merge_queue_gate_workflows import _evaluate

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
APP_TOKEN_ACTION = "actions/create-github-app-token@f418cff399f7aef4c2f0ad47e25ca7a6abbdd6fc"


def _wf(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _all() -> dict[str, tuple[dict, str]]:
    out = {}
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        text = path.read_text(encoding="utf-8")
        out[path.name] = (yaml.safe_load(text), text)
    return out


def test_only_queue_land_uses_the_merge_queue_environment_or_the_app_token_action():
    found = []
    for name, (data, text) in _all().items():
        for job_id, job in (data.get("jobs") or {}).items():
            environment = job.get("environment")
            if environment == "merge-queue" or (isinstance(environment, dict) and environment.get("name") == "merge-queue"):
                found.append((name, job_id))
            for step in job.get("steps") or []:
                if "create-github-app-token" in str(step.get("uses", "")):
                    found.append((name, job_id, step["uses"]))
        if name != "security-required.yml":
            assert "MQ_APP_" not in text, name
    assert found == [("security-required.yml", "queue-land"),
                     ("security-required.yml", "queue-land", APP_TOKEN_ACTION)]


def test_queue_land_is_exactly_the_pinned_job():
    """Pinned here as well as in the license-first contracts, whose workflow loop may stop covering
    security-required.yml once it holds only the kick (TASK-15788)."""
    _assert_exact_queue_land("security-required.yml", _wf("security-required.yml"))


def test_the_merge_queue_app_secrets_appear_only_in_queue_land():
    data, text = _all()["security-required.yml"]
    assert text.count("secrets.MQ_APP_CLIENT_ID") == 1 and text.count("secrets.MQ_APP_PRIVATE_KEY") == 1
    for job_id, job in data["jobs"].items():
        if job_id != "queue-land":
            assert "secrets." not in yaml.safe_dump(job), job_id


def _land_values(event, ref, queue, batch, land):
    return {"github.event_name": event, "github.ref": ref, "vars.MERGE_QUEUE": queue,
            "vars.MERGE_QUEUE_BATCH": batch, "needs.queue-kick.outputs.land": land}


def test_queue_land_runs_only_after_a_kick_on_dev_with_both_switches_on_and_a_candidate():
    condition = _wf("security-required.yml")["jobs"]["queue-land"]["if"]
    for event, ref, queue, batch, land in product(
            ("workflow_dispatch", "pull_request", "push"), ("refs/heads/dev", "refs/heads/queue/batch"),
            ("", "dry", "on"), ("", "off", "dry", "on"), ("", "c" * 40)):
        expected = (event == "workflow_dispatch" and ref == "refs/heads/dev" and queue == "on" and batch == "on"
                    and land != "")
        assert _evaluate(condition, _land_values(event, ref, queue, batch, land)) is expected, (event, ref, queue, batch)


def test_the_land_token_is_downscoped_to_contents_write_and_only_the_land_step_sees_it():
    job = _wf("security-required.yml")["jobs"]["queue-land"]
    mint, land = job["steps"][1], job["steps"][2]
    assert {k: v for k, v in mint["with"].items() if k.startswith("permission-")} == {"permission-contents": "write"}
    assert land["env"]["MQ_LAND_TOKEN"] == "${{ steps.app.outputs.token }}"
    assert job["permissions"] == {"contents": "read", "pull-requests": "read", "actions": "read",
                                  "checks": "read", "statuses": "read"}
    assert "steps.app.outputs.token" not in yaml.safe_dump(_wf("security-required.yml")["jobs"]["queue-kick"])


def test_the_kick_is_the_only_job_that_hands_a_landing_over():
    """MERGE_QUEUE_LANDER makes the queue write its `land` output instead of waking a kick."""
    for name, (_data, text) in _all().items():
        if name != "security-required.yml":
            assert "MERGE_QUEUE_LANDER" not in text, name
    kick = _wf("security-required.yml")["jobs"]["queue-kick"]
    assert kick["steps"][1]["env"]["MERGE_QUEUE_LANDER"] == "queue-land"
    assert kick["outputs"] == {"land": "${{ steps.advance.outputs.land }}"}


def test_both_queue_entry_points_pass_the_batch_switches():
    queue = _wf("merge-queue.yml")["jobs"]["queue"]["steps"][1]["env"]
    kick = _wf("security-required.yml")["jobs"]["queue-kick"]["steps"][1]["env"]
    for env in (queue, kick):
        assert env["MERGE_QUEUE_BATCH"] == "${{ vars.MERGE_QUEUE_BATCH }}"
        assert env["MERGE_QUEUE_BATCH_MAX"] == "${{ vars.MERGE_QUEUE_BATCH_MAX }}"


# The line as merge_queue.read_prs reads it since TASK-15791 (#3831): LINE_PAGE_SIZE PRs a page, each page
# tried up to LINE_READ_ATTEMPTS times on a transient error, waiting LINE_RETRY_S between tries. Until that
# change is on this branch these are its values; once it is, the module's own constants are used.
LINE_DEFAULTS = {"LINE_PAGE_SIZE": 25, "LINE_READ_ATTEMPTS": 3, "LINE_RETRY_S": (5, 15)}
# 171 PRs were open into dev on 2026-11-30; this leaves room to grow. read_prs's own cap (40 pages, 1000
# PRs) is not a line this repository has, and would be a budget no runner should be held for.
OPEN_PRS = 250
# GitHub ends a GraphQL request after 10 s (the 502s of 2026-11-30): the slowest a failed try can be.
GRAPHQL_LIMIT_S = 10


def _line_read_worst_s(mq) -> float:
    """Every page of the line needing every try, each as slow as GraphQL allows, plus every wait."""
    line = {name: getattr(mq, name, default) for name, default in LINE_DEFAULTS.items()}
    pages = -(-OPEN_PRS // line["LINE_PAGE_SIZE"])
    return pages * (line["LINE_READ_ATTEMPTS"] * GRAPHQL_LIMIT_S + sum(line["LINE_RETRY_S"]))


def test_the_kick_timeout_holds_a_watch_and_one_queue_pass():
    """A kick waits for its watch, reads the line (retrying pages, see LINE_DEFAULTS), then makes one pass:
    either the one-at-a-time pass (after settling an UNKNOWN front once, in the batch pass or in its own)
    or a hand-over, whose landing checks end in the tree check (a clone and every re-merge, bounded as a
    whole by batch_trees.TREE_BUDGET_S)."""
    from Helper_Scripts.ci import batch_trees
    from Helper_Scripts.ci import merge_queue as mq
    from Helper_Scripts.ci import merge_queue_batch as mb

    kick = _wf("security-required.yml")["jobs"]["queue-kick"]
    watch = mb.WATCH_TRIES * mb.WATCH_POLL_S
    line = _line_read_worst_s(mq)
    settle = mq.UNKNOWN_REREADS * mq.UNKNOWN_SLEEP_S  # an UNKNOWN front, settled once
    one_at_a_time = settle + mq.RUN_BUDGET.total_seconds()
    reads = 60  # the batch PR, branches, members, contexts and rules, twice around the tree check
    hand_over = reads + batch_trees.TREE_BUDGET_S
    assert watch + line + max(one_at_a_time, hand_over) + 60 <= kick["timeout-minutes"] * 60


def test_the_line_read_worst_case_is_counted_with_3831s_retries():
    """The kick budget above counts the line's retries: ten pages of 25, three 10-second tries each, and
    the 5 s and 15 s waits between them."""
    from Helper_Scripts.ci import merge_queue as mq

    assert _line_read_worst_s(mq) == 10 * (3 * 10 + 5 + 15)


def test_the_jobs_that_check_trees_have_time_for_the_whole_tree_budget():
    from Helper_Scripts.ci import batch_trees

    land = _wf("security-required.yml")["jobs"]["queue-land"]
    licence = _wf("frontend-license-gate.yml")["jobs"]["frontend-license-gate-batch"]
    for job in (land, licence):
        # checkout, the token or the resolve step, the reads, and the tree check
        assert job["timeout-minutes"] * 60 >= batch_trees.TREE_BUDGET_S + 120


# --- the license gate's batch job -------------------------------------------------------------------


LICENSE = "frontend-license-gate.yml"
BATCH_JOB = "frontend-license-gate-batch"


def _batch_values(event, ref, batch):
    return {"github.event_name": event, "github.ref": ref, "github.event.inputs.batch": batch}


def test_the_batch_job_and_the_dispatch_job_split_dispatches_on_dev_by_the_batch_input():
    jobs = _wf(LICENSE)["jobs"]
    for event, ref, batch in product(("workflow_dispatch", "pull_request_target"),
                                     ("refs/heads/dev", "refs/heads/feat/x"), ("", "true", "false")):
        on_dev = event == "workflow_dispatch" and ref == "refs/heads/dev"
        values = _batch_values(event, ref, batch)
        assert _evaluate(jobs[BATCH_JOB]["if"], values) is (on_dev and batch == "true"), (event, ref, batch)
        assert _evaluate(jobs["frontend-license-gate-dispatch"]["if"], values) is (on_dev and batch != "true")


def _audit_values(ref, repo, login):
    return {"github.event_name": "pull_request_target", "github.event.pull_request.head.ref": ref,
            "github.event.pull_request.head.repo.full_name": repo, "github.repository": "rmusser01/tldw_server",
            "github.event.pull_request.user.login": login}


def test_the_audit_job_skips_only_the_queues_own_batch_pr():
    condition = _wf(LICENSE)["jobs"]["frontend-license-gate-audit"]["if"]
    assert not _evaluate(condition, _audit_values("queue/batch", "rmusser01/tldw_server", "github-actions[bot]"))
    for ref, repo, login in (("queue/batch", "fork/tldw_server", "github-actions[bot]"),
                             ("queue/batch", "rmusser01/tldw_server", "someone"),
                             ("feat/x", "rmusser01/tldw_server", "github-actions[bot]"),
                             ("feat/x", "rmusser01/tldw_server", "rmusser01")):
        assert _evaluate(condition, _audit_values(ref, repo, login)), (ref, repo, login)


def test_the_batch_job_posts_with_the_audit_jobs_own_steps_and_least_privilege():
    jobs = _wf(LICENSE)["jobs"]
    audit, batch = jobs["frontend-license-gate-audit"], jobs[BATCH_JOB]

    def named(job, name):
        return next(step for step in job["steps"] if step["name"] == name)

    assert named(batch, "Mark trusted policy pending") == named(audit, "Mark trusted policy pending")
    # The publisher is the audit job's, except that an `unchecked` verdict (git could not check the
    # candidate) publishes nothing, so the status stays pending rather than failing the batch.
    publish, audit_publish = named(batch, "Publish trusted policy result"), named(audit, "Publish trusted policy result")
    assert {k: v for k, v in publish.items() if k != "if"} == {k: v for k, v in audit_publish.items() if k != "if"}
    assert publish["if"] == f"{audit_publish['if']} && steps.evaluate.outputs.verdict != 'unchecked'"
    assert [s["name"] for s in batch["steps"]] == [
        "Checkout trusted policy", "Resolve the batch candidate and its members", "Mark trusted policy pending",
        "Evaluate every member's changes with its own author", "Publish trusted policy result",
    ]
    checkout = named(batch, "Checkout trusted policy")
    assert checkout["with"] == {"ref": "${{ github.sha }}", "fetch-depth": 1, "persist-credentials": False}
    assert batch["permissions"] == {"contents": "read", "pull-requests": "read", "statuses": "write"}
    assert named(batch, "Resolve the batch candidate and its members")["env"] == {
        "PR_INPUT": "${{ inputs.pr }}", "HEAD_INPUT": "${{ inputs.head }}"}
    assert named(batch, "Resolve the batch candidate and its members")["run"] == \
        "python3 -m Helper_Scripts.ci.license_gate_batch resolve"
    assert named(batch, "Evaluate every member's changes with its own author")["run"] == \
        "python3 -m Helper_Scripts.ci.license_gate_batch evaluate"
    assert batch.get("id") is None and named(batch, "Evaluate every member's changes with its own author")["id"] == "evaluate"
