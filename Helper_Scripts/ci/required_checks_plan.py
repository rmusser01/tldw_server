"""Decide which lanes of required-checks.yml run, from its one change classification.

The orchestrator's `detect` job classifies the changed files once
(`.github/actions/detect-required-gate-changes`) and then runs this to decide which lanes, each a
former required gate workflow, the run needs. See
Docs/superpowers/specs/2026-11-30-single-required-check-design.md (TASK-15788).

It fails open: a change under `.github/`, an empty diff or a classifier that did not succeed sets
every change flag and selects every lane eligible for the event, so a doubt runs more, never less.
The license wait is not decided here and never fails open.

Run from the workflow as `python3 -m Helper_Scripts.ci.required_checks_plan`. Inputs come from the
environment and the decision goes to `$GITHUB_OUTPUT`:

- `lanes`: a JSON object mapping every lane to whether it runs. The aggregate requires exactly
  these lanes to be the jobs it waits for.
- `run_<lane>`: `true` or `false` for each lane, with `-` spelled `_`, for the lanes' `if:`.
- each change flag, as the lanes receive it (after failing open).
- `fail_open`: why it failed open, or empty.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

LANES = ("backend", "frontend", "security", "coverage", "e2e", "container", "e2e-critical", "pre-commit")
FLAGS = (
    "backend_changed",
    "frontend_changed",
    "tldw_frontend_changed",
    "family_guardrails_changed",
    "admin_ui_changed",
    "e2e_changed",
    "security_relevant_changed",
    "coverage_required",
    "chacha_owner_scope_changed",
    "rag_pipeline_changed",
    "chat_executors_changed",
)
# The label that opts a dev PR into both E2E lanes. It is read from the event's payload, so it takes
# effect on the next push (or a close and reopen): the orchestrator does not trigger on `labeled`.
E2E_LABEL = "run-e2e"
# Files the dependency review compares. Without a change to one it finds nothing, so the security
# lane may skip when no security-relevant path changed either.
DEPENDENCY_MANIFESTS = frozenset({
    "package.json",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lock",
    "bun.lockb",
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "setup.py",
    "setup.cfg",
})


@dataclass(frozen=True)
class Plan:
    """What one orchestrator run does.

    Attributes:
        lanes: Every lane, mapped to whether it runs.
        flags: The change flags the lanes receive.
        fail_open: Why every flag was set, or empty.
    """

    lanes: dict[str, bool]
    flags: dict[str, bool]
    fail_open: str


def _is_dependency_manifest(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name in DEPENDENCY_MANIFESTS or (name.startswith("requirements") and name.endswith(".txt"))


def fail_open_reason(changed_files: list[str], classified: bool) -> str:
    """Why the classification cannot be trusted to skip anything, or empty when it can."""
    if not classified:
        return "the change classifier did not succeed"
    if not changed_files:
        return "the diff is empty"
    workflow_changes = [path for path in changed_files if path.startswith(".github/")]
    if workflow_changes:
        return f"CI configuration changed ({workflow_changes[0]})"
    return ""


def scope_of(event: str, base_ref: str, ref: str) -> str:
    """Which column of the lane table applies: dev-pr, main-pr, dev-push or main-push.

    A dispatch is a diagnostic and selects like a main PR.

    Raises:
        ValueError: An event or branch the orchestrator does not trigger on.
    """
    if event == "pull_request":
        if base_ref == "dev":
            return "dev-pr"
        if base_ref == "main":
            return "main-pr"
        raise ValueError(f"pull_request into {base_ref!r}: the orchestrator only runs for dev and main")
    if event == "push":
        if ref == "refs/heads/dev":
            return "dev-push"
        if ref == "refs/heads/main":
            return "main-push"
        raise ValueError(f"push to {ref!r}: the orchestrator only runs for dev and main")
    if event == "workflow_dispatch":
        return "main-pr"
    raise ValueError(f"event {event!r}: the orchestrator does not run for it")


def plan(
    *,
    event: str,
    base_ref: str,
    ref: str,
    labels: Iterable[str],
    flags: Mapping[str, bool],
    changed_files: list[str],
    classified: bool,
) -> Plan:
    """Decide the lanes (the table in section 2 of the design).

    Args:
        event: `github.event_name`.
        base_ref: `github.base_ref` (empty outside pull requests).
        ref: `github.ref`.
        labels: The pull request's label names, from the event payload.
        flags: The classifier's change flags.
        changed_files: The changed paths the classifier read.
        classified: Whether the classifier step succeeded.

    Returns:
        The plan.
    """
    scope = scope_of(event, base_ref, ref)
    reason = fail_open_reason(changed_files, classified)
    effective = dict.fromkeys(FLAGS, True) if reason else {name: bool(flags.get(name)) for name in FLAGS}
    dependencies = bool(reason) or any(_is_dependency_manifest(path) for path in changed_files)
    labelled = event == "pull_request" and E2E_LABEL in set(labels)
    pull_request = scope in ("dev-pr", "main-pr")
    main = scope == "main-pr"
    e2e_relevant = effective["backend_changed"] or effective["e2e_changed"]
    # Heavy E2E runs on main PRs and for a labelled dev PR; on dev it otherwise runs nightly only
    # (server-regression-nightly.yml), never on push (owner decision, 2026-11-30).
    lanes = {
        "backend": pull_request and effective["backend_changed"],
        "frontend": pull_request and effective["frontend_changed"],
        "security": pull_request and (effective["security_relevant_changed"] or dependencies),
        "coverage": main and effective["coverage_required"],
        "e2e": labelled or (main and effective["e2e_changed"]),
        "container": main,
        "e2e-critical": labelled or (main and e2e_relevant),
        "pre-commit": True,
    }
    if tuple(lanes) != LANES:
        raise RuntimeError(f"plan decided {tuple(lanes)}, not the lanes {LANES}")
    return Plan(lanes=lanes, flags=effective, fail_open=reason)


def _flag(value: str | None) -> bool:
    return (value or "").strip() == "true"


def main() -> int:
    env = os.environ
    changed_path = Path(env.get("CHANGED_FILES", ""))
    changed_files: list[str] = []
    if env.get("CHANGED_FILES") and changed_path.is_file():
        changed_files = [line.strip() for line in changed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = json.loads(env.get("LABELS") or "[]") or []
    result = plan(
        event=env["EVENT_NAME"],
        base_ref=env.get("BASE_REF", ""),
        ref=env.get("REF", ""),
        labels=[str(label) for label in labels],
        flags={name: _flag(env.get(f"FLAG_{name}")) for name in FLAGS},
        changed_files=changed_files,
        classified=env.get("CLASSIFY_OUTCOME") == "success",
    )
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"lanes={json.dumps(result.lanes, sort_keys=True)}\n")
        for lane, selected in result.lanes.items():
            output.write(f"run_{lane.replace('-', '_')}={'true' if selected else 'false'}\n")
        for name, value in result.flags.items():
            output.write(f"{name}={'true' if value else 'false'}\n")
        output.write(f"fail_open={result.fail_open}\n")
    summary = env.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write("### Lanes\n\n| Lane | Runs |\n|---|---|\n")
            out.writelines(f"| {lane} | {'yes' if selected else 'no'} |\n" for lane, selected in result.lanes.items())
            if result.fail_open:
                out.write(f"\nFailed open: {result.fail_open}; every change flag is set.\n")
    if result.fail_open:
        print(f"::notice title=Lanes failed open::{result.fail_open}; every lane eligible for this event runs.")
    print(json.dumps(result.lanes, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
