"""Decide which lanes of required-checks.yml run, from its one change classification.

The orchestrator's `detect` job classifies the changed files once
(`.github/actions/detect-required-gate-changes`) and then runs this to decide which lanes, each a
former required gate workflow, the run needs. See
Docs/superpowers/specs/2026-11-30-single-required-check-design.md (TASK-15788).

It fails open: a change under `.github/`, a change to this planner or to the path classifier, an
empty diff or a classifier that did not succeed sets every change flag and selects every lane
eligible for the event, so a doubt runs more, never less. The license wait is not decided here and
never fails open.

The orchestrator runs only for pull requests into dev and main (review C1 of TASK-15788): a push or
dispatch run would publish its check names on a commit that is also a PR head.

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
    "outbound_browser_changed",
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
# Files the dependency review compares: every manifest and lock file GitHub's dependency graph
# reads, for every ecosystem it supports, whether or not this repository uses it yet. Without a
# change to one the review finds nothing, so the security lane may skip when no security-relevant
# path changed either. GitHub Actions' own manifests (workflows, action.yml) are under `.github/`,
# which fails open; an `action.yml` elsewhere is listed too. Listing too much only runs the lane.
# test_required_checks_workflow.py walks `git ls-files` against GitHub's list.
DEPENDENCY_MANIFESTS = frozenset({
    # npm, Yarn, pnpm, Bun
    "package.json", "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "bun.lock", "bun.lockb",
    # pip, Pipenv, Poetry, uv, PDM, setuptools (requirements*.txt is matched below)
    "pyproject.toml", "uv.lock", "poetry.lock", "pdm.lock", "Pipfile", "Pipfile.lock", "setup.py", "setup.cfg",
    # Go modules
    "go.mod", "go.sum",
    # Cargo
    "Cargo.toml", "Cargo.lock",
    # Swift Package Manager
    "Package.swift", "Package.resolved",
    # RubyGems and Bundler (*.gemspec is matched below)
    "Gemfile", "Gemfile.lock", "gems.rb", "gems.locked",
    # Composer
    "composer.json", "composer.lock",
    # Maven and Gradle (*.gradle and *.gradle.kts are matched below)
    "pom.xml", "gradle.lockfile",
    # NuGet (project files are matched below)
    "packages.config", "packages.lock.json", "Directory.Packages.props", "paket.lock",
    # pub (Dart) and Hex (Elixir)
    "pubspec.yaml", "pubspec.lock", "mix.exs", "mix.lock",
    # GitHub Actions outside .github/
    "action.yml", "action.yaml",
})
DEPENDENCY_MANIFEST_SUFFIXES = (
    ".gemspec", ".gradle", ".gradle.kts", ".csproj", ".vbproj", ".fsproj", ".vcxproj", ".nuspec",
)
# The files that decide the lanes, besides `.github/` (the workflow and the classifier action): a
# change to either could make the plan select less, so it is not trusted to skip anything.
PLAN_SOURCES = frozenset({"Helper_Scripts/ci/required_checks_plan.py", "Helper_Scripts/ci/path_classifier.py"})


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


def is_dependency_manifest(path: str) -> bool:
    """Whether the dependency review reads this file (see DEPENDENCY_MANIFESTS)."""
    name = path.rsplit("/", 1)[-1]
    return (
        name in DEPENDENCY_MANIFESTS
        or name.endswith(DEPENDENCY_MANIFEST_SUFFIXES)
        or ("requirements" in name and name.endswith((".txt", ".in")))
    )


def fail_open_reason(changed_files: list[str], classified: bool) -> str:
    """Why the classification cannot be trusted to skip anything, or empty when it can."""
    if not classified:
        return "the change classifier did not succeed"
    if not changed_files:
        return "the diff is empty"
    workflow_changes = [path for path in changed_files if path.startswith(".github/") or path in PLAN_SOURCES]
    if workflow_changes:
        return f"CI configuration changed ({workflow_changes[0]})"
    return ""


def scope_of(event: str, base_ref: str) -> str:
    """Which column of the lane table applies: dev-pr or main-pr.

    Raises:
        ValueError: An event or base the orchestrator does not trigger on. Push-time work is
            post-merge.yml's, whose job names no ruleset requires.
    """
    if event != "pull_request":
        raise ValueError(f"event {event!r}: the orchestrator runs only for pull requests")
    if base_ref == "dev":
        return "dev-pr"
    if base_ref == "main":
        return "main-pr"
    raise ValueError(f"pull_request into {base_ref!r}: the orchestrator only runs for dev and main")


def plan(
    *,
    event: str,
    base_ref: str,
    labels: Iterable[str],
    flags: Mapping[str, bool],
    changed_files: list[str],
    classified: bool,
) -> Plan:
    """Decide the lanes (the table in section 2 of the design).

    Args:
        event: `github.event_name`.
        base_ref: `github.base_ref`.
        labels: The pull request's label names, from the event payload.
        flags: The classifier's change flags.
        changed_files: The changed paths the classifier read.
        classified: Whether the classifier step succeeded.

    Returns:
        The plan.
    """
    main = scope_of(event, base_ref) == "main-pr"
    reason = fail_open_reason(changed_files, classified)
    effective = dict.fromkeys(FLAGS, True) if reason else {name: bool(flags.get(name)) for name in FLAGS}
    dependencies = bool(reason) or any(is_dependency_manifest(path) for path in changed_files)
    labelled = E2E_LABEL in set(labels)
    e2e_relevant = effective["backend_changed"] or effective["e2e_changed"]
    # Heavy E2E runs on main PRs and for a labelled dev PR; on dev it otherwise runs nightly only
    # (server-regression-nightly.yml), never on push (owner decision, 2026-11-30).
    lanes = {
        "backend": effective["backend_changed"],
        "frontend": effective["frontend_changed"] or (main and effective["outbound_browser_changed"]),
        "security": effective["security_relevant_changed"] or dependencies,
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
