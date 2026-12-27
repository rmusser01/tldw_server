---
id: TASK-15788
title: Report PR CI as one required check from one orchestrator workflow
status: In Progress
assignee: []
created_date: ''
updated_date: '2026-11-30 20:17'
labels:
  - ci
  - merge-queue
  - performance
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The account's hosted-runner pool is capped (about 40 concurrent jobs) and throttled, so every job and serial hop costs queue time. dev requires seven check contexts, each from its own workflow with its own change detection, license wait and gate job: seven checkouts and seven queue slots per PR even when most no-op. Replace them with one orchestrator (detect, then the selected lanes as reusable workflows, then one versioned aggregate, 'All required checks pass (v1)'), move heavy E2E off dev PRs to nightly runs and a run-e2e label (never on push), make caches restore-only on PRs and saved only on push, and teach the merge queue that one run reports one context. Design: Docs/superpowers/specs/2026-11-30-single-required-check-design.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One orchestrator workflow runs detect, the lanes it selects (called with uses:), and an if: always() aggregate named 'All required checks pass (v1)'; detect fails open on .github changes, an empty diff or an API failure
- [x] #2 The aggregate fails when a selected lane did not succeed, when an unselected lane did not skip, when detect did not succeed, when the license wait did not pass, and when lanes were cancelled; pinned by tests
- [x] #3 The legacy seven contexts keep reporting (skipped when green) until the ruleset switch, so the PR is mergeable under today's rulesets
- [x] #4 merge_queue.py tracks one gate context from one workflow (held-run approval, stand-ins, restarts, retries) and the ruleset transition is documented step by step
- [x] #5 PR runs restore caches but never save them; push to dev or main saves, where that saves time
- [x] #6 tldw_Server_API/tests/CI passes, actionlint with shellcheck is clean, and an old-vs-new replay finds only the documented differences
- [x] #7 Heavy E2E leaves dev PRs: on dev it runs nightly (all browser tiers) and for a PR labelled run-e2e, which it then gates, never on push; main PRs keep full E2E
- [ ] #8 After required-checks.yml is available on main and verified on a main PR, add the aggregate alongside release qualification and retain the trusted main license status.
- [ ] #9 After both branch switches, retire the seven compatibility jobs and update the release helper list and tests together.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stacked on ci/license-first-in-changes (PR #3759); rebase onto dev after it lands.

Measured with gh api (2026-11-30). Before, every PR started 7 required-gate jobs in 2 serial hops (changes, then gate):

- docs PRs: about 4.8 runner-min and 1.6 min wall clock;
- backend: about 7.8 runner-min and 3.9 min;
- frontend: about 10.5 runner-min and 6.4 min.

Estimated after:

- docs: 3 jobs, about 2.6 runner-min;
- backend: 5 jobs, about 6.5;
- frontend: 4 jobs, about 7.8.

There are 3 hops (detect, lanes, aggregate). The last is a job of a few seconds with no checkout.

E2E on dev PRs today: none. The four dev-status-only workflows start no runner, so moving heavy E2E off dev PRs changes nothing there.

Replay: the seven gate workflows at 4715e407c3 against required-checks.yml, its plan and its aggregate. It covered 168 PR and 14 push scenarios: 7 change kinds through the real path classifier, dev/main, license pass/negative/crash, detection ok/failed, and with or without run-e2e.

- Mergeability matches in 140 of 168. The 28 differences are all a failed classifier, which used to go red and now fails open (every eligible lane runs).
- The legacy-context differences are those 28, plus one more case: on dev PRs whose license did not pass, the four dev-status-only contexts report red instead of skipped (the PR was red either way).

Tests: tests/CI, tests/Infrastructure/test_workflow_concurrency_policy.py, tests/Utils/test_release_helper.py and tests/Docs, all green; counts are in the final report. actionlint 1.7.12 with shellcheck 0.11.0 is clean. Bandit is not applicable: the change is CI YAML, a stdlib-only planner script and tests, and the planner reads only env and a file the workflow wrote.

The ruleset switch and the follow-up PR are owner actions; see CI_REQUIRED_GATES.md, Ruleset transition. CLAUDE.md/AGENTS.md still say dev requires seven statuses. Agents may not edit those, so the owner updates that line at the switch.
Owner decisions, 2026-11-30: (1) main-full-ci (27745295) gets All required checks pass (v1) next to Main PR release qualification, after the dev switch (CI_REQUIRED_GATES.md, Ruleset transition, step 4); (2) coverage and container stay off dev PRs; (3) no E2E on push to dev: removed from the plan, so a push runs pre-commit alone, and dev's E2E is the nightly plus the run-e2e opt-in; (4) a labelled dev PR's E2E blocks it, as built. The push-to-dev E2E cost note is gone; a push now costs about +0.7 runner-min over the old pre-commit-only run (detect and the aggregate).
Code review of 4715e407c3..13d4ce2d3f ("with fixes"), fixed on 2026-11-30.

- C1: required-checks.yml runs for pull requests only. Its push and dispatch runs reported the aggregate and the seven legacy names (skipped counts as passing) on dev's and main's heads, which are release and back-merge PR heads and what release.py reads.
  - Push-time work moved to post-merge.yml: pre-commit and its hook-cache save, under prefixed names.
  - The dispatch-only base_sha plumbing went with the trigger, including in the lanes. This also resolves M5: there is no dispatch base left to validate.
  - The nightly's direct dispatch of frontend-e2e-tiers.yml names its critical job 'E2E Critical (dispatch)'.
  - A test evaluates every workflow's job names under every trigger except pull_request against the dev and main required lists plus the aggregate. It catches the old files: 16 offenders.
- I2: legacy backend-required also reports pre-commit, and any failure no legacy name covers fails all seven. A test checks that the legacy names are red exactly when the aggregate is, over every lane state. The merge_queue comment is corrected.
- I3: DEPENDENCY_MANIFESTS now covers every ecosystem GitHub's dependency graph reads. A test walks git ls-files against a separately transcribed list. I kept selection rather than always running the lane, so docs and backlog PRs still skip a job.
- M4: the plan fails open when the planner or path_classifier.py changes. Both new test files are in backend's 'Enforce CI contracts' list and in pre-commit's.
- M6: once the aggregate has failed twice on a head, the queue reads each failure's job and run attempt. A failure from a cancelled attempt is read as cancelled.
- M7: the queue judges every listed aggregate version. Stand-ins and starts group contexts by workflow.
- M8: the pre-commit save is skipped on an exact restore, and setup-bun's cache is off on PRs. The pip-cache doc is corrected: nothing in these workflows saves it now.
- M9: each lane's verdict is pinned to its gate job.
- M10: documented that pre-commit no longer runs on PRs into other branches.
- Landing additions and three fail-closed transition checks are in CI_REQUIRED_GATES.md and design section 7. The checks are: a matrix job's result, the outputs of a failed called workflow, and check-run id = job id.
ADR required: no. This applies the dev switch already specified by Docs/ADR/115-single-required-check.md and section 7 of the design. Verified #3857 and PR-only trigger fix 01a68dfd297 in dev 46e5abacc51. Actions integration 15368 reported a successful aggregate for #5002 and #5868. The queue and orchestrator preflight passed 905 tests, with one existing Bash 4+ skip. Migrated dev-core-required-gates (21824526) from version 58227847 to 63556114 by replacing only the required check list. Verified the active strict rule and unchanged bypass actors, branch scope and trusted license rule. GitHub and the queue reader agree on the two required checks. Open PR #5454 reports both and remains behind the current base. The separate main release and license gates are unchanged. main c786f6fdd81 lacks required-checks.yml and open main PR #5098 cannot emit the aggregate. Retain the transition jobs and release helper list through the main rollout. Track remaining steps in Docs/Development/CI_REQUIRED_GATES.md under Ruleset transition.
Post-switch evidence: GitHub rule suite 5938614803 passed the core status, license status and pull-request rule without bypass on #5020, merge 92cd9054674. Both required checks succeeded for head 2bd24f788cd. The combined queue, required workflow, Backlog, release helper and release documentation suites passed 1,078 tests, including strict MkDocs. The existing Bash 4+ test skipped on Bash 3. No workflow or Python code changed.
PR #5873 review verified the conditional license wait in required-checks.yml and confirmed that release.py checks the fetched origin/main SHA before preparing release metadata. Verify the aggregate on that commit before retiring compatibility jobs.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
required-checks.yml now runs PR CI:

- The detect job waits for the trusted audit when LICENSE_FIRST_CI_ENABLED is true. After admission it checks Backlog IDs and classifies the change once for Helper_Scripts/ci/required_checks_plan.py.
- The former gates as workflow_call lanes: backend, frontend, security-lane, coverage, e2e, container, e2e-critical, pre-commit.
- One if: always() aggregate, 'All required checks pass (v1)'. It fails when a selected lane did not succeed, an unselected lane did not skip, detection did not succeed, or the license did not pass.

The dev ruleset requires the aggregate on the current base and a separate trusted license status. The queue reads the configured aggregate and requires success. The seven legacy names remain available for release validation and rollback until the main switch and verification of the pre-bump origin/main SHA.

PRs restore caches and never save; pushes save. Heavy E2E left required dev-PR CI: on dev it runs nightly (all browser tiers) and for a PR labelled run-e2e, which it then gates, never on push; main PRs keep full E2E.

Docs: the design spec, ADR-115, CI_REQUIRED_GATES.md (one check, transition steps, queue) and notes in the merge-queue specs. land_required_gates.sh now judges the aggregate.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
