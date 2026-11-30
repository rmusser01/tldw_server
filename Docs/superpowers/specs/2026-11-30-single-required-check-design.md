# One Required Check for PR CI

**Date:** 2026-11-30
**Task:** TASK-15788
**ADR:** [ADR-110](../../ADR/110-single-required-check.md)
**Builds on:** TASK-15735 (the license wait inside the first job), ADR-063 (merge queue), ADR-106 (dev PRs run sanity checks)

## 1. Why

The account's hosted-runner pool is capped at about 40 concurrent jobs, and it is often throttled. Every job queues for a
runner, and every serial hop queues again.

A dev PR today runs seven required workflows. Each has its own change detection, its own license wait and its own gate
job. Measured on three PRs merged into dev on 2026-11-29, before TASK-15735:

| PR | Kind | Jobs started | Runner-minutes |
|---|---|---|---|
| #3721 | backend | 14 | 9.1 |
| #3682 | frontend | 11 | 9.4 |
| #3720 | docs only | 14 | 5.4 |

The job steps show where the time goes:

- A full-history checkout of a 30,000-file repository takes 22-44 s, and every job does one.
- `bun install` takes 17 s and the pre-commit hooks 24 s, so installs are not the cost.
- Bandit takes 154 s on backend PRs.

Four of the seven required workflows (coverage, e2e, container build and E2E Critical) start no runner on dev at all:
every job is skipped. They only report a skipped required check.

## 2. Shape

One orchestrator workflow, `.github/workflows/required-checks.yml` ("Required Checks"), runs on `pull_request` to dev and
main (no `paths`), and on nothing else.
- A push or dispatch run would report the aggregate and the legacy names on the commit it ran for. A skipped legacy
  check counts as passing, and that commit is also the head of the next release or back-merge PR. So such a run could
  satisfy a ruleset before the PR's own run did, and `release.py` reads those names on main's tip.
- Push-time work is `post-merge.yml`'s: it calls pre-commit, which saves the hook cache. Its check names carry its
  caller job's prefix, so no ruleset requires them.
- A test pins, for every workflow and every trigger other than `pull_request`, that no job reports a name a ruleset
  requires.
- (2026-11-30 review fix C1. The first version also ran on push and dispatch.)

Its jobs:

```
detect ──> backend ────────┐
       ──> frontend ───────┤
       ──> security ───────┤
       ──> coverage ───────┤
       ──> e2e ────────────┼──> all-required ──> queue-tick (failure only)
       ──> container ──────┤                ──> legacy contexts (failure only, transition)
       ──> e2e-critical ───┤
       ──> pre-commit ─────┘
```

- **`detect`** is the one change classification.
  - It checks out the merge commit blobless (`filter: blob:none`, `fetch-depth: 0`), because it only diffs names.
  - It runs the license wait (`.github/actions/license-first-gate`), the shared classifier
    (`.github/actions/detect-required-gate-changes`), the backlog task-id check and the dev quickstart dry check.
  - It then runs `Helper_Scripts/ci/required_checks_plan.py`, which decides the lanes.
- **Lanes** are the former gate workflows, now `on: workflow_call` children called with `uses:`.
  - Each runs only when `detect` selected it.
  - Each exports one `verdict` output: the result of the job or jobs that used to be the required check.
- **`all-required`** ("All required checks pass (v1)") is the one required check.
  - Its `if: always()` means it never skips, including on a cancelled run.
  - It has no checkout and runs one inline script over `toJSON(needs)`.
- **`queue-tick`** wakes the merge queue when the aggregate fails, exactly as the per-gate ticks did.
- **Legacy contexts** are seven jobs named after today's required checks. They exist only for the ruleset transition
  (section 7).

The license audit (`frontend-license-policy/trusted/<base>`, from `pull_request_target`) stays separate and trusted.

### Lanes and when `detect` selects them

| Lane | Child workflow | Verdict | dev PR | main PR |
|---|---|---|---|---|
| backend | backend-required.yml | `backend-required` job | backend changed | backend changed |
| frontend | frontend-required.yml | `frontend-required` job | frontend changed | frontend changed |
| security | security-lane.yml | `security-required` job | security-relevant or dependency manifest changed | same |
| coverage | coverage-required.yml | both coverage jobs | no | coverage required |
| e2e | e2e-required.yml | `e2e-required` job | `run-e2e` label | e2e changed or label |
| container | container-build-check.yml | the `build` matrix | no | always |
| e2e-critical | frontend-e2e-tiers.yml | `critical` job | `run-e2e` label | backend or e2e changed, or label |
| pre-commit | pre-commit.yml | `run-pre-commit` job | always | always |

A push to dev or main runs pre-commit alone, through `post-merge.yml`; heavy E2E never runs on push (owner decision,
2026-11-30). A test pins each verdict to its job.

The selection matches today's behaviour wherever today's gate would no-op:
- An unselected backend or frontend lane is one whose gate job would have printed "No-op pass".
- An unselected security lane is one where bandit would not have run and no dependency manifest changed.
  - `DEPENDENCY_MANIFESTS` lists every manifest and lock file GitHub's dependency graph reads, for every ecosystem it
    supports, whether or not this repository uses it yet: Go, Swift, Cargo, Bundler, Composer, Maven/Gradle, NuGet,
    pub and Hex, besides npm-family and Python.
  - So a PR that changes none of them gives the dependency review nothing to compare.
  - A test walks `git ls-files` against GitHub's list, transcribed separately, so a newly added manifest of a known
    kind cannot slip through.
  - (Review fix I3: the first version missed `go.mod`, `go.sum` and `Package.swift`, and claimed parity it did not
    have.)
- The dev columns match ADR-106: no image builds, coverage floors or browser tests on dev PRs.

**Fail open.** `detect` selects every lane eligible for the base, with every change flag set, when any of these holds:
- a path under `.github/` changed;
- the planner itself (`Helper_Scripts/ci/required_checks_plan.py`) or the path classifier changed;
- the diff is empty;
- the classifier step failed (it runs with `continue-on-error`, so a diff error runs more, not less).

The license wait never fails open.

### Gate semantics of `all-required`

`all-required` fails when:

1. `detect` did not succeed;
2. on a pull request, the license wait did not report a pass (it says which of the two happened, as TASK-15735's refusal does);
3. `detect` reported no lane plan, or a plan whose lanes differ from the jobs it needs;
4. a selected lane's `verdict` is not `success`. This covers failed, cancelled and never-started lanes, and a lane whose
   called workflow could not start;
5. an unselected lane did not skip.

It passes only when none of these holds. A lane's advisory jobs do not affect its verdict: frontend's shared-UI coverage
shards, and E2E's ux-regression job.

**Versioning.** The name carries a version: "All required checks pass (v1)". When the lanes it requires or their
semantics change, the version is bumped together with a ruleset update. A green from an older definition then stops
counting on PRs that have not rerun. In practice strict mode already forces a rerun, so this is defence in depth.

### Children

Each child keeps its job ids and step content.
- Its triggers become `workflow_call`. It takes inputs for every change flag, plus `base_sha` for dispatch diagnostics.
- These are removed from it: its `changes` job, `admission` and `await_license` jobs, license and change-detection
  refusal steps, `queue-tick`, and workflow-level `concurrency`.
- `needs.changes.outputs.<flag>` becomes `inputs.<flag>`.
- **Pure aggregators are folded away.** `coverage-required` and `container-build-check` become the lane verdict.
- **Gate jobs that also do work keep their internal checks.** `backend-required` still checks its four main-only test
  jobs, and `frontend-required` its unit shards. On main PRs that keeps today's extra hop; on dev those jobs are skipped.
- **Called workflows can't hold write jobs.** A called workflow cannot hold a job asking for more permissions than its
  caller grants, so no child keeps a write-permission job.
  - The queue kick therefore stays a dispatch-only job in `security-required.yml`. That file exists on main, and GitHub
    only dispatches a file that exists on main.
  - The security lane itself moves to the new `security-lane.yml`.
- `frontend-e2e-tiers.yml` also keeps `workflow_dispatch` (its `tier` input), for manual tiers and the nightly.
- `pre-commit.yml` gains the dev-only CI/backlog contract tests. They used to sit in backend-required's `changes` job,
  where they delayed the backend gate; here every PR runs them without delaying anything.
  - Its own push trigger moves to the orchestrator.

## 3. E2E

Today no E2E runs on a dev PR: E2E Critical, e2e-required and every browser workflow are skipped or not triggered for a
dev base. They run only on main PRs and in main-scheduled nightlies.

- **No E2E on push to dev** (owner decision, 2026-11-30). A merge to dev starts no browser or in-process E2E; dev's
  E2E coverage between releases is the nightly.
- **Nightly.** `server-regression-nightly.yml` also dispatches `frontend-e2e-tiers.yml` on dev with `tier=all-tiers`.
  Schedules run from main's copy, so this takes effect after the next release. It runs the browser tiers only;
  the in-process suite (`e2e-required.yml`) is a `workflow_call` lane and runs on main PRs and labelled dev PRs.
- **Opt-in.** The `run-e2e` label on a dev PR selects both E2E lanes, and they then gate that PR.
  - The orchestrator does not trigger on `labeled`: a run for an unrelated label would cancel the real run, and any
    path that skipped the aggregate would read as a pass.
  - So the label is read on the next push, or on close and reopen.
- **Main PRs** keep full E2E: critical (when relevant), ux-regression and the in-process suite.
- No PR smoke is added. The cheap smoke that catches real breakage on dev PRs is already there: the frontend lane's
  typecheck and lint, and backend's compile and HTTP-guard checks.

## 4. Caches

PR runs restore caches and never save them. Push runs to dev or main save. A PR-saved cache is scoped to that PR's
merge ref: no other PR can read it, and it evicts useful entries under the repository's 10 GB limit.

| Cache | Change | Why |
|---|---|---|
| pip (setup-python-deps) | `actions/cache/restore` always; `actions/cache/save` only on push | setup-python's built-in cache saved from every PR run. Under uv it holds little more than the uv wheel, so this is churn removal, not speed. No lane that installs Python dependencies runs on push, so nothing here saves it: the lanes restore, by prefix, what the other push workflows that use the action save (such as `onboarding-docs-gate.yml`), or nothing. |
| pre-commit hook environments | restore on every run, save on push unless the restore was exact | Every PR builds the ruff, black and pre-commit-hooks environments. `post-merge.yml` runs pre-commit on push to dev or main, which saves them. |
| Bun binary (`oven-sh/setup-bun`) | its cache off on pull requests (`no-cache`) | The action saves in a post step on every event, so PR runs saved PR-scoped copies. Downloading the binary takes seconds. |
| Docker layers (container lane) | `cache-from: type=gha` only, never `cache-to` | `publish-ghcr-main.yml` already saves the app image's layers on push to main. Main PRs restore them at no save cost. |
| uv package cache | not added | Python dependencies are installed only off the dev hot path (main PRs, labelled dev PRs and the nightly). The `dev` extra is multi-GB, and saving it per key would churn the 10 GB limit. Revisit with a measured install time. |
| bun install cache | not added | `bun install` measured 17 s. Restoring a multi-hundred-MB cache costs about the same. |
| Playwright browsers | not added | E2E-only, and `install --with-deps` is dominated by apt packages, which a browser cache does not cover. |

## 5. Merge queue

`Helper_Scripts/ci/merge_queue.py` judges one check context, `All required checks pass (v1)`, from one workflow file,
`required-checks.yml`, plus the license status (and `Server CI verdict` when the dev ruleset requires it).

- `CONTEXTS` and `GATE_WORKFLOWS` hold one gate workflow. A ruleset naming two aggregate versions (around a bump) gives
  that workflow two contexts, and the queue judges both, as GitHub does (review fix M7). Stand-ins and starts group
  contexts by workflow, so one run stands in for, or is approved or restarted once for, all of them.
- **Held-run approval** after a queue rebase approves one run. `cleanup_approval_runs` deletes every other held run, as
  today. pre-commit is now part of the approved run, so it runs on rebased heads, which it did not before.
- **`required_run_stand_ins`.** A live orchestrator run stands in as running. A completed run without the aggregate check
  stands in as one failure.
- **The cancelled-run restart** re-runs the whole orchestrator once per head. The aggregate runs in a cancelled run too
  (`if: always()`) and fails there. Once the aggregate has failed twice on a head, the queue reads each failure's job
  and run attempt. A failure from an attempt that ended cancelled is read as cancelled, not as the first of two
  failures (review fix M6).
- **A retry** re-runs the run's failed jobs. A failed reusable-workflow job re-runs its whole called workflow, and the
  aggregate re-runs after it. `detect` is not re-run, so a negative license verdict is still kept, as before.
- **Two differences** from today's seven gates:
  - A failure is known only when every lane has finished, because the aggregate needs them all. Today a fast gate could be
    retried while a slow one was still running.
  - Failed lanes are retried together, once, and a second failure evicts.
- **Which aggregate name.** The queue reads the dev ruleset at start-up (as `_configure_server_ci_gate` already does). It
  uses the `All required checks pass (v…)` name it finds there, or v1 if the ruleset still lists the legacy names.
  Before the ruleset switch the legacy contexts and the aggregate agree by construction, so judging the aggregate is the
  same decision:
  - each legacy context fails when one of its lanes fails the aggregate;
  - backend-required also fails when pre-commit does, because pre-commit now holds the contract tests that used to fail
    it (review fix I2);
  - all seven fail when the aggregate fails for a reason none of them covers.

  A test runs every lane state and checks that the legacy names are red exactly when the aggregate is.

## 6. Expected cost

The estimates combine the step timings measured on the three PRs above with the new job graph. A "hop" is one serial
runner wait.

| PR | Jobs (now → new) | Serial hops (now → new) | Runner-min (now → new) | Wall clock on a free pool (now → new) |
|---|---|---|---|---|
| backend (#3721) | 7 → 5 | 2 → 3 | ~7.8 → ~6.5 | ~3.9 → ~3.5 min |
| frontend (#3682) | 7 → 4 | 2 → 3 | ~10.5 → ~7.8 | ~6.4 → ~6.2 min |
| docs only (#3720) | 7 → 3 | 2 → 3 | ~4.8 → ~2.6 | ~1.6 → ~2.6 min |

- "Now" is the TASK-15735 shape: the change detection and the gate per workflow, plus pre-commit.
- Wall clock adds one queue wait per hop.
- **The new shape has one more hop but up to 4 fewer jobs.** Under a throttled pool, fewer queued jobs matter more than
  one tiny extra hop. The aggregate needs no checkout and takes seconds.
- **Docs-only PRs pay for the moved contracts.** The pre-commit lane now carries the CI/backlog contract tests (~40 s)
  that used to run inside backend's change detection.
- On green, the legacy jobs are skipped and start no runner.
- **A push to dev or main** starts 1 job, pre-commit through `post-merge.yml` (~1.5 runner-min), as it did before. It
  starts no E2E, so the earlier estimate of about one E2E Critical run per quiet stretch of merges no longer applies.

## 7. Ruleset transition

Today the dev ruleset (`dev-core-required-gates`, ID `21824526`) requires the seven legacy names. The PR that introduces
the orchestrator has to be mergeable under that ruleset, and dev must never require a context that dev's own code does
not report.

**Chosen: report both names, then switch the ruleset, then drop the legacy names.**

1. **The orchestrator PR reports both.**
   - It reports "All required checks pass (v1)" and seven legacy jobs named `backend-required`, `security-required`,
     `coverage-required`, `frontend-required`, `e2e-required`, `container-build-check` and
     `E2E Critical (Tier 1 + Journeys)`.
   - A legacy job is skipped (no runner, and it counts as passing) when its lanes passed the aggregate. It runs and
     fails otherwise.
   - `backend-required` also fails when pre-commit does.
   - All seven fail when the aggregate fails for a reason none of them covers.
   - So the PR satisfies today's ruleset, and no legacy name is ever green while the aggregate is red.
2. **Land it by hand, with the queue paused.**
   - Land #3759 first, then retarget this PR to dev. It is stacked on `ci/license-first-in-changes`, and the orchestrator
     triggers only for a base of dev or main.
   - Never arm this PR. dev's queue code is the old code until this merges. It knows neither the orchestrator's held run
     (it would delete it after a rebase) nor its contexts.
   - Steps: set `MERGE_QUEUE=off`, rebase the branch by hand, wait for the seven legacy checks and the license status,
     merge, then set `MERGE_QUEUE=on`.
   - From then on dev's queue judges the aggregate.
   - Expect armed PRs to be evicted with the "dev changed workflow files" reason: the Actions token cannot rebase
     across a workflow change. Their owners rebase by hand and arm again.
   - Make the ruleset edits only with review fix C1 on dev (the orchestrator triggers on pull requests only). Without
     it, a push run's green aggregate and skipped legacy checks on dev's head could satisfy a ruleset.
3. **Switch the dev ruleset any time after step 2, then add the aggregate to the main ruleset** (the exact edits are
   below). Every PR's `pull_request` run uses its merge commit's workflows, so every open PR runs the orchestrator from
   step 2 on and reports both names. Both edits are reversible at any time.
4. **A follow-up PR removes the legacy jobs** and the doc's legacy list (`Helper_Scripts/release.py` reads it) after the
   switch.

**Rejected: switch the ruleset first, then merge.**
- From the switch until the merge, no PR can merge: none reports the new context yet.
- If the PR fails or must be reverted, dev is blocked until the ruleset is reverted too.
- The ordering is fragile and buys only the removal of seven skipped jobs.

**Exact ruleset edits (owner, after step 2):**

- **`dev-core-required-gates` (21824526).** In the `required_status_checks` rule:
  - Remove the seven contexts.
  - Add `All required checks pass (v1)` with `integration_id` 15368 (GitHub Actions).
  - Keep `strict_required_status_checks_policy: true`.
  - Change nothing else.
- **`frontend-license-gate-dev` (19362594):** unchanged. The license status stays separate.
- **`main-full-ci` (27745295), after the dev switch** (owner decision, 2026-11-30). In its `required_status_checks`
  rule:
  - Keep `Main PR release qualification`.
  - Add `All required checks pass (v1)` with `integration_id` 15368.
  - Keep `strict_required_status_checks_policy: true`.
  - Change nothing else.

  Main PRs then also require the lanes that run there (coverage, the image builds, E2E). A release PR from dev reports
  the aggregate as soon as dev has the orchestrator. A PR into main whose branch does not contain
  `required-checks.yml` (a hotfix cut from main before the release that carries it) cannot report it. So if a hotfix
  might be needed first, make this edit when that release has merged.
- **`safee` (5653432):** unchanged.

**Rollback.**
- Put the seven contexts back in the dev ruleset. The legacy jobs report them until step 4.
- Remove the aggregate from `main-full-ci`.

**Transition checks: verify each once on GitHub.** All three fail closed: a wrong assumption gives a false red, never a
false green.
1. **A matrix job's result.** `jobs.<matrix job>.result` in a reusable workflow should be the whole matrix's result
   (the container lane's verdict). Verify on the first main PR.
2. **Outputs of a failed called workflow.** A reusable workflow's outputs should be set when the called workflow fails.
   Verify with a frontend PR whose advisory coverage shard fails: the lane's verdict should still read `success`.
3. **Check-run ids.** An Actions check run's id should equal its job id; the queue's cancelled-attempt lookup (section 5)
   relies on it. Verify on the first restart.

`CI_REQUIRED_GATES.md` says where to look for each.

## 8. Differences that remain

**What the replay found.** The replay ran the seven gate workflows as they were (4715e407c3) against the
orchestrator over 168 PR scenarios. These covered seven change kinds (classified by the real path classifier),
`dev` and `main`, license pass / negative / crash, detection ok or failed, and with or without `run-e2e`. Two kinds
of difference remain, both intended:

- **A classifier that failed fails open** (28 scenarios). The old gates went red; the plan now runs every eligible
  lane, and the aggregate passes only if they do.
- **On a `dev` PR whose license wait did not pass, the four dev-status-only legacy contexts go red.** They used to
  report skipped. The PR is red either way; only the number of red checks differs.

**What changes in the work that starts.**
- **The security lane is skipped when no security-relevant path and no dependency manifest changed.** Before, its job
  ran on every PR.
  - A skipped lane loses nothing: with no manifest of any ecosystem GitHub's dependency graph reads changed, the
    dependency review has nothing to compare, and bandit would not have run.
  - The first version of this design claimed that parity while missing several ecosystems (review I3, section 2).
- Nothing runs E2E on push to `dev`, as before. Dev's E2E is nightly (all browser tiers) or opt-in by label.
- A change under `.github/`, to the planner or to the path classifier runs every lane.
- A docs-only `main` PR no longer starts the ux-regression job, which would have skipped itself.

**Other differences:**

- pre-commit becomes part of the required check. It was not required before.
- **There is no manual dispatch of the required gates any more.**
  - It went with the `base_sha` diagnostic input, because a dispatched run would publish the required names (review C1).
  - To re-check a PR, re-run its run.
  - `security-required.yml` keeps only the queue kick.
  - `frontend-e2e-tiers.yml` keeps its dispatch, for the nightly and manual tiers. Its critical job is then named
    `E2E Critical (dispatch)`.
- **A PR into a branch other than dev or main no longer runs pre-commit.** pre-commit used to trigger on every pull
  request (review M10).
- The check names inside lanes gain a prefix, for example `Backend / backend-required`.
- **On a negative license verdict, `detect` is green** with the gate's `::error::` and every lane is skipped. The
  aggregate is red. That matches TASK-15735's `changes` job.

## 9. Owner decisions (answered 2026-11-30)

1. **main ruleset: yes.** After the dev switch, `main-full-ci` requires `All required checks pass (v1)` next to
   `Main PR release qualification` (section 7). Main PRs then also require coverage, the image builds and E2E,
   which until now ran there without being required.
2. **Coverage and container build on dev PRs: off**, as ADR-106 decided and as built.
3. **E2E on push to dev: no.** Dev's E2E is nightly only, plus the `run-e2e` opt-in; main PRs keep full E2E.
4. **A labelled dev PR's E2E: blocking**, as built. It is part of the aggregate.

## 10. Tests

- `tldw_Server_API/tests/CI` pins the orchestrator's jobs, conditions, permissions and lanes.
- The aggregate script is executed over every lane state: selected and success, failure, cancelled or skipped;
  unselected and skipped or ran; detect failed; license negative; missing plan.
- The plan script is executed over events, bases, labels and fail-open cases.
- The queue tests cover one gate workflow: held-run approval, stand-ins, restart and retry.
- An old-against-new replay over scenarios compares lane selection and required outcomes with today's seven gates.
- Review fixes (2026-11-30):
  - **C1.** For every workflow and every trigger other than `pull_request`, no job name, evaluated for that event,
    is a name the dev or main rulesets require (dev's list as `release.py` reads it, main's release qualification, the
    aggregate).
  - **I2.** Every lane state leaves the legacy names red exactly when the aggregate is, and a pre-commit failure fails
    `backend-required`.
  - **I3.** `git ls-files` is walked against GitHub's manifest list.
  - **M6.** A cancelled attempt's aggregate failure is retried, not counted twice.
  - **M7.** Two listed versions are both judged, and one run stands in for both.
  - **M8.** No lane step saves a cache on a pull request.
  - **M9.** Each lane's verdict is its former gate job.
