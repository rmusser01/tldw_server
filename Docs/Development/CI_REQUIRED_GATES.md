# CI Required Gates

This document defines the required pull-request gates and server CI tiers.

## Server CI tiers

[ADR-106](../ADR/106-dev-pr-sanity-only.md) (amended by [ADR-324](../ADR/324-dev-pr-backend-static-ratchets.md)) defines the `dev` sanity checks. [ADR-096](../ADR/096-tiered-development-and-release-ci.md) defines full server qualification.

| Event | Validation |
| --- | --- |
| `dev` PR, including forks | Trusted license status, backlog ID and format validation, path-scoped Python syntax, HTTP client patch guard, embeddings call-graph check, blocking diff-gated `ruff` and `mypy` ratchets, bare-Python pure-AST static lint suite (`Helper_Scripts/ci/static_lint_suite.py`), frontend lint and type checking, and static security. Pre-commit and workflow lint retain their existing PR scopes. |
| Nightly on `dev` | Existing broad Linux 3.12 shards and the `TEST_MODE=0` rate-limit lane, at the regression run's immutable event SHA |
| PR into `main` | Complete existing Linux/macOS/Windows matrices and checked wheel/sdist, including a clean wheel install and import. The five-image build check and path-scoped browser and coverage suites retain their existing routes. Require `Main PR release qualification` at the current base. |
| `main` push, tagged Docker publication or manual server publication | The same full validation at the actual event SHA before eligible PyPI or GHCR jobs can publish |

Full Linux regression runs on nightly and release events. Focused Jobs and browser suites retain their own workflows. Standalone MCP Unified publication retains its own release gates.

For a non-publishing full qualification, dispatch `CI` with `nightly=false` on the intended ref. Check the resulting run's SHA and `Full release qualification` conclusion. The default-branch `Server Nightly Dispatcher` runs at 09:43 UTC and dispatches `CI` with `nightly=true` on `dev`. It skips an active or successful nightly for the observed SHA and retries a SHA without such a run. A push during dispatch can advance `dev`, so verify the SHA of the regression run itself. Dispatcher success alone establishes neither coverage nor regression success.

1. Verify that backend, frontend, and documentation PRs into `dev` report all required contexts. Confirm no image build, coverage, or browser job starts. Check that docs and backlog-only PRs still reach backlog ID validation.
2. Open a CI-only promotion to `main`. Verify `Main PR release qualification` reports from the pull-request event and succeeds at the current base. Bind that exact context to GitHub Actions (integration `15368`) in a strict `main` ruleset alongside the existing license status. Then merge the promotion. After qualification, the push follows the normal rolling image and PyPI publication policy.
3. Observe the scheduled dispatcher and its broad nightly run. Confirm the reported SHA and unchanged-SHA deduplication. A failed nightly remains retryable. Use the manual CI dispatch for an additional full qualification without publication.

When retargeting a PR, update its branch against the new base to trigger that base's checks. Publish from refs that contain the qualification workflows so release and manual triggers use the new gates.

## One Required Check (TASK-15788)

Since TASK-15788 one workflow, `.github/workflows/required-checks.yml` ("Required Checks"), runs every
required gate on pull requests to `dev` and `main`. Design: `Docs/superpowers/specs/2026-11-30-single-required-check-design.md`;
decision: [ADR-115](../ADR/115-single-required-check.md).

**It runs for pull requests only.**
- A push or dispatch run would report `All required checks pass (v1)` and the legacy names on the commit it ran
  for. A skipped check counts as passing, and that commit is also the head of the next release or back-merge PR,
  so such a run could satisfy a ruleset before the PR's own run.
- `Helper_Scripts/release.py` reads the required names on `main`'s tip.
- Push-time work lives in `.github/workflows/post-merge.yml` instead. It runs pre-commit and saves its hook cache,
  and no ruleset requires its job names.
- `test_no_run_outside_a_pull_request_reports_a_required_name` pins this for every workflow.

A PR into a branch other than `dev` or `main` no longer runs pre-commit. pre-commit used to trigger on every pull
request.

- **`detect`.** It waits for the license audit (`.github/actions/license-first-gate`) and classifies the change
  once. It also checks backlog task ids and the dev quickstart target. Then `Helper_Scripts/ci/required_checks_plan.py`
  chooses the lanes.
  - It fails open, running every lane eligible for the base, when any of these holds:
    - a change under `.github/`;
    - a change to the planner or to `Helper_Scripts/ci/path_classifier.py`;
    - an empty diff;
    - a failed classifier.
- **Lanes.** The former gate workflows, now `workflow_call` children, each run only when selected:
  `backend-required.yml`, `frontend-required.yml`, `security-lane.yml`, `coverage-required.yml`,
  `e2e-required.yml`, `container-build-check.yml`, `frontend-e2e-tiers.yml` (tier `critical`) and `pre-commit.yml`.
  - `dev` PRs never select coverage, the image builds or E2E (ADR-106), except that a `run-e2e` label selects both
    E2E lanes.
  - `main` PRs select everything relevant.
  - The security lane runs when a security-relevant path or a dependency manifest changed. The manifests
    (`DEPENDENCY_MANIFESTS`) cover every ecosystem GitHub's dependency graph reads, so a PR that changes none of
    them has nothing for the dependency review to compare. A test walks `git ls-files` against GitHub's list.
- **`All required checks pass (v1)`.** The one required check, `if: always()`. It fails when:
  - `detect` did not succeed;
  - the license wait did not pass;
  - a selected lane's `verdict` is not `success` (failed, cancelled or never started);
  - an unselected lane did not skip.

  Each lane's verdict is the result of the job that used to be its required check.
- **The name's version** changes with the check's definition, together with the ruleset.
- **`queue-tick`** wakes the merge queue when the aggregate fails. `security-required.yml` now holds only the queue's
  kick: it has to be a dispatchable file that exists on `main`.

The license status `frontend-license-policy/trusted/dev` stays separate: the `pull_request_target` audit posts it.

**Caches.** Pull requests restore caches and never save them.
- **pre-commit's hook environments:** saved by `post-merge.yml` on a push to `dev` or `main`, unless the restore was
  exact.
- **setup-python-deps' pip cache:** no lane that installs Python dependencies runs on push, so nothing here saves
  it. The lanes restore, by prefix, whatever other push workflows that use the action saved (such as
  `onboarding-docs-gate.yml`), or nothing. Under uv that cache holds little more than the uv wheel.
- **The Bun binary** (`oven-sh/setup-bun`, which saves in a post step on every event): its cache is off on pull
  requests.
- **The container builds' Docker layers:** restored (`cache-from: type=gha`) only from `publish-ghcr-main.yml`'s
  saves on `main`, never saved by a PR.

**E2E.** Heavy E2E no longer runs on required `dev`-PR CI, and never on a push to `dev` (owner decision,
2026-11-30). On `dev` it runs:
- every night, all browser tiers, dispatched by `server-regression-nightly.yml` from `main`'s copy (it takes effect
  after the next release);
- on a `dev` PR labelled `run-e2e`, read on the next push. Both E2E lanes then gate that PR.

`main` PRs keep full E2E.

### Ruleset transition

1. **The PR that introduces the orchestrator reports both shapes.** Besides the aggregate, seven transition jobs
   carry the legacy names below.
   - Each one is skipped (no runner, and it counts as passing) when its lanes passed the aggregate.
   - It runs and fails otherwise. `backend-required` also fails when pre-commit does, because pre-commit now holds
     the contract tests that used to fail it.
   - All seven fail when the aggregate fails for a reason none of them covers.
   - So that PR satisfies today's ruleset, and a legacy name is never green while the aggregate is red.
2. **Land that PR by hand, with the queue paused.**
   - **Land PR #3759 first, then retarget this PR to `dev`.** It is stacked on `ci/license-first-in-changes`, and the
     orchestrator triggers only for a base of `dev` or `main`, so nothing reports until it is retargeted.
   - **Never arm it.** dev's queue code is the old code until this PR merges, and the old code would delete the
     orchestrator's held run after a rebase.
   - Run `gh variable set MERGE_QUEUE --body off`, rebase the PR onto `dev` by hand, and wait for the seven legacy
     checks and the license status.
   - Merge it, then run `gh variable set MERGE_QUEUE --body on`. From then on the queue judges the aggregate.
   - **Expect armed PRs to be evicted** with the "`dev` changed workflow files" reason. The Actions token cannot
     rebase a branch across a workflow change. Each owner rebases by hand (`git fetch origin dev && git rebase
     origin/dev`, force-push with lease) and arms again.
   - **Make steps 3 and 4 only with this PR's review fix C1 on `dev`.** The orchestrator must trigger on pull
     requests only. Before that fix, a push run's skipped legacy checks and green aggregate on `dev`'s head could
     satisfy a ruleset.
3. **At any time after step 2, the owner edits ruleset `dev-core-required-gates` (21824526).** In its
   `required_status_checks` rule:
   - remove the seven contexts;
   - add `All required checks pass (v1)` with `integration_id` 15368;
   - keep `strict_required_status_checks_policy: true`.

   Rollback: put the seven back. The transition jobs report them until step 5.
4. **After step 3, the owner edits ruleset `main-full-ci` (27745295)** (owner decision, 2026-11-30). In its
   `required_status_checks` rule:
   - keep `Main PR release qualification`;
   - add `All required checks pass (v1)` with `integration_id` 15368;
   - keep `strict_required_status_checks_policy: true`.

   Main PRs then also require the lanes that run there (coverage, the image builds, E2E).
   - A release PR from `dev` reports the aggregate as soon as `dev` has the orchestrator.
   - A PR into `main` whose branch lacks `required-checks.yml` cannot report it. That means a hotfix cut from `main`
     before the release that carries the file. If such a hotfix may come first, make this edit once that release has
     merged.

   Rollback: remove the aggregate from `main-full-ci`.
5. **A follow-up PR removes the transition jobs.** It also replaces the list below, which `Helper_Scripts/release.py`
   reads, with the aggregate.

**Transition checks: verify each once on GitHub.** Each was designed to fail closed, so a wrong assumption gives a
false red, never a false green. The aggregate's job summary lists each lane's verdict and job result.

1. **A matrix job's result.** In a reusable workflow, `jobs.<matrix job>.result` should be the result of the whole
   matrix: `container-build-check.yml`'s verdict is `jobs.build.result`.
   - Where to look: the first `main` PR, where the container lane runs.
   - Expected: the summary shows `verdict 'success'` when every image built, and a failure when one did not.
2. **Outputs of a called workflow that failed.** A reusable workflow's outputs should still be set when the called
   workflow fails.
   - Where to look: a frontend PR whose advisory shared-UI coverage shard fails while `frontend-required` passes.
   - Expected: the aggregate passes.
   - If the output is empty instead, every advisory failure turns the required check red. The fix would be moving
     those advisory jobs out of the lane.
3. **Check-run ids.** An Actions check run's id should equal its job's id. The queue relies on this to discount the
   aggregate failure of a cancelled run attempt.
   - Where to look: the first run the queue restarts after a cancellation.
   - Expected: the queue's log reads the job and attempt.
   - If GitHub returns nothing, that failure still counts, as it did before.

## Required Check Names

The active `dev-core-required-gates` repository ruleset requires these checks until the switch in
[Ruleset transition](#ruleset-transition), after which it requires `All required checks pass (v1)` alone. Until the
follow-up PR, `required-checks.yml`'s transition jobs report them:

1. `backend-required`
2. `security-required`
3. `coverage-required`
4. `frontend-required`
5. `e2e-required`
6. `container-build-check`
7. `E2E Critical (Tier 1 + Journeys)`

These check names are stable and must remain unchanged. Each status is bound to
GitHub Actions integration `15368`.

`coverage-required`, `e2e-required`, `container-build-check`, and `E2E Critical (Tier 1 + Journeys)`
report skipped jobs on `dev` PRs. Keep those workflows' unfiltered `dev` PR triggers while the ruleset
requires the contexts. GitHub counts a skipped job as passing. A workflow skipped by a trigger filter can leave
its required check pending.

## Live `dev` Enforcement

GitHub aggregates two active, `dev`-only repository rulesets:

- `dev-core-required-gates` (ID `21824526`) requires all seven checks above (until the
  [Ruleset transition](#ruleset-transition)), uses strict/current-base enforcement, and has no bypass actors.
- `frontend-license-gate-dev` (ID `19362594`) retains the pull-request rule
  and requires `frontend-license-policy/trusted/dev` from integration `15368`.

The effective pull-request rule sets the required approving-review count to
zero, dismisses stale reviews after a push, and requires extra approval for
unattributed changes.
Neither ruleset grants an administrative bypass; GitHub reports
`current_user_can_bypass: never` for both.

If the additive core ruleset malfunctions, disable ruleset `21824526` without
deleting it or modifying ruleset `19362594`, then record the before/after API
responses in TASK-13013.2.

### Container Build Check Details

`container-build-check` builds `app`, `worker`, `audio-worker`, `webui`, and `admin-ui` on PRs to `main` and manual dispatches. All five builds run independently, and the matrix's result is the lane's verdict; there is no summary job since TASK-15788. PRs to `dev` never select the lane. The builds restore Docker layers (`cache-from: type=gha`) and never save them.

See [Container Image Lifecycle](Container_Image_Lifecycle.md) for the full build and publish pipeline.

### security-required: TEST_MODE-unset suites

The security gate is `security-lane.yml`, a lane of `required-checks.yml` (TASK-15788). The full security suites run on `main` PRs and manual diagnostics. On `dev` PRs the security gate performs static checks.

The "Security suites with TEST_MODE unset" step runs `tests/http_client`, `tests/AuthNZ/unit`, `tests/AuthNZ_Unit`, `tests/Security` and the sentinel `tests/CI/test_unset_test_flags_run.py` with `TLDW_UNSET_TEST_FLAGS=1`, which makes `tests/conftest.py` drop `TEST_MODE`, `TESTING` and `TLDW_TEST_MODE`; the same variable un-skips the sentinel, and `test_license_first_workflow_contracts.py` pins it. AuthNZ means the unit-level suites only, because the integration suites take about 90 shard-minutes. The run is not production parity: `PYTEST_CURRENT_TEST`-keyed branches stay live, and the root conftests' other test settings still apply (`WORKFLOWS_EGRESS_BLOCK_PRIVATE=false`, `WORKFLOWS_EGRESS_ALLOWED_PORTS=*`, `WORKFLOWS_WEBHOOK_ALLOWLIST=*`, `MINIMAL_TEST_APP=1`, the single-user test key). Postgres cases skip (`TLDW_TEST_NO_DOCKER=1`) and run in ci.yml's Postgres shard. A test that fails only here means production code still branches on `TEST_MODE`, `TESTING` or `TLDW_TEST_MODE`.

Reproduce a failure locally: `env -u TEST_MODE -u TESTING -u TLDW_TEST_MODE TLDW_UNSET_TEST_FLAGS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TLDW_TEST_NO_DOCKER=1 PYTHONPATH=. python -m pytest -p pytest_asyncio.plugin -p pytest_timeout <file>`

## Conditional Execution and No-op Behavior

Each required gate is designed to always report a status, so branch protection behaves
deterministically. Between an unknown date and 2026-09-23 it did not; see
[Gate Reporting and the `workflow_run` Admission Path](#gate-reporting-and-the-workflow_run-admission-path),
and check current behaviour rather than assuming.

- If relevant paths changed, the gate executes the checks for the target branch.
- If relevant paths did not change, the gate exits with an explicit no-op success message.
  `E2E Critical (Tier 1 + Journeys)` instead skips its job, which GitHub counts as passing;
  its workflow has no `paths:` filter, so the check always reports.
- If the change-detection job itself fails, the gate reports failure. Before TASK-13462 the gate job was skipped in
  that case, and GitHub counts a skipped required job as satisfied.
- The orchestrator's `detect` job also fails when two backlog task files share an id
  (`Helper_Scripts/ci/check_backlog_task_ids.py`, TASK-13960). That job runs on every PR, backlog-only ones
  included, so a duplicate id turns the required check red even when no backend path changed. Its log names
  each file; renumber the newer one with `task renumber` (AGENTS.md, Backlog.md Task Tracking).
- If the gate's own license wait is cancelled, fails, or reports a negative verdict, the gate reports
  failure. Each required workflow has its own license wait, so a runner that never picks one up affects only
  that workflow. Before TASK-13502 only `backend-required` reported this; the other five were skipped and read as
  passed (seen on #3188, where `container-build-check` showed as satisfied with nothing built).
- Where the license wait runs: since TASK-15788 it is the second step of `required-checks.yml`'s `detect` job,
  right after the checkout it is read from, and no lane runs unless `detect` selected it after the wait passed
  (TASK-15735 had put it in each gate's first job). If that job ends before the wait reports, the gate's refusal says change detection did not finish
  rather than blaming the licence. Hosted runners are shared across the account and often all busy, so each job
  that starts after another waits in the queue again: the separate `await_license` job took about 3 seconds of
  runner time but cost each of those workflows one whole extra queue wait. `container-build-check`, `E2E Critical`
  and the other pull-request workflows still wait in an `await_license` job (`license-first-await.yml`). Both forms
  run one composite action, `.github/actions/license-first-gate`.

Examples:

- UI-only PRs no-op `backend-required`.
- Backend-only PRs no-op `frontend-required`.
- For `main` PRs, `e2e-required` runs on frontend changes and selected backend API/schema/auth paths.
- For `main` PRs, `E2E Critical (Tier 1 + Journeys)` runs on backend, workflow, shared-UI, web or
  extension changes. On `dev` it reports skipped.

## Gate Reporting and the `workflow_run` Admission Path

Tracked as TASK-13355. Every claim below is dated, because the behaviour depends on
repository configuration that changes.

### What was observed, 2026-09-22

With `LICENSE_FIRST_CI_ENABLED` **unset**, required gates did not report at all. Across
four PRs (#2981-#2984) and six pushes, every check reached `CANCELLED` within roughly 40
seconds of each push -- 45 to 50 checks per PR, all six required gates included, with
zero `FAILURE` -- and each PR stayed `BLOCKED` until the gates were re-run by hand. All
four were landed with the procedure below.

### Configuration change, 2026-09-23

`LICENSE_FIRST_CI_ENABLED=true` was set at 05:14:57Z, which is the first of the two
resolutions TASK-13355 offers. It was then tested on PR #2988 and **it does not unblock
pull requests.** What it changes and what it does not:

- `admission` now succeeds instead of skipping. Confirmed: run `35821927623`
  (`event=workflow_run`, created 05:19:24Z) shows `admission / admission:
  completed/success`, where the same job was `SKIPPED` before.
- The admitted run then does the real work and passes. Confirmed: the same run reached
  `completed/success` on all three jobs including `backend-required` itself.
- **But its status never reaches the pull request.** That run's `head_sha` is
  `c2bab8a5`, the tip of `main`, not the PR head `116c9314`. `gh pr checks 2988` still
  lists exactly one check named `backend-required`, the `CANCELLED` one from the
  `pull_request` run.

The cause is a permissions asymmetry. `frontend-license-gate.yml` holds
`statuses: write` and posts its status explicitly against the PR head, which is why
`frontend-license-policy/trusted/dev` does appear on the PR. The six required workflows
hold only `contents: read` and rely on GitHub's implicit check run, which attaches to
their own `head_sha` -- and for a `workflow_run` event that is the default branch.

So only the `pull_request` run can report to a pull request, and that is the run the
admitted one cancels. Enabling the variable makes each PR run the gates twice, neither
occurrence of which unblocks it. **This is a design gap, not a configuration gap**, which
is why resolution A alone is insufficient.

### Fixed, 2026-09-23

PR #2989 scoped the concurrency group by event name, so a `workflow_run` run and a
`pull_request` run no longer share a group and the reporting run survives:

```yaml
group: <workflow>-${{ github.event_name }}-${{ ...pull request number... }}
```

Applied to all 27 workflows carrying both triggers, which is every workflow with a
`pull_request` trigger. It does not weaken admission: the `pull_request` lane already ran
unadmitted, its condition being `github.event_name != 'workflow_run'` with no admission
check, so nothing executes now that did not execute before -- the run is simply allowed to
finish and post its result. Same-event supersede still works, so pushing a new commit
still cancels the previous commit's runs.

Verified on #2989 itself, on both event paths. `pull_request` events read the workflow
file from the head branch, so the PR exercised its own change:

- `opened`: run `35826025283` at `event=pull_request`, `run_attempt=1` (never re-run),
  `conclusion=success`, `head_sha=aa97c71d` matching the PR head exactly.
- `synchronize`: after a rebase push, the audit reached `completed/success` -- the moment
  that previously killed every gate -- and all six gates survived and went green.
- Final tally on that PR: 62 checks `SUCCESS`, zero `FAILURE`, zero `CANCELLED`, against
  the 45 to 50 `CANCELLED` per PR recorded above.

The procedure below is therefore **historical**. It is kept because it is the fallback if
gates ever stop reporting again, and because `Helper_Scripts/ci/land_required_gates.sh`
still implements it.

### Mechanism

Steps 1, 2, 4 and 5 were observed directly. Step 3 is an inference; the evidence for it
is given.

1. A pull-request event fires `Frontend License Gate Audit`, which triggers on
   `pull_request_target` with types `[opened, reopened, synchronize, ready_for_review,
   edited]`. **`edited` is included, so editing a PR description counts.**
2. When that audit completes it fires every workflow declaring
   `workflow_run: [Frontend License Gate Audit]`. Those runs are attributed to the
   default branch, so they do not appear when listing runs for the PR branch -- which is
   what made this hard to see.
3. A `workflow_run` run resolves its concurrency group through
   `github.event.workflow_run.pull_requests[0].number`, the same PR number the
   `pull_request` run used, so both share one group and `cancel-in-progress: true` kills
   the `pull_request` run.

   This started as an inference, because GitHub does not expose which run cancelled
   which. The circumstantial evidence was that cancellations landed about six seconds
   after the audit succeeded, and that `license-first-admission.yml` requires
   `workflow_run.pull_requests` to contain exactly one valid number, so the field that
   collapses the two groups is populated. **The fix confirmed it:** adding
   `${{ github.event_name }}` to the group -- changing nothing else -- stopped the
   cancellations. If the shared group had not been the cause, that change would have had
   no effect.
4. That `workflow_run` run's `admission` job requires
   `vars.LICENSE_FIRST_CI_ENABLED == 'true'`, which was unset before 2026-09-23, so it
   was `SKIPPED`.
5. Each gate job requires `needs.admission.result == 'success'` for `workflow_run`
   events, so it skipped too. Observed as `event=workflow_run` runs of
   `backend-required`, `coverage-required`, `frontend-required` and `pre-commit` all at
   `completed/skipped`.

The run that would have reported a status was cancelled by a run that then reported
nothing.

### Checking the current state

Do not trust the prose above; check. The question that matters is whether the seven
required check *names* reach a conclusion on the pull request, so ask the pull request:

```bash
gh pr checks <pr> --json name,state \
  --template '{{range .}}{{.state}} {{.name}}{{"\n"}}{{end}}' \
  | grep -E "required|container-build-check|E2E Critical"
```

- `SUCCESS` for all seven (`SKIPPED` also passes for `E2E Critical`): gates are reporting,
  nothing to work around.
- `CANCELLED`: the run that would have reported was superseded. Use the landing
  procedure below.
- A name missing entirely: that lane never started for this head.

To see whether the admitted path is doing the work, and against which commit:

```bash
gh api "repos/rmusser01/tldw_server/actions/runs?event=workflow_run&per_page=20" \
  --template '{{range .workflow_runs}}{{.name}} {{.conclusion}} {{.head_sha}}{{"\n"}}{{end}}' \
  | grep -E "required|container-build-check"
```

`skipped` means admission is declining. A conclusion paired with a `head_sha` that is the
default-branch tip rather than the PR head means the work ran but the status landed
somewhere the pull request cannot see -- which is the state recorded above for
2026-09-23.

### Fallback: landing a pull request when gates do not report

Not needed as of 2026-09-23 -- see Fixed above. Use this only if the check below
shows gates being cancelled or skipped again.

`Helper_Scripts/ci/land_required_gates.sh <branch> <pr-number>` automates this. Run it
from a checkout whose branch is already rebased onto the current `dev` and pushed. Pass
`--no-merge` to stop after the gates go green.

The steps it performs, and why each is shaped that way:

1. **Rebase onto the current `dev` and push.** `dev-core-required-gates` uses
   strict/current-base enforcement, so a branch even one commit behind cannot merge, and
   GitHub reports the required checks as "expected" rather than counting those that
   already passed on the older base.
2. **Wait for the audit on that exact head SHA to complete.** Not merely "the latest
   audit" -- a rebase-push spawns a new one, and re-running gates while it is pending
   gets them cancelled when it finishes.
3. **Re-run the seven gates individually, paced roughly 40 seconds apart.** A burst makes
   them cancel each other, and `gh run rerun` fails on a run that is already queued or
   in progress, which silently skips that gate.
4. **Merge once all seven are green**, before anything else lands on `dev`.

**Landing several PRs is serial, not parallel.** Strict-base enforcement means each merge
moves `dev` and puts every remaining PR behind, so each one needs its own
rebase-push-gates-merge cycle, and an unrelated merge landing midway restarts the cycle
for the rest. Four PRs took roughly four hours of wall-clock on 2026-09-22 for this
reason.

Three traps worth stating outright:

- **Do not edit the PR description after opening it** if you want its gates to survive.
  `pull_request_target` fires on `edited`, which spawns an audit and cancels every gate
  run in flight.
- **`--admin` does not bypass either requirement**, and they fail differently. Neither
  ruleset grants an administrative bypass (`current_user_can_bypass: never`), so with
  checks missing `gh pr merge --admin` is refused with *"Repository rule violations found
  / 6 of 6 required status checks are expected"*. Separately, when the branch is behind,
  a plain `gh pr merge` is refused with *"the head branch is not up to date with the base
  branch"*. Merging through the GitHub UI as a user whose own admin bypass applies does
  work.
- **`--squash` is rejected repository-wide**; merges must use `--merge`.

## Merge Queue

Tracked as TASK-13462, decided in [ADR-063](../ADR/063-in-repo-merge-queue.md), designed in
`Docs/superpowers/specs/2026-10-04-merge-queue-design.md` and amended by
`Docs/superpowers/specs/2026-10-11-merge-queue-approve-held-runs-design.md` (TASK-13639).

Strict enforcement means one merge puts every other ready PR behind. The queue serializes that work by updating and
testing the armed PR at the front of the line.

The queue reads all open PRs targeting `dev`, including drafts, in pages of 25. It can read up to 80 pages
(2,000 PRs). If another page remains or a read fails after retries, the run stops before selecting a candidate.
When a run reports a partial line, check the total open PR count against this limit.

The shortened `dev` lane reduces the work after a rebase. Avoid rebasing waiting PRs in bulk. If the
maintainer changes the `dev` ruleset to loose required checks, GitHub can accept checks on a head that no
longer includes the latest `dev`. That saves rechecks and shifts detection of incompatible combinations to
later integration. See [GitHub's strict and loose check settings](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches#require-status-checks-before-merging).

### Mode

The repository variable `MERGE_QUEUE` is the switch. Check it before landing anything:

```bash
gh variable get MERGE_QUEUE
```

- unset or `off`: the queue does nothing. Use the manual procedure (rebase the one PR about to merge, wait for the
  required statuses, merge).
- `dry`: the queue writes what it would do to the `Merge queue` job summary and changes nothing. Manual procedure.
- `on`: the queue acts. Follow the rules below.

### Rules when the queue is `on`

1. Use the queue for every eligible PR, including the owner's and agents' PRs. When reviews settle, use GitHub's
   **Enable auto-merge** action. The GitHub CLI can merge an already mergeable PR immediately even with `--auto`.
   If GitHub already considers the PR mergeable and does not offer **Enable auto-merge**, wait for the queue to clear.
   [GitHub auto-merge documentation](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/incorporating-changes-from-a-pull-request/automatically-merging-a-pull-request) ·
   [GitHub CLI implementation](https://github.com/cli/cli/blob/trunk/pkg/cmd/pr/merge/merge.go)
2. Leave an armed PR's branch to the queue. A hand merge advances `dev` and invalidates the checks the front PR has
   already started.
3. To push more work, disarm first (`gh pr merge <n> --disable-auto`), push, then arm again. Re-arming puts the PR at
   the back of the line.
4. The queue approves an updated PR's required gate run (`required-checks.yml`'s) itself; approving it by hand is harmless.
   It judges every `All required checks pass (v…)` the dev ruleset names, so a ruleset that lists two versions
   during a version bump is judged on both, as GitHub does. Never dispatch
   a required gate by hand to unblock a PR: a dispatched run's check does not count toward the PR's required statuses,
   so the PR stays blocked.
5. An evicted PR gets one comment saying why (conflicts, a gate failed twice, a gate run GitHub would not re-run or
   approve, a gate kept being cancelled, a gate run waiting for someone else's approval, `dev` changed workflow files,
   auto-merge did not fire). Fix the cause and arm
   again.

Fork PRs and PRs opened by bots or apps stay manual. Land them when the queue is empty.

### What the queue does to the front PR

- **Behind `dev`:** requests a rebase with a pinned head. If GitHub reports a rebase conflict and the current PR can
  still take a merge update, it tries merging `dev` into the PR branch with the same pin, which can preserve resolutions
  from an earlier merge. GitHub then holds the new head's `pull_request` runs for approval. For either update, the queue
  dispatches `frontend-license-gate.yml` on `dev` with the PR number, approves the held run of `required-checks.yml`,
  deletes the other held runs, cancels the old head's runs and comments once. A dispatched gate would not count, so the
  queue never dispatches one.
- **A status failed:** re-runs the gate run's failed jobs once (a failed lane re-runs its whole called workflow, then
  the aggregate; the license gate is dispatched on `dev` again), and evicts the PR if it fails a second time on the
  same head. A failure is known only once every lane has finished, because the aggregate needs them all. The
  aggregate also runs in a cancelled run (`if: always()`) and fails there; that failure, from a run attempt that
  ended cancelled, is not counted toward "failed twice", since the queue restarts such a run. A gate run that finished without reporting its check counts as a
  failure; a cancelled gate run is restarted once per head.
- **All green:** checks the head against `dev` (the merge state can lag right after a merge) and waits for
  auto-merge. The merge pushes `dev`, which wakes the queue for the next PR.

The queue deletes held runs for supplemental workflows. pre-commit is a lane now, so it runs on rebased heads too.

### Generated OpenAPI conflicts

A rebase replays individual commits and can recreate a fingerprint conflict that a dev merge previously resolved.
If a branch still conflicts with `dev`, rebase the disarmed branch onto current `dev`. At a generated-file conflict,
resolve any source conflicts first. Regenerate the schema artifacts from that source before continuing the rebase.

```bash
source .venv/bin/activate
python Helper_Scripts/export_openapi_schema.py \
  --fingerprint apps/packages/api-types/openapi.fingerprint.json \
  --paths apps/packages/api-types/paths.d.ts
git add apps/packages/api-types/openapi.fingerprint.json apps/packages/api-types/paths.d.ts
git rebase --continue
```

Verify the artifacts again at the final head if later commits changed the API. Have a maintainer force-push with
lease if needed, then use **Enable auto-merge** to rejoin the queue.

### Three details that surprise people

- **The queue cannot rebase a PR across a change to workflow files.** GitHub does not let an Actions token create or
  update anything under `.github/workflows`. If `dev` gained a workflow change after your branch was cut, the queue
  removes the PR from the line with the steps to take: `git fetch origin dev && git rebase origin/dev`, force-push with
  lease, arm again. After that the queue can rebase it itself until the next workflow change lands.

- `frontend-required.yml` publishes `frontend-required-diagnostic`, never the protected name, on any dispatch.
- The queue wakes on arm, disarm, close, pushes to `dev`, and a failed required check: that run's `queue-tick` job
  dispatches `security-required.yml` on `dev` with `queue_kick=true`, whose `queue-kick` job waits for the failed run to
  finish and then runs the queue. Nothing wakes it on a timer. If the line looks stuck, arming or disarming a PR moves
  it.

### Batching (`MERGE_QUEUE_BATCH`)

Tracked as TASK-15790, decided in [ADR-111](../ADR/111-merge-queue-batching.md), designed in
`Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`. Owner steps:
`Docs/Development/Merge_Queue_Batching_Runbook.md`.

With `MERGE_QUEUE_BATCH=on` (and `MERGE_QUEUE=on`), the queue tests up to `MERGE_QUEUE_BATCH_MAX` (default 4) armed PRs
on one CI cycle and lands them together:

- **Who is batched.** The front PR, when it is behind `dev`, plus the next armed PRs that are green on their own head.
  A PR is never batched if it:
  - touches `.github/workflows/`;
  - has `ci:full` or `run-e2e`;
  - is waiting for a review the PR rule asks for (`reviewDecision` `REVIEW_REQUIRED` or `CHANGES_REQUESTED`);
  - carries a `batch-solo` comment.
- **Candidate.** The queue merges each member's current head (not rebased) onto `dev`'s tip on `queue/batch`. A draft
  PR, `[merge-queue batch] #a #b ...`, runs the required CI on it. The queue approves its held gate runs and dispatches
  `frontend-license-gate.yml` in batch mode, which judges each member's paths with that member's own author.
- **Green.** The queue kick re-checks everything, including that each merge is the clean merge of its parents. Its
  `queue-land` job then fast-forwards `dev` to the candidate with the merge queue App's token, never forced. GitHub
  checks dev's required statuses on that update and marks every member (and the batch PR) merged.
- **Red, refused or stuck.** A red batch, a landing refused twice, a candidate held from landing three times, or a
  license status missing after 2 dispatches gives every member one `batch-solo` comment. Each then goes through the
  one-at-a-time path, which retries a failure once and evicts on the second. A hand-over waits as long as its
  `queue-land` run is live (it may wait for a runner); a kick queued behind that run decides as soon as it ends.
- **Errors.** A transient GitHub error (a 5xx, a rate limit) keeps the batch, and a watch kick tries again; the third
  for one candidate sends its members solo. Any other error on the batch path shows as a `Merge queue batch` warning,
  closes the batch, and the one-at-a-time pass runs. While dev's rules require something a batch cannot meet,
  batching pauses with a warning.
- **Waking.** A passing required run wakes nothing, so watch kicks (`wait_run=watch-<run id>`) follow a candidate, one
  at a time.

Required contexts on `dev` are unchanged. With batching unset or `off`, the queue is exactly the one-at-a-time queue
described above. While `MERGE_QUEUE=on`, agent sessions land PRs only by arming them: never a direct, `--admin` or hand
merge into `dev`. Only the owner bypasses, and only to fix something broken.

### Switching it on (owner)

1. Enable **Allow auto-merge** in repository settings.
2. `gh variable set MERGE_QUEUE --body dry` for about a day; compare the job summaries with what armed PRs do.
3. `gh variable set MERGE_QUEUE --body on` with one low-risk PR first. That run answers the questions listed in the
   spec's rollout section, which cannot be checked without a real queue run. One throwaway PR with a deliberately
   failing gate shows the tick, the kick and the retry, and that the retry's own tick fires when the retry fails too.
   Check on the first PR that the queue's rebase commits (committed by `github-actions[bot]`) do not make the `dev`
   ruleset ask for an approving review: its `require_extra_approval_for_unattributed_changes` is on, and GitHub does not
   say which commits it counts. If they do, switch that option off for `dev`; nothing in the queue can change who
   commits a rebase.
4. Roll back at any time with `gh variable set MERGE_QUEUE --body off`.

## Security Threshold Policy

`security-required` enforces blocking findings at `HIGH`/`CRITICAL` severity with an allowlist.

- Allowlist file: `.github/security/ci-allowlist.yml`
- Every allowlist entry must include:
  - vulnerability id
  - owner
  - expiry date (ISO format)

Expired allowlist entries are ignored by the gate.

## Rollout Status

1. Introduce required lanes and deterministic no-op semantics.
2. Tighten blocking behavior across required lanes.
3. Refine path coupling and flake handling in `e2e-required`.
4. Enforce the required lane names on `dev` with strict/current-base checks.
5. Enforce `container-build-check` with the other required statuses.

The required-status enforcement described in phases 4 and 5 is complete for
`dev` as of 2026-08-29. The controlled TASK-13013.2 proof PR recorded a
failing `coverage-required` check from integration `15368` and GitHub reported
the ready pull request as `BLOCKED`.

## Legacy CI Workflow

The large legacy `.github/workflows/ci.yml` workflow remains available during rollout for broad visibility and historical comparison.
Required merge protection is provided by `required-checks.yml`'s aggregate (TASK-15788).
