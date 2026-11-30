# ADR-115: Report PR CI as one required check from one orchestrator

**Status:** Proposed
**Date:** 2026-11-30
**Decision owner:** Repository maintainer
**Related task:** TASK-15788
**Related spec/plan:** `Docs/superpowers/specs/2026-11-30-single-required-check-design.md`

## Decision

PR CI runs as one workflow, `required-checks.yml`.

- **Pull requests only.** The workflow runs for pull requests into dev and main, and on nothing else. A push or
  dispatch run would publish the required names on a commit that is also a PR head. Push-time work (pre-commit and
  its cache save) moves to `post-merge.yml`, whose check names no ruleset requires.
- **One `detect` job** waits for the license audit and classifies the change once. It fails open: a change under
  `.github/`, to the planner or to the path classifier, an empty diff or a failed classifier runs every eligible
  lane.
- **Lanes:** the former gate workflows, now `workflow_call` children, each called only when `detect` selected it.
- **One aggregate**, `All required checks pass (v1)`, is the only required check besides the trusted license status.
  It never skips. It fails when a selected lane did not succeed, an unselected lane did not skip, detection did not
  finish, or the license wait did not pass. Its name carries a version that changes together with the ruleset when
  its definition changes.
- **The merge queue** judges that one context from that one workflow.
- **Caches:** pull requests restore and never save; pushes to `dev` and `main` save (post-merge.yml).
- **Heavy E2E** leaves required `dev`-PR CI. On `dev` it runs nightly (all browser tiers) and for a PR labelled
  `run-e2e`, which it then gates, never on push. `main` PRs keep full E2E.
- **Rulesets:** `dev-core-required-gates` requires the aggregate instead of the seven contexts. After that switch,
  `main-full-ci` requires it next to `Main PR release qualification`, so the lanes that run on main PRs are required
  there too.

This changes the required-context part of [ADR-106](106-dev-pr-sanity-only.md): `dev` PRs require one aggregate
instead of seven contexts, four of which only reported skipped jobs. What each lane runs on `dev` and `main` is
unchanged, except that pre-commit becomes part of the required check. [ADR-063](063-in-repo-merge-queue.md)'s
queue rules stand; one run per head is the gate.

## Context

- **The shared hosted-runner pool is the constraint.** It is capped at about 40 concurrent jobs and often
  throttled, so every job and every serial hop waits in the queue.
- **Seven workflows cost seven checkouts and seven queue slots.** Each had its own change detection, license wait
  and gate job, and on most PRs most of them only printed "No-op pass".
- **Checkout dominated those jobs**: a full-history checkout took 22-44 s in each of them.

## Alternatives considered

| Option | Reason |
| --- | --- |
| Keep seven workflows, each waiting for the license inside its first job (TASK-15735) | Two hops per workflow, but seven checkouts, seven queue slots and seven required contexts per PR. |
| Run every lane unconditionally and skip `detect` | One fewer hop, but a runner per lane on every PR, even for a docs change. |
| Switch the ruleset first, then merge the orchestrator | Nothing could merge between the switch and the merge, and a revert would need the ruleset reverted too. |
| Copy the seven names from the aggregate with the Checks API | The aggregate would need `checks: write` in a workflow that runs pull-request code, and it could then post checks on any commit. |

## Consequences

- **Fewer jobs.** A `dev` PR starts 3-5 jobs instead of 7. Serial hops go from 2 to 3, but the extra hop is a
  tiny job with no checkout.
- **Failures are known later.** The aggregate waits for every lane, so a failure is known only when the slowest
  lane finishes.
- **The queue retries failed lanes together**, once.
- **The transition needs a few steps.** The orchestrator PR reports both shapes and is landed with the queue
  paused. The owner then switches the dev ruleset and adds the aggregate to the main ruleset, and a follow-up
  removes the transition jobs.
- **Dev learns of E2E regressions a night late** unless a PR carries `run-e2e`; main PRs still catch them before a
  release.
