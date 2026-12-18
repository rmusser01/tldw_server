# ADR-335: Verify the reviewed tree and the main merge before release

**Status:** Proposed
**Date:** 2026-12-18
**Backfilled from:** not backfilled
**Decision owner:** Repository maintainer
**Related task:** TASK-16556
**Related plan:** [Main merge validation](../superpowers/plans/2026-12-18-main-merge-validation.md)

## Decision

For a fresh release, verify the aggregate for the merged PR against the exact base and head,
require the same Git tree on the resulting two-parent merge, and require successful full
release qualification on that exact main push. The standalone verifier applies the same checks.

## Context

[ADR-115](115-single-required-check.md) reserves the aggregate for PRs. GitHub associates its jobs
with the PR head and can clear the run's PR list after branch deletion. [ADR-096](096-tiered-development-and-release-ci.md)
already qualifies the publication commit. The two runs establish different facts. A PR verdict alone
cannot verify the published commit, and a push qualification alone omits required PR lanes.

## Alternatives considered

| Option | Reason for rejection |
| --- | --- |
| Report the aggregate on every push | Could satisfy a PR context on a shared commit and duplicates CI. |
| Use a green second parent alone | Misses changed merge trees and checks for other bases or PRs. |
| Accept any successful run for the SHA | Can hide a superseding failure or an incomplete rerun. |

## Consequences

The workflow run title records target, PR number and base SHA. The helper checks GitHub Actions
workflow paths, events, SHAs and attempt-specific jobs. Keep the naming contracts in sync.
If the promotion branch is behind, bring it up to date before merging. Missing evidence, including
expired history or a partial rerun missing required jobs, stops verification. Re-run the complete
original workflow if necessary. The independent PR qualification and trusted license remain
branch protections. No new check names are posted on push and the rulesets are unchanged.
