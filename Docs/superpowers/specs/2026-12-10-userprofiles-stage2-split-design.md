# UserProfiles Stage 2 Split Delivery

- **Status:** Split approved by requester on 2026-12-10
- **Tracking:** TASK-13001
- **Reference:** [PR #3696](https://github.com/rmusser01/tldw_server/pull/3696), head `92bfcda5ec4191c8463b360442d599fd3f4136f7`
- **Discovery base:** `abf356d739c46b1eb0c049a28cb9e121322d27c1`

## Intent

Deliver the WP3-WP5 runtime in smaller PRs after the original draft diverged from
dev. Keep all five live single-update callers on one transaction owner at every
merge point. Preserve current dev behavior, including fixes that landed after
the original draft was qualified. The [Stage 2 design](2026-07-20-userprofiles-single-update-pipeline-stage2-design.md)
still governs runtime behavior; this document changes the delivery order.
Use the [reference implementation plan](https://github.com/rmusser01/tldw_server/blob/92bfcda5ec4191c8463b360442d599fd3f4136f7/Docs/superpowers/plans/2026-07-25-userprofiles-single-update-pipeline-stage2-implementation-plan.md)
for task boundaries and qualification scope, not as proof against current dev.

## Approaches

- **One refreshed runtime PR:** fewer merge points, but reviewers would again
  have to assess evaluations persistence, identity writes, startup, and
  removals together. The requester chose to split this work instead.
- **Four sequential PRs:** isolate active evaluations fencing, the inactive
  typed core, the atomic live cutover, and legacy removal. Do not split the
  cutover by endpoint or introduce a flag: either would create two live
  single-update paths with different transaction behavior.

## PR 1: Evaluations Configuration Writes

Tracking: TASK-16439. [PR 1 implementation plan](../plans/2026-12-10-evaluations-config-fencing-pr1.md).

Port the generation-fenced configuration writer against dev's current database
owner and limiter, using Task 12 and `60fc34981e` as references. Route active
configuration writes for default creation, expiry reset, tier upgrades, and
any additional dev writers through the same reservation and apply rules.
Retain compatible imports for existing consumers. Keep usage accounting,
evaluation runs, generated files, collection cleanup, and ownership/RLS out
of scope. Provision generation state only through the managed existing-store
paths. PR 1 hands off the upgrade capability and does not add profile startup
discovery or change dev's existing default-store initialization.

Qualify existing-store upgrade, stale and concurrent reservations, fresh
committed snapshots instead of a second cache, expiry/default/upgrade paths, cancellation,
worker deadlines and reap. Preserve any stronger current dev controls. This
PR changes a live evaluations path but leaves profile callers alone.

## PR 2: Typed Profile Command Core

After PR 1 lands, port the typed contracts, planner, executors, transaction
orchestration, effects, and pure response mappings from Tasks 9-11 and 13-15.
Reuse the existing transaction/version gateways and the ordered membership
writer. Introduce only the narrow connection-bound staging those tests need.
Where policy is shared with the live bulk facade, keep ordering, receipts,
partial-success behavior, and version touches unchanged.

No production caller or startup path activates the new core here. Leave the
legacy flat single-update service intact until the next PR. Use real SQLite
and official PostgreSQL fixtures to verify rollback, cancellation,
contention, one-slot operation, earliest required user locks, and one final
monotonic version touch, including inherited floors and no-op/dry-run cases.
Retain dev's fail-fast behavior for nested same-task SQLite writes.

Qualify the final identity transaction behavior directly in the core. A
wrong password that dev counts commits only the attempt count, before any
profile mutation. A real address change commits its counter and recovery
history with the address. Keep ADR-104's two-change limit across ordered
email entries; no-ops consume no allowance. An over-limit atomic command
cannot commit partial profile writes or counts. Check duplicate email
entries on exact dev, and record any observed discrepancy with the accepted
cap separately before cutover. Prove that failure and Retry-After reflect
persisted state, not a count rolled back with the batch.

Distinguish an acknowledged commit followed by connection cleanup failure
from a failed or uncertain commit, using dev's existing pool signal. Keep
the acknowledged result, with sanitized cleanup handling; do not retry the
body. Do not emit committed effects for a failed or uncertain commit. Cover
both dispositions on the relevant backends before any caller is moved.

## PR 3: Atomic Caller Cutover

Switch v1 self, v2 self, admin single, deprecated PUT, and Chatbooks restore
together, with pool-bound API and standalone worker startup ownership. Carry
the lifetime fixes from WP5 into this PR; callers must not construct a service
or borrow a second connection during a request. Keep legacy read contracts
and the active bulk facade. Preserve the existing CLI entry point and
readiness/cleanup behavior.

Before publishing readiness, the startup owners upgrade existing supported
evaluations stores using PR 1's managed owner path, then verify them
read-only. A failed upgrade or verification of a supported existing store
keeps the owner unready. Do not create a missing per-user store and do not
move schema work into a profile request. Verify the already-managed AuthNZ
schema on the canonical post-seed pool.

Characterize current dev before switching handlers. Preserve account lock and
take-back behavior, reauthentication, 403/423/429 responses and Retry-After,
committed email history and post-commit notice, archive profile-email
exclusion, and the bulk self-email ban with per-user receipts. Exercise the
core's count-only refusal and committed-result handling through the live
adapters; keep rollback paths free of success audit, notification, and version
touches. Email from the archive profile section stays excluded; archived
settings remain subject to the existing catalog and authorization rules. A new
restore-wide exclusion policy is out of scope. Preserve all other public
response, dry-run, and quota behavior as observed on the current base.

Run caller contracts, privacy and fault controls, the real SQLite and
PostgreSQL matrix (including identity rate limits, lock and take-back),
and app/standalone startup and cleanup. Compare live OpenAPI to exact dev.

## PR 4: Legacy Removal And Release Gates

After all five live callers have moved, remove only obsolete flat
single-update modules. Inventory current consumers and port unique legacy
test behavior before deletion. Preserve the real bulk facade and read
contracts. Qualify the import/write ownership checks and run the full
Stage 2 release matrix, live OpenAPI comparison, and touched-scope static
and security checks on this integrated tree.

## Delivery Rules

- Keep #3696 and its original branch unchanged as the reference. Port
  coherent changes onto current dev, not the entire old stack onto an old
  base, and omit work already landed on dev. Dependent slices may be prepared
  locally; open each against dev only after its prerequisite is verified on
  dev and its own applicable release checks and independent review are
  complete.
- Before each slice, confirm the live base, rerun the affected checks, and
  record exact head and evidence. Reuse proven unaffected results only with
  exact source/fixture equivalence; reproduce any inherited failure on the
  same base before attributing it. Do not relax assertions or CI policy.
- Use a Backlog.md task per reviewable slice via backlog-py. Opening the
  replacement PRs does not authorize merging or arming. The Change summary
  waiver for #3696 does not transfer to the new PRs. Do not close the old
  draft without owner direction.

**ADR check:** No new architecture decision for delivery order. Keep accepted
[ADR-064](../../ADR/064-usage-quotas-per-user-limits.md),
[ADR-085](../../ADR/085-authnz-membership-writer-transaction-and-version-ownership.md),
and [ADR-104](../../ADR/104-account-security-lock.md). Preserve the existing
proposed evaluations and typed-pipeline decisions as Proposed, publishing
each with its relevant slice and matching published mirror at an unused ID.
Dev already owns ADR-107; check live dev and open PRs before assigning IDs.
