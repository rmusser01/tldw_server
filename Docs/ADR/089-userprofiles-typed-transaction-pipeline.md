# ADR-089: Typed UserProfiles command owns the update transaction

**Status:** Proposed
**Date:** 2026-11-02
**Backfilled from:** Docs/superpowers/specs/2026-07-20-userprofiles-single-update-pipeline-stage2-design.md
**Decision owner:** Requester-approved Stage 2 design; current execution reconciliation
**Related task:** TASK-13001.3
**Related spec/plan:** Docs/superpowers/plans/2026-07-25-userprofiles-single-update-pipeline-stage2-implementation-plan.md

## Decision

Replace the single-update path with one recursively immutable typed plan executed by a transport-neutral command service that owns the AuthNZ transaction and exactly one profile-version anchor touch.

## Context

The approved Stage 2 design rejects a second validation/execution pass through
the legacy facade. Existing adapters still use the flat implementation, so WP3
must introduce infrastructure without breaking those callers. Membership
transaction/authorization/lock ordering is already governed by ADR085; this
record does not replace it. The typed implementation is not complete at this
record's creation, hence Proposed rather than an implementation claim.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Split the old facade into similarly large validation/execution classes | Repeats catalog dispatch and preserves effect coupling. |
| One strategy per catalog key | Adds unnecessary classes and registration burden instead of grouping stable storage behavior. |
| Rewrite live contracts before migrating callers | Breaks working intermediate checkpoints and leaves incompatible transaction ownership. |
| Runtime switch or public connection bridge | Creates a second active single-update path or defeats the command's commit ownership. |

## Consequences

- Commands exclude transport modes/connections; results distinguish accepted
  from committed applied keys and expose only stable domain failures.
- Planner policy is pure; volatile authorization is rechecked under the
  complete total-order lock set before mixed request-order execution.
- Storage executors use only the supplied transaction. Non-touch writes use
  caller-owned anchors; the command computes one exact final touch from all
  pre/post version floors, including future inherited timestamps.
- Known failures raise rollback control flow inside the established transaction
  gateway and become results only outside it. Never retry a body/effect/commit.
- Required effects precede commit; best-effort cache effects follow confirmed
  commit. Cancellation is not swallowed, and cross-store effects are not a
  distributed transaction.
- Typed command orchestration stays dormant in UserProfiles/pipeline until WP4
  cuts all five adapters over together. WP3 may share pure validation policy
  with the existing facade without activating a second command path. WP5
  removes obsolete single-update code but retains
  UserProfileUpdateService as the bulk-only partial-success facade.
- ADR064 remains quota authority: profile limits are layered overrides and do
  not emit evaluations tier writes. Current requester approval explicitly
  reconciles the older Stage 2 effect mapping.

## Follow-up

Verify Tasks 9-13, exact lock/version/rollback behavior on SQLite and official
isolated PostgreSQL, privacy/structural boundaries and independent review before
accepting this record. Complete adapter migration and removal in WP4/WP5.
