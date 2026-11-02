# ADR-087: Evaluations configuration generations and worker ownership

**Status:** Proposed
**Date:** 2026-11-02
**Backfilled from:** Docs/superpowers/specs/2026-07-20-userprofiles-single-update-pipeline-stage2-design.md
**Decision owner:** Requester-approved Stage 2 design; ADR064 applicability reconciliation
**Related task:** TASK-13001.3
**Related spec/plan:** Docs/superpowers/plans/2026-07-25-userprofiles-single-update-pipeline-stage2-implementation-plan.md

## Decision

Fence actual evaluations configuration writes with monotonic reserved/applied generations, bounded killable workers and applied-generation-validated caches.

## Context

An async timeout cannot stop an already running SQLite writer. Without a
reservation and conditional complete-state apply, a timed-out older write can
overwrite a newer configuration; a local cache TTL alone also permits stale
cross-worker limits. This records the approved Stage 2 protocol, not completed
implementation. It does not restore evaluations tiers as usage-quota authority:
accepted ADR064 and the requester's November 2 reconciliation keep all profile
limits as layered overrides. Defaults, expiry reset and direct tier APIs remain
actual configuration writers even though profile limits no longer invoke them.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| to_thread plus wait_for | Timeout/cancellation leaves a writer able to commit later. |
| Conditional generation write without fencing every writer | Direct/default/expiry writers can still restore stale configuration. |
| Evict only the parent cache or rely on TTL | Other workers can serve stale tightened configuration. |
| Restore profile-limit tier writes to exercise the handler | Violates current ADR064 quota authority and adds an unrelated external dependency. |

## Consequences

- One canonical frozen leaf model module is shared by repository, worker,
  limiter and typed effect. Ordered changes share one reservation and one
  complete-state write; duplicates fold in request order.
- A single per-user generation metadata ledger owns both counters, so a
  reservation for an absent user does not create visible default configuration.
  Existing configurations backfill at generation zero. Config/generation reads
  share a snapshot; configuration and applied-generation writes share a fenced
  transaction. Expiry persists the complete resolved FREE configuration and
  clears expiry, rather than retaining obsolete numeric values.
- Reservation commits a new token in a bounded child. A separate bounded child
  reads/merges/writes only if the token remains current, atomically advancing
  applied_generation with configuration. Stale tokens are no-ops, not success.
- Default creation, expiry reset and direct tier administration use the same
  repository. Usage/tracking inserts remain outside this configuration fence.
- Finite SQLite busy time and parent deadlines bound work. Cancellation/timeout
  terminates, then kills and reaps before returning; an unreaped child removes
  readiness and invokes process-fatal supervisor handling.
- Success requires child reap and local limiter-cache eviction. Cached values
  are usable only after a nonblocking bounded applied-generation read matches;
  read failure never falls back to a possibly stale value. TTL is retention.
- The protocol prevents stale final state, not distributed atomicity with an
  AuthNZ commit. No outbox, compensation or cross-database transaction is added.
- The typed SetEvaluationLimits capability is retained, but current profile
  limit planning emits only local override mutations and postcommit effective
  quota-cache invalidation, never CUSTOM selection or tier-store writes.

## Follow-up

Task 12 verifies all configuration writers, migration/backfill, independent
caches, process termination/reaping and cancellation before this record is
accepted. Task 13 verifies the applicable dispatch/commit boundaries. Preserve
accepted ADR064/085 rationale and existing per-user evaluations DB routing.
