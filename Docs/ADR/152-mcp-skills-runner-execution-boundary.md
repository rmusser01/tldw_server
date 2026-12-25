# ADR-152: Verify a Skill snapshot before paid MCP execution

**Status:** Proposed
**Date:** 2026-12-10
**Backfilled from:** not backfilled
**Decision owner:** MCP Skills workstream
**Related task:** [TASK-2294.3.3](../../backlog/tasks/task-2294.3.3%20-%20Add-strict-MCP-Skills-snapshot-loader-and-opt-in-runner.md)
**Related spec/plan:** [Design](../superpowers/specs/2026-07-23-mcp-skills-model-only-runner-design.md), [implementation plan](../superpowers/plans/2026-12-10-mcp-skills-runner-implementation-plan.md)

## Decision

The opt-in, effectful `skills.run` tool can invoke one model completion only
after proving exact current visibility of a single-file, owner-scoped Skill
snapshot under enforcing Context Integrity and releasing its database checkout.

Before execution or replay, the embedded host must independently authorize
the effectful tool and the named Skill. Resolve the current MCP Hub assignment
for the authenticated user and active scopes on every preparation. Require
an allowed tool pattern and a matching explicit `Skill(name)` decision.
An `ask` also requires an active Hub approval bound to the assignment, approval
policy, user context, conversation, active scope, Skill and exact arguments.
No approval overrides denial. This decision is part of the shared preparation
path, not the gateway, module, or model adapter.

## Context

Read-only Skill discovery and authoring support compatibility features that
do not establish execution authority. A billable call may also transmit
information outside the server. An execution snapshot must therefore bind
authorization to the exact captured bytes, rather than to a catalog cache
or a previous registry digest. If complete visibility cannot be proved without
reading supporting files, return the same outcome as a missing Skill.

[ADR-020](020-db-management-per-user-paths-and-content-backend.md) governs owner
paths and [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md)
governs checkout ownership. The proposed
[ADR-092](092-postgresql-skills-registry-owner-boundary.md) describes the owner
boundary used by the PostgreSQL registry. Existing completion-port work
implements the boundaries described in proposed
[ADR-086](086-authoritative-provider-credential-scope.md),
[ADR-087](087-mcp-durable-provider-accounting.md), and
[ADR-088](088-mcp-certified-completion-lifecycle.md).

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Reuse the read-only Skill loader before running a model | Compatibility coercion, discovery caching, and supporting-file reads are not an execution authorization boundary. |
| Rely on gateway permission rules alone | Direct mounted requests do not traverse the gateway, and unmatched rules are not positive authorization. |
| Hold the owner checkout while the model runs | Provider delay would extend database ownership past the moment the immutable snapshot is complete. |
| Wrap the managed completion port in a second provider timer or transport | This splits cancellation and accounting ownership and can discard a receipt the adapter already accepted. |

## Consequences

- Keep authoring and read-only calls unchanged. An extra file, restrictive
  platform, or unavailable enforcing resolver can prevent effectful use.
- Bound snapshot capture and checkout release separately. Reserve the adapter's
  run and cleanup time before dispatch and bound prompt expansion before
  allocating it.
- Reuse standard MCP authorization and replay. The existing managed port owns
  model credentials, egress, moderation, provider deadlines, and accounting.
  There are no tools, supporting files, retries, or fallbacks during a run.

## Follow-up

Implement and qualify `TASK-2294.3.3` before exposing the opt-in tool. Scope
nested execution separately.
