# ADR-152: Reverse-image search authority and storage

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Previously approved reverse-image search design on `codex/reverse-image-search` at `587d428bd7`
**Decision owner:** Project maintainer and design review
**Related task:** TASK-16188
**Related spec/plan:** `Docs/Design/2026-09-05-reverse-image-search-tools-design.md`

## Decision

Expose sources, similarity, and identification as three MCP tools with equivalent REST operations backed by one server-owned service. Reuse owner-scoped MediaFiles originals and store transient staging grants separately from durable uploads.

## Context

Image search can send public URLs or private image bytes to a selected provider. Both caller surfaces need the same authorization, outbound policy, resource accounting, and cleanup semantics. Owned upload references already have an identity and lifecycle in MediaFiles.

## Alternatives considered

| Option | Reason for retaining the approved design |
| --- | --- |
| Put provider adapters inside MCP | REST callers would need a second path for the same checks. |
| Store search uploads separately | This would create a second durable ownership and retention model. |
| Use request-local counters for each adapter | Shared deployment quotas and backend concurrency would be unenforceable across workers. |

## Consequences

- Administrative backend grants, per-operation checks, and the selected private submission mode all apply before acquisition or provider calls.
- Public acquisition uses the shared policy from [ADR-026](026-security-outbound-egress-and-ssrf-policy.md). Administrator-configured backends use origin-scoped authority in the style of [ADR-090](090-configured-searx-egress-policy.md). MCP output follows [ADR-033](033-mcp-unified-stdio-contract-hardening.md).
- Durable uploads publish a MediaFiles ID after storage readback. An externally reachable staging grant is short-lived, quota-limited, revocable, and uses shared records and bytes in multi-instance deployment.
- Multi-worker admission requires shared, fail-closed enforcement. The operator may explicitly select process-local admission for a single worker.
