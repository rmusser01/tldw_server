# ADR-343: Research Radar monitoring and work identity

**Status:** Proposed
**Date:** 2026-12-20
**Backfilled from:** Not backfilled
**Decision owner:** Watchlists and Research maintainers, review pending
**Related task:** TASK-16930
**Related spec/plan:** [PRD](../Product/Research_Radar_PRD.md), [Stage 2](../superpowers/plans/2026-12-20-research-radar.md#stage-2--durable-monitoring-and-recovery)

## Decision

Store one owner-scoped academic monitor per managed Watchlists job in the content database, with atomic page checkpoints and separate identities for provider observations, works, Watchlist membership and scheduled occurrences.

## Context

A URL feed cannot represent a dated author query. Providers can report the same DOI, reorder pages or update a preprint. Search snapshots expire. A search can span midnight, a scheduler retry or a query edit. A missed check and a complete empty check need distinct outcomes.

[ADR-003](003-jobs-vs-scheduler-default.md) and [ADR-141](141-watchlists-cadence-ia-and-ecosystem-boundaries.md) keep recurrence in Watchlists. Follow the generation fence in [ADR-322](322-watchlist-schedule-generation-ownership.md), the partial outcome in [ADR-109](109-watchlists-partial-runs.md), [route policy](018-resource-governance-endpoint-policy-and-route-map.md) and [egress policy](026-security-outbound-egress-and-ssrf-policy.md). This proposal leaves existing feed schemas and Research Workspace persistence intact.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Synthetic feeds and scraped items | A fabricated source would give the wrong provenance, lifecycle and lookup permissions. |
| One cron per provider or regular Deep Research runs | Neither coordinates a single local occurrence, a shared budget and per-provider recovery. |
| Deduplicate by title or a single preferred provider | Different works can share a title. Changing provider order would change identity. |
| Save a cursor before processing results | A crash could permanently skip evidence. |

## Consequences

- The authenticated owner supplies the namespace for every lookup, uniqueness constraint and mutation on both SQLite and PostgreSQL. Use an owner write fence and compare revisions. Atomic create reserves a confirmation key, job and pending monitor. A verified schedule attachment activates dispatch. Failed attachment remains recoverable. Edits fence in-flight work. A changed query starts a fresh baseline. Pause and soft delete preserve evidence. A separate confirmed purge removes unreferenced Radar data only.
- Freeze the trigger, nominal local slot and attached generation before queue submission. Scheduled and catch-up attempts share a logical daily identity independent of run ID. Manual checks cannot satisfy a scheduled delivery. Reuse the Watchlists scheduler with isolated dispatch for capable workers. Reject missing or inconsistent academic bindings before resolving feed sources. Keep the capability off until all scheduler producers and workers are upgraded. Disable and drain before rollback.
- Discovery reads bounded UTC windows outside transactions. Verify the live job, monitor, run and checkpoint before each commit. Persist immutable evidence, strong compatible aliases, membership, run matches and any analysis intent together with progress. Treat conflicting identifiers as review candidates. A provider ID connects versions, and an explicit shared identifier can connect a preprint to publication. Similar titles alone never establish equivalence.
- Keep distinct provider observations even when Discovery merges works. Check duplicate IDs across pages. Restart a frozen window on invalid progress, changed counts or expiry. Late indexing requires overlap. Never advance past missing coverage. Confirm author and journal identities during setup, pin them on the revision, and permit later zero-result days. The baseline has no new-work alerts.
- Health checks compare expected slots to receipts independently of queue submission. Keep an overdue record once per slot, bound recovery and distinguish partial, failed and complete-empty checks. Expose counts without query or credential logging. Analysis intents are durable inputs for Stage 3. This decision authorizes no model call, PDF download or delivery.

## Follow-up

Validate fleet readiness, provider limits, key distribution, retention and deletion policy before private activation. Rotate a dedicated continuation key by replaying incomplete windows. Preserve additive tables while disabled. Review owner decisions before enabling a production release.

The [private deployment guide](../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) documents the operational contract. A review of daily polling found that a 24-hour expiry can strand a second page indefinitely when a worker starts late. Use separate authenticated purposes for one-hour identity proofs, 24-hour interactive positions, match cursors and durable worker positions. Only the trusted worker can supply a durable position from the owner database. Never accept that position through an API. Rotation invalidates existing positions and forces bounded replay.
