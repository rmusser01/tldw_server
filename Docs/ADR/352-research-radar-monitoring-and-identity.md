# ADR-352: Research Radar monitoring and work identity

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** Not backfilled
**Decision owner:** Watchlists and Research maintainers
**Related task:** TASK-17017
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
- Freeze the trigger, nominal local slot and attached generation before queue submission. Scheduled and catch-up attempts share a logical daily identity independent of run ID. Manual checks cannot satisfy a scheduled delivery. Recovery of the current local day publishes that day's briefing, because the selection is unique per slot. Recovery of an earlier day adds to the next one. Reuse the Watchlists scheduler with isolated dispatch for capable workers. Reject missing or inconsistent academic bindings before resolving feed sources. Radar is on by default, which the owner decided on 2026-12-22. During a mixed-version upgrade, set `RESEARCH_RADAR_ENABLED=0` until all scheduler producers and workers are upgraded. Disable and drain before rollback.
- Discovery reads bounded UTC windows outside transactions. Verify the live job, monitor, run and checkpoint before each commit. Persist immutable evidence, strong compatible aliases, membership, run matches and any analysis intent together with progress. Treat conflicting identifiers as review candidates. A provider ID connects versions, and an explicit shared identifier can connect a preprint to publication. Similar titles alone never establish equivalence.
- Keep distinct provider observations even when Discovery merges works. Check duplicate IDs across pages. Restart a frozen window on invalid progress or expiry. When only the counts or order change, restart the interrupted date slice in half, once per run, so a busy topic still finishes. Late indexing requires overlap: seven days for arXiv and 14 for OpenAlex, never reaching behind the first silent window, where an older paper would arrive as new. Skip and count a record without a usable title or date instead of blocking the pages behind it. Refuse a page with no usable record. The overlap costs requests, so a busy topic with a low record limit can need several checks to reach its newest papers. Never advance past missing coverage. Confirm author and journal identities during setup, pin them on the revision, and permit later zero-result days. The baseline has no new-work alerts. Only newly stored evidence counts against the record limit, so the overlap cannot use up a check. A provider's update date and the adapter version are bookkeeping and do not create new evidence. Treat the DOI that arXiv registers for a preprint as its arXiv identity.
- Seal positions and proofs with `RESEARCH_RADAR_CONTINUATION_KEY` when it is set. Otherwise derive a key from the server's auth secret with a label for this purpose, so a normal install needs no setup and every process agrees. An invalid dedicated key turns Radar off instead of falling back.
- Ask arXiv for every word of a topic in any order, as OpenAlex does. An exact phrase would report a complete but empty check for most topics.
- Health checks compare expected slots to receipts independently of queue submission. First probe each account through a connection that is closed again, and open its store only when a slot is due or a briefing is unsent. Wait for a free worker before counting an attempt. A slot where every provider failed stays due for its three attempts, except for a citation watch. Keep an overdue record once per slot, bound recovery and distinguish partial, failed and complete-empty checks. Expose counts without query or credential logging. Analysis intents are durable inputs for Stage 3. This decision authorizes no model call, PDF download or delivery.

## Follow-up

The 14-day OpenAlex overlap is an estimate. Compare it with the indexing delays observed in the pilot. Validate fleet readiness, provider limits, key distribution, retention and deletion policy before private activation. Rotate a dedicated continuation key by replaying incomplete windows. Preserve additive tables while disabled. Review owner decisions before enabling a production release.

The [private deployment guide](../Architecture/research.md#research-radar-monitoring-phase-2-private-deployment) documents the operational contract. A review of daily polling found that a 24-hour expiry can strand a second page indefinitely when a worker starts late. Use separate authenticated purposes for one-hour identity proofs, 24-hour interactive positions, match cursors and durable worker positions. Only the trusted worker can supply a durable position from the owner database. Never accept that position through an API. Rotation invalidates existing positions and forces bounded replay.
