# ADR-357: Publication comparisons in Research Radar Reports

**Status:** Accepted
**Date:** 2026-12-20
**Backfilled from:** Not backfilled
**Decision owner:** Watchlists and Research maintainers
**Related task:** TASK-17025
**Related spec/plan:** [RR-09](../Product/Research_Radar_PRD.md), [Phase 5F](../superpowers/plans/2026-12-20-research-radar.md)

## Decision

Compare a topic monitor's distinct works against the union of active topic monitors in the same owner's Watchlist over two adjacent, equal periods of completed UTC publication days, withholding changes when coverage or sample size is insufficient.

## Context

[ADR-352](352-research-radar-monitoring-and-identity.md) retains observations and provider checkpoints. Ingestion order depends on scheduling, recovery and baseline collection. Reports must keep the [frozen daily briefing](353-research-radar-daily-selection.md) separate from a live comparison. [One-hop citation watches](355-research-radar-citation-watches.md) sample a different population.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Group by discovery day | Replaying a backlog would inflate today's count. |
| Use all libraries as the denominator | Unrelated or inaccessible material could affect the reader's result. |
| Store new daily aggregates | Adds invalidation and deletion work before the pilot confirms demand. |

## Consequences

- Read current revisions only. Deduplicate by Watchlist membership. Keep a consistent publication day per work and omit unresolved identities or dates. Show links to the underlying papers. Share means the fraction of this Watchlist's distinct topic works. A paper can belong to multiple topics.
- Use 7 or 30 days per period. Require at least five selected works in each period and complete non-baseline provider windows across both periods for every included monitor. The last day of a window was still in progress, so it needs a later window. Flag partial work, backfills and missing proof. Show descriptive counts separately from any relative change. Zero denominators yield no ratio.
- Keep the operator switch off pending pilot review. Reports are requested on demand, bounded and private. No outbound activity, new jobs, persistence, citation recursion or changes to ranking and alert selection.

## Follow-up

Revisit the sample threshold and measurement cost using matched pilot captures. Confirm that provider date conventions and indexing delays are understood before wider rollout.
